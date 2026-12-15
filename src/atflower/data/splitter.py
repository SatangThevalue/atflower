"""
Deterministic Stratified Dataset Splitter, Pre-Resizer & Canonical `data.yaml` Generator.

Ensures that YOLOv8, YOLO11, and YOLO26 train and evaluate on the EXACT same split
(identified by an immutable `dataset_sha256` fingerprint) and strict 10-class schema from
`configs/classes.txt`.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps

from atflower.config import (
    ClassRegistry,
    PipelineConfig,
    load_class_registry,
    resolve_project_path,
)
from atflower.data.augmenter import OfflineAugmentResult, augment_train_split
from atflower.data.auto_policy import AutoAugmentationDecision, compute_auto_augmentation_policy
from atflower.data.calibration import export_hailo_calibration_set
from atflower.data.diagnostics import PretrainDiagnosticsResult, generate_pretrain_diagnostics
from atflower.data.label_studio import SampleRecord, ingest_label_studio_exports
from atflower.data.validator import validate_and_clean_records
from atflower.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class PrepareResult:
    prepared_dir: Path
    data_yaml_path: Path | None
    qa_report_path: Path
    split_manifest_path: Path
    dataset_sha256: str
    split_counts: dict[str, int]
    qa_report: dict[str, Any]
    calib_summary: dict[str, Any] | None
    auto_decision: AutoAugmentationDecision | None = None
    augment_result: OfflineAugmentResult | None = None
    diagnostics: PretrainDiagnosticsResult | None = None


def _stratified_group_split(
    records: list[SampleRecord],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[SampleRecord]]:
    """
    Deterministic stratified split grouped by MD5 hash (zero data leakage)
    and stratified by `primary_class_id` so every class (including smallest class)
    is proportionally represented across train, val, and test.
    """
    rng = random.Random(seed)

    # Group by MD5 so identical images can NEVER cross split boundaries
    md5_groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        md5_groups[rec.md5].append(rec)

    strata: dict[int, list[str]] = defaultdict(list)
    for md5 in sorted(md5_groups.keys()):
        primary_cid = md5_groups[md5][0].primary_class_id
        strata[primary_cid].append(md5)

    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}

    for cid in sorted(strata.keys()):
        group_ids = list(strata[cid])
        rng.shuffle(group_ids)
        n = len(group_ids)
        if n == 1:
            n_train, n_val, n_test = 1, 0, 0
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        else:
            n_test = max(1, int(round(n * test_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            n_train = n - n_val - n_test
            if n_train < 1:
                n_train = 1
                remaining = n - 1
                n_val = max(1, remaining // 2)
                n_test = remaining - n_val

        train_ids = group_ids[:n_train]
        val_ids = group_ids[n_train : n_train + n_val]
        test_ids = group_ids[n_train + n_val :]

        for gid in train_ids:
            splits["train"].extend(md5_groups[gid])
        for gid in val_ids:
            splits["val"].extend(md5_groups[gid])
        for gid in test_ids:
            splits["test"].extend(md5_groups[gid])

    for split_name in splits:
        splits[split_name].sort(key=lambda r: r.unique_output_stem)

    return splits


def _compute_dataset_sha256(
    splits: dict[str, list[SampleRecord]],
    registry: ClassRegistry,
    auto_decision: AutoAugmentationDecision | None = None,
    augment_result: OfflineAugmentResult | None = None,
) -> str:
    """Deterministic SHA-256 over authoritative classes + exact split membership + augmentation policy."""
    hasher = hashlib.sha256()
    hasher.update("\n".join(registry.names).encode("utf-8"))
    if auto_decision is not None:
        policy_sig = json.dumps(
            {
                "offline_enabled": auto_decision.offline_enabled,
                "target_min_per_class": auto_decision.target_min_per_class,
                "max_aug_per_image": auto_decision.max_aug_per_image,
                "recommended_online_preset": auto_decision.recommended_online_preset,
            },
            sort_keys=True,
        )
        hasher.update(f"\n[policy]{policy_sig}\n".encode("utf-8"))
    for split_name in ("train", "val", "test"):
        hasher.update(f"\n[{split_name}]\n".encode("utf-8"))
        for rec in splits[split_name]:
            box_sig = ";".join(b.to_yolo_line() for b in rec.boxes)
            line = f"{rec.unique_output_stem}|{rec.md5}|{box_sig}\n"
            hasher.update(line.encode("utf-8"))
    if augment_result is not None and augment_result.added_entries:
        hasher.update(b"\n[train_offline_augmented]\n")
        for entry in sorted(augment_result.added_entries, key=lambda e: e.stem):
            box_sig = ";".join(b.to_yolo_line() for b in entry.boxes)
            line = f"{entry.stem}|{entry.d4_op}|{entry.lighting_op}|{box_sig}\n"
            hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def _save_prepared_image(
    src_path: Path,
    dst_path: Path,
    max_side: int | None,
    jpeg_quality: int,
) -> tuple[int, int]:
    """Save EXIF-corrected image (fast BILINEAR pre-resize, no slow optimize=True) as clean JPEG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if max_side is not None and max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            im = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
            w, h = new_w, new_h
        im.save(dst_path, format="JPEG", quality=jpeg_quality)
    return w, h


def prepare_dataset(
    pipeline_cfg: PipelineConfig,
    input_dir: Path | None = None,
    prepared_dir: Path | None = None,
    classes_file: Path | None = None,
    base_dir: Path | None = None,
    dry_run: bool = False,
) -> PrepareResult:
    """
    End-to-end Stage 1 Data Preparation:
      1. Load strict 10-class master schema from `configs/classes.txt`.
      2. Ingest all Label Studio folders & remap local class IDs strictly into Master IDs (0..9).
      3. Run QA checks, MD5 deduplication, and micro-box filtering.
      4. Deterministic stratified split (train/val/test) + compute immutable `dataset_sha256`.
      5. Unless `dry_run=True`, write pre-resized images, YOLO labels, `data.yaml`, and `hailo_calib/`.
    """
    resolved_classes = classes_file or resolve_project_path(pipeline_cfg.dataset.classes_file, base_dir)
    resolved_input = input_dir or resolve_project_path(pipeline_cfg.dataset.input_dir, base_dir)
    resolved_prepared = prepared_dir or resolve_project_path(pipeline_cfg.dataset.prepared_dir, base_dir)

    io_workers = max(1, int(pipeline_cfg.dataset.io_workers))
    registry = load_class_registry(resolved_classes)
    raw_records, ingestion_stats = ingest_label_studio_exports(
        input_dir=resolved_input,
        registry=registry,
        min_bbox_norm_size=pipeline_cfg.dataset.min_bbox_norm_size,
        io_workers=io_workers,
    )
    validated = validate_and_clean_records(
        records=raw_records,
        ingestion_stats=ingestion_stats,
        registry=registry,
        dedup_policy=pipeline_cfg.dataset.dedup_policy,
        drop_empty_labels=pipeline_cfg.dataset.drop_empty_labels,
    )

    ratios = pipeline_cfg.dataset.split_ratios
    splits = _stratified_group_split(
        records=validated.records,
        train_ratio=ratios.train,
        val_ratio=ratios.val,
        test_ratio=ratios.test,
        seed=pipeline_cfg.project.seed,
    )

    train_class_counts = Counter(
        rec.primary_class_id for rec in splits["train"] if rec.primary_class_id >= 0
    )
    auto_decision = compute_auto_augmentation_policy(
        train_class_image_counts=dict(train_class_counts),
        offline_cfg=pipeline_cfg.dataset.offline_augment,
        online_preset_requested=pipeline_cfg.training.augment_preset,
    )
    logger.info(
        "Auto-Augment Policy: offline=%s (target=%d/class) | online_preset='%s'",
        auto_decision.offline_enabled,
        auto_decision.target_min_per_class,
        auto_decision.recommended_online_preset,
    )

    resolved_prepared.mkdir(parents=True, exist_ok=True)
    qa_report_path = resolved_prepared / "qa_report.json"
    split_manifest_path = resolved_prepared / "split_manifest.json"
    diagnostics_dir = resolved_prepared / "diagnostics"

    augment_result: OfflineAugmentResult | None = None
    data_yaml_path: Path | None = None
    calib_summary: dict[str, Any] | None = None

    if not dry_run:
        # Clean old images/labels subdirs to avoid stale files from prior runs
        for sub in ("images", "labels"):
            sub_path = resolved_prepared / sub
            if sub_path.exists():
                shutil.rmtree(sub_path)

        prepared_image_map: dict[str, Path] = {}
        save_tasks: list[tuple[SampleRecord, Path, Path]] = []
        for split_name in ("train", "val", "test"):
            img_dir = resolved_prepared / "images" / split_name
            lbl_dir = resolved_prepared / "labels" / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)

            for rec in splits[split_name]:
                out_img = img_dir / f"{rec.unique_output_stem}.jpg"
                out_lbl = lbl_dir / f"{rec.unique_output_stem}.txt"
                prepared_image_map[rec.unique_output_stem] = out_img
                save_tasks.append((rec, out_img, out_lbl))

        logger.info(
            "[Prepare] Pre-resizing & writing %d images + labels (io_workers=%d, max_side=%s)...",
            len(save_tasks),
            io_workers,
            pipeline_cfg.dataset.pre_resize_max_side,
        )

        def _write_one(task: tuple[SampleRecord, Path, Path]) -> None:
            rec, out_img, out_lbl = task
            _save_prepared_image(
                src_path=rec.image_path,
                dst_path=out_img,
                max_side=pipeline_cfg.dataset.pre_resize_max_side,
                jpeg_quality=pipeline_cfg.dataset.jpeg_quality,
            )
            label_content = "\n".join(b.to_yolo_line() for b in rec.boxes)
            out_lbl.write_text((label_content + "\n") if label_content else "", encoding="utf-8")

        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            completed = 0
            step = max(1, len(save_tasks) // 5)
            for _ in pool.map(_write_one, save_tasks):
                completed += 1
                if completed % step == 0 or completed == len(save_tasks):
                    logger.info("[Prepare] Progress: %d/%d images written", completed, len(save_tasks))

        # Layer 2: Train-Only Offline Class-Balanced Augmentation (strictly post-split!)
        if auto_decision.offline_enabled and auto_decision.target_min_per_class > 0:
            augment_result = augment_train_split(
                train_records=splits["train"],
                prepared_train_img_dir=resolved_prepared / "images" / "train",
                prepared_train_lbl_dir=resolved_prepared / "labels" / "train",
                diagnostics_dir=diagnostics_dir,
                registry=registry,
                target_min_per_class=auto_decision.target_min_per_class,
                cfg=pipeline_cfg.dataset.offline_augment,
                jpeg_quality=pipeline_cfg.dataset.jpeg_quality,
                seed=pipeline_cfg.project.seed,
                io_workers=io_workers,
            )

        # Write authoritative classes.txt copy & canonical data.yaml
        (resolved_prepared / "classes.txt").write_text(
            "\n".join(registry.names) + "\n", encoding="utf-8"
        )
        data_yaml_path = resolved_prepared / "data.yaml"
        data_yaml_obj = {
            "path": str(resolved_prepared),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "nc": registry.num_classes,
            "names": registry.as_yolo_names_dict(),
        }
        data_yaml_path.write_text(
            yaml.safe_dump(data_yaml_obj, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        calib_summary = export_hailo_calibration_set(
            split_records=splits,
            prepared_image_map=prepared_image_map,
            output_dir=resolved_prepared,
            registry=registry,
            num_samples=pipeline_cfg.dataset.hailo_calib_samples,
            target_imgsz=pipeline_cfg.export.imgsz,
            seed=pipeline_cfg.project.seed,
            io_workers=io_workers,
        )

    dataset_sha256 = _compute_dataset_sha256(
        splits=splits,
        registry=registry,
        auto_decision=auto_decision,
        augment_result=augment_result,
    )

    diagnostics = generate_pretrain_diagnostics(
        splits=splits,
        qa_report=validated.qa_report,
        auto_decision=auto_decision,
        augment_result=augment_result,
        pipeline_cfg=pipeline_cfg,
        registry=registry,
        output_dir=resolved_prepared,
        dry_run=dry_run,
    )

    split_class_breakdown: dict[str, dict[str, int]] = {}
    manifest_items: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "val", "test"):
        c_counter: Counter[int] = Counter()
        entries: list[dict[str, Any]] = []
        for rec in splits[split_name]:
            for b in rec.boxes:
                c_counter[b.class_id] += 1
            entries.append(
                {
                    "stem": rec.unique_output_stem,
                    "filename": f"{rec.unique_output_stem}.jpg",
                    "source_folder": rec.source_folder,
                    "source_image": rec.image_path.name,
                    "md5": rec.md5,
                    "box_count": rec.box_count,
                    "primary_class_id": rec.primary_class_id,
                    "class_counts": dict(sorted(Counter(b.class_id for b in rec.boxes).items())),
                }
            )
        manifest_items[split_name] = entries
        split_class_breakdown[split_name] = {
            registry.id_to_name(cid): int(c_counter[cid]) for cid in range(registry.num_classes)
        }

    train_aug_added = len(augment_result.added_entries) if augment_result else 0
    split_counts = {
        "train_original": len(splits["train"]),
        "train_augmented_added": train_aug_added,
        "train": len(splits["train"]) + train_aug_added,
        "val": len(splits["val"]),
        "test": len(splits["test"]),
    }
    logger.info(
        "Dataset prepared summary: scanned=%d clean=%d dups_dropped=%d micro_filtered=%d split=%s sha256=%s",
        validated.qa_report["images_scanned"],
        validated.qa_report["images_after_cleaning"],
        validated.qa_report["duplicate_images_dropped"],
        validated.qa_report["micro_boxes_filtered_count"],
        split_counts,
        dataset_sha256[:12],
    )

    split_manifest = {
        "dataset_sha256": dataset_sha256,
        "seed": pipeline_cfg.project.seed,
        "authoritative_classes": registry.as_yolo_names_dict(),
        "split_ratios": ratios.model_dump(),
        "split_image_counts": split_counts,
        "split_class_box_counts": split_class_breakdown,
        "auto_augmentation_decision": auto_decision.to_dict(),
        "offline_augment_summary": augment_result.summary_dict(registry) if augment_result else None,
        "pretrain_health_status": diagnostics.health_report["overall_status"],
        "dry_run": dry_run,
        "splits": manifest_items,
    }

    qa_report_path.write_text(
        json.dumps(validated.qa_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    split_manifest_path.write_text(
        json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return PrepareResult(
        prepared_dir=resolved_prepared,
        data_yaml_path=data_yaml_path,
        qa_report_path=qa_report_path,
        split_manifest_path=split_manifest_path,
        dataset_sha256=dataset_sha256,
        split_counts=split_counts,
        qa_report=validated.qa_report,
        calib_summary=calib_summary,
        auto_decision=auto_decision,
        augment_result=augment_result,
        diagnostics=diagnostics,
    )
