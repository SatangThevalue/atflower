"""Stratified INT8 calibration dataset exporter for Hailo Dataflow Compiler (DFC)."""

from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from atflower.config import ClassRegistry
from atflower.data.label_studio import SampleRecord


def export_hailo_calibration_set(
    split_records: dict[str, list[SampleRecord]],
    prepared_image_map: dict[str, Path],
    output_dir: Path,
    registry: ClassRegistry,
    num_samples: int = 256,
    target_imgsz: int = 640,
    seed: int = 42,
    io_workers: int = 8,
) -> dict[str, Any]:
    """
    Select up to `num_samples` representative images stratified evenly across all 10 classes
    (preferring train + val splits, never touching test) and save them as RGB JPEGs for Hailo INT8 DFC.
    """
    pool = list(split_records.get("train", [])) + list(split_records.get("val", []))
    if not pool:
        pool = list(split_records.get("test", []))

    calib_dir = output_dir / "hailo_calib"
    if calib_dir.exists():
        shutil.rmtree(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    by_class: dict[int, list[SampleRecord]] = defaultdict(list)
    for rec in pool:
        by_class[rec.primary_class_id].append(rec)

    for cid in by_class:
        by_class[cid].sort(key=lambda r: r.unique_output_stem)
        rng.shuffle(by_class[cid])

    target = min(num_samples, len(pool))
    selected: list[SampleRecord] = []
    class_keys = sorted(by_class.keys())

    # Round-robin across all classes so every species/good/bad class is represented evenly
    idx_map = {cid: 0 for cid in class_keys}
    while len(selected) < target:
        added_any = False
        for cid in class_keys:
            if len(selected) >= target:
                break
            pos = idx_map[cid]
            if pos < len(by_class[cid]):
                selected.append(by_class[cid][pos])
                idx_map[cid] += 1
                added_any = True
        if not added_any:
            break

    class_dist: dict[str, int] = defaultdict(int)
    manifest_entries: list[dict[str, Any]] = []

    def _write_calib_image(rec: SampleRecord) -> dict[str, Any]:
        src_img = prepared_image_map.get(rec.unique_output_stem, rec.image_path)
        dst_img = calib_dir / f"{rec.unique_output_stem}.jpg"
        with Image.open(src_img) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im_resized = _letterbox_rgb(im, target_imgsz)
            im_resized.save(dst_img, format="JPEG", quality=92)
        cname = (
            registry.id_to_name(rec.primary_class_id)
            if 0 <= rec.primary_class_id < registry.num_classes
            else "background"
        )
        return {
            "file": dst_img.name,
            "source_folder": rec.source_folder,
            "primary_class_id": rec.primary_class_id,
            "primary_class_name": cname,
            "box_count": rec.box_count,
        }

    with ThreadPoolExecutor(max_workers=max(1, int(io_workers))) as pool:
        manifest_entries = list(pool.map(_write_calib_image, selected))

    for entry in manifest_entries:
        class_dist[entry["primary_class_name"]] += 1

    manifest = {
        "calib_dir": str(calib_dir),
        "num_images": len(manifest_entries),
        "imgsz": target_imgsz,
        "seed": seed,
        "class_distribution": dict(sorted(class_dist.items())),
        "images": manifest_entries,
    }
    (output_dir / "calib_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _letterbox_rgb(im: Image.Image, target_size: int) -> Image.Image:
    """Resize preserving aspect ratio with YOLO-standard gray (114, 114, 114) padding."""
    w, h = im.size
    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = im.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas
