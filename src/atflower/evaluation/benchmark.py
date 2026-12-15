"""Unified 3-Version Evaluation & PM Decision Scoreboard on the locked `test` split."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from atflower.config import (
    ModelsRegistryConfig,
    PipelineConfig,
    load_class_registry,
    resolve_project_path,
)
from atflower.evaluation.counting import ImagePredictionRecord, run_confidence_sweep
from atflower.evaluation.reporting import write_comparison_reports
from atflower.logging_utils import get_logger
from atflower.training.drive_sync import ensure_data_yaml_path, stage_dataset_to_local_ssd

logger = get_logger(__name__)


def _load_ground_truth_class_ids(label_path: Path) -> list[int]:
    if not label_path.exists():
        return []
    cids: list[int] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cids.append(int(float(parts[0])))
    return cids


def compute_pm_decision_scores(
    model_results: list[dict[str, Any]],
    weight_mae: float = 0.45,
    weight_map: float = 0.35,
    weight_edge: float = 0.20,
) -> list[dict[str, Any]]:
    """
    Compute normalized 0..100 PM Recommendation Score balancing:
      - Counting Accuracy (lower MAE -> higher score)
      - Detection Precision (higher mAP50-95 -> higher score)
      - Edge Efficiency (lower model size MB & inference latency -> higher score)
    """
    if not model_results:
        return model_results

    maes = [float(r["counting"]["best_metrics"]["mae"]) for r in model_results]
    latencies = [max(0.1, float(r["performance"]["avg_latency_ms"])) for r in model_results]

    max_mae = max(maes) if max(maes) > 0 else 1.0
    max_lat = max(latencies) if max(latencies) > 0 else 1.0

    for rec in model_results:
        mae = float(rec["counting"]["best_metrics"]["mae"])
        map95 = float(rec["detection"]["map50_95"])
        lat = max(0.1, float(rec["performance"]["avg_latency_ms"]))

        # Score in [0, 1]: MAE=0 -> 1.0; smooth decay with relative & absolute error
        mae_score = 1.0 / (1.0 + mae) * 0.7 + (1.0 - (mae / (max_mae + 1e-6)) * 0.5) * 0.3
        map_score = min(max(map95, 0.0), 1.0)
        edge_score = min(1.0, (min(latencies) / lat) * 0.7 + (1.0 - lat / (max_lat + 1e-6)) * 0.3)

        pm_score = 100.0 * (
            weight_mae * mae_score + weight_map * map_score + weight_edge * edge_score
        )
        rec["pm_score"] = round(pm_score, 2)

    ranked = sorted(model_results, key=lambda r: r["pm_score"], reverse=True)
    for idx, rec in enumerate(ranked, start=1):
        rec["pm_rank"] = idx
    return ranked


def evaluate_all_versions(
    pipeline_cfg: PipelineConfig,
    models_cfg: ModelsRegistryConfig,
    prepared_dir: Path | None = None,
    runs_root: Path | None = None,
    reports_root: Path | None = None,
    local_staging_dir: Path | None = None,
    base_dir: Path | None = None,
    mlflow_tracker: Any | None = None,
) -> dict[str, Any]:
    """Evaluate all trained YOLO versions (YOLOv8, YOLO11, YOLO26) on the identical `test` split."""
    from ultralytics import YOLO

    resolved_prepared = prepared_dir or resolve_project_path(pipeline_cfg.dataset.prepared_dir, base_dir)
    if local_staging_dir is not None:
        resolved_prepared = stage_dataset_to_local_ssd(resolved_prepared, local_staging_dir)
    resolved_classes = resolve_project_path(pipeline_cfg.dataset.classes_file, base_dir)
    registry = load_class_registry(resolved_classes)

    data_yaml = ensure_data_yaml_path(resolved_prepared)
    manifest_path = resolved_prepared / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_sha256 = manifest["dataset_sha256"]

    test_img_dir = resolved_prepared / "images" / "test"
    test_lbl_dir = resolved_prepared / "labels" / "test"
    test_images = sorted(test_img_dir.glob("*.jpg"))
    if not test_images:
        raise FileNotFoundError(f"No test images found under {test_img_dir}")

    exp_id = pipeline_cfg.project.experiment_id
    exp_runs_dir = (
        (runs_root / exp_id)
        if runs_root is not None
        else resolve_project_path(f"runs/{exp_id}", base_dir)
    )
    exp_reports_dir = (
        (reports_root / exp_id)
        if reports_root is not None
        else resolve_project_path(f"reports/{exp_id}", base_dir)
    )
    exp_reports_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = pipeline_cfg.evaluation
    min_sweep_conf = min(eval_cfg.conf_sweep)
    model_results: list[dict[str, Any]] = []

    for spec in models_cfg.enabled_models():
        best_pt = exp_runs_dir / spec.key / "weights" / "best.pt"
        if not best_pt.exists():
            logger.warning("Skipping '%s' — missing weights at %s", spec.key, best_pt)
            continue

        logger.info("Evaluating '%s' on %d test images...", spec.display_name, len(test_images))
        model = YOLO(str(best_pt))

        # 1. Standard Ultralytics detection metrics on locked `test` split
        val_res = model.val(
            data=str(data_yaml),
            split="test",
            imgsz=pipeline_cfg.training.imgsz,
            iou=eval_cfg.iou_threshold,
            max_det=eval_cfg.max_det,
            verbose=False,
        )
        box_metrics = val_res.box
        detection_dict = {
            "map50": round(float(box_metrics.map50), 4),
            "map50_95": round(float(box_metrics.map), 4),
            "precision": round(float(box_metrics.mp), 4),
            "recall": round(float(box_metrics.mr), 4),
        }

        # 2. Fast batched inference for counting sweep + accurate single-image latency sample (20 imgs)
        pred_records: list[ImagePredictionRecord] = []
        batch_size = 16
        for start in range(0, len(test_images), batch_size):
            batch_paths = test_images[start : start + batch_size]
            preds = model.predict(
                source=[str(p) for p in batch_paths],
                imgsz=pipeline_cfg.training.imgsz,
                conf=min_sweep_conf,
                iou=eval_cfg.iou_threshold,
                max_det=eval_cfg.max_det,
                verbose=False,
            )
            for img_path, pred in zip(batch_paths, preds, strict=True):
                lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
                gt_cids = _load_ground_truth_class_ids(lbl_path)
                boxes = pred.boxes
                p_cids = [int(x) for x in boxes.cls.cpu().tolist()] if boxes is not None and len(boxes) else []
                p_confs = [float(x) for x in boxes.conf.cpu().tolist()] if boxes is not None and len(boxes) else []
                pred_records.append(
                    ImagePredictionRecord(
                        image_id=img_path.name,
                        gt_class_ids=gt_cids,
                        pred_class_ids=p_cids,
                        pred_confidences=p_confs,
                    )
                )

        # Warmup + 20 single-image latency benchmark for realistic single-frame edge FPS
        latencies_ms: list[float] = []
        sample_for_lat = test_images[: min(20, len(test_images))]
        if sample_for_lat:
            model.predict(source=str(sample_for_lat[0]), imgsz=pipeline_cfg.training.imgsz, conf=min_sweep_conf, verbose=False)
            for img_path in sample_for_lat:
                t0 = time.perf_counter()
                model.predict(
                    source=str(img_path),
                    imgsz=pipeline_cfg.training.imgsz,
                    conf=min_sweep_conf,
                    iou=eval_cfg.iou_threshold,
                    max_det=eval_cfg.max_det,
                    verbose=False,
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        counting_sweep = run_confidence_sweep(
            records=pred_records,
            registry=registry,
            conf_thresholds=eval_cfg.conf_sweep,
            tolerance=eval_cfg.tolerance_count,
            hailo_int8_offset=spec.hailo_export.int8_conf_offset,
        )

        avg_lat = sum(latencies_ms) / len(latencies_ms)
        model_size_mb = best_pt.stat().st_size / (1024 * 1024)

        model_results.append(
            {
                "model_key": spec.key,
                "display_name": spec.display_name,
                "family": spec.family,
                "architecture": spec.architecture,
                "weights_path": str(best_pt),
                "detection": detection_dict,
                "counting": counting_sweep,
                "performance": {
                    "model_size_mb": round(model_size_mb, 2),
                    "avg_latency_ms": round(avg_lat, 2),
                    "estimated_fps": round(1000.0 / max(avg_lat, 0.1), 1),
                },
            }
        )

    w = eval_cfg.pm_score_weights
    ranked_results = compute_pm_decision_scores(
        model_results,
        weight_mae=w.counting_mae,
        weight_map=w.map50_95,
        weight_edge=w.edge_efficiency,
    )

    summary = {
        "experiment_id": exp_id,
        "dataset_sha256": dataset_sha256,
        "authoritative_classes": registry.as_yolo_names_dict(),
        "test_image_count": len(test_images),
        "recommended_winner": ranked_results[0]["model_key"] if ranked_results else None,
        "models": ranked_results,
    }

    write_comparison_reports(summary, exp_reports_dir)
    if mlflow_tracker is not None and getattr(mlflow_tracker, "enabled", False):
        mlflow_tracker.log_evaluation_stage(summary, reports_dir=exp_reports_dir)
    return summary
