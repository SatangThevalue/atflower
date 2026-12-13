"""
Flower Counting Metrics & Confidence Threshold Calibration.

Computes:
  - Total Flower Count MAE, RMSE, Mean Bias (over/under count), Exact Match %, Within ±k Match %
  - Good vs Bad Flower Count MAE
  - Per-Class (0..9 from `configs/classes.txt`) MAE
  - Confidence Threshold Sweep to find `best_count_conf` and `recommended_hailo_int8_conf`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from atflower.config import ClassRegistry


@dataclass(frozen=True)
class ImagePredictionRecord:
    """Ground-truth and raw predicted detections (before confidence filtering) for one image."""

    image_id: str
    gt_class_ids: list[int]
    pred_class_ids: list[int]
    pred_confidences: list[float]


@dataclass(frozen=True)
class CountingMetrics:
    conf_threshold: float
    num_images: int
    total_gt_flowers: int
    total_pred_flowers: int
    mae: float
    rmse: float
    mean_bias: float
    exact_match_pct: float
    within_tol_pct: float
    tolerance: int
    good_mae: float
    bad_mae: float
    per_class_mae: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "conf_threshold": round(self.conf_threshold, 4),
            "num_images": self.num_images,
            "total_gt_flowers": self.total_gt_flowers,
            "total_pred_flowers": self.total_pred_flowers,
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "mean_bias": round(self.mean_bias, 4),
            "exact_match_pct": round(self.exact_match_pct, 2),
            "within_tol_pct": round(self.within_tol_pct, 2),
            "tolerance": self.tolerance,
            "good_mae": round(self.good_mae, 4),
            "bad_mae": round(self.bad_mae, 4),
            "per_class_mae": {k: round(v, 4) for k, v in self.per_class_mae.items()},
        }


def compute_counting_metrics(
    records: list[ImagePredictionRecord],
    registry: ClassRegistry,
    conf_threshold: float = 0.25,
    tolerance: int = 1,
) -> CountingMetrics:
    """Compute flower counting metrics across `records` at a specific `conf_threshold`."""
    if not records:
        return CountingMetrics(
            conf_threshold=conf_threshold,
            num_images=0,
            total_gt_flowers=0,
            total_pred_flowers=0,
            mae=0.0,
            rmse=0.0,
            mean_bias=0.0,
            exact_match_pct=0.0,
            within_tol_pct=0.0,
            tolerance=tolerance,
            good_mae=0.0,
            bad_mae=0.0,
            per_class_mae={registry.id_to_name(cid): 0.0 for cid in range(registry.num_classes)},
        )

    abs_errors: list[float] = []
    sq_errors: list[float] = []
    signed_errors: list[float] = []
    exact_hits = 0
    within_tol_hits = 0
    total_gt = 0
    total_pred = 0
    good_abs_errs: list[float] = []
    bad_abs_errs: list[float] = []
    per_class_abs_errs: dict[int, list[float]] = {cid: [] for cid in range(registry.num_classes)}

    for rec in records:
        filtered_preds = [
            cid
            for cid, score in zip(rec.pred_class_ids, rec.pred_confidences, strict=True)
            if score >= conf_threshold
        ]

        gt_n = len(rec.gt_class_ids)
        pred_n = len(filtered_preds)
        total_gt += gt_n
        total_pred += pred_n

        diff = pred_n - gt_n
        abs_diff = abs(diff)
        signed_errors.append(float(diff))
        abs_errors.append(float(abs_diff))
        sq_errors.append(float(diff * diff))
        if abs_diff == 0:
            exact_hits += 1
        if abs_diff <= tolerance:
            within_tol_hits += 1

        gt_good = sum(1 for cid in rec.gt_class_ids if 0 <= cid < registry.num_classes and registry.is_good_class(cid))
        pred_good = sum(1 for cid in filtered_preds if 0 <= cid < registry.num_classes and registry.is_good_class(cid))
        gt_bad = sum(1 for cid in rec.gt_class_ids if 0 <= cid < registry.num_classes and registry.is_bad_class(cid))
        pred_bad = sum(1 for cid in filtered_preds if 0 <= cid < registry.num_classes and registry.is_bad_class(cid))
        good_abs_errs.append(float(abs(pred_good - gt_good)))
        bad_abs_errs.append(float(abs(pred_bad - gt_bad)))

        for cid in range(registry.num_classes):
            gt_c = sum(1 for x in rec.gt_class_ids if x == cid)
            pred_c = sum(1 for x in filtered_preds if x == cid)
            per_class_abs_errs[cid].append(float(abs(pred_c - gt_c)))

    n = len(records)
    mae = sum(abs_errors) / n
    rmse = math.sqrt(sum(sq_errors) / n)
    mean_bias = sum(signed_errors) / n
    exact_pct = 100.0 * exact_hits / n
    tol_pct = 100.0 * within_tol_hits / n
    good_mae = sum(good_abs_errs) / n
    bad_mae = sum(bad_abs_errs) / n
    per_class_mae = {
        registry.id_to_name(cid): (sum(vals) / n)
        for cid, vals in per_class_abs_errs.items()
    }

    return CountingMetrics(
        conf_threshold=conf_threshold,
        num_images=n,
        total_gt_flowers=total_gt,
        total_pred_flowers=total_pred,
        mae=mae,
        rmse=rmse,
        mean_bias=mean_bias,
        exact_match_pct=exact_pct,
        within_tol_pct=tol_pct,
        tolerance=tolerance,
        good_mae=good_mae,
        bad_mae=bad_mae,
        per_class_mae=per_class_mae,
    )


def run_confidence_sweep(
    records: list[ImagePredictionRecord],
    registry: ClassRegistry,
    conf_thresholds: list[float],
    tolerance: int = 1,
    hailo_int8_offset: float = -0.05,
) -> dict[str, Any]:
    """
    Sweep confidence thresholds to find `best_count_conf` minimizing Total Count MAE
    (tie-breaking by lower RMSE, then higher Exact Match %, then smaller |mean_bias|).
    """
    sweep_results = [
        compute_counting_metrics(
            records=records,
            registry=registry,
            conf_threshold=c,
            tolerance=tolerance,
        )
        for c in sorted(conf_thresholds)
    ]

    best = min(
        sweep_results,
        key=lambda m: (m.mae, m.rmse, -m.exact_match_pct, abs(m.mean_bias)),
    )
    recommended_hailo_conf = round(max(0.05, best.conf_threshold + hailo_int8_offset), 4)

    return {
        "best_count_conf": round(best.conf_threshold, 4),
        "recommended_hailo_int8_conf": recommended_hailo_conf,
        "best_metrics": best.to_dict(),
        "sweep": [m.to_dict() for m in sweep_results],
    }
