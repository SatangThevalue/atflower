"""Tests for Total/Good/Bad/Per-Class flower counting metrics, conf sweep, and PM decision score."""

from __future__ import annotations

from pathlib import Path

from atflower.config import load_class_registry
from atflower.evaluation.benchmark import compute_pm_decision_scores
from atflower.evaluation.counting import (
    ImagePredictionRecord,
    compute_counting_metrics,
    run_confidence_sweep,
)


def test_counting_metrics_and_conf_sweep(master_classes_file: Path) -> None:
    reg = load_class_registry(master_classes_file)

    # Image 1: GT = [1 (good), 1 (good), 0 (bad)] -> 3 flowers (2 good, 1 bad)
    #   Preds: 2 high-conf good + 1 high-conf bad + 1 low-conf noise (0.15)
    # Image 2: GT = [7 (good)] -> 1 flower (1 good, 0 bad)
    #   Preds: 1 high-conf good (0.80) + 1 medium-conf false positive (0.20)
    records = [
        ImagePredictionRecord(
            image_id="img1.jpg",
            gt_class_ids=[1, 1, 0],
            pred_class_ids=[1, 1, 0, 2],
            pred_confidences=[0.90, 0.85, 0.70, 0.15],
        ),
        ImagePredictionRecord(
            image_id="img2.jpg",
            gt_class_ids=[7],
            pred_class_ids=[7, 4],
            pred_confidences=[0.80, 0.20],
        ),
    ]

    # At conf=0.10 both false positives are included -> MAE = 1.0, bias = +1.0
    m_low = compute_counting_metrics(records, reg, conf_threshold=0.10, tolerance=1)
    assert m_low.mae == 1.0
    assert m_low.mean_bias == 1.0
    assert m_low.exact_match_pct == 0.0
    assert m_low.within_tol_pct == 100.0

    # At conf=0.30 both false positives disappear -> MAE = 0.0, Exact = 100%
    m_good = compute_counting_metrics(records, reg, conf_threshold=0.30, tolerance=1)
    assert m_good.mae == 0.0
    assert m_good.rmse == 0.0
    assert m_good.exact_match_pct == 100.0
    assert m_good.good_mae == 0.0
    assert m_good.bad_mae == 0.0

    sweep = run_confidence_sweep(
        records, reg, conf_thresholds=[0.10, 0.20, 0.30, 0.50], hailo_int8_offset=-0.05
    )
    assert sweep["best_count_conf"] == 0.30
    assert sweep["recommended_hailo_int8_conf"] == 0.25


def test_pm_decision_score_ranking() -> None:
    models = [
        {
            "model_key": "yolov8",
            "counting": {"best_metrics": {"mae": 0.45}},
            "detection": {"map50_95": 0.72},
            "performance": {"avg_latency_ms": 18.0},
        },
        {
            "model_key": "yolo26",
            "counting": {"best_metrics": {"mae": 0.15}},
            "detection": {"map50_95": 0.81},
            "performance": {"avg_latency_ms": 11.0},
        },
    ]
    ranked = compute_pm_decision_scores(models)
    assert ranked[0]["model_key"] == "yolo26"
    assert ranked[0]["pm_rank"] == 1
    assert ranked[0]["pm_score"] > ranked[1]["pm_score"]
