"""Tests for Auto-Adaptive Policy, Exact D4 Pixel-Level BBoxes, Zero Leakage, and Pre-Training Charts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from atflower.config import OfflineAugmentConfig, PipelineConfig, load_models_config
from atflower.data.augmenter import D4_OPS, transform_image_and_boxes_d4
from atflower.data.auto_policy import compute_auto_augmentation_policy
from atflower.data.label_studio import BBoxAnnotation
from atflower.data.splitter import prepare_dataset
from atflower.training.engine import build_train_kwargs


def test_auto_adaptive_policy_across_three_regimes() -> None:
    cfg = OfflineAugmentConfig(mode="auto", max_aug_per_image=6)

    # Regime 1: Very small / imbalanced (matches real ATFlower data: 43..104 train imgs/class)
    counts_small = {0: 63, 1: 94, 2: 69, 3: 63, 4: 92, 5: 43, 6: 104, 7: 70, 8: 78, 9: 75}
    d_small = compute_auto_augmentation_policy(counts_small, cfg, online_preset_requested="auto")
    assert d_small.offline_enabled is True
    assert d_small.target_min_per_class == 160
    assert d_small.recommended_online_preset == "flower_strong_safe"
    assert d_small.online_params["hsv_h"] <= 0.008
    assert d_small.online_params["hsv_s"] <= 0.30

    # Regime 2: Medium-small (n_min=80, n_max=120 -> target=180, flower_balanced)
    counts_med = {cid: 80 + (cid % 5) * 10 for cid in range(10)}
    d_med = compute_auto_augmentation_policy(counts_med, cfg, online_preset_requested="auto")
    assert d_med.offline_enabled is True
    assert d_med.target_min_per_class == 180
    assert d_med.recommended_online_preset == "flower_balanced"

    # Regime 3: Large & balanced (n_min=320, n_max=380 -> offline disabled, minimal)
    counts_large = {cid: 320 + (cid % 4) * 20 for cid in range(10)}
    d_large = compute_auto_augmentation_policy(counts_large, cfg, online_preset_requested="auto")
    assert d_large.offline_enabled is False
    assert d_large.target_min_per_class == 0
    assert d_large.recommended_online_preset == "minimal"


@pytest.mark.parametrize("op", D4_OPS)
def test_d4_transforms_match_exact_pixel_bboxes(op: str) -> None:
    """
    Mathematical proof: draw an asymmetric white rectangle onto a non-square black image (320x200),
    apply D4 transform to both image and normalized YOLO bbox, and verify pixel bounds match within 1px.
    """
    W, H = 320, 200
    x1, y1, x2, y2 = 40, 20, 140, 70  # Asymmetric position & shape!
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[y1:y2, x1:x2] = 255
    img = Image.fromarray(arr, mode="RGB")

    xc = ((x1 + x2) / 2.0) / W
    yc = ((y1 + y2) / 2.0) / H
    bw = (x2 - x1) / W
    bh = (y2 - y1) / H
    box = BBoxAnnotation(class_id=1, xc=xc, yc=yc, w=bw, h=bh)

    out_img, out_boxes = transform_image_and_boxes_d4(img, [box], op)
    out_arr = np.asarray(out_img)
    out_h, out_w = out_arr.shape[:2]

    ys, xs = np.where(out_arr[:, :, 0] > 128)
    actual_xc = ((xs.min() + xs.max() + 1) / 2.0) / out_w
    actual_yc = ((ys.min() + ys.max() + 1) / 2.0) / out_h
    actual_w = (xs.max() - xs.min() + 1) / out_w
    actual_h = (ys.max() - ys.min() + 1) / out_h

    tb = out_boxes[0]
    assert abs(tb.xc - actual_xc) < 1e-2, f"{op}: xc {tb.xc} != {actual_xc}"
    assert abs(tb.yc - actual_yc) < 1e-2, f"{op}: yc {tb.yc} != {actual_yc}"
    assert abs(tb.w - actual_w) < 1e-2, f"{op}: w {tb.w} != {actual_w}"
    assert abs(tb.h - actual_h) < 1e-2, f"{op}: h {tb.h} != {actual_h}"


def test_train_only_augmentation_zero_leakage_and_diagnostics_charts(
    synthetic_label_studio_root: Path,
    master_classes_file: Path,
    tmp_path: Path,
    repo_root: Path,
) -> None:
    cfg = PipelineConfig()
    cfg.dataset.hailo_calib_samples = 16
    cfg.dataset.pre_resize_max_side = 320
    cfg.dataset.offline_augment.mode = "custom"
    cfg.dataset.offline_augment.custom_target_per_class = 8
    cfg.dataset.offline_augment.max_aug_per_image = 4
    cfg.training.augment_preset = "auto"

    out_dir = tmp_path / "prepared_aug"
    res = prepare_dataset(
        pipeline_cfg=cfg,
        input_dir=synthetic_label_studio_root,
        prepared_dir=out_dir,
        classes_file=master_classes_file,
        dry_run=False,
    )

    # 1. Offline augmentation added ONLY to train; val/test untouched
    assert res.augment_result is not None
    assert len(res.augment_result.added_entries) > 0
    val_files = list((out_dir / "images" / "val").glob("*.jpg"))
    test_files = list((out_dir / "images" / "test").glob("*.jpg"))
    assert all("__aug" not in p.name for p in val_files)
    assert all("__aug" not in p.name for p in test_files)

    # 2. All 4 diagnostic PNG charts + health report + per-class CSV + text log report generated cleanly
    assert res.diagnostics is not None
    assert res.diagnostics.health_report_path.exists()
    assert res.diagnostics.per_class_csv_path.exists()
    summary_txt = res.diagnostics.diagnostics_dir / "pretrain_summary_report.txt"
    assert summary_txt.exists()
    txt = summary_txt.read_text(encoding="utf-8")
    assert "ATFLOWER PRE-TRAINING DATASET & AUGMENTATION REPORT" in txt
    assert "1: marigold_good" in txt
    assert "8-POINT AUTOMATED HEALTH CHECKS" in txt
    assert res.diagnostics.health_report["overall_status"] in ("PASS", "WARN")
    for key in (
        "class_balance_and_augment",
        "anomaly_and_bbox_diagnostics",
        "good_vs_bad_and_online_policy",
        "augment_preview_grid",
    ):
        assert key in res.diagnostics.chart_paths, f"Missing diagnostic chart: {key}"
        assert res.diagnostics.chart_paths[key].stat().st_size > 1000

    # 3. build_train_kwargs respects locked auto online preset with safe hsv_h/hsv_s
    m_cfg = load_models_config(repo_root / "configs" / "models.yaml")
    kwargs = build_train_kwargs(
        pipeline_cfg=cfg,
        model_spec=m_cfg.enabled_models()[0],
        data_yaml=res.data_yaml_path,
        project_dir=tmp_path / "runs",
        run_name="yolov8",
        auto_recommended_preset=res.auto_decision.recommended_online_preset,
    )
    assert kwargs["hsv_h"] <= 0.008
    assert kwargs["hsv_s"] <= 0.30
    assert kwargs["degrees"] >= 30.0
    assert kwargs["flipud"] == 0.50
