"""Tests for UI visualizer, ROI filtering, 10-class filter, video processor, and Gradio Blocks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from atflower.config import load_class_registry
from atflower.ui.engine import ATFlowerInferenceEngine
from atflower.ui.video_runner import VideoProcessConfig, process_video_source
from atflower.ui.visualizer import (
    DetectionItem,
    ROIBox,
    draw_detections_on_rgb,
    filter_detections_by_roi_and_class,
)


def test_roi_and_class_filtering_and_hud_drawing(master_classes_file: Path) -> None:
    reg = load_class_registry(master_classes_file)
    dets = [
        DetectionItem(1, reg.id_to_name(1), 0.91, 100, 100, 160, 160),   # center (130, 130) inside ROI (good)
        DetectionItem(10, reg.id_to_name(10), 0.85, 10, 10, 30, 30),     # center (20, 20) outside ROI (bad)
        DetectionItem(2, reg.id_to_name(2), 0.78, 120, 120, 180, 180),   # center (150, 150) inside ROI (bad)
    ]

    roi = ROIBox(xmin_pct=25, ymin_pct=25, xmax_pct=80, ymax_pct=80)
    filtered_roi = filter_detections_by_roi_and_class(dets, width=320, height=240, roi=roi)
    assert [d.class_id for d in filtered_roi] == [1, 2]

    engine = ATFlowerInferenceEngine(classes_file=master_classes_file)
    good_only = engine.resolve_class_filter("Good Only (*_good)")
    filtered_good = filter_detections_by_roi_and_class(
        dets, width=320, height=240, roi=roi, allowed_class_ids=good_only
    )
    assert [d.class_id for d in filtered_good] == [1]

    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    rendered = draw_detections_on_rgb(
        image_rgb=blank,
        detections=filtered_roi,
        registry=reg,
        roi=roi,
        show_center_dots=True,
        model_tag="yolo26",
        latency_ms=12.5,
    )
    assert rendered.shape == (240, 320, 3)
    assert rendered.sum() > 0


def test_video_processor_stride_and_csv_output(master_classes_file: Path, tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    reg = load_class_registry(master_classes_file)
    engine = ATFlowerInferenceEngine(classes_file=master_classes_file)

    # Create a tiny 6-frame synthetic MP4 video
    src_vid = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(src_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(6):
        frame = np.full((120, 160, 3), i * 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    def _mock_predict(_rgb: np.ndarray):
        dets = [
            DetectionItem(1, reg.id_to_name(1), 0.9, 20, 20, 60, 60, track_id=1),
            DetectionItem(10, reg.id_to_name(10), 0.8, 70, 30, 110, 80, track_id=2),
        ]
        return engine.summarize_detections(dets, latency_ms=8.0)

    res = process_video_source(
        source=src_vid,
        engine=engine,
        weight_path=tmp_path / "dummy.pt",
        model_tag="yolo11",
        cfg=VideoProcessConfig(frame_stride=2, use_tracker=True),
        output_dir=tmp_path / "vid_out",
        predictor_override=_mock_predict,
    )
    assert res.processed_frames == 3  # 6 frames with stride=2 -> frames 0, 2, 4
    assert res.output_video_path.exists()
    assert res.csv_log_path.exists()
    assert res.summary_stats["unique_tracked_ids"] == 2

    with res.csv_log_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3
    assert int(rows[0]["total_count"]) == 2
    assert int(rows[0]["1: marigold_good"]) == 1
    assert int(rows[0]["10: pansy_bad"]) == 1


def test_gradio_blocks_instantiates(master_classes_file: Path, tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from atflower.ui.gradio_app import build_gradio_app

    # Create mock discovered model files
    runs_dir = tmp_path / "runs"
    for key in ("yolov8", "yolo11", "yolo26"):
        w = runs_dir / key / "weights" / "best.pt"
        w.parent.mkdir(parents=True)
        w.write_bytes(b"mock")

    engine = ATFlowerInferenceEngine(classes_file=master_classes_file, runs_dir=runs_dir)
    assert len(engine.list_model_labels()) == 3

    demo = build_gradio_app(engine)
    assert demo is not None
