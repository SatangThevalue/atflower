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

    demo_full = build_gradio_app(engine, ui_mode="full_inspector", api_settings_path=tmp_path / "api.json")
    assert demo_full is not None

    demo_kiosk = build_gradio_app(engine, ui_mode="kiosk_7inch", api_settings_path=tmp_path / "api.json")
    assert demo_kiosk is not None


def test_focus_sharpness_hef_discovery_and_live_api_dispatch(
    master_classes_file: Path, tmp_path: Path, monkeypatch
) -> None:
    import json
    import urllib.request

    from atflower.config import load_class_registry
    from atflower.ui.api_client import (
        ApiSettings,
        append_dispatch_log,
        build_inspection_payload,
        load_api_settings,
        save_api_settings,
        send_inspection_to_api,
    )
    from atflower.ui.visualizer import compute_focus_sharpness

    # 1. Focus Sharpness Meter separates crisp checkerboard vs flat blurry image
    sharp_img = np.zeros((160, 160, 3), dtype=np.uint8)
    sharp_img[::4, ::4] = 255
    blur_img = np.full((160, 160, 3), 120, dtype=np.uint8)
    f_sharp = compute_focus_sharpness(sharp_img, threshold=100.0)
    f_blur = compute_focus_sharpness(blur_img, threshold=100.0)
    assert f_sharp.status == "SHARP"
    assert f_blur.status == "BLURRY"
    assert f_sharp.score > f_blur.score

    # 2. .hef (hailo10h) discovery & strict exclusion of `0: background`
    exports_dir = tmp_path / "exports"
    (exports_dir / "yolo11").mkdir(parents=True)
    (exports_dir / "yolo11" / "atflower_yolo11s_exp1_img640_hailo10h.hef").write_bytes(b"hef")
    (exports_dir / "yolo11" / "atflower_yolo11s_exp1_img640.onnx").write_bytes(b"onnx")
    engine = ATFlowerInferenceEngine(classes_file=master_classes_file, exports_dir=exports_dir)
    all_labels = engine.list_model_labels(include_non_runnable=True)
    assert any(".hef" in lbl for lbl in all_labels)
    assert any(".onnx" in lbl for lbl in all_labels)
    default_filter = engine.resolve_class_filter("All 10 Flower Classes")
    assert default_filter is not None and 0 not in default_filter and len(default_filter) == 10

    # 3. summarize_detections strips `0: background` and computes exact Good/Bad %
    reg = load_class_registry(master_classes_file)
    out = engine.summarize_detections(
        [
            DetectionItem(0, reg.id_to_name(0), 0.99, 0, 0, 10, 10),   # background -> ignored!
            DetectionItem(1, reg.id_to_name(1), 0.90, 10, 10, 50, 50),  # marigold_good
            DetectionItem(1, reg.id_to_name(1), 0.85, 60, 10, 90, 50),  # marigold_good
            DetectionItem(2, reg.id_to_name(2), 0.80, 10, 60, 50, 90),  # marigold_bad
            DetectionItem(10, reg.id_to_name(10), 0.75, 60, 60, 90, 90),  # pansy_bad
        ],
        latency_ms=11.0,
    )
    assert out.total_count == 4
    assert out.good_count == 2 and out.bad_count == 2
    assert out.good_pct == 50.0 and out.bad_pct == 50.0
    assert "0: background" not in out.per_class_counts
    assert out.per_class_percentages["1: marigold_good"] == 50.0

    # 4. ApiSettings save/load + HTTP POST payload/header verification + dispatch_log.csv
    captured: list[tuple[str, str, str, dict]] = []

    class _FakeResp:
        status = 201

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, _n=-1):
            return b'{"ok": true}'

    def _fake_urlopen(req, timeout=10.0):
        body = json.loads(req.data.decode("utf-8"))
        captured.append((req.full_url, req.get_method(), req.get_header("X-api-key") or "", body))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    settings_file = tmp_path / "api_settings.json"
    cfg = ApiSettings(
        api_url="https://api.example.com/v1/flower-counts",
        http_method="POST",
        auth_header_name="X-API-Key",
        auth_header_value="test-secret-key",
        device_id="rpi5-aihat2-unit01",
    )
    save_api_settings(cfg, settings_file)
    loaded = load_api_settings(settings_file)
    assert loaded.api_url == cfg.api_url
    assert loaded.auth_header_value == "test-secret-key"

    payload = build_inspection_payload(
        inference_out=out,
        registry=reg,
        model_key="yolo11",
        model_label="yolo11s",
        conf_used=0.25,
        focus_metrics=f_sharp,
        settings=loaded,
    )
    assert payload["summary"]["total_count"] == 4
    assert payload["summary"]["good_pct"] == 50.0
    assert all(c["class_id"] != 0 for c in payload["classes"])

    res = send_inspection_to_api(payload, loaded)
    assert res.success is True
    assert res.status_code == 201
    assert len(captured) == 1
    assert captured[0][0] == "https://api.example.com/v1/flower-counts"
    assert captured[0][1] == "POST"
    assert captured[0][2] == "test-secret-key"
    assert captured[0][3]["summary"]["good_count"] == 2

    log_csv = append_dispatch_log(tmp_path / "dispatch_log.csv", payload, res)
    assert log_csv.exists()
    assert "SENT (201)" in log_csv.read_text(encoding="utf-8-sig")


def test_user_agnostic_multi_bundle_model_discovery(repo_root: Path, tmp_path: Path) -> None:
    """Verify ~/atflower_device/models/ discovers NCNN, Hailo .hef, and ONNX across multiple unpacked bundles."""
    models_root = tmp_path / "models"
    for bundle, conf_val in (("exp_scale_s", 0.30), ("exp_scale_m", 0.25)):
        for mk in ("yolov8", "yolo11", "yolo26"):
            mdir = models_root / bundle / mk
            ncnn_dir = mdir / f"atflower_{mk}s_{bundle}_img640_ncnn_model"
            ncnn_dir.mkdir(parents=True)
            (ncnn_dir / "model.ncnn.param").write_text("param\n", encoding="utf-8")
            (mdir / f"atflower_{mk}s_{bundle}_img640.onnx").write_bytes(b"onnx")
            (mdir / f"atflower_{mk}s_{bundle}_img640_hailo10h.hef").write_bytes(b"hef")
            (mdir / "metadata.yaml").write_text(
                f"best_count_conf: {conf_val}\nrecommended_hailo_int8_conf: {conf_val - 0.05:.2f}\n",
                encoding="utf-8",
            )

    engine = ATFlowerInferenceEngine(
        classes_file=repo_root / "configs" / "classes.txt",
        exports_dir=models_root,
    )
    all_labels = engine.list_model_labels(include_non_runnable=True)
    runnable = engine.list_model_labels(include_non_runnable=False)
    # 2 bundles * 3 models * 3 formats (hef + ncnn + onnx) = 18 discovered entries
    assert len(all_labels) == 18
    # NCNN + ONNX (12 entries) are always runnable everywhere
    assert len(runnable) >= 12
    assert any("NCNN Pi5" in lbl and "[exp_scale_s]" in lbl for lbl in runnable)
    assert any("NCNN Pi5" in lbl and "[exp_scale_m]" in lbl for lbl in runnable)
    # Calibrated confidence loaded cleanly from sibling metadata.yaml
    s_ncnn = next(lbl for lbl in runnable if "[exp_scale_s] yolov8 (NCNN Pi5" in lbl)
    assert engine.get_calibrated_conf(s_ncnn, simulate_hailo_int8=False) == 0.30
    assert engine.get_calibrated_conf(s_ncnn, simulate_hailo_int8=True) == 0.25


def test_white_tray_focus_sharpness_and_kiosk_confirm_modal(repo_root: Path) -> None:
    from atflower.ui.api_client import ApiSettings, build_inspection_payload
    from atflower.ui.gradio_app import (
        render_kiosk_class_list_html,
        render_kiosk_confirm_modal_html,
        render_kiosk_kpi_cards,
    )
    from atflower.ui.visualizer import compute_focus_sharpness

    # 1. White-paper tray (92% uniform white) with 2 sharp flowers in the middle
    tray = np.full((640, 640, 3), 245, dtype=np.uint8)
    # Sharp high-frequency flower texture inside a small 80x80 patch
    patch = np.zeros((80, 80, 3), dtype=np.uint8)
    patch[::2, ::2] = [200, 30, 80]
    patch[1::2, 1::2] = [60, 140, 40]
    tray[280:360, 280:360] = patch

    f_tiles = compute_focus_sharpness(tray, threshold=120.0)
    assert f_tiles.status == "SHARP" and f_tiles.score >= 120.0

    det_flower = DetectionItem(3, "3: dianthus_good", 0.91, 280, 280, 360, 360)
    f_crop = compute_focus_sharpness(tray, threshold=120.0, detections=[det_flower])
    assert f_crop.status == "SHARP" and f_crop.score >= 120.0

    # Genuinely blurry tray still flags BLURRY
    blurry = np.full((640, 640, 3), 240, dtype=np.uint8)
    assert compute_focus_sharpness(blurry, threshold=120.0).status == "BLURRY"

    # 2. Kiosk 800x480 HTML cards + Confirm Modal (with double-submit warning)
    reg = load_class_registry(repo_root / "configs" / "classes.txt")
    engine = ATFlowerInferenceEngine(classes_file=repo_root / "configs" / "classes.txt")
    out = engine.summarize_detections([det_flower, DetectionItem(0, "0: background", 0.99, 0, 0, 10, 10)], 142.0)

    kpi_html = render_kiosk_kpi_cards(out)
    assert "รวมทั้งหมด" in kpi_html and "100.0%" in kpi_html

    cls_html = render_kiosk_class_list_html(out, reg)
    assert "3: dianthus_good" in cls_html
    assert "0: background" not in cls_html

    cfg = ApiSettings(api_url="https://api.example.com/v1/flower-counts", device_id="rpi5-01")
    payload = build_inspection_payload(out, reg, "yolov8", "yolov8s", 0.30, f_crop, cfg)
    modal_first = render_kiosk_confirm_modal_html(payload, cfg, already_sent=False)
    assert "ยืนยันการส่งข้อมูลรับซื้อไปที่ API" in modal_first
    assert "https://api.example.com/v1/flower-counts" in modal_first
    assert "เคยกดส่งไปที่ API สำเร็จแล้ว" not in modal_first

    modal_repeat = render_kiosk_confirm_modal_html(payload, cfg, already_sent=True)
    assert "เคยกดส่งไปที่ API สำเร็จแล้ว" in modal_repeat
