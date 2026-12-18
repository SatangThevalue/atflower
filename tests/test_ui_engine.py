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


def test_zip_bundle_install_delete_lan_telemetry_and_admin_pin(repo_root: Path, tmp_path: Path) -> None:
    import zipfile

    from atflower.ui.api_client import (
        ApiDispatchResult,
        ApiSettings,
        append_dispatch_log,
        load_api_settings,
        load_recent_dispatch_rows,
        save_api_settings,
    )
    from atflower.ui.bundle_installer import (
        delete_installed_bundle,
        get_device_lan_telemetry,
        install_model_bundle_zip,
        list_installed_bundles,
    )
    from atflower.ui.gradio_app import (
        build_gradio_app,
        render_dispatch_history_html,
        render_installed_bundles_html,
        render_lan_mini_strip_html,
        render_lan_telemetry_html,
        render_species_breakdown_html,
    )

    models_root = tmp_path / "models"
    models_root.mkdir()

    # 1. Default Admin PIN = "0000" and persists cleanly
    default_cfg = ApiSettings()
    assert default_cfg.admin_pin == "0000"
    settings_path = tmp_path / "api_settings.json"
    save_api_settings(default_cfg, settings_path)
    assert load_api_settings(settings_path).admin_pin == "0000"

    # 2. Wrapped .zip bundle (standard Stage 4 export)
    wrapped_zip = tmp_path / "atflower_rpi5_deploy_exp_v2.zip"
    with zipfile.ZipFile(wrapped_zip, "w") as zf:
        zf.writestr("exp_v2/yolov8/atflower_yolov8s_exp_v2_img640_ncnn_model/model.ncnn.param", "param\n")
        zf.writestr("exp_v2/yolov8/atflower_yolov8s_exp_v2_img640_ncnn_model/model.ncnn.bin", b"\x00\x01")
        zf.writestr("exp_v2/yolov8/atflower_yolov8s_exp_v2_img640.onnx", b"onnxdata")
        zf.writestr("exp_v2/yolov8/metadata.yaml", "best_count_conf: 0.30\n")

    res_wrap = install_model_bundle_zip(wrapped_zip, models_root)
    assert res_wrap.success is True
    assert res_wrap.bundle_name == "exp_v2"
    assert res_wrap.ncnn_count == 1
    assert res_wrap.onnx_count == 1
    assert (models_root / "exp_v2" / "yolov8" / "atflower_yolov8s_exp_v2_img640.onnx").is_file()

    # 3. Flat .zip bundle (no top-level wrapper folder) — also verify CWD stays intact!
    flat_zip = tmp_path / "atflower_rpi5_deploy_scale_m.zip"
    with zipfile.ZipFile(flat_zip, "w") as zf:
        zf.writestr("yolo11/atflower_yolo11m_scale_m_img640.onnx", b"onnxm")

    res_flat = install_model_bundle_zip(flat_zip, models_root)
    assert res_flat.success is True
    assert res_flat.bundle_name == "scale_m"
    assert res_flat.onnx_count == 1
    assert (repo_root / "configs" / "classes.txt").is_file()  # Defensive check: never touches CWD!

    # 4. Security: reject Zip-Slip traversal
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.onnx", b"bad")
    res_evil = install_model_bundle_zip(evil_zip, models_root)
    assert res_evil.success is False
    assert "Zip-Slip" in res_evil.message

    # 5. Reject .zip with no model files
    empty_model_zip = tmp_path / "no_models.zip"
    with zipfile.ZipFile(empty_model_zip, "w") as zf:
        zf.writestr("readme.txt", "hello")
    res_nomodel = install_model_bundle_zip(empty_model_zip, models_root)
    assert res_nomodel.success is False

    # 6. List installed bundles & verify traversal-safe delete
    bundles = list_installed_bundles(models_root)
    assert [b.bundle_name for b in bundles] == ["exp_v2", "scale_m"]

    assert delete_installed_bundle("../models", models_root).success is False
    assert delete_installed_bundle("exp_v2/yolov8", models_root).success is False

    del_res = delete_installed_bundle("scale_m", models_root)
    assert del_res.success is True
    assert not (models_root / "scale_m").exists()
    assert [b.bundle_name for b in list_installed_bundles(models_root)] == ["exp_v2"]

    # 7. LAN telemetry & Recent dispatch rows (newest first)
    tel = get_device_lan_telemetry(models_root=models_root, port=7865)
    assert ":7865" in tel["lan_url"]
    assert tel["disk_total_gb"] > 0
    tel_html = render_lan_telemetry_html(models_root, server_port=7865, model_count=2)
    assert "LAN Management Console" in tel_html and ":7865" in tel_html
    mini_html = render_lan_mini_strip_html(models_root, server_port=7865, model_count=2)
    assert ":7865" in mini_html and "2 โมเดล" in mini_html
    bundle_html = render_installed_bundles_html(models_root)
    assert "exp_v2" in bundle_html and "NCNN ×1" in bundle_html
    assert "ยังไม่มีแพ็กเกจโมเดล" in render_installed_bundles_html(tmp_path / "empty_models")

    # Species breakdown & dispatch history HTML cards (empty + populated)
    assert "ยังไม่มีผลตรวจนับ" in render_species_breakdown_html(None)
    sp_html = render_species_breakdown_html(
        {
            "species_summary": [
                {"species": "marigold", "good_count": 8, "bad_count": 2, "total_count": 10, "good_pct": 80.0, "bad_pct": 20.0}
            ]
        }
    )
    assert "Marigold" in sp_html and "80.0%" in sp_html and "atflower-bar-good" in sp_html

    assert "ยังไม่มีประวัติการส่ง API" in render_dispatch_history_html([])

    csv_path = tmp_path / "dispatch_log.csv"
    for idx in (1, 2):
        append_dispatch_log(
            csv_path,
            {
                "timestamp_utc": f"2026-12-18T00:00:0{idx}Z",
                "device_id": "rpi5-test",
                "model_key": "yolov8",
                "summary": {"total_count": idx, "good_count": idx, "bad_count": 0, "good_pct": 100.0, "bad_pct": 0.0},
                "classes": [],
            },
            ApiDispatchResult(
                success=True,
                status_code=200,
                elapsed_ms=12.0,
                response_preview="OK",
                error=None,
                api_url="https://api.example.com/v1/counts",
                http_method="POST",
            ),
        )
    recent = load_recent_dispatch_rows(csv_path, limit=10)
    assert len(recent) == 2
    assert recent[0]["total_count"] == "2"  # newest first
    hist_html = render_dispatch_history_html(recent)
    assert "SENT (200)" in hist_html and "yolov8" in hist_html

    # 8. Both Gradio UI modes construct cleanly with installed models
    engine = ATFlowerInferenceEngine(
        classes_file=repo_root / "configs" / "classes.txt",
        exports_dir=models_root,
    )
    kiosk_app = build_gradio_app(engine=engine, ui_mode="kiosk_7inch", api_settings_path=settings_path, server_port=7865)
    full_app = build_gradio_app(engine=engine, ui_mode="full_inspector", api_settings_path=settings_path, server_port=7865)
    assert kiosk_app is not None and full_app is not None


def test_zero_tofu_icons_and_semantic_confirm_modal(repo_root: Path) -> None:
    """Guarantee zero missing-glyph Unicode emojis in Pi 5 UI modules and semantic modal CSS classes."""
    import re

    from atflower.ui.api_client import ApiSettings
    from atflower.ui.gradio_app import KIOSK_DARK_HEAD, render_kiosk_confirm_modal_html

    emoji_re = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")
    for rel in (
        "src/atflower/ui/gradio_app.py",
        "src/atflower/ui/bundle_installer.py",
        "src/atflower/ui/hailo_runtime.py",
        "src/atflower/ui/device_power.py",
    ):
        src = (repo_root / rel).read_text(encoding="utf-8")
        found = emoji_re.findall(src)
        assert not found, f"Found Pi 5 tofu-risk Unicode emoji(s) {set(found)} in {rel}"

    assert "lockDark" in KIOSK_DARK_HEAD and "MutationObserver" in KIOSK_DARK_HEAD

    sample_payload = {
        "model_label": "yolov8s (NCNN)",
        "summary": {"total_count": 61, "good_count": 49, "bad_count": 12, "good_pct": 80.3, "bad_pct": 19.7},
        "classes": [
            {"class_id": 2, "class_name": "2: marigold_bad", "quality": "bad", "count": 12, "percentage": 19.7},
            {"class_id": 3, "class_name": "3: dianthus_good", "quality": "good", "count": 49, "percentage": 80.3},
        ],
    }
    modal_html = render_kiosk_confirm_modal_html(sample_payload, ApiSettings(api_url=""), already_sent=True)
    for cls in (
        "atflower-modal-title",
        "atflower-modal-warn",
        "atflower-modal-err",
        "atflower-modal-meta",
        "atflower-modal-list",
        "atflower-modal-row",
        "atflower-dot-good",
        "atflower-dot-bad",
        "<svg",
    ):
        assert cls in modal_html, f"Expected semantic class/icon '{cls}' in confirm modal HTML"
    assert not emoji_re.findall(modal_html)


def test_device_power_safety_guards_and_confirmation_modal(tmp_path: Path, monkeypatch) -> None:
    import signal
    from types import SimpleNamespace

    from atflower.ui import device_power
    from atflower.ui.gradio_app import render_kiosk_power_modal_html, render_kiosk_power_panel_html

    # 1. Non-Pi host strictly blocks reboot & shutdown (safe on dev PC / Colab!)
    monkeypatch.delenv("ATFLOWER_ALLOW_POWER_CONTROL", raising=False)
    monkeypatch.setattr(device_power, "is_raspberry_pi_edge", lambda *a, **kw: False)
    r_block = device_power.reboot_device(delay_sec=0)
    s_block = device_power.shutdown_device(delay_sec=0)
    assert r_block.success is False and "เฉพาะบน Raspberry Pi 5" in r_block.message
    assert s_block.success is False and "เฉพาะบน Raspberry Pi 5" in s_block.message

    # 2. On Raspberry Pi edge, reboot & shutdown execute systemctl cleanly
    monkeypatch.setattr(device_power, "is_raspberry_pi_edge", lambda *a, **kw: True)
    ran_cmds: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        ran_cmds.append(cmd)
        return SimpleNamespace(returncode=0)

    assert device_power.reboot_device(delay_sec=0, runner=_fake_run).success is True
    assert ran_cmds[-1] == ["systemctl", "reboot"]
    assert device_power.shutdown_device(delay_sec=0, runner=_fake_run).success is True
    assert ran_cmds[-1] == ["systemctl", "poweroff"]

    # 3. exit_kiosk_browser terminates ONLY the tracked kiosk PID and cleans up PID file
    pid_file = tmp_path / "kiosk_browser.pid"
    pid_file.write_text("424242\n", encoding="utf-8")
    killed: list[tuple[int, int]] = []
    res_exit = device_power.exit_kiosk_browser(
        pid_file=pid_file,
        kill_fn=lambda pid, sig: killed.append((pid, sig)),
    )
    assert res_exit.success is True
    assert killed == [(424242, signal.SIGTERM)]
    assert not pid_file.exists()

    # 4. Panel & Confirmation Popup HTML render cleanly for all 3 actions with zero emojis
    panel_html = render_kiosk_power_panel_html(tmp_path, server_port=7865, is_rpi=True)
    assert "Raspberry Pi 5 Edge" in panel_html and ":7865" in panel_html
    for act, expected_txt in (
        ("exit_kiosk", "ออกจากหน้าจอเต็ม"),
        ("reboot", "รีสตาร์ตเครื่อง"),
        ("shutdown", "ปิดเครื่อง Raspberry Pi 5 อย่างปลอดภัย"),
    ):
        m_html = render_kiosk_power_modal_html(act, is_rpi=False)
        assert expected_txt in m_html and "<svg" in m_html
