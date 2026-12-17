"""
ATFlower Dual-Mode Gradio Inspection & API Dispatch UI (Google Colab, Local PC & RPi 5 7" DSI).

Modes:
  - `full_inspector` (default in Notebook 02 — 6 Tabs):
      1. Flower Inspection & Dispatch (Count + Class/% Breakdown + Focus Meter + Send to API)
      2. Image & Batch Counter (Single/Batch -> CSV + ROI + Calibrated Conf)
      3. Configurable Video & RTSP (Stride + ROI + ByteTrack + MP4/CSV)
      4. Live Camera (ZW LRCP FHD / Webcam + Real-Time Focus Meter + Hailo INT8 Sim + Send API)
      5. Compare 3 Versions (YOLOv8 vs YOLO11 vs YOLO26 + Offline Test Scoreboard)
      6. Settings (API URL, HTTP Method, Auth Header/Key, Timeout, Device ID, Save & Test API)
  - `kiosk_7inch` (Touch-first 800x480 layout for Official Raspberry Pi 7-inch DSI Touchscreen):
      Compact 2-Tab touch interface: [ตรวจนับ & ส่ง API] + [ตั้งค่า (Settings)].
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Literal

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from atflower.ui.api_client import (
    ApiSettings,
    append_dispatch_log,
    build_inspection_payload,
    load_api_settings,
    save_api_settings,
    send_inspection_to_api,
)
from atflower.ui.engine import ATFlowerInferenceEngine, InferenceOutput
from atflower.ui.video_runner import VideoProcessConfig, process_video_source
from atflower.ui.visualizer import (
    FocusMetrics,
    ROIBox,
    compute_focus_sharpness,
    draw_detections_on_rgb,
)

_KIOSK_800X480_STYLE = """
<style>
.gradio-container { max-width: 800px !important; padding: 6px 8px !important; }
button.primary, button.secondary { min-height: 48px !important; font-size: 16px !important; font-weight: 700 !important; }
.atflower-kpi { background: #0f172a; color: #f8fafc; border-radius: 10px; padding: 10px 12px; font-size: 15px; line-height: 1.45; }
.atflower-kpi .big { font-size: 22px; font-weight: 800; }
.atflower-good { color: #4ade80; font-weight: 800; }
.atflower-bad { color: #f87171; font-weight: 800; }
</style>
"""

_FULL_INSPECTOR_STYLE = """
<style>
.atflower-kpi { background: #0f172a; color: #f8fafc; border-radius: 10px; padding: 12px 16px; font-size: 15px; line-height: 1.5; }
.atflower-kpi .big { font-size: 22px; font-weight: 800; }
.atflower-good { color: #4ade80; font-weight: 800; }
.atflower-bad { color: #f87171; font-weight: 800; }
</style>
"""


def build_gradio_app(
    engine: ATFlowerInferenceEngine,
    ui_mode: Literal["full_inspector", "kiosk_7inch"] = "full_inspector",
    api_settings_path: Path | None = None,
    dispatch_log_dir: Path | None = None,
    default_api_url: str = "",
    default_api_auth_value: str = "",
    default_device_id: str = "rpi5-aihat2-station01",
    focus_threshold: float = 120.0,
) -> gr.Blocks:
    """Construct the ATFlower Gradio Blocks app in `full_inspector` or `kiosk_7inch` (800x480) mode."""
    model_choices = engine.list_model_labels(include_non_runnable=False)
    default_model = model_choices[0] if model_choices else None
    active_class_ids = engine.registry.active_class_ids
    active_class_names = [engine.registry.id_to_name(cid) for cid in active_class_ids]
    filter_modes = ["All 10 Flower Classes", "Good Only (*_good)", "Bad Only (*_bad)", "Custom Selection"]

    resolved_settings_path = (
        api_settings_path
        if api_settings_path is not None
        else (Path.home() / ".atflower" / "api_settings.json")
    )
    resolved_log_dir = (
        dispatch_log_dir
        if dispatch_log_dir is not None
        else Path(tempfile.mkdtemp(prefix="atflower_dispatch_"))
    )
    dispatch_csv_path = resolved_log_dir / "dispatch_log.csv"

    initial_api_settings = load_api_settings(
        settings_path=resolved_settings_path,
        fallback_url=default_api_url,
        fallback_auth_value=default_api_auth_value,
        fallback_device_id=default_device_id,
    )

    def _per_class_df(res: InferenceOutput, only_detected: bool = False) -> pd.DataFrame:
        rows = []
        for cid in active_class_ids:
            cname = engine.registry.id_to_name(cid)
            cnt = int(res.per_class_counts.get(cname, 0))
            if only_detected and cnt == 0:
                continue
            pct = float(res.per_class_percentages.get(cname, 0.0))
            status = "Good" if engine.registry.is_good_class(cid) else "Bad"
            rows.append(
                {
                    "ID": cid,
                    "Class Name": cname,
                    "Quality": status,
                    "Count": cnt,
                    "Share (%)": pct,
                }
            )
        return pd.DataFrame(rows)

    def _species_df(payload: dict[str, Any] | None) -> pd.DataFrame:
        if not payload or not payload.get("species_summary"):
            return pd.DataFrame(columns=["Species", "Good", "Bad", "Total", "Good (%)", "Bad (%)"])
        rows = [
            {
                "Species": s["species"],
                "Good": s["good_count"],
                "Bad": s["bad_count"],
                "Total": s["total_count"],
                "Good (%)": s["good_pct"],
                "Bad (%)": s["bad_pct"],
            }
            for s in payload["species_summary"]
        ]
        return pd.DataFrame(rows)

    def _format_kpi_html(res: InferenceOutput, tag: str, focus: FocusMetrics | None) -> str:
        focus_badge = ""
        if focus is not None:
            f_icon = {"SHARP": "🟢", "SOFT": "🟡", "BLURRY": "🔴"}.get(focus.status, "⚪")
            focus_badge = f"<br/>{f_icon} <b>Focus (ZW LRCP FHD):</b> {focus.status} ({focus.score:.0f}) — {focus.advice}"
        return (
            f"<div class='atflower-kpi'>"
            f"<div class='big'>Total: {res.total_count} ดอก &nbsp;|&nbsp; "
            f"<span class='atflower-good'>Good: {res.good_count} ({res.good_pct:.1f}%)</span> &nbsp;|&nbsp; "
            f"<span class='atflower-bad'>Bad: {res.bad_count} ({res.bad_pct:.1f}%)</span></div>"
            f"<div>Model: <b>{tag}</b> &nbsp;|&nbsp; Avg Conf: {res.avg_confidence:.3f} &nbsp;|&nbsp; Latency: {res.latency_ms:.1f} ms"
            f"{focus_badge}</div></div>"
        )

    def _apply_calibrated(model_label: str | None, hailo_sim: bool) -> float:
        return engine.get_calibrated_conf(model_label or "", simulate_hailo_int8=hailo_sim)

    def _model_key_from_label(model_label: str | None, fallback_tag: str) -> str:
        if model_label and model_label in engine.discovered_models:
            return engine.discovered_models[model_label].model_key
        return fallback_tag

    # ---- Shared Settings Handlers ----
    def _save_settings_handler(
        api_url: str,
        http_method: str,
        auth_header_name: str,
        auth_header_value: str,
        timeout_sec: float,
        device_id: str,
        include_zero: bool,
    ) -> tuple[dict[str, Any], str]:
        cfg = ApiSettings(
            api_url=(api_url or "").strip(),
            http_method="PUT" if str(http_method).upper() == "PUT" else "POST",
            auth_header_name=(auth_header_name or "Authorization").strip(),
            auth_header_value=(auth_header_value or "").strip(),
            timeout_sec=max(1.0, float(timeout_sec or 10.0)),
            device_id=(device_id or "rpi5-aihat2-station01").strip(),
            include_zero_classes=bool(include_zero),
        )
        save_api_settings(cfg, resolved_settings_path)
        masked_auth = "***set***" if cfg.auth_header_value else "(none)"
        msg = (
            f"บันทึกการตั้งค่าเรียบร้อย -> `{resolved_settings_path}`\n"
            f"- **API URL:** `{cfg.api_url or '(ยังไม่ได้กรอก)'}` ({cfg.http_method})\n"
            f"- **Auth Header:** `{cfg.auth_header_name}` = `{masked_auth}` | **Device ID:** `{cfg.device_id}`"
        )
        return cfg.model_dump(), msg

    def _test_api_handler(
        api_url: str,
        http_method: str,
        auth_header_name: str,
        auth_header_value: str,
        timeout_sec: float,
        device_id: str,
        include_zero: bool,
    ) -> tuple[dict[str, Any], str]:
        cfg_dict, _ = _save_settings_handler(
            api_url, http_method, auth_header_name, auth_header_value, timeout_sec, device_id, include_zero
        )
        cfg = ApiSettings.model_validate(cfg_dict)
        sample_payload = {
            "event": "atflower_api_connection_test",
            "device_id": cfg.device_id,
            "summary": {"total_count": 10, "good_count": 8, "bad_count": 2, "good_pct": 80.0, "bad_pct": 20.0},
            "classes": [
                {"class_id": 1, "class_name": "1: marigold_good", "species": "marigold", "quality": "good", "count": 8, "percentage": 80.0},
                {"class_id": 2, "class_name": "2: marigold_bad", "species": "marigold", "quality": "bad", "count": 2, "percentage": 20.0},
            ],
        }
        res = send_inspection_to_api(sample_payload, cfg)
        if res.success:
            msg = (
                f"✅ **เชื่อมต่อ API สำเร็จ!** (`{res.http_method} {res.api_url}` -> **HTTP {res.status_code}**, {res.elapsed_ms} ms)\n"
                f"```text\n{res.response_preview or '(empty response body)'}\n```"
            )
        else:
            msg = (
                f"❌ **ส่งทดสอบไม่สำเร็จ:** `{res.error}` ({res.elapsed_ms} ms)\n"
                f"```text\n{res.response_preview}\n```"
            )
        return cfg_dict, msg

    # ---- Shared Inspection & Dispatch Handler ----
    def _run_inspection_and_prepare_payload(
        image_rgb: np.ndarray | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        hailo_sim: bool,
        note: str,
        settings_dict: dict[str, Any],
        only_detected_table: bool = False,
    ) -> tuple[np.ndarray | None, str, pd.DataFrame, pd.DataFrame, str, dict[str, Any] | None]:
        if image_rgb is None:
            return None, "<div class='atflower-kpi'>กรุณาอัปโหลดภาพหรือถ่ายภาพจากกล้องก่อนกดนับดอกไม้</div>", pd.DataFrame(), pd.DataFrame(), "{}", None
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        eff_conf = max(0.05, float(conf) - 0.05) if hailo_sim else float(conf)
        focus = compute_focus_sharpness(image_rgb, threshold=focus_threshold)
        allowed = engine.resolve_class_filter("All 10 Flower Classes", None)
        res = engine.predict_rgb(
            image_rgb=image_rgb,
            weight_path=weight_path,
            conf=eff_conf,
            iou=float(iou),
            imgsz=int(imgsz),
            allowed_class_ids=allowed,
        )
        annotated = draw_detections_on_rgb(
            image_rgb=image_rgb,
            detections=res.detections,
            registry=engine.registry,
            show_hud=True,
            model_tag=f"{tag}{'[INT8-sim]' if hailo_sim else ''}",
            latency_ms=res.latency_ms,
            focus_metrics=focus,
        )
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        payload = build_inspection_payload(
            inference_out=res,
            registry=engine.registry,
            model_key=_model_key_from_label(model_label, tag),
            model_label=tag,
            conf_used=eff_conf,
            focus_metrics=focus,
            settings=cfg,
            note=note or "",
        )
        kpi_html = _format_kpi_html(res, tag, focus)
        return (
            annotated,
            kpi_html,
            _per_class_df(res, only_detected=only_detected_table),
            _species_df(payload),
            json.dumps(payload, indent=2, ensure_ascii=False),
            payload,
        )

    def _dispatch_latest_payload(
        payload: dict[str, Any] | None,
        settings_dict: dict[str, Any],
    ) -> tuple[str, str | None]:
        if not payload:
            return "⚠️ ยังไม่มีผลนับดอกไม้ — กรุณากด **นับดอกไม้** ก่อนกดส่งผลไปยัง API", None
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        # Refresh device_id in case Settings was updated after counting
        payload_to_send = {**payload, "device_id": cfg.device_id}
        res = send_inspection_to_api(payload_to_send, cfg)
        log_file = append_dispatch_log(dispatch_csv_path, payload_to_send, res)
        if res.success:
            status_md = (
                f"✅ **ส่งผลไปที่ API สำเร็จ!** (`{res.http_method} {res.api_url}` -> **HTTP {res.status_code}**, {res.elapsed_ms} ms)\n"
                f"- Total: `{payload_to_send['summary']['total_count']}` | Good: `{payload_to_send['summary']['good_count']} ({payload_to_send['summary']['good_pct']}%)` | Bad: `{payload_to_send['summary']['bad_count']} ({payload_to_send['summary']['bad_pct']}%)`\n"
                f"```text\n{res.response_preview or '(OK)'}\n```"
            )
        else:
            status_md = (
                f"❌ **ส่ง API ไม่สำเร็จ:** `{res.error}` ({res.elapsed_ms} ms) *(บันทึกประวัติลง `dispatch_log.csv` แล้ว)*\n"
                f"```text\n{res.response_preview}\n```"
            )
        return status_md, str(log_file)

    # ---- Legacy / Full-Inspector Handlers (Tabs 2..5) ----
    def _run_single_image(
        image_rgb: np.ndarray | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        filter_mode: str,
        custom_classes: list[str],
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        show_boxes: bool,
        show_dots: bool,
        show_labels: bool,
        box_thickness: int,
    ) -> tuple[np.ndarray | None, str, pd.DataFrame]:
        if image_rgb is None:
            return None, "Please upload or select an image.", pd.DataFrame()
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        roi = ROIBox(xmin, ymin, xmax, ymax)
        allowed = engine.resolve_class_filter(filter_mode, custom_classes)
        focus = compute_focus_sharpness(image_rgb, threshold=focus_threshold)
        res = engine.predict_rgb(
            image_rgb=image_rgb,
            weight_path=weight_path,
            conf=conf,
            iou=iou,
            imgsz=int(imgsz),
            max_det=int(max_det),
            roi=roi,
            allowed_class_ids=allowed,
        )
        annotated = draw_detections_on_rgb(
            image_rgb=image_rgb,
            detections=res.detections,
            registry=engine.registry,
            roi=roi,
            show_boxes=show_boxes,
            show_center_dots=show_dots,
            show_labels=show_labels,
            show_hud=True,
            box_thickness=int(box_thickness),
            model_tag=tag,
            latency_ms=res.latency_ms,
            focus_metrics=focus,
        )
        summary_md = (
            f"### Flower Count Summary ({tag})\n"
            f"- **Total:** `{res.total_count}` | **Good:** `{res.good_count} ({res.good_pct:.1f}%)` | **Bad:** `{res.bad_count} ({res.bad_pct:.1f}%)`\n"
            f"- **Focus (ZW LRCP FHD):** `{focus.status} ({focus.score:.0f})` | **Avg Conf:** `{res.avg_confidence:.3f}` | **Latency:** `{res.latency_ms:.1f} ms`"
        )
        return annotated, summary_md, _per_class_df(res)

    def _run_batch_images(
        files: list[str] | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        filter_mode: str,
        custom_classes: list[str],
    ) -> tuple[pd.DataFrame, str | None]:
        if not files:
            return pd.DataFrame(), None
        weight_path, _ = engine.resolve_weight_path(model_label, custom_weight)
        allowed = engine.resolve_class_filter(filter_mode, custom_classes)
        rows: list[dict[str, Any]] = []
        for fpath in files:
            p = Path(fpath)
            with Image.open(p) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
            res = engine.predict_rgb(
                image_rgb=rgb,
                weight_path=weight_path,
                conf=conf,
                iou=iou,
                imgsz=int(imgsz),
                max_det=int(max_det),
                allowed_class_ids=allowed,
            )
            row: dict[str, Any] = {
                "File": p.name,
                "Total": res.total_count,
                "Good": res.good_count,
                "Bad": res.bad_count,
                "Good (%)": res.good_pct,
                "Bad (%)": res.bad_pct,
                "Avg Conf": res.avg_confidence,
                "Latency ms": res.latency_ms,
            }
            row.update(res.per_class_counts)
            rows.append(row)
        df = pd.DataFrame(rows)
        tmp_csv = Path(tempfile.mkdtemp(prefix="atflower_batch_")) / "batch_flower_counts.csv"
        df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
        return df, str(tmp_csv)

    def _run_video(
        uploaded_video: str | None,
        stream_or_path: str,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        max_det: int,
        frame_stride: int,
        output_fps: float,
        max_frames: int,
        use_tracker: bool,
        filter_mode: str,
        custom_classes: list[str],
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        show_boxes: bool,
        show_dots: bool,
        show_labels: bool,
    ) -> tuple[str | None, str | None, str | None, str]:
        src = stream_or_path.strip() if stream_or_path and stream_or_path.strip() else uploaded_video
        if not src:
            return None, None, None, "Please upload a video or enter a local/Drive/RTSP path."
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        allowed = engine.resolve_class_filter(filter_mode, custom_classes)
        vcfg = VideoProcessConfig(
            conf=conf,
            iou=iou,
            imgsz=int(imgsz),
            max_det=int(max_det),
            frame_stride=int(frame_stride),
            output_fps=output_fps if output_fps > 0 else None,
            max_frames=int(max_frames),
            use_tracker=use_tracker,
            roi=ROIBox(xmin, ymin, xmax, ymax),
            allowed_class_ids=allowed,
            show_boxes=show_boxes,
            show_center_dots=show_dots,
            show_labels=show_labels,
        )
        result = process_video_source(
            source=src,
            engine=engine,
            weight_path=weight_path,
            model_tag=tag,
            cfg=vcfg,
        )
        s = result.summary_stats
        md = (
            f"### Video Inspection Summary ({tag})\n"
            f"- **Processed Frames:** `{s['processed_frames']}` (read `{s['total_frames_read']}`)\n"
            f"- **Count (Min / Avg / Max):** `{s['min_count']} / {s['avg_count']} / {s['max_count']}`\n"
            f"- **Avg Good / Bad:** `{s['avg_good_count']} / {s['avg_bad_count']}`\n"
            f"- **Unique Tracked IDs:** `{s['unique_tracked_ids']}` | **Avg Latency:** `{s['avg_latency_ms']} ms`"
        )
        chart_str = str(result.chart_image_path) if result.chart_image_path else None
        return str(result.output_video_path), chart_str, str(result.csv_log_path), md

    def _run_webcam_frame(
        frame_rgb: np.ndarray | None,
        model_label: str | None,
        custom_weight: str | None,
        conf: float,
        iou: float,
        imgsz: int,
        simulate_hailo: bool,
        filter_mode: str,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        settings_dict: dict[str, Any],
    ) -> tuple[np.ndarray | None, str, dict[str, Any] | None]:
        if frame_rgb is None:
            return None, "Waiting for webcam frames...", None
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        eff_conf = max(0.05, conf - 0.05) if simulate_hailo else conf
        roi = ROIBox(xmin, ymin, xmax, ymax)
        allowed = engine.resolve_class_filter(filter_mode, None)
        focus = compute_focus_sharpness(frame_rgb, threshold=focus_threshold)
        res = engine.predict_rgb(
            image_rgb=frame_rgb,
            weight_path=weight_path,
            conf=eff_conf,
            iou=iou,
            imgsz=int(imgsz),
            roi=roi,
            allowed_class_ids=allowed,
        )
        annotated = draw_detections_on_rgb(
            image_rgb=frame_rgb,
            detections=res.detections,
            registry=engine.registry,
            roi=roi,
            show_hud=True,
            model_tag=f"{tag}{'[INT8-sim]' if simulate_hailo else ''}",
            latency_ms=res.latency_ms,
            focus_metrics=focus,
        )
        cfg = ApiSettings.model_validate(settings_dict or initial_api_settings.model_dump())
        payload = build_inspection_payload(
            inference_out=res,
            registry=engine.registry,
            model_key=_model_key_from_label(model_label, tag),
            model_label=tag,
            conf_used=eff_conf,
            focus_metrics=focus,
            settings=cfg,
        )
        f_icon = {"SHARP": "🟢", "SOFT": "🟡", "BLURRY": "🔴"}.get(focus.status, "⚪")
        status = (
            f"**Total:** `{res.total_count}` | **Good:** `{res.good_count} ({res.good_pct:.1f}%)` | "
            f"**Bad:** `{res.bad_count} ({res.bad_pct:.1f}%)` | "
            f"{f_icon} **Focus:** `{focus.status} ({focus.score:.0f})` | "
            f"**Conf:** `{eff_conf:.2f}` | **Latency:** `{res.latency_ms:.1f} ms`"
        )
        return annotated, status, payload

    def _run_3model_compare(
        image_rgb: np.ndarray | None,
        m1_label: str | None,
        m2_label: str | None,
        m3_label: str | None,
        use_per_model_cal: bool,
        shared_conf: float,
        iou: float,
        imgsz: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, pd.DataFrame]:
        if image_rgb is None:
            return None, None, None, pd.DataFrame()
        outputs_img: list[np.ndarray | None] = []
        rows: list[dict[str, Any]] = []
        allowed = engine.resolve_class_filter("All 10 Flower Classes", None)
        for label in (m1_label, m2_label, m3_label):
            if not label or label not in engine.discovered_models:
                outputs_img.append(None)
                continue
            spec = engine.discovered_models[label]
            eff_conf = spec.best_count_conf if use_per_model_cal else shared_conf
            res = engine.predict_rgb(
                image_rgb=image_rgb,
                weight_path=spec.path,
                conf=eff_conf,
                iou=iou,
                imgsz=int(imgsz),
                allowed_class_ids=allowed,
            )
            ann = draw_detections_on_rgb(
                image_rgb=image_rgb,
                detections=res.detections,
                registry=engine.registry,
                show_hud=True,
                model_tag=spec.model_key,
                latency_ms=res.latency_ms,
            )
            outputs_img.append(ann)
            rows.append(
                {
                    "Model": spec.label,
                    "Conf Used": eff_conf,
                    "Total Count": res.total_count,
                    "Good": res.good_count,
                    "Bad": res.bad_count,
                    "Good (%)": res.good_pct,
                    "Bad (%)": res.bad_pct,
                    "Avg Conf": res.avg_confidence,
                    "Latency (ms)": res.latency_ms,
                    "Est FPS": round(1000.0 / max(res.latency_ms, 0.1), 1),
                }
            )
        while len(outputs_img) < 3:
            outputs_img.append(None)
        return outputs_img[0], outputs_img[1], outputs_img[2], pd.DataFrame(rows)

    # =========================================================================
    # MODE B: 7-INCH DSI TOUCHSCREEN KIOSK (800 x 480 px)
    # =========================================================================
    if ui_mode == "kiosk_7inch":
        hw_badge = engine.get_hardware_status_badge()
        init_kiosk_conf = engine.get_calibrated_conf(default_model, False) if default_model else 0.25

        def _kiosk_refresh_models(current_model: str | None) -> tuple[Any, float, str]:
            engine.refresh_models()
            choices = engine.list_model_labels(include_non_runnable=False)
            selected = current_model if current_model in choices else (choices[0] if choices else None)
            new_conf = engine.get_calibrated_conf(selected, False) if selected else 0.25
            badge = engine.get_hardware_status_badge()
            return (
                gr.update(choices=choices, value=selected),
                new_conf,
                f"{badge} | พบ {len(choices)} โมเดลพร้อมรัน",
            )

        def _kiosk_on_model_change(model_label: str | None, hailo_sim: bool) -> float:
            if not model_label:
                return 0.25
            return engine.get_calibrated_conf(model_label, simulate_hailo_int8=hailo_sim)

        with gr.Blocks(title="ATFlower — 7-inch Inspection & Dispatch (800×480)") as demo:
            gr.HTML(_KIOSK_800X480_STYLE)
            api_state = gr.State(initial_api_settings.model_dump())
            latest_payload = gr.State(None)

            with gr.Tab("ตรวจนับ & ส่ง API (800×480)"):
                with gr.Row():
                    k_model_dd = gr.Dropdown(
                        choices=model_choices,
                        value=default_model,
                        label="เลือกโมเดล YOLO (YOLOv8 / YOLO11 / YOLO26 — .hef / NCNN / ONNX)",
                        scale=7,
                    )
                    k_refresh_btn = gr.Button("🔄 รีเฟรชโมเดล", size="sm", scale=2)
                k_hw_md = gr.Markdown(f"{hw_badge} | พบ {len(model_choices)} โมเดลพร้อมรัน")
                with gr.Row():
                    with gr.Column(scale=5):
                        k_in = gr.Image(
                            sources=["webcam", "upload"],
                            type="numpy",
                            label="กล้อง ZW LRCP FHD / อัปโหลดภาพ",
                            height=195,
                        )
                        k_out = gr.Image(type="numpy", label="ผลตรวจจับ YOLO", height=195)
                    with gr.Column(scale=5):
                        k_kpi = gr.HTML(
                            "<div class='atflower-kpi'>พร้อมตรวจนับดอกไม้กินได้ (Raspberry Pi 5 + AI HAT+ 2 Hailo-10H)</div>"
                        )
                        with gr.Row():
                            k_count_btn = gr.Button("1. นับดอกไม้", variant="primary")
                            k_send_btn = gr.Button("2. ส่งผลไป API", variant="secondary")
                        k_api_status = gr.Markdown("สถานะ API: พร้อมส่ง")
                        k_cls_df = gr.Dataframe(
                            label="คลาสที่พบ (ID 1..10) + จำนวน + %",
                            interactive=False,
                        )
                        k_species_df = gr.Dataframe(label="สรุปดี/เสียรายสายพันธุ์", interactive=False)
                        k_json_hidden = gr.Code(visible=False, language="json")
                        k_log_file = gr.File(visible=False)

            with gr.Tab("ตั้งค่า (Settings)"):
                with gr.Row():
                    k_conf = gr.Slider(0.05, 0.95, value=init_kiosk_conf, step=0.01, label="Confidence (ปรับอัตโนมัติตามรุ่น)")
                    k_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                with gr.Row():
                    k_imgsz = gr.Dropdown([640, 960], value=640, label="Image Size")
                    k_hailo_sim = gr.Checkbox(value=False, label="Hailo INT8 (-0.05)")
                k_custom_w = gr.File(label="อัปโหลดน้ำหนัก (.pt / .onnx / .hef)", type="filepath")
                k_note = gr.Textbox(label="หมายเหตุ / รหัสล็อต (Optional)", value="")

                gr.Markdown("### ตั้งค่า API ปลายทาง (API Dispatch)")
                with gr.Row():
                    s_url = gr.Textbox(value=initial_api_settings.api_url, label="API URL (http/https)", placeholder="https://api.example.com/v1/flower-counts")
                    s_method = gr.Dropdown(["POST", "PUT"], value=initial_api_settings.http_method, label="Method")
                with gr.Row():
                    s_hname = gr.Textbox(value=initial_api_settings.auth_header_name, label="Auth Header Name")
                    s_hval = gr.Textbox(value=initial_api_settings.auth_header_value, label="API Key / Bearer Token", type="password")
                with gr.Row():
                    s_timeout = gr.Number(value=initial_api_settings.timeout_sec, label="Timeout (sec)")
                    s_dev = gr.Textbox(value=initial_api_settings.device_id, label="Device ID")
                    s_zero = gr.Checkbox(value=initial_api_settings.include_zero_classes, label="ส่งครบ 10 คลาส (รวม 0)")
                with gr.Row():
                    s_save_btn = gr.Button("บันทึกการตั้งค่า", variant="primary")
                    s_test_btn = gr.Button("ทดสอบ API", variant="secondary")
                s_msg = gr.Markdown()

            k_refresh_btn.click(
                fn=_kiosk_refresh_models,
                inputs=[k_model_dd],
                outputs=[k_model_dd, k_conf, k_hw_md],
            )
            k_model_dd.change(
                fn=_kiosk_on_model_change,
                inputs=[k_model_dd, k_hailo_sim],
                outputs=k_conf,
            )
            k_count_btn.click(
                fn=lambda im, ml, cw, cf, io, sz, hs, nt, st: _run_inspection_and_prepare_payload(
                    im, ml, cw, cf, io, sz, hs, nt, st, only_detected_table=True
                ),
                inputs=[k_in, k_model_dd, k_custom_w, k_conf, k_iou, k_imgsz, k_hailo_sim, k_note, api_state],
                outputs=[k_out, k_kpi, k_cls_df, k_species_df, k_json_hidden, latest_payload],
            )
            k_send_btn.click(
                fn=_dispatch_latest_payload,
                inputs=[latest_payload, api_state],
                outputs=[k_api_status, k_log_file],
            )
            s_save_btn.click(
                fn=_save_settings_handler,
                inputs=[s_url, s_method, s_hname, s_hval, s_timeout, s_dev, s_zero],
                outputs=[api_state, s_msg],
            )
            s_test_btn.click(
                fn=_test_api_handler,
                inputs=[s_url, s_method, s_hname, s_hval, s_timeout, s_dev, s_zero],
                outputs=[api_state, s_msg],
            )
        return demo

    # =========================================================================
    # MODE A: FULL INSPECTOR (DEFAULT IN NOTEBOOK 02 — 6 TABS)
    # =========================================================================
    with gr.Blocks(title="ATFlower — Edible Flower Counting & Quality Inspection UI") as demo:
        gr.HTML(_FULL_INSPECTOR_STYLE)
        api_state = gr.State(initial_api_settings.model_dump())
        latest_inspect_payload = gr.State(None)
        latest_cam_payload = gr.State(None)

        gr.Markdown(
            "# ATFlower — การพัฒนาต้นแบบเครื่องตรวจนับและตรวจสอบคุณภาพดอกไม้กินได้\n"
            f"*Target Hardware:* **Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H 40 TOPS, 8GB RAM)** | "
            f"**ZW LRCP FHD USB Camera (Manual Focus)** | **7-inch DSI Touchscreen (800×480)**  \n"
            f"*Active Runtime:* **{engine.get_hardware_status_badge()}** | "
            f"Active Flower Schema: **10 Classes (`ID 1..10`)** from `{engine.registry.source_path.name}` "
            "(auto-excludes `0: background`; Green = `*_good`, Red/Orange = `*_bad`)."
        )

        # ---- TAB 1: Flower Inspection & Dispatch ----
        with gr.Tab("1. Flower Inspection & Dispatch"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Row():
                        ins_model_dd = gr.Dropdown(
                            choices=model_choices,
                            value=default_model,
                            label="Model Version (.hef / NCNN / .onnx / .pt)",
                            scale=4,
                        )
                        ins_refresh_btn = gr.Button("🔄 Refresh", size="sm", scale=1)
                    ins_custom_w = gr.File(label="Or Upload Custom Weight (.pt / .onnx / .hef)", type="filepath")
                    with gr.Row():
                        ins_conf = gr.Slider(
                            0.05,
                            0.95,
                            value=engine.get_calibrated_conf(default_model, False) if default_model else 0.25,
                            step=0.01,
                            label="Confidence",
                        )
                        ins_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU Threshold")
                    with gr.Row():
                        ins_cal_btn = gr.Button("Use Calibrated Conf", size="sm")
                        ins_hailo_sim = gr.Checkbox(value=False, label="Hailo-10H INT8/INT4 (-0.05)")
                    ins_imgsz = gr.Dropdown([640, 960, 1280], value=640, label="Image Size")
                    ins_note = gr.Textbox(label="หมายเหตุ / รหัสชุดตรวจ (Optional)", placeholder="เช่น ล็อตเช้า-สวน A")
                    ins_in = gr.Image(sources=["upload", "webcam"], type="numpy", label="ภาพดอกไม้ / กล้อง ZW LRCP FHD")
                    with gr.Row():
                        ins_count_btn = gr.Button("1. นับดอกไม้ (Count Flowers)", variant="primary")
                        ins_send_btn = gr.Button("2. ส่งผลไปที่ API (Send to API)", variant="secondary")

                with gr.Column(scale=2):
                    ins_kpi = gr.HTML(
                        "<div class='atflower-kpi'>อัปโหลดภาพหรือถ่ายภาพแล้วกด <b>1. นับดอกไม้</b> — หลังตรวจผลครบแล้วกด <b>2. ส่งผลไปที่ API</b> (ตั้งค่า URL ได้ในแท็บ <b>6. Settings</b>)</div>"
                    )
                    ins_out = gr.Image(type="numpy", label="Annotated Inspection Output (with Focus & Good/Bad %)")
                    ins_api_status = gr.Markdown("สถานะการส่ง API: ยังไม่ได้ส่ง")
                    with gr.Row():
                        ins_cls_df = gr.Dataframe(label="คลาสที่ได้จาก YOLO (ID 1..10) — จำนวน & เปอร์เซ็นต์ (%)", interactive=False)
                        ins_sp_df = gr.Dataframe(label="สรุปดี / เสีย แยกรายสายพันธุ์ (%)", interactive=False)
                    with gr.Accordion("JSON Payload Preview & Dispatch Log CSV", open=False):
                        ins_json_preview = gr.Code(label="JSON Payload ที่จะยิงไปยัง API", language="json")
                        ins_log_csv = gr.File(label="Download dispatch_log.csv")

            def _full_refresh_models(current_model: str | None) -> tuple[Any, float]:
                engine.refresh_models()
                choices = engine.list_model_labels(include_non_runnable=False)
                selected = current_model if current_model in choices else (choices[0] if choices else None)
                new_conf = engine.get_calibrated_conf(selected, False) if selected else 0.25
                return gr.update(choices=choices, value=selected), new_conf

            ins_refresh_btn.click(fn=_full_refresh_models, inputs=[ins_model_dd], outputs=[ins_model_dd, ins_conf])
            ins_model_dd.change(fn=_apply_calibrated, inputs=[ins_model_dd, ins_hailo_sim], outputs=ins_conf)
            ins_cal_btn.click(fn=_apply_calibrated, inputs=[ins_model_dd, ins_hailo_sim], outputs=ins_conf)
            ins_count_btn.click(
                fn=lambda im, ml, cw, cf, io, sz, hs, nt, st: _run_inspection_and_prepare_payload(
                    im, ml, cw, cf, io, sz, hs, nt, st, only_detected_table=False
                ),
                inputs=[ins_in, ins_model_dd, ins_custom_w, ins_conf, ins_iou, ins_imgsz, ins_hailo_sim, ins_note, api_state],
                outputs=[ins_out, ins_kpi, ins_cls_df, ins_sp_df, ins_json_preview, latest_inspect_payload],
            )
            ins_send_btn.click(
                fn=_dispatch_latest_payload,
                inputs=[latest_inspect_payload, api_state],
                outputs=[ins_api_status, ins_log_csv],
            )

        # ---- TAB 2: Image & Batch ----
        with gr.Tab("2. Image & Batch Counter"):
            with gr.Row():
                with gr.Column(scale=1):
                    img_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version (.pt / .onnx)")
                    img_custom_w = gr.File(label="Or Upload Custom Weight (.pt / .onnx)", type="filepath")
                    with gr.Row():
                        img_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                        img_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU Threshold")
                    with gr.Row():
                        img_cal_btn = gr.Button("Use Calibrated Conf", size="sm")
                        img_hailo_sim = gr.Checkbox(value=False, label="Hailo INT8 (-0.05)")
                    with gr.Row():
                        img_size = gr.Dropdown([640, 960, 1280], value=640, label="Image Size")
                        img_max_det = gr.Slider(10, 500, value=300, step=10, label="Max Detections")
                    img_filter_mode = gr.Radio(filter_modes, value="All 10 Flower Classes", label="Class Filter")
                    img_custom_cls = gr.CheckboxGroup(active_class_names, value=active_class_names, label="Custom Classes (ID 1..10)")
                    with gr.Accordion("ROI Zone (%) & Overlay Style", open=False):
                        with gr.Row():
                            img_xmin = gr.Slider(0, 100, value=0, step=1, label="ROI Xmin %")
                            img_xmax = gr.Slider(0, 100, value=100, step=1, label="ROI Xmax %")
                        with gr.Row():
                            img_ymin = gr.Slider(0, 100, value=0, step=1, label="ROI Ymin %")
                            img_ymax = gr.Slider(0, 100, value=100, step=1, label="ROI Ymax %")
                        with gr.Row():
                            img_show_box = gr.Checkbox(value=True, label="Boxes")
                            img_show_dot = gr.Checkbox(value=False, label="Center Dots")
                            img_show_lbl = gr.Checkbox(value=True, label="Labels")
                            img_thick = gr.Slider(1, 8, value=3, step=1, label="Thickness")

                with gr.Column(scale=2):
                    img_in = gr.Image(type="numpy", label="Upload Flower Image")
                    img_run_btn = gr.Button("Run Flower Counting", variant="primary")
                    img_out = gr.Image(type="numpy", label="Annotated Output")
                    img_summary = gr.Markdown()
                    img_table = gr.Dataframe(label="Per-Class Breakdown (ID 1..10 — Count & %)")

            with gr.Accordion("Batch Multi-Image Folder / Upload -> CSV", open=False):
                batch_files = gr.File(file_count="multiple", type="filepath", label="Upload Multiple Images")
                batch_btn = gr.Button("Run Batch Count")
                batch_df = gr.Dataframe(label="Batch Flower Counts")
                batch_csv = gr.File(label="Download Batch CSV")

            img_cal_btn.click(fn=_apply_calibrated, inputs=[img_model_dd, img_hailo_sim], outputs=img_conf)
            img_run_btn.click(
                fn=_run_single_image,
                inputs=[
                    img_in, img_model_dd, img_custom_w, img_conf, img_iou, img_size, img_max_det,
                    img_filter_mode, img_custom_cls, img_xmin, img_ymin, img_xmax, img_ymax,
                    img_show_box, img_show_dot, img_show_lbl, img_thick,
                ],
                outputs=[img_out, img_summary, img_table],
            )
            batch_btn.click(
                fn=_run_batch_images,
                inputs=[
                    batch_files, img_model_dd, img_custom_w, img_conf, img_iou, img_size,
                    img_max_det, img_filter_mode, img_custom_cls,
                ],
                outputs=[batch_df, batch_csv],
            )

        # ---- TAB 3: Configurable Video & RTSP ----
        with gr.Tab("3. Configurable Video & RTSP"):
            with gr.Row():
                with gr.Column(scale=1):
                    vid_in = gr.Video(label="Upload Video (MP4 / MOV / AVI)")
                    vid_url = gr.Textbox(
                        label="Or Enter Drive Path / RTSP / HTTP Stream URL",
                        placeholder="rtsp://user:pass@192.168.1.50:554/stream1 or /content/drive/.../test.mp4",
                    )
                    vid_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version")
                    vid_custom_w = gr.File(label="Or Upload Custom Weight (.pt / .onnx)", type="filepath")
                    with gr.Row():
                        vid_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                        vid_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                    with gr.Row():
                        vid_size = gr.Dropdown([640, 960, 1280], value=640, label="Image Size")
                        vid_max_det = gr.Slider(10, 500, value=300, step=10, label="Max Det")
                    with gr.Row():
                        vid_stride = gr.Slider(1, 30, value=2, step=1, label="Frame Stride (every N frames)")
                        vid_fps = gr.Number(value=0, label="Output FPS (0 = auto)")
                        vid_max_frames = gr.Slider(30, 3000, value=300, step=30, label="Max Processed Frames")
                    vid_track = gr.Checkbox(value=False, label="Enable ByteTrack Unique-ID Counting (Conveyor/Panning)")
                    vid_filter = gr.Radio(filter_modes, value="All 10 Flower Classes", label="Class Filter")
                    vid_custom_cls = gr.CheckboxGroup(active_class_names, value=active_class_names, label="Custom Classes (ID 1..10)")
                    with gr.Accordion("ROI Zone (%) & Overlay", open=False):
                        with gr.Row():
                            vid_xmin = gr.Slider(0, 100, value=0, step=1, label="ROI Xmin %")
                            vid_xmax = gr.Slider(0, 100, value=100, step=1, label="ROI Xmax %")
                        with gr.Row():
                            vid_ymin = gr.Slider(0, 100, value=0, step=1, label="ROI Ymin %")
                            vid_ymax = gr.Slider(0, 100, value=100, step=1, label="ROI Ymax %")
                        with gr.Row():
                            vid_box = gr.Checkbox(value=True, label="Boxes")
                            vid_dot = gr.Checkbox(value=False, label="Center Dots")
                            vid_lbl = gr.Checkbox(value=True, label="Labels")
                    vid_run_btn = gr.Button("Process Video / Stream", variant="primary")

                with gr.Column(scale=2):
                    vid_out = gr.Video(label="Annotated Output Video (MP4)")
                    vid_chart = gr.Image(label="Flower Count Over Time")
                    vid_md = gr.Markdown()
                    vid_csv = gr.File(label="Download Per-Frame 10-Class CSV")

            vid_run_btn.click(
                fn=_run_video,
                inputs=[
                    vid_in, vid_url, vid_model_dd, vid_custom_w, vid_conf, vid_iou, vid_size,
                    vid_max_det, vid_stride, vid_fps, vid_max_frames, vid_track, vid_filter,
                    vid_custom_cls, vid_xmin, vid_ymin, vid_xmax, vid_ymax, vid_box, vid_dot, vid_lbl,
                ],
                outputs=[vid_out, vid_chart, vid_csv, vid_md],
            )

        # ---- TAB 4: Live Camera (ZW LRCP FHD / Webcam) ----
        with gr.Tab("4. Live Camera (ZW LRCP FHD / Webcam)"):
            with gr.Row():
                with gr.Column(scale=1):
                    cam_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version")
                    cam_custom_w = gr.File(label="Or Upload Custom Weight", type="filepath")
                    cam_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                    cam_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                    cam_size = gr.Dropdown([640, 960], value=640, label="Image Size")
                    cam_hailo_sim = gr.Checkbox(value=False, label="Simulate Hailo-10H INT8/INT4 Offset (-0.05)")
                    cam_filter = gr.Radio(["All 10 Flower Classes", "Good Only (*_good)", "Bad Only (*_bad)"], value="All 10 Flower Classes", label="Class Filter")
                    with gr.Accordion("ROI Zone (%)", open=False):
                        with gr.Row():
                            cam_xmin = gr.Slider(0, 100, value=0, step=1, label="Xmin %")
                            cam_xmax = gr.Slider(0, 100, value=100, step=1, label="Xmax %")
                        with gr.Row():
                            cam_ymin = gr.Slider(0, 100, value=0, step=1, label="Ymin %")
                            cam_ymax = gr.Slider(0, 100, value=100, step=1, label="Ymax %")
                    cam_send_btn = gr.Button("ส่งผลเฟรมล่าสุดไปที่ API (Send Latest to API)", variant="primary")
                    cam_api_status = gr.Markdown()
                    cam_log_csv = gr.File(visible=False)

                with gr.Column(scale=2):
                    with gr.Row():
                        cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live ZW LRCP FHD / Webcam Input")
                        cam_out = gr.Image(type="numpy", label="Live Flower Detection Output")
                    cam_status = gr.Markdown("เปิดกล้องเพื่อเริ่มตรวจนับและเช็ก Focus Sharpness แบบเรียลไทม์")

            cam_in.stream(
                fn=_run_webcam_frame,
                inputs=[
                    cam_in, cam_model_dd, cam_custom_w, cam_conf, cam_iou, cam_size,
                    cam_hailo_sim, cam_filter, cam_xmin, cam_ymin, cam_xmax, cam_ymax, api_state,
                ],
                outputs=[cam_out, cam_status, latest_cam_payload],
                stream_every=0.2,
                time_limit=120,
            )
            cam_send_btn.click(
                fn=_dispatch_latest_payload,
                inputs=[latest_cam_payload, api_state],
                outputs=[cam_api_status, cam_log_csv],
            )

        # ---- TAB 5: 3-Model Side-by-Side Comparison ----
        with gr.Tab("5. Compare 3 Versions (YOLOv8 vs YOLO11 vs YOLO26)"):
            with gr.Row():
                cmp_m1 = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[0] if len(model_choices) > 0 else None,
                    label="Model 1 (e.g. YOLOv8)",
                )
                cmp_m2 = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[1] if len(model_choices) > 1 else default_model,
                    label="Model 2 (e.g. YOLO11)",
                )
                cmp_m3 = gr.Dropdown(
                    choices=model_choices,
                    value=model_choices[2] if len(model_choices) > 2 else default_model,
                    label="Model 3 (e.g. YOLO26)",
                )
            with gr.Row():
                cmp_use_cal = gr.Checkbox(value=True, label="Use Per-Model Calibrated Threshold (`best_count_conf`)")
                cmp_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Shared Conf (when unchecked)")
                cmp_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                cmp_size = gr.Dropdown([640, 960], value=640, label="Image Size")

            cmp_in = gr.Image(type="numpy", label="Upload Test Image for Side-by-Side Comparison")
            cmp_btn = gr.Button("Compare All 3 YOLO Versions", variant="primary")

            with gr.Row():
                cmp_out1 = gr.Image(type="numpy", label="Model 1 Output")
                cmp_out2 = gr.Image(type="numpy", label="Model 2 Output")
                cmp_out3 = gr.Image(type="numpy", label="Model 3 Output")
            cmp_live_df = gr.Dataframe(label="Live Side-by-Side Comparison Metrics (with Good/Bad %)")

            gr.Markdown("### Offline Test-Set Benchmark Scoreboard (`comparison_summary.json`)")
            offline_rows = engine.load_offline_benchmark_rows()
            gr.Dataframe(
                value=pd.DataFrame(offline_rows) if offline_rows else pd.DataFrame(),
                label="Locked Test Split Benchmark (YOLOv8 vs YOLO11 vs YOLO26)",
            )

            cmp_btn.click(
                fn=_run_3model_compare,
                inputs=[cmp_in, cmp_m1, cmp_m2, cmp_m3, cmp_use_cal, cmp_conf, cmp_iou, cmp_size],
                outputs=[cmp_out1, cmp_out2, cmp_out3, cmp_live_df],
            )

        # ---- TAB 6: Settings (API Dispatch & Device Config) ----
        with gr.Tab("6. Settings (API & Device)"):
            gr.Markdown(
                "### ตั้งค่าปลายทาง API สำหรับปุ่ม **ส่งผลไปที่ API (Send Result to API)**\n"
                f"ค่าที่บันทึกจะถูกเก็บลงไฟล์ Local (`{resolved_settings_path}`, `chmod 600`) และไม่ถูก Commit ขึ้น GitHub"
            )
            with gr.Row():
                set_url = gr.Textbox(
                    value=initial_api_settings.api_url,
                    label="API URL (Endpoint ปลายทาง)",
                    placeholder="https://api.example.com/v1/flower-inspections หรือ http://192.168.1.100:8000/api/counts",
                )
                set_method = gr.Dropdown(["POST", "PUT"], value=initial_api_settings.http_method, label="HTTP Method")
            with gr.Row():
                set_hname = gr.Textbox(
                    value=initial_api_settings.auth_header_name,
                    label="Auth Header Name (เช่น Authorization หรือ X-API-Key)",
                )
                set_hval = gr.Textbox(
                    value=initial_api_settings.auth_header_value,
                    label="Auth Header Value / API Key (ซ่อนรหัส)",
                    type="password",
                )
            with gr.Row():
                set_timeout = gr.Number(value=initial_api_settings.timeout_sec, label="Timeout (วินาที)")
                set_dev = gr.Textbox(value=initial_api_settings.device_id, label="Device ID (รหัสเครื่องต้นแบบ)")
                set_zero = gr.Checkbox(
                    value=initial_api_settings.include_zero_classes,
                    label="ส่งครบทั้ง 10 คลาส (รวมคลาสที่นับได้ 0)",
                )
            with gr.Row():
                set_save_btn = gr.Button("บันทึกการตั้งค่า (Save Settings)", variant="primary")
                set_test_btn = gr.Button("ทดสอบการเชื่อมต่อ API (Test Send)", variant="secondary")
            set_status = gr.Markdown()

            set_save_btn.click(
                fn=_save_settings_handler,
                inputs=[set_url, set_method, set_hname, set_hval, set_timeout, set_dev, set_zero],
                outputs=[api_state, set_status],
            )
            set_test_btn.click(
                fn=_test_api_handler,
                inputs=[set_url, set_method, set_hname, set_hval, set_timeout, set_dev, set_zero],
                outputs=[api_state, set_status],
            )

    return demo


def launch_gradio_ui(
    classes_file: Path,
    runs_dir: Path | None = None,
    exports_dir: Path | None = None,
    reports_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    ui_mode: Literal["full_inspector", "kiosk_7inch"] = "full_inspector",
    api_settings_path: Path | None = None,
    dispatch_log_dir: Path | None = None,
    default_api_url: str = "",
    default_api_auth_value: str = "",
    default_device_id: str = "rpi5-aihat2-station01",
    focus_threshold: float = 120.0,
) -> None:
    engine = ATFlowerInferenceEngine(
        classes_file=classes_file,
        runs_dir=runs_dir,
        exports_dir=exports_dir,
        reports_dir=reports_dir,
    )
    demo = build_gradio_app(
        engine=engine,
        ui_mode=ui_mode,
        api_settings_path=api_settings_path,
        dispatch_log_dir=dispatch_log_dir,
        default_api_url=default_api_url,
        default_api_auth_value=default_api_auth_value,
        default_device_id=default_device_id,
        focus_threshold=focus_threshold,
    )
    demo.launch(server_name=host, server_port=port, share=share)
