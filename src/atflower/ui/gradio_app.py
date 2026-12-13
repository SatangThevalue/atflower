"""
ATFlower Dual-Mode Gradio 5 Inspection UI (Runs on both Google Colab & Local PC).

Tabs:
  1. Image & Batch Flower Counter (10-class Good/Bad breakdown + ROI + Calibrated Conf)
  2. Configurable Video & Stream Inspector (Upload / Path / RTSP + Stride + ByteTrack + MP4/CSV)
  3. Live Camera (Webcam) Stream (Gradio .stream() + Hailo INT8 -0.05 threshold simulator)
  4. 3-Model Side-by-Side Comparison (YOLOv8 vs YOLO11 vs YOLO26 + Offline Test Scoreboard)
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from atflower.ui.engine import ATFlowerInferenceEngine
from atflower.ui.video_runner import VideoProcessConfig, process_video_source
from atflower.ui.visualizer import ROIBox, draw_detections_on_rgb


def build_gradio_app(engine: ATFlowerInferenceEngine) -> gr.Blocks:
    """Construct the 4-tab Gradio Blocks application bound to `engine`."""
    model_choices = engine.list_model_labels()
    default_model = model_choices[0] if model_choices else None
    all_class_names = list(engine.registry.names)
    filter_modes = ["All 10 Classes", "Good Only (*_good)", "Bad Only (*_bad)", "Custom Selection"]

    def _per_class_df(per_class_counts: dict[str, int]) -> pd.DataFrame:
        rows = []
        for idx, cname in enumerate(all_class_names):
            cnt = per_class_counts.get(cname, 0)
            status = "Good" if engine.registry.is_good_class(idx) else "Bad"
            rows.append({"ID": idx, "Class Name": cname, "Quality": status, "Count": cnt})
        return pd.DataFrame(rows)

    def _apply_calibrated(model_label: str | None, hailo_sim: bool) -> float:
        return engine.get_calibrated_conf(model_label or "", simulate_hailo_int8=hailo_sim)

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
        )
        summary_md = (
            f"### Flower Count Summary ({tag})\n"
            f"- **Total Flowers:** `{res.total_count}` | **Good:** `{res.good_count}` | **Bad:** `{res.bad_count}`\n"
            f"- **Avg Confidence:** `{res.avg_confidence:.3f}` | **Latency:** `{res.latency_ms:.1f} ms`"
        )
        return annotated, summary_md, _per_class_df(res.per_class_counts)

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
                "Avg Conf": res.avg_confidence,
                "Latency ms": res.latency_ms,
            }
            row.update(res.per_class_counts)
            rows.append(row)
        df = pd.DataFrame(rows)
        tmp_csv = Path(tempfile.mkdtemp(prefix="atflower_batch_")) / "batch_flower_counts.csv"
        df.to_csv(tmp_csv, index=False)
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
    ) -> tuple[np.ndarray | None, str]:
        if frame_rgb is None:
            return None, "Waiting for webcam frames..."
        weight_path, tag = engine.resolve_weight_path(model_label, custom_weight)
        eff_conf = max(0.05, conf - 0.05) if simulate_hailo else conf
        roi = ROIBox(xmin, ymin, xmax, ymax)
        allowed = engine.resolve_class_filter(filter_mode, None)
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
        )
        status = (
            f"**Total:** `{res.total_count}` | **Good:** `{res.good_count}` | **Bad:** `{res.bad_count}` | "
            f"**Conf:** `{eff_conf:.2f}` | **Latency:** `{res.latency_ms:.1f} ms`"
        )
        return annotated, status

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
                    "Avg Conf": res.avg_confidence,
                    "Latency (ms)": res.latency_ms,
                    "Est FPS": round(1000.0 / max(res.latency_ms, 0.1), 1),
                }
            )
        while len(outputs_img) < 3:
            outputs_img.append(None)
        return outputs_img[0], outputs_img[1], outputs_img[2], pd.DataFrame(rows)

    with gr.Blocks(title="ATFlower — Multi-YOLO Flower Quality & Counting Inspector") as demo:
        gr.Markdown(
            "# ATFlower — Multi-YOLO (`YOLOv8` / `YOLO11` / `YOLO26`) Inspection UI\n"
            f"Authoritative 10-Class Schema loaded from `{engine.registry.source_path.name}` "
            "(Green = `*_good`, Red/Orange = `*_bad`). Runs on **Google Colab** & **Local PC**."
        )

        # ---- TAB 1: Image & Batch ----
        with gr.Tab("1. Image & Batch Counter"):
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
                    img_filter_mode = gr.Radio(filter_modes, value="All 10 Classes", label="Class Filter")
                    img_custom_cls = gr.CheckboxGroup(all_class_names, value=all_class_names, label="Custom Classes")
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
                    img_table = gr.Dataframe(label="Per-Class Breakdown (ID 0..9)")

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

        # ---- TAB 2: Configurable Video & RTSP ----
        with gr.Tab("2. Configurable Video & RTSP"):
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
                    vid_filter = gr.Radio(filter_modes, value="All 10 Classes", label="Class Filter")
                    vid_custom_cls = gr.CheckboxGroup(all_class_names, value=all_class_names, label="Custom Classes")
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

        # ---- TAB 3: Live Webcam Stream ----
        with gr.Tab("3. Live Camera (Webcam)"):
            with gr.Row():
                with gr.Column(scale=1):
                    cam_model_dd = gr.Dropdown(choices=model_choices, value=default_model, label="Model Version")
                    cam_custom_w = gr.File(label="Or Upload Custom Weight", type="filepath")
                    cam_conf = gr.Slider(0.05, 0.95, value=0.25, step=0.01, label="Confidence")
                    cam_iou = gr.Slider(0.10, 0.95, value=0.50, step=0.01, label="IoU")
                    cam_size = gr.Dropdown([640, 960], value=640, label="Image Size")
                    cam_hailo_sim = gr.Checkbox(value=False, label="Simulate Hailo INT8 Threshold Offset (-0.05)")
                    cam_filter = gr.Radio(["All 10 Classes", "Good Only (*_good)", "Bad Only (*_bad)"], value="All 10 Classes", label="Class Filter")
                    with gr.Accordion("ROI Zone (%)", open=False):
                        with gr.Row():
                            cam_xmin = gr.Slider(0, 100, value=0, step=1, label="Xmin %")
                            cam_xmax = gr.Slider(0, 100, value=100, step=1, label="Xmax %")
                        with gr.Row():
                            cam_ymin = gr.Slider(0, 100, value=0, step=1, label="Ymin %")
                            cam_ymax = gr.Slider(0, 100, value=100, step=1, label="Ymax %")

                with gr.Column(scale=2):
                    with gr.Row():
                        cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live Webcam Input")
                        cam_out = gr.Image(type="numpy", label="Live Flower Detection Output")
                    cam_status = gr.Markdown("Start your webcam to begin real-time flower counting.")

            cam_in.stream(
                fn=_run_webcam_frame,
                inputs=[
                    cam_in, cam_model_dd, cam_custom_w, cam_conf, cam_iou, cam_size,
                    cam_hailo_sim, cam_filter, cam_xmin, cam_ymin, cam_xmax, cam_ymax,
                ],
                outputs=[cam_out, cam_status],
                stream_every=0.2,
                time_limit=120,
            )

        # ---- TAB 4: 3-Model Side-by-Side Comparison ----
        with gr.Tab("4. Compare 3 Versions (YOLOv8 vs YOLO11 vs YOLO26)"):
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
            cmp_live_df = gr.Dataframe(label="Live Side-by-Side Comparison Metrics")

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

    return demo


def launch_gradio_ui(
    classes_file: Path,
    runs_dir: Path | None = None,
    exports_dir: Path | None = None,
    reports_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
) -> None:
    engine = ATFlowerInferenceEngine(
        classes_file=classes_file,
        runs_dir=runs_dir,
        exports_dir=exports_dir,
        reports_dir=reports_dir,
    )
    demo = build_gradio_app(engine)
    demo.launch(server_name=host, server_port=port, share=share)
