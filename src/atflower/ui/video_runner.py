"""Configurable Video & RTSP Stream Inspector with Per-Frame 10-Class CSV & Annotated MP4 Export."""

from __future__ import annotations

import csv
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from atflower.config import ClassRegistry
from atflower.ui.engine import ATFlowerInferenceEngine, InferenceOutput
from atflower.ui.visualizer import ROIBox, draw_detections_on_rgb


@dataclass(frozen=True)
class VideoProcessConfig:
    conf: float = 0.25
    iou: float = 0.50
    imgsz: int = 640
    max_det: int = 300
    frame_stride: int = 1
    output_fps: float | None = None
    max_frames: int = 600
    use_tracker: bool = False
    roi: ROIBox = ROIBox()
    allowed_class_ids: set[int] | None = None
    show_boxes: bool = True
    show_center_dots: bool = False
    show_labels: bool = True
    box_thickness: int = 3


@dataclass
class VideoProcessResult:
    output_video_path: Path
    csv_log_path: Path
    chart_image_path: Path | None
    processed_frames: int
    total_frames_read: int
    summary_stats: dict[str, Any]


def process_video_source(
    source: str | Path,
    engine: ATFlowerInferenceEngine,
    weight_path: Path,
    model_tag: str,
    cfg: VideoProcessConfig,
    output_dir: Path | None = None,
    predictor_override: Callable[[np.ndarray], InferenceOutput] | None = None,
) -> VideoProcessResult:
    """
    Process an uploaded video file, local/Drive path, or RTSP/HTTP stream with configurable
    stride, ROI, ByteTrack unique-ID counting, annotated MP4 output, and 10-class CSV logs.
    """
    import cv2

    out_root = output_dir or Path(tempfile.mkdtemp(prefix="atflower_vid_"))
    out_root.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video/stream source: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 120:
        src_fps = 25.0
    stride = max(1, int(cfg.frame_stride))
    effective_fps = float(cfg.output_fps) if cfg.output_fps and cfg.output_fps > 0 else max(1.0, src_fps / stride)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    out_video = out_root / "annotated_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, effective_fps, (width, height))

    csv_path = out_root / "frame_flower_counts.csv"
    class_names = [engine.registry.id_to_name(cid) for cid in engine.registry.active_class_ids]
    rows: list[dict[str, Any]] = []
    seen_track_ids: set[int] = set()
    frame_idx = 0
    processed = 0

    try:
        while processed < cfg.max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx % stride != 0:
                frame_idx += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if predictor_override is not None:
                res = predictor_override(frame_rgb)
            else:
                res = engine.predict_rgb(
                    image_rgb=frame_rgb,
                    weight_path=weight_path,
                    conf=cfg.conf,
                    iou=cfg.iou,
                    imgsz=cfg.imgsz,
                    max_det=cfg.max_det,
                    roi=cfg.roi,
                    allowed_class_ids=cfg.allowed_class_ids,
                    use_tracker=cfg.use_tracker,
                    persist_track=cfg.use_tracker,
                )

            if cfg.use_tracker:
                for det in res.detections:
                    if det.track_id is not None:
                        seen_track_ids.add(det.track_id)

            annotated_rgb = draw_detections_on_rgb(
                image_rgb=frame_rgb,
                detections=res.detections,
                registry=engine.registry,
                roi=cfg.roi,
                show_boxes=cfg.show_boxes,
                show_center_dots=cfg.show_center_dots,
                show_labels=cfg.show_labels,
                show_hud=True,
                box_thickness=cfg.box_thickness,
                model_tag=model_tag,
                latency_ms=res.latency_ms,
                unique_track_count=len(seen_track_ids) if cfg.use_tracker else None,
            )
            writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

            ts_sec = round(frame_idx / src_fps, 3)
            row: dict[str, Any] = {
                "frame": frame_idx,
                "timestamp_sec": ts_sec,
                "total_count": res.total_count,
                "good_count": res.good_count,
                "bad_count": res.bad_count,
                "unique_ids_cumulative": len(seen_track_ids) if cfg.use_tracker else "",
                "avg_conf": res.avg_confidence,
                "latency_ms": res.latency_ms,
            }
            for cname in class_names:
                row[cname] = res.per_class_counts.get(cname, 0)
            rows.append(row)

            processed += 1
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    fieldnames = [
        "frame",
        "timestamp_sec",
        "total_count",
        "good_count",
        "bad_count",
        "unique_ids_cumulative",
        "avg_conf",
        "latency_ms",
        *class_names,
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    totals = [int(r["total_count"]) for r in rows]
    goods = [int(r["good_count"]) for r in rows]
    bads = [int(r["bad_count"]) for r in rows]
    lats = [float(r["latency_ms"]) for r in rows]

    summary_stats = {
        "processed_frames": processed,
        "total_frames_read": frame_idx,
        "min_count": min(totals) if totals else 0,
        "avg_count": round(sum(totals) / len(totals), 2) if totals else 0.0,
        "max_count": max(totals) if totals else 0,
        "avg_good_count": round(sum(goods) / len(goods), 2) if goods else 0.0,
        "avg_bad_count": round(sum(bads) / len(bads), 2) if bads else 0.0,
        "unique_tracked_ids": len(seen_track_ids) if cfg.use_tracker else None,
        "avg_latency_ms": round(sum(lats) / len(lats), 2) if lats else 0.0,
    }

    chart_path = _plot_video_timeseries(rows, out_root, engine.registry)
    return VideoProcessResult(
        output_video_path=out_video,
        csv_log_path=csv_path,
        chart_image_path=chart_path,
        processed_frames=processed,
        total_frames_read=frame_idx,
        summary_stats=summary_stats,
    )


def _plot_video_timeseries(
    rows: list[dict[str, Any]],
    output_dir: Path,
    registry: ClassRegistry,
) -> Path | None:
    if not rows:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    xs = [r["timestamp_sec"] for r in rows]
    tot = [r["total_count"] for r in rows]
    good = [r["good_count"] for r in rows]
    bad = [r["bad_count"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=130)
    ax.plot(xs, tot, label="Total Flowers", linewidth=2.2, color="#0f172a")
    ax.plot(xs, good, label="Good (*_good)", linewidth=1.8, color="#16a34a")
    ax.plot(xs, bad, label="Bad (*_bad)", linewidth=1.8, color="#dc2626")
    ax.set_title(f"Flower Count Over Time ({registry.num_classes} Authoritative Classes)")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Flower Count")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    chart_path = output_dir / "video_count_timeseries.png"
    fig.savefig(chart_path)
    plt.close(fig)
    return chart_path
