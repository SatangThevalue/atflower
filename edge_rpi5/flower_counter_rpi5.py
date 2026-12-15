#!/usr/bin/env python3
"""
Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H 40 TOPS INT4 + 8GB RAM) Flower Counter Script.

Designed for the ATFlower Prototype Device:
  - Compute: Raspberry Pi 5 + Raspberry Pi AI HAT+ 2 (Hailo-10H via PCIe)
  - Camera : ZW LRCP FHD USB Camera (Manual Focus, 1920x1080 / 1280x720)
  - Display: 7-inch DSI Touchscreen Display (800 x 480 px)

Loads authoritative nc=11 schema from `metadata.yaml` or `configs/classes.txt`
(auto-skips reserved `0: background`), shows Good/Bad % and live Manual-Focus
Sharpness score on the HUD, and optionally renders fullscreen for 800x480 DSI screens.

Usage on Raspberry Pi 5:
    python3 edge_rpi5/flower_counter_rpi5.py \
        --model ./yolo11/atflower_yolo11s_<exp_id>_img640_hailo10h.hef \
        --metadata ./yolo11/metadata.yaml \
        --source 0 --width 1280 --height 720 --fullscreen
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_metadata(metadata_path: Path | None, classes_file: Path) -> tuple[dict[int, str], float]:
    if metadata_path and metadata_path.exists():
        meta = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        names = {int(k): str(v) for k, v in (meta.get("names") or {}).items()}
        conf = float(meta.get("recommended_hailo_int8_conf", 0.20))
        if names:
            return names, conf

    lines = [
        line.strip()
        for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return {i: name for i, name in enumerate(lines)}, 0.20


def is_background_label(label: str) -> bool:
    slug = label.split(":", 1)[-1].strip().lower()
    return slug == "background"


def compute_laplacian_focus(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if max(h, w) > 640:
        scale = 640.0 / max(h, w)
        gray = cv2.resize(gray, (max(8, int(w * scale)), max(8, int(h * scale))))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main() -> int:
    parser = argparse.ArgumentParser(description="ATFlower RPi 5 + AI HAT+ 2 (Hailo-10H) Counter")
    parser.add_argument("--model", type=Path, required=True, help="Path to compiled hailo10h .hef (or .onnx/.pt)")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to exported metadata.yaml")
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.txt"), help="Fallback classes.txt")
    parser.add_argument("--source", type=str, default="0", help="USB camera index (0 for ZW LRCP FHD), video, or RTSP")
    parser.add_argument("--width", type=int, default=1280, help="USB camera capture width (1920 or 1280)")
    parser.add_argument("--height", type=int, default=720, help="USB camera capture height (1080 or 720)")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution")
    parser.add_argument("--focus-threshold", type=float, default=120.0, help="Manual-focus sharpness threshold")
    parser.add_argument("--fullscreen", action="store_true", help="Fullscreen window for 7-inch DSI 800x480 screen")
    parser.add_argument("--headless", action="store_true", help="Disable cv2.imshow GUI window")
    args = parser.parse_args()

    names, default_conf = load_metadata(args.metadata, args.classes)
    conf_thr = args.conf if args.conf is not None else default_conf

    from ultralytics import YOLO

    print(f"[RPi5 AI HAT+ 2] Loading {args.model} (conf={conf_thr:.2f}, classes={len(names)})...")
    model = YOLO(str(args.model))

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open video/camera source: {args.source}")
    if isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    win_name = "ATFlower RPi5 AI HAT+ 2 (Hailo-10H)"
    if not args.headless and args.fullscreen:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            focus_score = compute_laplacian_focus(frame)
            focus_tag = "SHARP" if focus_score >= args.focus_threshold else "BLUR"

            t0 = time.perf_counter()
            results = model.predict(source=frame, imgsz=args.imgsz, conf=conf_thr, verbose=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)

            boxes = results[0].boxes
            counts: Counter[int] = Counter()
            if boxes is not None and len(boxes):
                for cid_val, conf_val, xyxy in zip(
                    boxes.cls.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.xyxy.cpu().tolist(),
                    strict=True,
                ):
                    cid = int(cid_val)
                    label = names.get(cid, str(cid))
                    if is_background_label(label):
                        continue
                    counts[cid] += 1
                    color = (40, 200, 60) if label.lower().endswith("_good") else (40, 60, 230)
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"{label} {conf_val:.2f}",
                        (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

            total = sum(counts.values())
            good_n = sum(v for k, v in counts.items() if names.get(k, "").lower().endswith("_good"))
            bad_n = sum(v for k, v in counts.items() if names.get(k, "").lower().endswith("_bad"))
            good_pct = (100.0 * good_n / total) if total > 0 else 0.0
            hud = (
                f"Total:{total} | Good:{good_n}({good_pct:.0f}%) | Bad:{bad_n} | "
                f"Focus:{focus_tag}({focus_score:.0f}) | {fps:.1f}FPS"
            )
            cv2.rectangle(frame, (8, 8), (min(frame.shape[1] - 8, 780), 44), (20, 20, 20), -1)
            cv2.putText(frame, hud, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

            if args.headless:
                print(hud)
            else:
                cv2.imshow(win_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
