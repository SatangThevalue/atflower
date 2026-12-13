#!/usr/bin/env python3
"""
Raspberry Pi 5 + AI HAT+ (Hailo-8 / Hailo-8L) Flower Counter Starter Script.

Loads authoritative 10-class labels from `metadata.yaml` or `configs/classes.txt`,
runs hardware-accelerated `.hef` inference via Ultralytics/HailoRT (with CPU `.onnx` fallback
for testing without NPU), and prints real-time Total + Good/Bad + Per-Class flower counts.

Usage on Raspberry Pi 5 (after `sudo apt install hailo-all`):
    python3 edge_rpi5/flower_counter_rpi5.py \
        --model /path/to/yolo11_hailo8.hef \
        --metadata /path/to/metadata.yaml \
        --source 0
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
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


def main() -> int:
    parser = argparse.ArgumentParser(description="ATFlower Raspberry Pi 5 + Hailo AI HAT+ Counter")
    parser.add_argument("--model", type=Path, required=True, help="Path to compiled .hef (or .onnx/.pt)")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to exported metadata.yaml")
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.txt"), help="Fallback classes.txt")
    parser.add_argument("--source", type=str, default="0", help="Camera index (0), video file, or RTSP URL")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution")
    parser.add_argument("--headless", action="store_true", help="Disable cv2.imshow GUI window")
    args = parser.parse_args()

    names, default_conf = load_metadata(args.metadata, args.classes)
    conf_thr = args.conf if args.conf is not None else default_conf

    from ultralytics import YOLO

    print(f"[RPi5 ATFlower] Loading {args.model} (conf={conf_thr:.2f}, classes={len(names)})...")
    model = YOLO(str(args.model))

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"ERROR: Could not open video/camera source: {args.source}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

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
                    counts[cid] += 1
                    label = names.get(cid, str(cid))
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
            hud = f"Total: {total} | Good: {good_n} | Bad: {bad_n} | {fps:.1f} FPS ({dt_ms:.1f} ms)"
            cv2.rectangle(frame, (8, 8), (680, 46), (20, 20, 20), -1)
            cv2.putText(frame, hud, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            if args.headless:
                print(hud)
            else:
                cv2.imshow("ATFlower RPi5 Hailo Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
