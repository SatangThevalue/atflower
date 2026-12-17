#!/usr/bin/env python3
"""
Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H 40 TOPS INT4 + 8GB RAM) Flower Counter Script.

Designed for the ATFlower Prototype Device:
  - Compute: Raspberry Pi 5 + Raspberry Pi AI HAT+ 2 (Hailo-10H via PCIe)
  - Camera : ZW LRCP FHD USB Camera (Manual Focus, /dev/video*, 1280x720 or 1920x1080)
  - Display: 7-inch DSI Touchscreen Display (800 x 480 px)

Supports ALL 4 deployment formats seamlessly:
  1. Hailo-10H Native `.hef` (via `hailo_platform.VDevice` from `python3-h10-hailort`)
  2. Ultralytics `*_hailo_model/` bundle
  3. ARM64 `*_ncnn_model/` (fast Pi 5 CPU runtime usable immediately before DFC v5.x)
  4. Static `.onnx` or `.pt`

Usage on Raspberry Pi 5:
    # Auto-discover best model (.hef -> NCNN -> ONNX) under user-agnostic ~/atflower_device/models:
    python3 edge_rpi5/flower_counter_rpi5.py --auto-model ~/atflower_device/models --source 0 --fullscreen

    # Or specify an explicit model path:
    python3 edge_rpi5/flower_counter_rpi5.py \
        --model ~/atflower_device/models/<exp_id>/yolov8/atflower_yolov8s_<exp_id>_img640_hailo10h.hef \
        --source 0 --width 1280 --height 720 --fullscreen
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

# Allow importing `atflower` when invoked directly from repo root or unpacked deploy bundle
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))


def load_metadata(metadata_path: Path | None, classes_file: Path, is_hailo: bool = False) -> tuple[dict[int, str], float]:
    if metadata_path and metadata_path.is_file():
        meta = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        names = {int(k): str(v) for k, v in (meta.get("names") or {}).items()}
        conf_key = "recommended_hailo_int8_conf" if is_hailo else "best_count_conf"
        conf = float(meta.get(conf_key, meta.get("recommended_hailo_int8_conf", 0.20)))
        if names:
            return names, conf

    lines = [
        line.strip()
        for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return {i: name for i, name in enumerate(lines)}, (0.20 if is_hailo else 0.25)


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


def auto_discover_best_model(models_root: Path) -> tuple[Path, Path | None]:
    """
    Search a flat or multi-experiment models directory (`~/atflower_device/models`)
    and pick the fastest runnable artifact:
      1. Hailo-10H `*_hailo_model/` or `*.hef` (if `/dev/hailo0` & `hailo_platform` are ready)
      2. ARM64 `*_ncnn_model/` (fast Pi 5 CPU)
      3. Static `*.onnx`
      4. PyTorch `*.pt`
    Returns `(model_path, sibling_metadata_yaml_or_None)`.
    """
    has_npu = Path("/dev/hailo0").exists()
    if has_npu:
        try:
            import hailo_platform  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            has_npu = False

    candidates: list[tuple[int, Path]] = []
    if has_npu:
        for d in sorted(models_root.rglob("*_hailo_model")):
            if d.is_dir():
                candidates.append((0, d))
        for f in sorted(models_root.rglob("*hailo10h*.hef")) + sorted(models_root.rglob("*.hef")):
            if f.is_file():
                candidates.append((1, f))

    for d in sorted(models_root.rglob("*_ncnn_model")):
        if d.is_dir():
            candidates.append((2, d))
    for f in sorted(models_root.rglob("*.onnx")):
        if f.is_file():
            candidates.append((3, f))
    for f in sorted(models_root.rglob("*.pt")):
        if f.is_file():
            candidates.append((4, f))

    if not candidates:
        raise FileNotFoundError(
            f"No runnable model (.hef / *_ncnn_model / .onnx / .pt) found under {models_root}"
        )

    candidates.sort(key=lambda item: (item[0], str(item[1])))
    chosen = candidates[0][1]
    sibling_meta = chosen.parent / "metadata.yaml"
    return chosen, (sibling_meta if sibling_meta.is_file() else None)


def _dispatch_counts_http(
    api_url: str,
    counts: Counter[int],
    names: dict[int, str],
    device_id: str,
    model_name: str,
) -> str:
    total = sum(counts.values())
    good_n = sum(v for k, v in counts.items() if names.get(k, "").lower().endswith("_good"))
    bad_n = sum(v for k, v in counts.items() if names.get(k, "").lower().endswith("_bad"))
    payload = {
        "device_id": device_id,
        "model": model_name,
        "summary": {
            "total_count": total,
            "good_count": good_n,
            "bad_count": bad_n,
            "good_pct": round(100.0 * good_n / total, 2) if total else 0.0,
            "bad_pct": round(100.0 * bad_n / total, 2) if total else 0.0,
        },
        "classes": [
            {
                "class_id": cid,
                "class_name": names.get(cid, str(cid)),
                "count": int(cnt),
                "percentage": round(100.0 * cnt / total, 2) if total else 0.0,
            }
            for cid, cnt in sorted(counts.items())
            if not is_background_label(names.get(cid, ""))
        ],
    }
    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return f"API OK (HTTP {resp.status})"
    except Exception as exc:
        return f"API ERR ({exc})"


def main() -> int:
    parser = argparse.ArgumentParser(description="ATFlower RPi 5 + AI HAT+ 2 (Hailo-10H / NCNN) Counter")
    parser.add_argument("--model", type=Path, default=None, help="Path to .hef, *_hailo_model/, *_ncnn_model/, .onnx, or .pt")
    parser.add_argument("--auto-model", type=Path, default=None, help="Auto-discover best model under directory (e.g. ~/atflower_device/models)")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to exported metadata.yaml")
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.txt"), help="Fallback classes.txt")
    parser.add_argument("--source", type=str, default="0", help="USB camera index (0 for ZW LRCP FHD), video, or RTSP")
    parser.add_argument("--width", type=int, default=1280, help="USB camera capture width (1920 or 1280)")
    parser.add_argument("--height", type=int, default=720, help="USB camera capture height (1080 or 720)")
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference resolution")
    parser.add_argument("--focus-threshold", type=float, default=120.0, help="Manual-focus sharpness threshold")
    parser.add_argument("--api-url", type=str, default="", help="Optional API URL; press 's' to POST counts")
    parser.add_argument("--device-id", type=str, default="rpi5-aihat2-station01", help="Device ID for API payload")
    parser.add_argument("--fullscreen", action="store_true", help="Fullscreen window for 7-inch DSI 800x480 screen")
    parser.add_argument("--headless", action="store_true", help="Disable cv2.imshow GUI window")
    args = parser.parse_args()

    model_path = args.model
    meta_path = args.metadata
    if model_path is None:
        if args.auto_model is None:
            raise SystemExit("ERROR: Provide either --model <path> or --auto-model <models_dir>.")
        model_path, discovered_meta = auto_discover_best_model(args.auto_model)
        meta_path = meta_path or discovered_meta
    elif meta_path is None and (model_path.parent / "metadata.yaml").is_file():
        meta_path = model_path.parent / "metadata.yaml"

    is_native_hef = model_path.is_file() and model_path.suffix.lower() == ".hef"
    is_hailo = is_native_hef or model_path.name.endswith("_hailo_model")
    names, default_conf = load_metadata(meta_path, args.classes, is_hailo=is_hailo)
    conf_thr = args.conf if args.conf is not None else default_conf

    hailo_runner: Any = None
    yolo_model: Any = None
    if is_native_hef:
        from atflower.ui.hailo_runtime import Hailo10HInferencer

        print(f"[RPi5 AI HAT+ 2] Loading native Hailo-10H .hef: {model_path} (conf={conf_thr:.2f})...")
        hailo_runner = Hailo10HInferencer(model_path, imgsz=args.imgsz)
    else:
        from ultralytics import YOLO

        print(f"[RPi5 Edge] Loading {model_path} via Ultralytics (conf={conf_thr:.2f}, classes={len(names)})...")
        yolo_model = YOLO(str(model_path), task="detect")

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

    last_api_note = ""
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            focus_score = compute_laplacian_focus(frame)
            focus_tag = "SHARP" if focus_score >= args.focus_threshold else "BLUR"

            t0 = time.perf_counter()
            dets: list[tuple[int, float, float, float, float, float]] = []
            if hailo_runner is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                dets = hailo_runner.predict_rgb(frame_rgb, conf=conf_thr, iou=0.50, max_det=300)
            else:
                results = yolo_model.predict(source=frame, imgsz=args.imgsz, conf=conf_thr, verbose=False)
                boxes = results[0].boxes
                if boxes is not None and len(boxes):
                    for cid_val, conf_val, xyxy in zip(
                        boxes.cls.cpu().tolist(),
                        boxes.conf.cpu().tolist(),
                        boxes.xyxy.cpu().tolist(),
                        strict=True,
                    ):
                        dets.append((int(cid_val), float(conf_val), *map(float, xyxy)))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)

            counts: Counter[int] = Counter()
            for cid, conf_val, x1f, y1f, x2f, y2f in dets:
                label = names.get(cid, str(cid))
                if is_background_label(label):
                    continue
                counts[cid] += 1
                color = (40, 200, 60) if label.lower().endswith("_good") else (40, 60, 230)
                x1, y1, x2, y2 = int(x1f), int(y1f), int(x2f), int(y2f)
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
            if last_api_note:
                hud += f" | {last_api_note}"
            cv2.rectangle(frame, (8, 8), (min(frame.shape[1] - 8, 790), 44), (20, 20, 20), -1)
            cv2.putText(frame, hud, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

            if args.headless:
                print(hud)
            else:
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and args.api_url:
                    last_api_note = _dispatch_counts_http(args.api_url, counts, names, args.device_id, model_path.name)
                    print(f"[API Dispatch] {last_api_note}")
    finally:
        cap.release()
        if hailo_runner is not None:
            hailo_runner.close()
        if not args.headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
