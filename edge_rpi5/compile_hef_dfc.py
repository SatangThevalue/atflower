#!/usr/bin/env python3
"""
Standalone Hailo Dataflow Compiler (DFC) ONNX -> HEF Compiler for ATFlower.

Supports YOLOv8, YOLO11, and YOLO26 targeting Raspberry Pi 5 + AI HAT+
(`hailo8` 26 TOPS, `hailo8l` 13 TOPS, or `hailo10h`).

Must be executed on an x86_64 Linux host (or Google Colab isolated venv) with
`hailo_dataflow_compiler-*.whl` installed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def load_calibration_array(calib_dir: Path, imgsz: int) -> np.ndarray:
    """Load RGB calibration images resized to `(N, imgsz, imgsz, 3)` uint8 for Hailo DFC."""
    img_paths = sorted(
        p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not img_paths:
        raise FileNotFoundError(f"No calibration images found in {calib_dir}")

    batch = []
    for p in img_paths:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR)
            batch.append(np.asarray(im, dtype=np.uint8))
    return np.stack(batch, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile ATFlower ONNX model to Hailo .hef via DFC")
    parser.add_argument("--onnx", type=Path, required=True, help="Input static-shape .onnx model")
    parser.add_argument("--model-name", type=str, required=True, help="Model key (yolov8 / yolo11 / yolo26)")
    parser.add_argument("--hw-arch", type=str, default="hailo8", help="Target Hailo chip (hailo8 / hailo8l / hailo10h)")
    parser.add_argument("--calib-dir", type=Path, required=True, help="Directory with RGB calibration images")
    parser.add_argument("--alls", type=Path, default=None, help="Optional Hailo .alls model script")
    parser.add_argument("--output-hef", type=Path, required=True, help="Output .hef file path")
    parser.add_argument("--imgsz", type=int, default=640, help="Static input image size")
    args = parser.parse_args()

    try:
        from hailo_sdk_client import ClientRunner  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "ERROR: hailo_sdk_client is not installed in this Python environment.\n"
            "Install hailo_dataflow_compiler-*.whl (x86_64 Linux) via scripts/install_hailo_dfc_venv.sh."
        ) from exc

    print(f"[DFC] Initializing ClientRunner for hw_arch={args.hw_arch}...")
    runner = ClientRunner(hw_arch=args.hw_arch)

    print(f"[DFC] Translating ONNX model: {args.onnx}")
    runner.translate_onnx_model(
        str(args.onnx),
        args.model_name,
        net_input_shapes={None: [1, 3, args.imgsz, args.imgsz]},
    )

    if args.alls and args.alls.exists():
        print(f"[DFC] Loading model optimization script: {args.alls}")
        runner.load_model_script(str(args.alls))

    print(f"[DFC] Loading calibration dataset from {args.calib_dir}...")
    calib_data = load_calibration_array(args.calib_dir, args.imgsz)
    print(f"[DFC] Optimizing (INT8 quantization) with {len(calib_data)} calibration images...")
    runner.optimize(calib_data)

    print("[DFC] Compiling HAR -> HEF...")
    hef_bytes = runner.compile()

    args.output_hef.parent.mkdir(parents=True, exist_ok=True)
    args.output_hef.write_bytes(hef_bytes)
    print(f"[DFC] SUCCESS: Saved {args.output_hef} ({len(hef_bytes) / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
