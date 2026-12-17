#!/usr/bin/env python3
"""
Standalone Hailo Dataflow Compiler (DFC) ONNX -> HEF Compiler for ATFlower.

Supports YOLOv8, YOLO11, and YOLO26 targeting Raspberry Pi 5 + AI HAT+ 2
(`hailo10h` 40 TOPS INT4 + 8GB RAM, default) as well as `hailo8` / `hailo8l`.

Must be executed on an x86_64 Linux host (or Google Colab isolated Python 3.10–3.12 venv)
with `hailo_dataflow_compiler-5.x-*.whl` (for Hailo-10H) installed.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Official Hailo Model Zoo detection-head Conv output patterns (before DFL/Concat/Reshape)
_YOLO_HEAD_CONV_RE = re.compile(r"/(?:model\.\d+)/cv[23]\.[012]/cv[23]\.[012]\.2/Conv$")


def detect_onnx_input_name(onnx_path: Path) -> str:
    """Read the primary input tensor name from an ONNX graph (typically 'images')."""
    try:
        import onnx  # type: ignore

        model = onnx.load(str(onnx_path))
        if model.graph.input:
            return str(model.graph.input[0].name)
    except Exception:
        pass
    return "images"


def detect_yolo_end_nodes(onnx_path: Path, model_name: str) -> list[str] | None:
    """
    Auto-detect Hailo-compatible detection head `end_node_names` for YOLOv8 / YOLO11
    (6 Conv outputs across 3 scales before DFL/Concat decode, matching hailo_model_zoo).
    Returns `None` for YOLO26 (native end-to-end NMS-free head) or unrecognized graphs.
    """
    if "yolo26" in model_name.lower():
        return None
    try:
        import onnx  # type: ignore

        model = onnx.load(str(onnx_path))
        matched = [node.name for node in model.graph.node if node.name and _YOLO_HEAD_CONV_RE.search(node.name)]
        if len(matched) == 6:
            return matched
    except Exception:
        pass
    return None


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
    parser.add_argument(
        "--hw-arch",
        type=str,
        default="hailo10h",
        help="Target Hailo chip (default: hailo10h for AI HAT+ 2; also supports hailo8 / hailo8l)",
    )
    parser.add_argument("--calib-dir", type=Path, required=True, help="Directory with RGB calibration images")
    parser.add_argument("--alls", type=Path, default=None, help="Optional Hailo .alls model script")
    parser.add_argument("--output-hef", type=Path, required=True, help="Output .hef file path")
    parser.add_argument("--imgsz", type=int, default=640, help="Static input image size")
    parser.add_argument("--classes", type=int, default=11, help="Authoritative nc (default 11: 0:background + 1..10)")
    parser.add_argument(
        "--end-nodes",
        type=str,
        default=None,
        help="Optional comma-separated ONNX end_node_names (auto-detected for YOLOv8/YOLO11 if omitted)",
    )
    parser.add_argument("--save-har", action="store_true", help="Save intermediate quantized .har alongside .hef")
    args = parser.parse_args()

    try:
        from hailo_sdk_client import ClientRunner  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "ERROR: hailo_sdk_client is not installed in this Python environment.\n"
            "Install hailo_dataflow_compiler-5.x-*.whl (for Hailo-10H) via scripts/install_hailo_dfc_venv.sh."
        ) from exc

    input_name = detect_onnx_input_name(args.onnx)
    end_nodes = (
        [n.strip() for n in args.end_nodes.split(",") if n.strip()]
        if args.end_nodes
        else detect_yolo_end_nodes(args.onnx, args.model_name)
    )

    print(
        f"[DFC] Initializing ClientRunner for hw_arch={args.hw_arch}, "
        f"input='{input_name}', nc={args.classes}, end_nodes={end_nodes or 'auto'}"
    )
    runner = ClientRunner(hw_arch=args.hw_arch)

    translate_kwargs: dict[str, object] = {
        "net_input_shapes": {input_name: [1, 3, args.imgsz, args.imgsz]},
    }
    if end_nodes:
        translate_kwargs["end_node_names"] = end_nodes

    print(f"[DFC] Translating ONNX model: {args.onnx}")
    runner.translate_onnx_model(str(args.onnx), args.model_name, **translate_kwargs)

    if args.alls and args.alls.exists():
        print(f"[DFC] Loading model optimization script: {args.alls}")
        runner.load_model_script(str(args.alls))

    print(f"[DFC] Loading calibration dataset from {args.calib_dir}...")
    calib_data = load_calibration_array(args.calib_dir, args.imgsz)
    print(f"[DFC] Optimizing (INT8 quantization) with {len(calib_data)} calibration images...")
    runner.optimize(calib_data)

    if args.save_har:
        har_path = args.output_hef.with_suffix(".har")
        har_path.parent.mkdir(parents=True, exist_ok=True)
        runner.save_har(str(har_path))
        print(f"[DFC] Saved intermediate quantized HAR: {har_path}")

    print("[DFC] Compiling HAR -> HEF...")
    hef_bytes = runner.compile()

    args.output_hef.parent.mkdir(parents=True, exist_ok=True)
    args.output_hef.write_bytes(hef_bytes)
    print(f"[DFC] SUCCESS: Saved {args.output_hef} ({len(hef_bytes) / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
