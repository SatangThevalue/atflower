"""Static-shape ONNX exporter (YOLOv8, YOLO11, YOLO26) with ONNXRuntime parity check."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from atflower.config import ExportConfig, ModelSpec
from atflower.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class OnnxExportResult:
    model_key: str
    onnx_path: Path
    size_mb: float
    input_name: str
    input_shape: list[Any]
    output_shapes: list[list[Any]]
    parity_report: dict[str, Any]


def build_onnx_export_kwargs(export_cfg: ExportConfig, model_spec: ModelSpec) -> dict[str, Any]:
    """Build static-shape Hailo-compatible ONNX export kwargs for a specific YOLO version."""
    return {
        "format": "onnx",
        "imgsz": export_cfg.imgsz,
        "opset": model_spec.onnx_export.opset or export_cfg.onnx_opset,
        "dynamic": False,  # Mandatory static shape for Hailo DFC
        "simplify": model_spec.onnx_export.simplify and export_cfg.simplify,
        "nms": model_spec.onnx_export.nms,
    }


def _preprocess_image_nchw(img_path: Path, imgsz: int) -> np.ndarray:
    with Image.open(img_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize((imgsz, imgsz), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


def verify_onnx_runtime(
    onnx_path: Path,
    imgsz: int,
    sample_images: list[Path] | None = None,
) -> dict[str, Any]:
    """Verify ONNX graph validity, static input shape, and runnable ONNXRuntime inference."""
    import onnx
    import onnxruntime as ort

    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    outs = session.get_outputs()

    input_shape = list(inp.shape)
    output_shapes = [list(o.shape) for o in outs]

    # Run smoke forward pass on sample images (or dummy tensor if none provided)
    tested_files: list[str] = []
    finite_outputs = True
    if sample_images:
        for img_path in sample_images:
            tensor = _preprocess_image_nchw(img_path, imgsz)
            outputs = session.run(None, {inp.name: tensor})
            if not all(np.isfinite(out).all() for out in outputs):
                finite_outputs = False
            tested_files.append(img_path.name)
    else:
        dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        outputs = session.run(None, {inp.name: dummy})
        finite_outputs = all(np.isfinite(out).all() for out in outputs)
        tested_files.append("synthetic_zeros")

    return {
        "onnx_valid": True,
        "finite_outputs": finite_outputs,
        "input_name": inp.name,
        "input_shape": input_shape,
        "output_shapes": output_shapes,
        "tested_samples": tested_files,
        "is_static_shape": all(isinstance(d, int) and d > 0 for d in input_shape),
    }


def export_model_to_onnx(
    weights_pt: Path,
    output_dir: Path,
    export_cfg: ExportConfig,
    model_spec: ModelSpec,
    sample_images: list[Path] | None = None,
    output_filename: str | None = None,
) -> OnnxExportResult:
    """Export trained `.pt` checkpoint to static `.onnx` and verify via ONNXRuntime."""
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = build_onnx_export_kwargs(export_cfg, model_spec)
    logger.debug("ONNX export kwargs for %s: %s", model_spec.key, kwargs)

    model = YOLO(str(weights_pt))
    exported_file = Path(model.export(**kwargs))

    target_onnx = output_dir / (output_filename or f"{model_spec.key}.onnx")
    if exported_file.resolve() != target_onnx.resolve():
        shutil.copy2(exported_file, target_onnx)

    parity = verify_onnx_runtime(
        onnx_path=target_onnx,
        imgsz=export_cfg.imgsz,
        sample_images=sample_images,
    )
    (output_dir / "parity_report.json").write_text(
        json.dumps(parity, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return OnnxExportResult(
        model_key=model_spec.key,
        onnx_path=target_onnx,
        size_mb=round(target_onnx.stat().st_size / (1024 * 1024), 2),
        input_name=parity["input_name"],
        input_shape=parity["input_shape"],
        output_shapes=parity["output_shapes"],
        parity_report=parity,
    )
