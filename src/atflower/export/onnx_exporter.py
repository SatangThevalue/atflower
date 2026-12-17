"""Static-shape ONNX exporter (YOLOv8, YOLO11, YOLO26), real PyTorch-vs-ORT parity, and ARM64 NCNN export."""

from __future__ import annotations

import json
import shutil
import tempfile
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


@dataclass(frozen=True)
class NcnnExportResult:
    model_key: str
    status: str  # "exported" | "skipped" | "failed"
    ncnn_dir: Path | None
    size_mb: float
    message: str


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


def _extract_primary_numpy_output(raw_out: Any) -> np.ndarray | None:
    """Extract the primary tensor as a float32 numpy array from Ultralytics PyTorch forward output."""
    if raw_out is None:
        return None
    if isinstance(raw_out, dict):
        for preferred in ("one2one", "one2many"):
            if preferred in raw_out:
                return _extract_primary_numpy_output(raw_out[preferred])
        if raw_out:
            return _extract_primary_numpy_output(next(iter(raw_out.values())))
        return None
    if isinstance(raw_out, (tuple, list)):
        if not raw_out:
            return None
        return _extract_primary_numpy_output(raw_out[0])
    if hasattr(raw_out, "detach"):
        return raw_out.detach().cpu().float().numpy()
    if isinstance(raw_out, np.ndarray):
        return raw_out.astype(np.float32, copy=False)
    return None


def compare_primary_outputs(
    pt_out: np.ndarray | None,
    ort_out: np.ndarray,
) -> tuple[float, float] | None:
    """
    Compute `(max_abs_diff, mean_abs_diff)` between PyTorch and ONNXRuntime primary outputs.

    Handles both:
      1. Exact shape match (YOLOv8 / YOLO11 `(1, 15, 8400)`)
      2. End-to-end NMS-free detection tensors with differing top-K cap (YOLO26 `(1, 300, 6)` vs `(1, 1000, 6)`)
    """
    if pt_out is None:
        return None
    pt_arr = np.asarray(pt_out, dtype=np.float32)
    ort_arr = np.asarray(ort_out, dtype=np.float32)

    if pt_arr.shape == ort_arr.shape:
        diff = np.abs(pt_arr - ort_arr)
        return float(diff.max()), float(diff.mean())

    # End-to-end (1, K, 6) or (K, 6) where PyTorch and ONNX use different K (e.g. 300 vs 1000)
    pt_2d = pt_arr[0] if (pt_arr.ndim == 3 and pt_arr.shape[0] == 1) else pt_arr
    ort_2d = ort_arr[0] if (ort_arr.ndim == 3 and ort_arr.shape[0] == 1) else ort_arr
    if pt_2d.ndim == 2 and ort_2d.ndim == 2 and pt_2d.shape[1] == 6 and ort_2d.shape[1] == 6:
        k = min(pt_2d.shape[0], ort_2d.shape[0])
        if k == 0:
            return None
        pt_sorted = pt_2d[np.argsort(-pt_2d[:, 4])][:k]
        ort_sorted = ort_2d[np.argsort(-ort_2d[:, 4])][:k]
        diff = np.abs(pt_sorted - ort_sorted)
        return float(diff.max()), float(diff.mean())

    return None


def _compute_pytorch_vs_ort_parity(
    weights_pt: Path,
    ort_session: Any,
    input_name: str,
    sample_tensors: list[np.ndarray],
) -> dict[str, Any]:
    """Compare raw PyTorch forward output vs ONNXRuntime output on identical NCHW float32 tensors."""
    try:
        import torch  # type: ignore[import-not-found]
        from ultralytics import YOLO  # type: ignore[import-not-found]

        yolo = YOLO(str(weights_pt))
        pt_model = yolo.model.eval().cpu().float()

        max_diffs: list[float] = []
        mean_diffs: list[float] = []
        with torch.no_grad():
            for arr in sample_tensors:
                ort_out = np.asarray(ort_session.run(None, {input_name: arr})[0], dtype=np.float32)
                pt_raw = pt_model(torch.from_numpy(arr))
                pt_out = _extract_primary_numpy_output(pt_raw)
                cmp = compare_primary_outputs(pt_out, ort_out)
                if cmp is None:
                    continue
                max_diffs.append(cmp[0])
                mean_diffs.append(cmp[1])

        if not max_diffs:
            return {
                "pytorch_parity_checked": False,
                "parity_note": "PyTorch and ONNX primary output shapes differed; skipped direct tensor diff.",
            }
        return {
            "pytorch_parity_checked": True,
            "max_abs_diff": round(max(max_diffs), 6),
            "mean_abs_diff": round(float(np.mean(mean_diffs)), 6),
        }
    except Exception as exc:
        logger.debug("Skipped PyTorch-vs-ORT numerical parity for %s: %s", weights_pt, exc)
        return {
            "pytorch_parity_checked": False,
            "parity_note": f"Skipped PyTorch numerical diff: {exc}",
        }


def verify_onnx_runtime(
    onnx_path: Path,
    imgsz: int,
    sample_images: list[Path] | None = None,
    weights_pt: Path | None = None,
) -> dict[str, Any]:
    """Verify ONNX graph validity, static input shape, ORT execution, and optional PyTorch numerical parity."""
    import onnx
    import onnxruntime as ort

    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    outs = session.get_outputs()

    input_shape = list(inp.shape)
    output_shapes = [list(o.shape) for o in outs]

    # Run smoke forward pass on stratified sample images (or dummy tensor if none provided)
    tested_files: list[str] = []
    sample_tensors: list[np.ndarray] = []
    finite_outputs = True
    if sample_images:
        for img_path in sample_images:
            tensor = _preprocess_image_nchw(img_path, imgsz)
            outputs = session.run(None, {inp.name: tensor})
            if not all(np.isfinite(out).all() for out in outputs):
                finite_outputs = False
            tested_files.append(img_path.name)
            sample_tensors.append(tensor)
    else:
        dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        outputs = session.run(None, {inp.name: dummy})
        finite_outputs = all(np.isfinite(out).all() for out in outputs)
        tested_files.append("synthetic_zeros")
        sample_tensors.append(dummy)

    report: dict[str, Any] = {
        "onnx_valid": True,
        "finite_outputs": finite_outputs,
        "input_name": inp.name,
        "input_shape": input_shape,
        "output_shapes": output_shapes,
        "tested_samples": tested_files,
        "is_static_shape": all(isinstance(d, int) and d > 0 for d in input_shape),
    }

    if weights_pt is not None and weights_pt.exists():
        report.update(_compute_pytorch_vs_ort_parity(weights_pt, session, inp.name, sample_tensors))

    return report


def export_model_to_onnx(
    weights_pt: Path,
    output_dir: Path,
    export_cfg: ExportConfig,
    model_spec: ModelSpec,
    sample_images: list[Path] | None = None,
    output_filename: str | None = None,
) -> OnnxExportResult:
    """
    Export trained `.pt` checkpoint to static `.onnx` and verify via ONNXRuntime + PyTorch parity.

    Stages `best.pt` into a local temp directory before calling `YOLO().export(...)` so Ultralytics
    never writes duplicate intermediate `best.onnx` files into `03_runs/.../weights/` on Shared Drive.
    """
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = build_onnx_export_kwargs(export_cfg, model_spec)
    logger.debug("ONNX export kwargs for %s: %s", model_spec.key, kwargs)

    target_onnx = output_dir / (output_filename or f"{model_spec.key}.onnx")
    with tempfile.TemporaryDirectory(prefix=f"atflower_onnx_{model_spec.key}_") as tmp_dir:
        staged_pt = Path(tmp_dir) / weights_pt.name
        shutil.copy2(weights_pt, staged_pt)
        model = YOLO(str(staged_pt))
        exported_file = Path(model.export(**kwargs))
        shutil.copy2(exported_file, target_onnx)

        parity = verify_onnx_runtime(
            onnx_path=target_onnx,
            imgsz=export_cfg.imgsz,
            sample_images=sample_images,
            weights_pt=staged_pt,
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


def export_model_to_ncnn(
    weights_pt: Path,
    output_dir: Path,
    export_cfg: ExportConfig,
    model_spec: ModelSpec,
    output_dirname: str | None = None,
) -> NcnnExportResult:
    """
    Export trained `.pt` checkpoint to ARM64 NCNN (`_ncnn_model/` folder) for fast Raspberry Pi 5 CPU
    inference (~2.5-3x faster than FP32 ONNX — immediately usable before Hailo DFC v5.x `.hef`).
    Stages `best.pt` on local temp disk so `03_runs/.../weights/` on Shared Drive stays clean.
    """
    if not export_cfg.export_ncnn:
        return NcnnExportResult(
            model_key=model_spec.key,
            status="skipped",
            ncnn_dir=None,
            size_mb=0.0,
            message="export.export_ncnn is false.",
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    target_dir = output_dir / (output_dirname or f"{model_spec.key}_img{export_cfg.imgsz}_ncnn_model")

    try:
        from ultralytics import YOLO

        with tempfile.TemporaryDirectory(prefix=f"atflower_ncnn_{model_spec.key}_") as tmp_dir:
            staged_pt = Path(tmp_dir) / weights_pt.name
            shutil.copy2(weights_pt, staged_pt)
            model = YOLO(str(staged_pt))
            exported_path = Path(model.export(format="ncnn", imgsz=export_cfg.imgsz))
            if not exported_path.is_dir():
                return NcnnExportResult(
                    model_key=model_spec.key,
                    status="failed",
                    ncnn_dir=None,
                    size_mb=0.0,
                    message=f"Expected NCNN directory output, got: {exported_path}",
                )

            if target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.copytree(exported_path, target_dir)

        total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
        size_mb = round(total_bytes / (1024 * 1024), 2)
        return NcnnExportResult(
            model_key=model_spec.key,
            status="exported",
            ncnn_dir=target_dir,
            size_mb=size_mb,
            message=f"Exported ARM64 NCNN bundle ({size_mb} MB) ready for Raspberry Pi 5 CPU.",
        )
    except Exception as exc:
        logger.warning("ARM64 NCNN export skipped/failed for %s: %s", model_spec.key, exc)
        return NcnnExportResult(
            model_key=model_spec.key,
            status="failed",
            ncnn_dir=None,
            size_mb=0.0,
            message=f"NCNN export failed (non-fatal): {exc}",
        )
