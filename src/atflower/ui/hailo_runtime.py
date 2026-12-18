"""
Native Hailo-10H (Raspberry Pi AI HAT+ 2) Inference Runtime using `hailo_platform`.

Uses the modern `VDevice` + `create_infer_model()` API provided by `python3-h10-hailort`
(installed via `sudo apt install -y dkms hailo-h10-all` on Raspberry Pi OS 64-bit).

Shared by BOTH:
  - Gradio 7-inch Kiosk UI (`src/atflower/ui/engine.py`)
  - Lightweight OpenCV Edge Counter (`edge_rpi5/flower_counter_rpi5.py`)
"""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from atflower.logging_utils import get_logger

logger = get_logger(__name__)


def has_hailo_device() -> bool:
    """Return True when a Hailo PCIe NPU device node (`/dev/hailo0`) is present."""
    return Path("/dev/hailo0").exists()


def has_hailo_python_sdk() -> bool:
    """Return True when `hailo_platform` (`python3-h10-hailort`) is importable."""
    try:
        import hailo_platform  # type: ignore[import-not-found]  # noqa: F401

        return True
    except Exception:
        return False


def detect_rpi5_hardware_status() -> dict[str, Any]:
    """Return a structured hardware readiness summary and display badge for the UI."""
    arch = platform.machine().lower()
    is_arm64 = arch in ("aarch64", "arm64")
    hailo_dev = has_hailo_device()
    hailo_sdk = has_hailo_python_sdk()

    if hailo_dev and hailo_sdk:
        badge = "[Hailo-10H READY] AI HAT+ 2 NPU (/dev/hailo0)"
        mode = "hailo10h_npu"
    elif hailo_dev and not hailo_sdk:
        badge = "[Hailo-10H] พบ /dev/hailo0 แต่ venv ไม่เห็น hailo_platform (ใช้ --system-site-packages) — ใช้ NCNN/ONNX ชั่วคราว"
        mode = "hailo_missing_sdk"
    elif is_arm64:
        badge = "[ARM64 NCNN] Raspberry Pi 5 CPU Mode"
        mode = "rpi5_cpu_ncnn"
    else:
        badge = "[Colab / PC] PyTorch / ONNX / NCNN Mode"
        mode = "colab_pc"

    return {
        "arch": arch,
        "is_arm64": is_arm64,
        "has_hailo_device": hailo_dev,
        "has_hailo_sdk": hailo_sdk,
        "mode": mode,
        "badge": badge,
    }


def letterbox_rgb(
    image_rgb: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize RGB image preserving aspect ratio with symmetric padding to `(target_size, target_size, 3)`."""
    h, w = image_rgb.shape[:2]
    scale = min(target_size / max(h, 1), target_size / max(w, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = np.asarray(
        Image.fromarray(image_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, (pad_x, pad_y)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Pure-NumPy greedy NMS returning kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        order = order[1:][iou <= iou_thr]
    return keep


def decode_hailo_outputs(
    outputs: dict[str, Any],
    orig_w: int,
    orig_h: int,
    input_size: int,
    scale: float,
    pad: tuple[int, int],
    conf_thr: float,
    iou_thr: float = 0.50,
    max_det: int = 300,
) -> list[tuple[int, float, float, float, float, float]]:
    """
    Decode Hailo-10H inference outputs into `(class_id, score, x1, y1, x2, y2)` in original image pixels.

    Supports:
      1. HailoRT NMS-by-class outputs (`list[np.ndarray]` of `[ymin, xmin, ymax, xmax, score]` normalized 0..1)
      2. End-to-end NMS-free tensors `(1, N, 6)` -> `[x1, y1, x2, y2, score, cls]` (e.g. YOLO26)
      3. Standard raw YOLO tensors `(1, 4+nc, N)` or `(1, N, 4+nc)` -> `[cx, cy, w, h, cls_scores...]`
    """
    pad_x, pad_y = pad
    raw_dets: list[tuple[int, float, float, float, float, float]] = []

    def _unpad_clip(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
        ux1 = max(0.0, min(float(orig_w), (x1 - pad_x) / scale))
        uy1 = max(0.0, min(float(orig_h), (y1 - pad_y) / scale))
        ux2 = max(0.0, min(float(orig_w), (x2 - pad_x) / scale))
        uy2 = max(0.0, min(float(orig_h), (y2 - pad_y) / scale))
        return ux1, uy1, ux2, uy2

    for _name, val in outputs.items():
        # Format 1: Hailo NMS-by-class (list/object array of length `nc`, each item `(K, 5)` [ymin, xmin, ymax, xmax, score])
        if isinstance(val, (list, tuple)) or (isinstance(val, np.ndarray) and val.dtype == object):
            per_cls = val[0] if (len(val) == 1 and isinstance(val[0], (list, tuple))) else val
            for cid, dets in enumerate(per_cls):
                arr = np.asarray(dets, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] < 5:
                    continue
                for row in arr:
                    score = float(row[4])
                    if score < conf_thr:
                        continue
                    ymin, xmin, ymax, xmax = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    if max(ymin, xmin, ymax, xmax) <= 1.5:
                        x1, y1, x2, y2 = xmin * input_size, ymin * input_size, xmax * input_size, ymax * input_size
                    else:
                        x1, y1, x2, y2 = xmin, ymin, xmax, ymax
                    ux1, uy1, ux2, uy2 = _unpad_clip(x1, y1, x2, y2)
                    if ux2 > ux1 and uy2 > uy1:
                        raw_dets.append((int(cid), score, ux1, uy1, ux2, uy2))
            continue

        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            continue

        # Format 2: End-to-end NMS-free `(N, 6)` -> `[x1, y1, x2, y2, score, cls]` (YOLO26)
        if arr.shape[1] == 6:
            for row in arr:
                score = float(row[4])
                if score < conf_thr:
                    continue
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                if max(x1, y1, x2, y2) <= 1.5:
                    x1, y1, x2, y2 = x1 * input_size, y1 * input_size, x2 * input_size, y2 * input_size
                ux1, uy1, ux2, uy2 = _unpad_clip(x1, y1, x2, y2)
                if ux2 > ux1 and uy2 > uy1:
                    raw_dets.append((int(round(float(row[5]))), score, ux1, uy1, ux2, uy2))
            continue

        # Format 3: Raw YOLO `(4+nc, N)` or `(N, 4+nc)`
        if arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
            arr = arr.T  # -> (N, 4+nc)
        if arr.shape[1] >= 5:
            boxes_cxcywh = arr[:, :4]
            cls_scores = arr[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(arr)), cls_ids]
            mask = scores >= conf_thr
            if not np.any(mask):
                continue
            boxes_f = boxes_cxcywh[mask]
            scores_f = scores[mask]
            cls_f = cls_ids[mask]
            xyxy = np.empty_like(boxes_f)
            xyxy[:, 0] = boxes_f[:, 0] - boxes_f[:, 2] / 2.0
            xyxy[:, 1] = boxes_f[:, 1] - boxes_f[:, 3] / 2.0
            xyxy[:, 2] = boxes_f[:, 0] + boxes_f[:, 2] / 2.0
            xyxy[:, 3] = boxes_f[:, 1] + boxes_f[:, 3] / 2.0
            keep = _nms_xyxy(xyxy, scores_f, iou_thr=iou_thr)
            for idx in keep[:max_det]:
                ux1, uy1, ux2, uy2 = _unpad_clip(*xyxy[idx].tolist())
                if ux2 > ux1 and uy2 > uy1:
                    raw_dets.append((int(cls_f[idx]), float(scores_f[idx]), ux1, uy1, ux2, uy2))

    raw_dets.sort(key=lambda d: d[1], reverse=True)
    return raw_dets[:max_det]


class Hailo10HInferencer:
    """Native Hailo-10H (AI HAT+ 2) `.hef` runner using `hailo_platform.VDevice.create_infer_model`."""

    def __init__(self, hef_path: Path, imgsz: int = 640) -> None:
        self.hef_path = hef_path.resolve()
        self.imgsz = imgsz
        self._vdevice: Any = None
        self._infer_model: Any = None
        self._configured: Any = None
        self._configured_cm: Any = None
        self._input_name: str = ""
        self._input_is_float: bool = False
        self._output_names: list[str] = []
        self._open()

    def _open(self) -> None:
        try:
            from hailo_platform import FormatType, VDevice  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "hailo_platform (python3-h10-hailort) is not importable in this Python environment.\n"
                "On Raspberry Pi 5 + AI HAT+ 2:\n"
                "  1. Install official drivers: sudo apt install -y dkms hailo-h10-all && sudo reboot\n"
                "  2. Create venv with system site packages: python3 -m venv --system-site-packages .venv"
            ) from exc

        try:
            params = VDevice.create_params()
            self._vdevice = VDevice(params)
            self._infer_model = self._vdevice.create_infer_model(str(self.hef_path))
            in_names = list(self._infer_model.get_input_names())
            self._input_name = in_names[0]
            in_tensor = self._infer_model.input(self._input_name)
            if hasattr(in_tensor, "shape") and len(in_tensor.shape) >= 3:
                # Hailo NHWC tensor shape: (H, W, C) or (1, H, W, C)
                dims = list(in_tensor.shape)
                self.imgsz = int(dims[1] if len(dims) == 4 else dims[0])
            # Prefer UINT8 when normalization is embedded in .alls; allow FLOAT32 if model expects float
            try:
                in_tensor.set_format_type(FormatType.UINT8)
                self._input_is_float = False
            except Exception:
                in_tensor.set_format_type(FormatType.FLOAT32)
                self._input_is_float = True

            self._output_names = list(self._infer_model.get_output_names())
            for out_name in self._output_names:
                try:
                    self._infer_model.output(out_name).set_format_type(FormatType.FLOAT32)
                except Exception:
                    pass

            self._configured_cm = self._infer_model.configure()
            self._configured = self._configured_cm.__enter__()
            logger.info(
                "[Hailo-10H] Loaded %s (input='%s' %dx%d, outputs=%s)",
                self.hef_path.name,
                self._input_name,
                self.imgsz,
                self.imgsz,
                self._output_names,
            )
        except Exception as exc:
            self.close()
            msg = str(exc)
            if "OUT_OF_PHYSICAL_DEVICES" in msg or "HAILO_OUT_OF_PHYSICAL_DEVICES" in msg:
                raise RuntimeError(
                    "Hailo-10H NPU (/dev/hailo0) is currently locked by another process "
                    "(e.g. `hailo-ollama`). Stop it with:\n"
                    "  sudo systemctl disable --now hailo-ollama"
                ) from exc
            raise

    def predict_rgb(
        self,
        image_rgb: np.ndarray,
        conf: float = 0.20,
        iou: float = 0.50,
        max_det: int = 300,
    ) -> list[tuple[int, float, float, float, float, float]]:
        """Run synchronous inference on Hailo-10H NPU and return `(cid, score, x1, y1, x2, y2)`."""
        h, w = image_rgb.shape[:2]
        padded, scale, pad = letterbox_rgb(image_rgb, target_size=self.imgsz)
        inp_arr = padded.astype(np.float32) if self._input_is_float else np.ascontiguousarray(padded, dtype=np.uint8)

        bindings = self._configured.create_bindings()
        bindings.input(self._input_name).set_buffer(inp_arr)

        out_buffers: dict[str, np.ndarray] = {}
        for out_name in self._output_names:
            out_shape = tuple(self._infer_model.output(out_name).shape)
            buf = np.empty(out_shape, dtype=np.float32)
            out_buffers[out_name] = buf
            bindings.output(out_name).set_buffer(buf)

        self._configured.run([bindings], timeout=5000)
        return decode_hailo_outputs(
            outputs=out_buffers,
            orig_w=w,
            orig_h=h,
            input_size=self.imgsz,
            scale=scale,
            pad=pad,
            conf_thr=conf,
            iou_thr=iou,
            max_det=max_det,
        )

    def close(self) -> None:
        if self._configured_cm is not None:
            try:
                self._configured_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._configured_cm = None
            self._configured = None
        if self._vdevice is not None:
            try:
                self._vdevice.release()
            except Exception:
                pass
            self._vdevice = None
