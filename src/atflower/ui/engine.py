"""Model registry, lazy cache, and unified inference engine for Gradio UI (supports .hef, NCNN, .onnx, .pt)."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from atflower.config import ClassRegistry, load_class_registry
from atflower.logging_utils import get_logger
from atflower.ui.hailo_runtime import (
    Hailo10HInferencer,
    detect_rpi5_hardware_status,
    has_hailo_device,
    has_hailo_python_sdk,
)
from atflower.ui.visualizer import DetectionItem, ROIBox, filter_detections_by_roi_and_class

logger = get_logger(__name__)


@dataclass
class DiscoveredModel:
    label: str
    model_key: str
    format_type: str  # "hef" | "hailo_model" | "ncnn" | "onnx" | "pt"
    path: Path
    best_count_conf: float = 0.25
    hailo_int8_conf: float = 0.20
    runtime_target: str = "colab_pc"  # "colab_pc" | "rpi5_cpu_ncnn" | "rpi5_hailo10h"
    runnable_here: bool = True
    bundle_name: str = ""


@dataclass
class InferenceOutput:
    detections: list[DetectionItem]
    total_count: int
    good_count: int
    bad_count: int
    good_pct: float
    bad_pct: float
    per_class_counts: dict[str, int]
    per_class_percentages: dict[str, float]
    latency_ms: float
    avg_confidence: float


def _read_metadata_thresholds(model_dir: Path) -> dict[str, float]:
    meta_path = model_dir / "metadata.yaml"
    if not meta_path.is_file():
        return {}
    try:
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        out: dict[str, float] = {}
        if "best_count_conf" in meta:
            out["best_count_conf"] = float(meta["best_count_conf"])
        if "recommended_hailo_int8_conf" in meta:
            out["hailo_int8_conf"] = float(meta["recommended_hailo_int8_conf"])
        return out
    except Exception:
        return {}


class ATFlowerInferenceEngine:
    """Thread-safe lazy cache managing YOLOv8, YOLO11, and YOLO26 across Hailo-10H .hef, NCNN, ONNX, and PyTorch."""

    def __init__(
        self,
        classes_file: Path,
        runs_dir: Path | None = None,
        exports_dir: Path | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        self.registry: ClassRegistry = load_class_registry(classes_file)
        self.runs_dir = runs_dir
        self.exports_dir = exports_dir
        self.reports_dir = reports_dir
        self._model_cache: dict[str, Any] = {}
        self._hailo_cache: dict[str, Hailo10HInferencer] = {}
        self.hardware_status: dict[str, Any] = detect_rpi5_hardware_status()
        self.calibrated_thresholds: dict[str, dict[str, float]] = self._load_calibrated_thresholds()
        self.discovered_models: dict[str, DiscoveredModel] = self.refresh_models()

    def get_hardware_status_badge(self) -> str:
        self.hardware_status = detect_rpi5_hardware_status()
        return str(self.hardware_status["badge"])

    def _load_calibrated_thresholds(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        if self.reports_dir and (self.reports_dir / "comparison_summary.json").exists():
            try:
                data = json.loads((self.reports_dir / "comparison_summary.json").read_text(encoding="utf-8"))
                for m in data.get("models", []):
                    out[m["model_key"]] = {
                        "best_count_conf": float(m["counting"]["best_count_conf"]),
                        "hailo_int8_conf": float(m["counting"]["recommended_hailo_int8_conf"]),
                    }
            except Exception:
                pass
        if self.exports_dir and self.exports_dir.is_dir():
            manifests = [self.exports_dir / "deployment_manifest.json"]
            manifests.extend(sorted(self.exports_dir.glob("*/deployment_manifest.json")))
            for manifest_file in manifests:
                if not manifest_file.is_file():
                    continue
                try:
                    data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    for m in data.get("models", []):
                        out.setdefault(
                            m["model_key"],
                            {
                                "best_count_conf": float(m.get("best_count_conf", 0.25)),
                                "hailo_int8_conf": float(m.get("recommended_hailo_int8_conf", 0.20)),
                            },
                        )
                except Exception:
                    pass
        return out

    def load_offline_benchmark_rows(self) -> list[dict[str, Any]]:
        if not self.reports_dir:
            return []
        summary_path = self.reports_dir / "comparison_summary.json"
        if not summary_path.exists():
            return []
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
            rows = []
            for m in data.get("models", []):
                bm = m["counting"]["best_metrics"]
                rows.append(
                    {
                        "Rank": m.get("pm_rank"),
                        "Model": m["display_name"],
                        "PM Score": m.get("pm_score"),
                        "mAP50": m["detection"]["map50"],
                        "mAP50-95": m["detection"]["map50_95"],
                        "Best Conf": m["counting"]["best_count_conf"],
                        "Hailo Conf": m["counting"]["recommended_hailo_int8_conf"],
                        "Count MAE": bm["mae"],
                        "Exact %": bm["exact_match_pct"],
                        "Latency ms": m["performance"]["avg_latency_ms"],
                    }
                )
            return rows
        except Exception:
            return []

    def _collect_export_roots(self) -> list[tuple[str, Path]]:
        """
        Return `(bundle_prefix, export_root)` pairs supporting BOTH:
          - Single experiment dir: `exports/<exp_id>/{yolov8,yolo11,yolo26}`
          - User-agnostic Pi 5 models root: `~/atflower_device/models/<any_exp_id>/{yolov8,yolo11,yolo26}`
        """
        if not self.exports_dir or not self.exports_dir.exists():
            return []
        keys = ("yolov8", "yolo11", "yolo26")
        roots: list[tuple[str, Path]] = []

        # Direct children (flat layout)
        if any((self.exports_dir / k).is_dir() for k in keys):
            roots.append(("", self.exports_dir))

        # Nested experiment/bundle directories (multi-bundle user-agnostic layout)
        for child in sorted(self.exports_dir.iterdir()):
            if not child.is_dir() or child.name in keys or child.name.startswith("."):
                continue
            if any((child / k).is_dir() for k in keys):
                roots.append((child.name, child))

        return roots

    def refresh_models(self) -> dict[str, DiscoveredModel]:
        """Auto-discover `.hef`, `*_hailo_model/`, `*_ncnn_model/`, `.onnx`, and `.pt` across all versions."""
        self.hardware_status = detect_rpi5_hardware_status()
        self.calibrated_thresholds = self._load_calibrated_thresholds()
        items: list[DiscoveredModel] = []
        keys = ("yolov8", "yolo11", "yolo26")

        has_hailo_npu = has_hailo_device() and has_hailo_python_sdk()
        is_arm64 = bool(self.hardware_status.get("is_arm64", False))

        # 1. Trained PyTorch weights under runs_dir
        if self.runs_dir and self.runs_dir.exists():
            for key in keys:
                weights_dir = self.runs_dir / key / "weights"
                if not weights_dir.is_dir():
                    continue
                named_pts = sorted(weights_dir.glob("atflower_*_best.pt"))
                best_pt = named_pts[-1] if named_pts else (weights_dir / "best.pt")
                if best_pt.exists():
                    cal = self.calibrated_thresholds.get(key, {})
                    items.append(
                        DiscoveredModel(
                            label=f"{key} (PyTorch .pt — {best_pt.name})",
                            model_key=key,
                            format_type="pt",
                            path=best_pt,
                            best_count_conf=cal.get("best_count_conf", 0.25),
                            hailo_int8_conf=cal.get("hailo_int8_conf", 0.20),
                            runtime_target="colab_pc",
                            runnable_here=True,
                        )
                    )

        # 2. Exported deployment bundles (Hailo-10H .hef, ARM64 NCNN, ONNX)
        for bundle_name, exp_root in self._collect_export_roots():
            prefix = f"[{bundle_name}] " if bundle_name else ""
            for key in keys:
                exp_dir = exp_root / key
                if not exp_dir.is_dir():
                    continue
                meta_cal = _read_metadata_thresholds(exp_dir)
                cal = {**self.calibrated_thresholds.get(key, {}), **meta_cal}
                best_c = cal.get("best_count_conf", 0.25)
                hailo_c = cal.get("hailo_int8_conf", round(max(0.05, best_c - 0.05), 4))

                # 2a. Ultralytics `*_hailo_model/` bundle (preferred Hailo package)
                hailo_dirs = sorted(p for p in exp_dir.glob("*_hailo_model") if p.is_dir())
                if hailo_dirs:
                    hdir = hailo_dirs[-1]
                    items.append(
                        DiscoveredModel(
                            label=f"{prefix}{key} (Hailo-10H NPU — {hdir.name})",
                            model_key=key,
                            format_type="hailo_model",
                            path=hdir,
                            best_count_conf=best_c,
                            hailo_int8_conf=hailo_c,
                            runtime_target="rpi5_hailo10h",
                            runnable_here=has_hailo_npu,
                            bundle_name=bundle_name,
                        )
                    )

                # 2b. Standalone Hailo `.hef` (native VDevice runtime on Raspberry Pi 5 + AI HAT+ 2)
                hef_candidates = sorted(exp_dir.glob("*hailo10h*.hef")) or sorted(exp_dir.glob("*.hef"))
                if hef_candidates:
                    hef_file = hef_candidates[-1]
                    items.append(
                        DiscoveredModel(
                            label=f"{prefix}{key} (Hailo .hef — {hef_file.name})",
                            model_key=key,
                            format_type="hef",
                            path=hef_file,
                            best_count_conf=best_c,
                            hailo_int8_conf=hailo_c,
                            runtime_target="rpi5_hailo10h",
                            runnable_here=has_hailo_npu,
                            bundle_name=bundle_name,
                        )
                    )

                # 2c. ARM64 NCNN (`*_ncnn_model/` — fast Raspberry Pi 5 CPU runtime)
                ncnn_dirs = sorted(p for p in exp_dir.glob("*_ncnn_model") if p.is_dir())
                if ncnn_dirs:
                    ndir = ncnn_dirs[-1]
                    items.append(
                        DiscoveredModel(
                            label=f"{prefix}{key} (NCNN Pi5 — {ndir.name})",
                            model_key=key,
                            format_type="ncnn",
                            path=ndir,
                            best_count_conf=best_c,
                            hailo_int8_conf=hailo_c,
                            runtime_target="rpi5_cpu_ncnn",
                            runnable_here=True,
                            bundle_name=bundle_name,
                        )
                    )

                # 2d. Static ONNX (`.onnx`)
                named_onnx = sorted(exp_dir.glob("*.onnx"))
                onnx_file = named_onnx[-1] if named_onnx else (exp_dir / f"{key}.onnx")
                if onnx_file.exists():
                    items.append(
                        DiscoveredModel(
                            label=f"{prefix}{key} (ONNX — {onnx_file.name})",
                            model_key=key,
                            format_type="onnx",
                            path=onnx_file,
                            best_count_conf=best_c,
                            hailo_int8_conf=hailo_c,
                            runtime_target="colab_pc",
                            runnable_here=True,
                            bundle_name=bundle_name,
                        )
                    )

        # Smart priority sorting based on active hardware
        if has_hailo_npu:
            fmt_rank = {"hailo_model": 0, "hef": 1, "ncnn": 2, "onnx": 3, "pt": 4}
        elif is_arm64:
            fmt_rank = {"ncnn": 0, "onnx": 1, "pt": 2, "hailo_model": 3, "hef": 4}
        else:
            fmt_rank = {"pt": 0, "ncnn": 1, "onnx": 2, "hailo_model": 3, "hef": 4}

        key_rank = {"yolov8": 0, "yolo11": 1, "yolo26": 2}
        items.sort(
            key=lambda m: (
                0 if m.runnable_here else 1,
                fmt_rank.get(m.format_type, 9),
                key_rank.get(m.model_key, 9),
                m.label,
            )
        )

        discovered = {m.label: m for m in items}
        self.discovered_models = discovered
        logger.debug("Discovered %d model(s) for Gradio UI: %s", len(discovered), list(discovered.keys()))
        return discovered

    def list_model_labels(self, include_non_runnable: bool = False) -> list[str]:
        if include_non_runnable:
            return list(self.discovered_models.keys())
        return [lbl for lbl, spec in self.discovered_models.items() if spec.runnable_here]

    def get_calibrated_conf(self, model_label: str, simulate_hailo_int8: bool = False) -> float:
        spec = self.discovered_models.get(model_label)
        if spec is None:
            return 0.20 if simulate_hailo_int8 else 0.25
        is_hailo = spec.format_type in ("hef", "hailo_model")
        return spec.hailo_int8_conf if (simulate_hailo_int8 or is_hailo) else spec.best_count_conf

    def resolve_class_filter(self, filter_mode: str, selected_classes: list[str] | None = None) -> set[int] | None:
        if filter_mode == "Good Only (*_good)":
            return {cid for cid in self.registry.active_class_ids if self.registry.is_good_class(cid)}
        if filter_mode == "Bad Only (*_bad)":
            return {cid for cid in self.registry.active_class_ids if self.registry.is_bad_class(cid)}
        if filter_mode == "Custom Selection" and selected_classes:
            wanted = set(selected_classes)
            return {
                cid
                for cid in self.registry.active_class_ids
                if self.registry.id_to_name(cid) in wanted
            }
        # Default: All 10 active flower classes (strictly excluding `0: background`)
        return set(self.registry.active_class_ids)

    def clear_model_caches(self) -> None:
        """Release loaded YOLO and Hailo-10H model handles (safe before overwriting/deleting bundles)."""
        for runner in list(self._hailo_cache.values()):
            try:
                runner.close()
            except Exception:
                pass
        self._hailo_cache.clear()
        self._model_cache.clear()

    def _get_or_load_yolo(self, weight_path: Path) -> Any:
        key = str(weight_path.resolve())
        if key not in self._model_cache:
            from ultralytics import YOLO

            self._model_cache[key] = YOLO(key, task="detect")
        return self._model_cache[key]

    def _get_or_load_hailo(self, hef_path: Path, imgsz: int = 640) -> Hailo10HInferencer:
        key = str(hef_path.resolve())
        if key not in self._hailo_cache:
            # Close any previously open HEF context so Hailo-10H single-VDevice stays clean
            for old_key, runner in list(self._hailo_cache.items()):
                runner.close()
                del self._hailo_cache[old_key]
            self._hailo_cache[key] = Hailo10HInferencer(hef_path, imgsz=imgsz)
        return self._hailo_cache[key]

    def resolve_weight_path(self, model_label: str | None, custom_weight_path: str | None = None) -> tuple[Path, str]:
        if custom_weight_path and Path(custom_weight_path).exists():
            p = Path(custom_weight_path)
            return p, p.stem
        if model_label and model_label in self.discovered_models:
            spec = self.discovered_models[model_label]
            return spec.path, spec.label
        raise FileNotFoundError(
            "No trained model found yet. Train/export models first, unpack "
            "`atflower_rpi5_deploy_<exp_id>.zip` into `~/atflower_device/models/`, "
            "or upload a `.pt` / `.onnx` weight file in the UI."
        )

    def predict_rgb(
        self,
        image_rgb: np.ndarray,
        weight_path: Path,
        conf: float = 0.25,
        iou: float = 0.50,
        imgsz: int = 640,
        max_det: int = 300,
        roi: ROIBox | None = None,
        allowed_class_ids: set[int] | None = None,
        use_tracker: bool = False,
        persist_track: bool = False,
    ) -> InferenceOutput:
        """Run detection on an RGB image (Native Hailo-10H `.hef`, Ultralytics `NCNN`/`.onnx`/`.pt`)."""
        h, w = image_rgb.shape[:2]
        raw_dets: list[DetectionItem] = []

        if weight_path.is_file() and weight_path.suffix.lower() == ".hef":
            runner = self._get_or_load_hailo(weight_path, imgsz=imgsz)
            t0 = time.perf_counter()
            hailo_dets = runner.predict_rgb(image_rgb=image_rgb, conf=conf, iou=iou, max_det=max_det)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            for cid, score, x1, y1, x2, y2 in hailo_dets:
                cname = (
                    self.registry.id_to_name(cid)
                    if 0 <= cid < self.registry.num_classes
                    else f"class_{cid}"
                )
                raw_dets.append(
                    DetectionItem(
                        class_id=cid,
                        class_name=cname,
                        confidence=float(score),
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        track_id=None,
                    )
                )
        else:
            model = self._get_or_load_yolo(weight_path)
            # Ultralytics expects BGR numpy arrays when passing ndarray directly
            image_bgr = image_rgb[:, :, ::-1].copy()

            t0 = time.perf_counter()
            if use_tracker:
                results = model.track(
                    source=image_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    max_det=max_det,
                    tracker="bytetrack.yaml",
                    persist=persist_track,
                    verbose=False,
                )
            else:
                results = model.predict(
                    source=image_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    max_det=max_det,
                    verbose=False,
                )
            latency_ms = (time.perf_counter() - t0) * 1000.0

            boxes = results[0].boxes
            if boxes is not None and len(boxes):
                cls_list = boxes.cls.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                xyxy_list = boxes.xyxy.cpu().tolist()
                id_list = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(cls_list)

                for cid_f, score, xyxy, tid in zip(cls_list, conf_list, xyxy_list, id_list, strict=True):
                    cid = int(cid_f)
                    cname = (
                        self.registry.id_to_name(cid)
                        if 0 <= cid < self.registry.num_classes
                        else f"class_{cid}"
                    )
                    raw_dets.append(
                        DetectionItem(
                            class_id=cid,
                            class_name=cname,
                            confidence=float(score),
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                            track_id=int(tid) if tid is not None else None,
                        )
                    )

        filtered = filter_detections_by_roi_and_class(
            raw_dets, width=w, height=h, roi=roi, allowed_class_ids=allowed_class_ids
        )
        return self.summarize_detections(filtered, latency_ms)

    def summarize_detections(
        self,
        detections: list[DetectionItem],
        latency_ms: float,
    ) -> InferenceOutput:
        # Exclude any reserved `0: background` detections from flower counts & percentages
        flower_dets = [
            d
            for d in detections
            if not (0 <= d.class_id < self.registry.num_classes and self.registry.is_background_class(d.class_id))
        ]
        counts: Counter[int] = Counter(d.class_id for d in flower_dets)
        total = len(flower_dets)
        per_class = {
            self.registry.id_to_name(cid): int(counts[cid])
            for cid in self.registry.active_class_ids
        }
        per_class_pct = {
            cname: round((100.0 * cnt / total), 2) if total > 0 else 0.0
            for cname, cnt in per_class.items()
        }
        good_n = sum(
            cnt
            for cid, cnt in counts.items()
            if 0 <= cid < self.registry.num_classes and self.registry.is_good_class(cid)
        )
        bad_n = sum(
            cnt
            for cid, cnt in counts.items()
            if 0 <= cid < self.registry.num_classes and self.registry.is_bad_class(cid)
        )
        good_pct = round((100.0 * good_n / total), 2) if total > 0 else 0.0
        bad_pct = round((100.0 * bad_n / total), 2) if total > 0 else 0.0
        avg_conf = (
            sum(d.confidence for d in flower_dets) / total if total else 0.0
        )
        return InferenceOutput(
            detections=flower_dets,
            total_count=total,
            good_count=good_n,
            bad_count=bad_n,
            good_pct=good_pct,
            bad_pct=bad_pct,
            per_class_counts=per_class,
            per_class_percentages=per_class_pct,
            latency_ms=round(latency_ms, 2),
            avg_confidence=round(avg_conf, 4),
        )
