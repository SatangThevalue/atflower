"""Model registry, lazy cache, and unified inference engine for Gradio UI (supports .pt and .onnx)."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from atflower.config import ClassRegistry, load_class_registry
from atflower.logging_utils import get_logger
from atflower.ui.visualizer import DetectionItem, ROIBox, filter_detections_by_roi_and_class

logger = get_logger(__name__)


@dataclass
class DiscoveredModel:
    label: str
    model_key: str
    format_type: str  # "pt" | "onnx" | "hef"
    path: Path
    best_count_conf: float = 0.25
    hailo_int8_conf: float = 0.20
    runtime_target: str = "colab_pc"  # "colab_pc" | "rpi5_hailo10h"
    runnable_here: bool = True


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


class ATFlowerInferenceEngine:
    """Thread-safe lazy cache managing YOLOv8, YOLO11, and YOLO26 weights for Gradio inspection."""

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
        self.calibrated_thresholds: dict[str, dict[str, float]] = self._load_calibrated_thresholds()
        self.discovered_models: dict[str, DiscoveredModel] = self.refresh_models()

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
        if self.exports_dir and (self.exports_dir / "deployment_manifest.json").exists():
            try:
                data = json.loads((self.exports_dir / "deployment_manifest.json").read_text(encoding="utf-8"))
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

    def refresh_models(self) -> dict[str, DiscoveredModel]:
        """Auto-discover trained `.pt` and exported `.onnx` models for yolov8, yolo11, yolo26."""
        discovered: dict[str, DiscoveredModel] = {}
        keys = ("yolov8", "yolo11", "yolo26")

        if self.runs_dir and self.runs_dir.exists():
            for key in keys:
                weights_dir = self.runs_dir / key / "weights"
                if not weights_dir.is_dir():
                    continue
                named_pts = sorted(weights_dir.glob("atflower_*_best.pt"))
                best_pt = named_pts[-1] if named_pts else (weights_dir / "best.pt")
                if best_pt.exists():
                    cal = self.calibrated_thresholds.get(key, {})
                    label = f"{key} (PyTorch .pt — {best_pt.name})"
                    discovered[label] = DiscoveredModel(
                        label=label,
                        model_key=key,
                        format_type="pt",
                        path=best_pt,
                        best_count_conf=cal.get("best_count_conf", 0.25),
                        hailo_int8_conf=cal.get("hailo_int8_conf", 0.20),
                    )

        has_hailo_npu = Path("/dev/hailo0").exists()

        if self.exports_dir and self.exports_dir.exists():
            for key in keys:
                exp_dir = self.exports_dir / key
                if not exp_dir.is_dir():
                    continue
                named_onnx = sorted(exp_dir.glob("*.onnx"))
                onnx_file = named_onnx[-1] if named_onnx else (exp_dir / f"{key}.onnx")
                if onnx_file.exists():
                    cal = self.calibrated_thresholds.get(key, {})
                    label = f"{key} (ONNX — {onnx_file.name})"
                    discovered[label] = DiscoveredModel(
                        label=label,
                        model_key=key,
                        format_type="onnx",
                        path=onnx_file,
                        best_count_conf=cal.get("best_count_conf", 0.25),
                        hailo_int8_conf=cal.get("hailo_int8_conf", 0.20),
                        runtime_target="colab_pc",
                        runnable_here=True,
                    )

                # Discover Hailo-10H / Hailo-8 .hef models (runnable on RPi 5 + AI HAT+ 2)
                hef_candidates = sorted(exp_dir.glob("*hailo10h*.hef")) or sorted(exp_dir.glob("*.hef"))
                if hef_candidates:
                    hef_file = hef_candidates[-1]
                    cal = self.calibrated_thresholds.get(key, {})
                    label = f"{key} (Hailo .hef — {hef_file.name})"
                    discovered[label] = DiscoveredModel(
                        label=label,
                        model_key=key,
                        format_type="hef",
                        path=hef_file,
                        best_count_conf=cal.get("best_count_conf", 0.25),
                        hailo_int8_conf=cal.get("hailo_int8_conf", 0.20),
                        runtime_target="rpi5_hailo10h",
                        runnable_here=has_hailo_npu,
                    )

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
        return spec.hailo_int8_conf if simulate_hailo_int8 else spec.best_count_conf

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

    def _get_or_load_yolo(self, weight_path: Path) -> Any:
        key = str(weight_path.resolve())
        if key not in self._model_cache:
            from ultralytics import YOLO

            self._model_cache[key] = YOLO(key, task="detect")
        return self._model_cache[key]

    def resolve_weight_path(self, model_label: str | None, custom_weight_path: str | None = None) -> tuple[Path, str]:
        if custom_weight_path and Path(custom_weight_path).exists():
            p = Path(custom_weight_path)
            return p, p.stem
        if model_label and model_label in self.discovered_models:
            spec = self.discovered_models[model_label]
            return spec.path, spec.label
        raise FileNotFoundError(
            "No trained model found yet. Train models first via `atflower train`, "
            "point `--runs-dir` / `--drive-root` to your Shared Drive experiment folder, "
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
        """Run detection (or ByteTrack tracking) on an RGB image and return structured counts."""
        model = self._get_or_load_yolo(weight_path)
        h, w = image_rgb.shape[:2]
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
        raw_dets: list[DetectionItem] = []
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
