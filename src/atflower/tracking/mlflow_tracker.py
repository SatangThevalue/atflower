"""
Privacy-Guarded MLflow Experiment Tracker for ATFlower (DagsHub + Fail-Safe Local Fallback).

STRICT DATA PRIVACY RULE (Zero Flower Photos & Zero Labels on DagsHub):
  - `is_safe_mlflow_artifact()` enforces a hard allowlist + denylist so flower photos,
    Label Studio `.txt` files, `augment_preview_grid.png`, `train_batch*.jpg`,
    `val_batch*.jpg`, `hailo_calib/`, and dataset `.tar` bundles can NEVER be uploaded.
  - Disables Ultralytics auto-MLflow (`settings.update({"mlflow": False})`) to prevent
    Ultralytics from uploading training batch images containing real flowers.
  - Supports independent 3-mode toggle (`auto` | `on` | `off`) configurable via Colab Env/Secrets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atflower.config import TrackingConfig
from atflower.logging_utils import get_logger
from atflower.naming import get_colab_or_env

logger = get_logger(__name__)

_FORBIDDEN_PATH_PARTS = {
    "images",
    "labels",
    "hailo_calib",
    "processed",
    "01_raw_processed",
    "02_prepared_dataset",
}

_FORBIDDEN_NAME_PREFIXES = (
    "augment_preview_grid",
    "train_batch",
    "val_batch",
)

_FORBIDDEN_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".txt",
    ".tar",
    ".zip",
    ".mp4",
    ".avi",
    ".mov",
}

_ALLOWED_STAT_PNG_PREFIXES = (
    "01_class_balance_and_augment",
    "02_anomaly_and_bbox_diagnostics",
    "03_good_vs_bad_and_online_policy",
    "model_comparison",
    "atflower_benchmark_",
    "results",
    "confusion_matrix",
    "pr_curve",
    "f1_curve",
    "p_curve",
    "r_curve",
)

_ALLOWED_DATA_EXTENSIONS = {".json", ".csv", ".yaml", ".yml"}


def is_safe_mlflow_artifact(path: Path) -> bool:
    """
    HARD PRIVACY GUARDRAIL: Return True ONLY for non-photo statistical charts, JSON/CSV/YAML
    reports, and manifests. Strictly blocks all flower images, label `.txt` files, preview grids,
    Ultralytics batch grids, and dataset archives.
    """
    p = Path(path)
    name_lower = p.name.lower()
    ext = p.suffix.lower()
    parts_lower = {part.lower() for part in p.parts}

    if ext in _FORBIDDEN_EXTENSIONS:
        return False
    if any(name_lower.startswith(pref) for pref in _FORBIDDEN_NAME_PREFIXES):
        return False
    if parts_lower & _FORBIDDEN_PATH_PARTS:
        # Still allow pure JSON/CSV reports inside diagnostics/ if explicitly outside images/labels
        if "diagnostics" not in parts_lower or ext not in _ALLOWED_DATA_EXTENSIONS:
            if not (ext == ".png" and any(name_lower.startswith(pref) for pref in _ALLOWED_STAT_PNG_PREFIXES)):
                return False

    if ext in _ALLOWED_DATA_EXTENSIONS:
        return True
    if ext == ".png" and any(name_lower.startswith(pref) for pref in _ALLOWED_STAT_PNG_PREFIXES):
        return True
    return False


def _parse_mode_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    v = raw.strip().lower()
    if v in ("off", "false", "0", "no", "disabled"):
        return "off"
    if v in ("on", "true", "1", "yes", "enabled"):
        return "on"
    if v == "auto":
        return "auto"
    return None


_MLFLOW_DEFAULT_EXP_FALLBACK = "ATFlower-MultiYOLO-EdibleFlowers"


def _resolve_experiment_name(
    tracking_cfg: TrackingConfig,
    experiment_id: str = "",
) -> tuple[str, str]:
    """
    Resolve DagsHub/MLflow Experiment Name with priority:
      1. Explicit `MLFLOW_EXPERIMENT_NAME` from OS env or Colab Secrets
      2. When `tracking_cfg.experiment_name == "auto"` (default):
         a) `CUSTOM_EXPERIMENT_ID` / `ATFLOWER_EXPERIMENT_ID` from OS env or Colab Secrets
         b) Active `experiment_id` of the current run (1:1 with `03_runs/<EXPERIMENT_ID>/`)
         c) Fallback `"ATFlower-MultiYOLO-EdibleFlowers"`
      3. Otherwise static `tracking_cfg.experiment_name` from `configs/pipeline.yaml`
    """
    env_mlf_name, env_mlf_src = get_colab_or_env(("MLFLOW_EXPERIMENT_NAME",))
    if env_mlf_name:
        return env_mlf_name, env_mlf_src

    cfg_name = (tracking_cfg.experiment_name or "").strip()
    if cfg_name and cfg_name.lower() != "auto":
        return cfg_name, "config:tracking.experiment_name"

    custom_exp, custom_src = get_colab_or_env(("CUSTOM_EXPERIMENT_ID", "ATFLOWER_EXPERIMENT_ID"))
    if custom_exp:
        return custom_exp, custom_src

    cleaned_id = (experiment_id or "").strip()
    if cleaned_id:
        return cleaned_id, "active_experiment_id"

    return _MLFLOW_DEFAULT_EXP_FALLBACK, "default_fallback"


@dataclass(frozen=True)
class ResolvedMLflowConfig:
    enabled: bool
    mode: str
    tracking_uri: str | None
    experiment_name: str
    username: str
    has_token: bool
    is_remote_dagshub: bool
    reason: str
    token: str = ""
    experiment_name_source: str = "default_fallback"


def resolve_mlflow_config(
    tracking_cfg: TrackingConfig,
    explicit_mode: str | None = None,
    local_fallback_dir: Path | None = None,
    experiment_id: str = "",
) -> ResolvedMLflowConfig:
    """Resolve MLflow activation, experiment name, and tracking URI from config + Colab Env/Secrets."""
    mode = _parse_mode_str(explicit_mode) or tracking_cfg.mlflow_mode
    if mode == "auto":
        env_mode_raw, _ = get_colab_or_env(("ENABLE_MLFLOW", "ATFLOWER_ENABLE_MLFLOW"))
        parsed_env = _parse_mode_str(env_mode_raw)
        if parsed_env in ("on", "off"):
            mode = parsed_env

    exp_name, exp_name_src = _resolve_experiment_name(tracking_cfg, experiment_id=experiment_id)
    username, _ = get_colab_or_env(
        ("DAGSHUB_USERNAME", "MLFLOW_TRACKING_USERNAME"),
        default=tracking_cfg.dagshub_repo_owner,
    )
    token, _ = get_colab_or_env(("DAGSHUB_TOKEN", "MLFLOW_TRACKING_PASSWORD"))
    explicit_uri, _ = get_colab_or_env(("MLFLOW_TRACKING_URI",))

    if mode == "off":
        return ResolvedMLflowConfig(
            enabled=False,
            mode="off",
            tracking_uri=None,
            experiment_name=exp_name,
            username=username,
            has_token=bool(token),
            is_remote_dagshub=False,
            reason="MLflow explicitly disabled (mode='off').",
            experiment_name_source=exp_name_src,
        )

    if explicit_uri:
        return ResolvedMLflowConfig(
            enabled=True,
            mode=mode,
            tracking_uri=explicit_uri,
            experiment_name=exp_name,
            username=username,
            has_token=bool(token),
            is_remote_dagshub="dagshub.com" in explicit_uri.lower(),
            reason=f"Using explicit MLFLOW_TRACKING_URI ({explicit_uri}).",
            token=token,
            experiment_name_source=exp_name_src,
        )

    if token:
        uri = f"https://dagshub.com/{tracking_cfg.dagshub_repo_owner}/{tracking_cfg.dagshub_repo_name}.mlflow"
        return ResolvedMLflowConfig(
            enabled=True,
            mode=mode,
            tracking_uri=uri,
            experiment_name=exp_name,
            username=username,
            has_token=True,
            is_remote_dagshub=True,
            reason=f"Auto-connected to DagsHub MLflow ({uri}).",
            token=token,
            experiment_name_source=exp_name_src,
        )

    # No remote URI or token
    if mode == "auto":
        return ResolvedMLflowConfig(
            enabled=False,
            mode="auto",
            tracking_uri=None,
            experiment_name=exp_name,
            username=username,
            has_token=False,
            is_remote_dagshub=False,
            reason="MLflow auto-skipped (no DAGSHUB_TOKEN / MLFLOW_TRACKING_URI in Colab Secrets or env).",
            experiment_name_source=exp_name_src,
        )

    # mode == "on" without token -> fail-safe local file store fallback
    if tracking_cfg.fallback_local_mlruns:
        fb_dir = (local_fallback_dir or (Path.cwd() / "mlruns")).resolve()
        fb_dir.mkdir(parents=True, exist_ok=True)
        return ResolvedMLflowConfig(
            enabled=True,
            mode="on",
            tracking_uri=fb_dir.as_uri(),
            experiment_name=exp_name,
            username=username,
            has_token=False,
            is_remote_dagshub=False,
            reason=f"MLflow local fallback store ({fb_dir}).",
            experiment_name_source=exp_name_src,
        )

    return ResolvedMLflowConfig(
        enabled=False,
        mode="on",
        tracking_uri=None,
        experiment_name=exp_name,
        username=username,
        has_token=False,
        is_remote_dagshub=False,
        reason="MLflow disabled: no token/URI and fallback_local_mlruns=False.",
        experiment_name_source=exp_name_src,
    )


def disable_ultralytics_auto_mlflow() -> None:
    """Disable Ultralytics built-in MLflow logger so it never uploads raw flower batch photos."""
    try:
        from ultralytics import settings as ul_settings

        if ul_settings.get("mlflow", False):
            ul_settings.update({"mlflow": False})
            logger.debug("Disabled Ultralytics auto-MLflow to enforce ATFlower privacy guardrails.")
    except Exception:
        pass


class ATFlowerMLflowTracker:
    """Fail-safe nested Parent-Child MLflow tracker (never crashes training on network errors)."""

    def __init__(
        self,
        tracking_cfg: TrackingConfig,
        experiment_id: str,
        operator: str = "",
        explicit_mode: str | None = None,
        local_fallback_dir: Path | None = None,
    ) -> None:
        self.tracking_cfg = tracking_cfg
        self.experiment_id = experiment_id
        self.operator = operator
        self.resolved = resolve_mlflow_config(
            tracking_cfg=tracking_cfg,
            explicit_mode=explicit_mode,
            local_fallback_dir=local_fallback_dir,
            experiment_id=experiment_id,
        )
        self._mlflow: Any = None
        self.parent_run_id: str | None = None
        self._active_child_run_id: str | None = None
        self.enabled = False

        if not self.resolved.enabled:
            logger.info("[MLflow] %s", self.resolved.reason)
            return

        try:
            import mlflow  # type: ignore[import-not-found]

            disable_ultralytics_auto_mlflow()
            if self.resolved.token:
                os.environ["MLFLOW_TRACKING_USERNAME"] = self.resolved.username
                os.environ["MLFLOW_TRACKING_PASSWORD"] = self.resolved.token
            mlflow.set_tracking_uri(self.resolved.tracking_uri)
            mlflow.set_experiment(self.resolved.experiment_name)
            self._mlflow = mlflow
            self.enabled = True
            logger.info("[MLflow] Active -> %s (experiment='%s')", self.resolved.tracking_uri, self.resolved.experiment_name)
        except Exception as exc:
            logger.warning("[MLflow] Disabled cleanly (%s). Training continues unaffected.", exc)
            self.enabled = False

    def ensure_parent_run(self, extra_tags: dict[str, str] | None = None) -> str | None:
        if not self.enabled or self._mlflow is None:
            return None
        if self.parent_run_id:
            return self.parent_run_id
        try:
            tags = {
                "atflower.experiment_id": self.experiment_id,
                "atflower.operator": self.operator or "unknown",
                "atflower.privacy_policy": "zero_images_zero_labels",
            }
            if extra_tags:
                tags.update({str(k): str(v) for k, v in extra_tags.items()})
            run = self._mlflow.start_run(run_name=self.experiment_id, tags=tags)
            self.parent_run_id = run.info.run_id
            return self.parent_run_id
        except Exception as exc:
            logger.warning("[MLflow] Could not start parent run (%s); continuing fail-safe.", exc)
            return None

    def end_parent_run(self) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            while self._mlflow.active_run() is not None:
                self._mlflow.end_run()
            self.parent_run_id = None
            self._active_child_run_id = None
        except Exception as exc:
            logger.warning("[MLflow] Could not close parent run cleanly: %s", exc)

    def log_params_safe(self, params: dict[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            clean = {str(k): str(v)[:250] for k, v in params.items() if v is not None}
            if clean:
                self._mlflow.log_params(clean)
        except Exception as exc:
            logger.debug("[MLflow] Ignored log_params error: %s", exc)

    def log_metrics_safe(self, metrics: dict[str, float | int], step: int | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            clean: dict[str, float] = {}
            for k, v in metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    safe_key = "".join(c if c.isalnum() or c in "_-./ " else "_" for c in str(k))
                    clean[safe_key] = float(v)
            if clean:
                self._mlflow.log_metrics(clean, step=step)
        except Exception as exc:
            logger.debug("[MLflow] Ignored log_metrics error: %s", exc)

    def log_safe_artifact(self, path: Path, artifact_subdir: str | None = None) -> bool:
        """Upload artifact ONLY if it passes `is_safe_mlflow_artifact()` (zero flower photos/labels)."""
        if not self.enabled or self._mlflow is None:
            return False
        p = Path(path)
        if not p.exists() or not p.is_file():
            return False
        if not is_safe_mlflow_artifact(p):
            logger.info("[MLflow Privacy Guard] Blocked upload of sensitive/media file: %s", p.name)
            return False
        try:
            self._mlflow.log_artifact(str(p), artifact_path=artifact_subdir)
            return True
        except Exception as exc:
            logger.debug("[MLflow] Ignored log_artifact error for %s: %s", p.name, exc)
            return False

    def log_prepare_stage(
        self,
        dataset_sha256: str,
        split_counts: dict[str, Any],
        auto_decision: dict[str, Any] | None,
        diagnostics_dir: Path | None,
        hw_arch: str = "hailo10h",
    ) -> None:
        if not self.enabled:
            return
        self.ensure_parent_run({"atflower.dataset_sha256": dataset_sha256, "atflower.hw_arch": hw_arch})
        params: dict[str, Any] = {
            "dataset_sha256": dataset_sha256,
            "target_hw_arch": hw_arch,
            "train_final": split_counts.get("train"),
            "val_images": split_counts.get("val"),
            "test_images": split_counts.get("test"),
        }
        if auto_decision:
            params["offline_aug_enabled"] = auto_decision.get("offline_enabled")
            params["offline_target_per_class"] = auto_decision.get("target_min_per_class")
            params["online_augment_preset"] = auto_decision.get("recommended_online_preset")
        self.log_params_safe(params)

        if diagnostics_dir and diagnostics_dir.is_dir():
            for fname in ("pretrain_health_report.json", "per_class_diagnostics.csv"):
                self.log_safe_artifact(diagnostics_dir / fname, "prepare_diagnostics")
            if self.tracking_cfg.log_non_photo_charts:
                # Strictly upload ONLY non-photo statistical charts (augment_preview_grid.png is blocked!)
                for png in sorted(diagnostics_dir.glob("*.png")):
                    self.log_safe_artifact(png, "prepare_diagnostics")

    def start_model_run(
        self,
        model_key: str,
        display_name: str,
        dataset_sha256: str,
        train_kwargs: dict[str, Any],
    ) -> str | None:
        if not self.enabled or self._mlflow is None:
            return None
        self.ensure_parent_run({"atflower.dataset_sha256": dataset_sha256})
        try:
            run = self._mlflow.start_run(
                run_name=f"{self.experiment_id}_{model_key}",
                nested=True,
                tags={
                    "atflower.model_key": model_key,
                    "atflower.display_name": display_name,
                    "atflower.dataset_sha256": dataset_sha256,
                },
            )
            self._active_child_run_id = run.info.run_id
            safe_params = {
                k: v
                for k, v in train_kwargs.items()
                if k in ("epochs", "imgsz", "batch", "seed", "hsv_h", "hsv_s", "hsv_v", "degrees", "mosaic", "mixup", "erasing", "amp", "cache")
            }
            safe_params["model_key"] = model_key
            safe_params["dataset_sha256"] = dataset_sha256
            self.log_params_safe(safe_params)
            return self._active_child_run_id
        except Exception as exc:
            logger.warning("[MLflow] Could not start child run for %s: %s", model_key, exc)
            return None

    def end_model_run(self, model_dir: Path | None = None, elapsed_seconds: float | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        try:
            if elapsed_seconds is not None:
                self.log_metrics_safe({"train_elapsed_seconds": round(elapsed_seconds, 2)})
            if model_dir and model_dir.is_dir():
                self.log_safe_artifact(model_dir / "results.csv", "training")
                if self.tracking_cfg.log_non_photo_charts:
                    for name in ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png", "F1_curve.png"):
                        self.log_safe_artifact(model_dir / name, "training")
            if self._active_child_run_id is not None:
                self._mlflow.end_run()
                self._active_child_run_id = None
        except Exception as exc:
            logger.debug("[MLflow] Could not finalize child run cleanly: %s", exc)

    def log_evaluation_stage(self, summary: dict[str, Any], reports_dir: Path | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        self.ensure_parent_run({"atflower.dataset_sha256": summary.get("dataset_sha256", "")})
        if summary.get("recommended_winner"):
            self.log_params_safe({"recommended_winner": summary["recommended_winner"]})
        for m in summary.get("models", []):
            mk = m["model_key"]
            det = m.get("detection", {})
            cnt = m.get("counting", {})
            bm = cnt.get("best_metrics", {})
            perf = m.get("performance", {})
            self.log_metrics_safe(
                {
                    f"eval.{mk}.map50": det.get("map50", 0.0),
                    f"eval.{mk}.map50_95": det.get("map50_95", 0.0),
                    f"eval.{mk}.count_mae": bm.get("mae", 0.0),
                    f"eval.{mk}.exact_match_pct": bm.get("exact_match_pct", 0.0),
                    f"eval.{mk}.within_1_pct": bm.get("within_tolerance_pct", 0.0),
                    f"eval.{mk}.best_count_conf": cnt.get("best_count_conf", 0.25),
                    f"eval.{mk}.hailo_int8_conf": cnt.get("recommended_hailo_int8_conf", 0.20),
                    f"eval.{mk}.pm_score": m.get("pm_score", 0.0),
                    f"eval.{mk}.avg_latency_ms": perf.get("avg_latency_ms", 0.0),
                }
            )
        if reports_dir and reports_dir.is_dir():
            for fname in ("comparison_summary.json", "model_comparison.csv", "model_comparison.png"):
                self.log_safe_artifact(reports_dir / fname, "evaluation")

    def log_export_stage(self, manifest: dict[str, Any], exports_dir: Path | None = None) -> None:
        if not self.enabled or self._mlflow is None:
            return
        self.ensure_parent_run()
        params: dict[str, Any] = {
            "export.target_hw_arch": manifest.get("target_hw_arch", "hailo10h"),
        }
        if manifest.get("rpi5_bundle_zip"):
            params["export.rpi5_bundle_zip"] = Path(str(manifest["rpi5_bundle_zip"])).name
        for m in manifest.get("models", []):
            mk = m.get("model_key", "unknown")
            parity = m.get("onnx_parity") or {}
            metrics: dict[str, float] = {}
            if "max_abs_diff" in parity:
                metrics[f"export.{mk}.onnx_max_abs_diff"] = float(parity["max_abs_diff"])
            if "mean_abs_diff" in parity:
                metrics[f"export.{mk}.onnx_mean_abs_diff"] = float(parity["mean_abs_diff"])
            if m.get("onnx_size_mb") is not None:
                metrics[f"export.{mk}.onnx_size_mb"] = float(m["onnx_size_mb"])
            if m.get("ncnn_size_mb"):
                metrics[f"export.{mk}.ncnn_size_mb"] = float(m["ncnn_size_mb"])
            if metrics:
                self.log_metrics_safe(metrics)
            params[f"export.{mk}.ncnn_status"] = str(m.get("ncnn_status", "unknown"))
            params[f"export.{mk}.hef_status"] = str(m.get("hef_status", "unknown"))
        self.log_params_safe(params)
        if exports_dir and exports_dir.is_dir():
            self.log_safe_artifact(exports_dir / "deployment_manifest.json", "export")
