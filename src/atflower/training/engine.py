"""
Unified Multi-YOLO Training Engine (YOLOv8, YOLO11, YOLO26).

Features:
  - Strict dataset immutability check (`dataset_sha256` must match across all 3 models).
  - Fast local SSD staging on Colab while persisting checkpoints to Shared Google Drive.
  - Automatic idempotent skip (completed models) & Auto-Resume (`last.pt`) after Colab disconnects.
  - Explicit CUDA VRAM cleanup (`torch.cuda.empty_cache()` + `gc.collect()`) between versions.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from atflower.config import (
    ModelSpec,
    ModelsRegistryConfig,
    PipelineConfig,
    load_class_registry,
    resolve_project_path,
)
from atflower.logging_utils import get_logger
from atflower.naming import build_artifact_names, record_team_ledger
from atflower.training.drive_sync import (
    ensure_data_yaml_path,
    read_run_state,
    stage_dataset_to_local_ssd,
    sync_directory,
    sync_essential_checkpoints,
    write_run_state,
)

logger = get_logger(__name__)


@dataclass
class ModelTrainSummary:
    model_key: str
    display_name: str
    status: str
    best_weights: Path | None
    last_weights: Path | None
    run_dir: Path
    elapsed_seconds: float
    dataset_sha256: str


def _read_split_manifest(prepared_dir: Path) -> dict[str, Any]:
    manifest_path = prepared_dir / "split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing split_manifest.json in {prepared_dir}. Run `atflower prepare` first."
        )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _verify_data_yaml_matches_classes(data_yaml: Path, classes_file: Path) -> None:
    registry = load_class_registry(classes_file)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names") or {}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    expected = registry.as_yolo_names_dict()
    if {int(k): str(v) for k, v in names.items()} != expected:
        raise ValueError(
            f"data.yaml class names do not match authoritative {classes_file}!\n"
            f"Expected: {expected}\nFound:    {names}"
        )


def _resolve_device(device_cfg: str) -> str | int:
    if device_cfg != "auto":
        return device_cfg
    try:
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _clear_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _resolve_smart_batch(batch_cfg: int) -> int:
    """Resolve `batch=0` into a VRAM-aware optimal batch size (skipping slow AutoBatch probe)."""
    if batch_cfg != 0:
        return batch_cfg
    try:
        import torch

        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb >= 35:
                return 64
            if vram_gb >= 20:
                return 32
            return 16  # Optimal for Colab T4 15-16 GB
    except Exception:
        pass
    return 8


def _resolve_smart_cache(cache_cfg: str) -> str | bool:
    """Use fast RAM caching when >= 6 GB free memory is available; otherwise disk cache."""
    if cache_cfg == "none":
        return False
    if cache_cfg in ("ram", "disk"):
        return cache_cfg
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                avail_gb = int(line.split()[1]) / (1024 * 1024)
                return "ram" if avail_gb >= 6.0 else "disk"
    except Exception:
        pass
    return "disk"


def _resolve_smart_workers(workers_cfg: int) -> int:
    """Clamp DataLoader workers to host CPU count so Colab 2-vCPU doesn't thrash."""
    if workers_cfg <= 0:
        return 0
    cpu_n = os.cpu_count() or 2
    return min(workers_cfg, max(2, cpu_n))


def build_train_kwargs(
    pipeline_cfg: PipelineConfig,
    model_spec: ModelSpec,
    data_yaml: Path,
    project_dir: Path,
    run_name: str,
    auto_recommended_preset: str | None = None,
) -> dict[str, Any]:
    """Assemble identical Ultralytics training arguments for fair 3-version comparison."""
    t = pipeline_cfg.training
    preset_name, aug = t.resolved_augment(auto_recommended_preset=auto_recommended_preset)
    eff_batch = _resolve_smart_batch(t.batch)
    eff_cache = _resolve_smart_cache(t.cache)
    eff_workers = _resolve_smart_workers(t.workers)
    logger.info(
        "Resolved train settings for '%s': preset='%s', batch=%s, cache=%s, workers=%d, amp=%s (hsv_h=%.3f, hsv_s=%.2f)",
        model_spec.key,
        preset_name,
        eff_batch,
        eff_cache,
        eff_workers,
        t.amp,
        aug.hsv_h,
        aug.hsv_s,
    )
    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": t.imgsz,
        "epochs": t.epochs,
        "patience": t.patience,
        "batch": eff_batch,
        "workers": eff_workers,
        "cache": eff_cache,
        "amp": t.amp,
        "optimizer": t.optimizer,
        "lr0": t.lr0,
        "cos_lr": t.cos_lr,
        "seed": pipeline_cfg.project.seed,
        "deterministic": True,
        "save_period": t.save_period,
        "device": _resolve_device(t.device),
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "degrees": aug.degrees,
        "translate": aug.translate,
        "scale": aug.scale,
        "shear": aug.shear,
        "perspective": aug.perspective,
        "fliplr": aug.fliplr,
        "flipud": aug.flipud,
        "mosaic": aug.mosaic,
        "close_mosaic": aug.close_mosaic,
        "mixup": aug.mixup,
        "erasing": aug.erasing,
        "hsv_h": aug.hsv_h,
        "hsv_s": aug.hsv_s,
        "hsv_v": aug.hsv_v,
    }
    kwargs.update(model_spec.train_overrides)
    return kwargs


def train_all_versions(
    pipeline_cfg: PipelineConfig,
    models_cfg: ModelsRegistryConfig,
    prepared_dir: Path | None = None,
    runs_root: Path | None = None,
    local_staging_dir: Path | None = None,
    selected_keys: list[str] | None = None,
    epochs_override: int | None = None,
    force_retrain: bool = False,
    base_dir: Path | None = None,
    mlflow_tracker: Any | None = None,
) -> list[ModelTrainSummary]:
    """
    Train YOLOv8, YOLO11, and YOLO26 sequentially on the EXACT same prepared dataset.
    """
    from ultralytics import YOLO  # Lazy import so data/test tools work without GPU/torch

    from atflower.tracking.mlflow_tracker import disable_ultralytics_auto_mlflow

    # Always disable Ultralytics auto-MLflow so raw flower batch images never leak to DagsHub
    disable_ultralytics_auto_mlflow()

    resolved_prepared = prepared_dir or resolve_project_path(pipeline_cfg.dataset.prepared_dir, base_dir)
    resolved_classes = resolve_project_path(pipeline_cfg.dataset.classes_file, base_dir)
    manifest = _read_split_manifest(resolved_prepared)
    dataset_sha256 = str(manifest["dataset_sha256"])
    auto_recommended_preset = (manifest.get("auto_augmentation_decision") or {}).get(
        "recommended_online_preset"
    )

    data_yaml = resolved_prepared / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml in {resolved_prepared}. Run `atflower prepare` first.")
    _verify_data_yaml_matches_classes(data_yaml, resolved_classes)

    # Optional Colab fast local SSD staging
    active_dataset_dir = (
        stage_dataset_to_local_ssd(resolved_prepared, local_staging_dir)
        if local_staging_dir is not None
        else resolved_prepared
    )
    active_data_yaml = ensure_data_yaml_path(active_dataset_dir)

    exp_id = pipeline_cfg.project.experiment_id
    persistent_exp_dir = (
        (runs_root / exp_id)
        if runs_root is not None
        else resolve_project_path(f"runs/{exp_id}", base_dir)
    )
    persistent_exp_dir.mkdir(parents=True, exist_ok=True)

    # Enforce strict_dataset_hash_match across experiment runs
    exp_meta_file = persistent_exp_dir / "experiment_dataset_lock.json"
    if exp_meta_file.exists() and pipeline_cfg.project.strict_dataset_hash_match and not force_retrain:
        locked = json.loads(exp_meta_file.read_text(encoding="utf-8"))
        if locked.get("dataset_sha256") != dataset_sha256:
            raise RuntimeError(
                f"Dataset hash mismatch for experiment '{exp_id}'!\n"
                f"Locked sha256:  {locked.get('dataset_sha256')}\n"
                f"Current sha256: {dataset_sha256}\n"
                "Rule 3 prohibits mixing different dataset splits within the same experiment_id. "
                "Create a new experiment_id or pass --force-retrain."
            )
    else:
        exp_meta_file.write_text(
            json.dumps(
                {
                    "experiment_id": exp_id,
                    "dataset_sha256": dataset_sha256,
                    "classes_file": str(resolved_classes),
                    "seed": pipeline_cfg.project.seed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    models_to_run = models_cfg.enabled_models()
    if selected_keys:
        wanted = set(selected_keys)
        models_to_run = [m for m in models_to_run if m.key in wanted]
        if not models_to_run:
            raise ValueError(f"No enabled models matched keys={selected_keys}")

    summaries: list[ModelTrainSummary] = []

    for spec in models_to_run:
        persistent_model_dir = persistent_exp_dir / spec.key
        local_work_project = (
            (local_staging_dir / "runs" / exp_id)
            if local_staging_dir is not None
            else persistent_exp_dir
        )
        local_model_dir = local_work_project / spec.key

        prev_state = read_run_state(persistent_model_dir)
        best_pt = persistent_model_dir / "weights" / "best.pt"
        last_pt = persistent_model_dir / "weights" / "last.pt"

        if (
            not force_retrain
            and prev_state.get("status") == "completed"
            and prev_state.get("dataset_sha256") == dataset_sha256
            and best_pt.exists()
        ):
            logger.info("Skipping '%s' — already completed on identical dataset_sha256.", spec.key)
            summaries.append(
                ModelTrainSummary(
                    model_key=spec.key,
                    display_name=spec.display_name,
                    status="skipped_completed",
                    best_weights=best_pt,
                    last_weights=last_pt if last_pt.exists() else None,
                    run_dir=persistent_model_dir,
                    elapsed_seconds=0.0,
                    dataset_sha256=dataset_sha256,
                )
            )
            continue

        # Resume check after Colab disconnect
        can_resume = (
            not force_retrain
            and prev_state.get("status") == "running"
            and prev_state.get("dataset_sha256") == dataset_sha256
            and last_pt.exists()
        )
        if can_resume and local_model_dir != persistent_model_dir:
            sync_directory(persistent_model_dir, local_model_dir)

        start_ts = time.perf_counter()
        write_run_state(
            persistent_model_dir,
            {
                "model_key": spec.key,
                "display_name": spec.display_name,
                "weights_init": spec.weights,
                "status": "running",
                "dataset_sha256": dataset_sha256,
                "resumed": can_resume,
            },
        )

        logger.info(
            "Starting '%s' (%s) %s...",
            spec.display_name,
            spec.weights,
            "[RESUMING]" if can_resume else "[FRESH]",
        )
        kwargs = build_train_kwargs(
            pipeline_cfg=pipeline_cfg,
            model_spec=spec,
            data_yaml=active_data_yaml,
            project_dir=local_work_project,
            run_name=spec.key,
            auto_recommended_preset=auto_recommended_preset,
        )
        if epochs_override is not None:
            kwargs["epochs"] = epochs_override
        logger.debug("Ultralytics train kwargs for %s: %s", spec.key, kwargs)

        if mlflow_tracker is not None and getattr(mlflow_tracker, "enabled", False):
            mlflow_tracker.start_model_run(
                model_key=spec.key,
                display_name=spec.display_name,
                dataset_sha256=dataset_sha256,
                train_kwargs=kwargs,
            )

        if can_resume:
            resume_ckpt = local_model_dir / "weights" / "last.pt"
            model = YOLO(str(resume_ckpt))
            model.train(resume=True)
        else:
            model = YOLO(spec.weights)
            # Attach lightweight periodic Drive checkpoint sync & optional MLflow epoch logger
            sync_every = max(1, pipeline_cfg.training.sync_every_n_epochs)
            need_sync = local_model_dir.resolve() != persistent_model_dir.resolve()
            need_mlflow = mlflow_tracker is not None and getattr(mlflow_tracker, "enabled", False)
            if need_sync or need_mlflow:

                def _on_fit_epoch_end(
                    trainer: Any,
                    _src=local_model_dir,
                    _dst=persistent_model_dir,
                    _se=sync_every,
                    _do_sync=need_sync,
                    _mlf=mlflow_tracker if need_mlflow else None,
                ) -> None:
                    epoch_num = getattr(trainer, "epoch", 0) + 1
                    if _do_sync and epoch_num % _se == 0:
                        sync_essential_checkpoints(_src, _dst)
                    if _mlf is not None:
                        metrics_dict = getattr(trainer, "metrics", None)
                        if isinstance(metrics_dict, dict):
                            _mlf.log_metrics_safe(metrics_dict, step=epoch_num)

                model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

            model.train(**kwargs)

        elapsed = time.perf_counter() - start_ts

        # Final sync back to persistent Shared Drive folder
        sync_directory(local_model_dir, persistent_model_dir)
        if mlflow_tracker is not None and getattr(mlflow_tracker, "enabled", False):
            mlflow_tracker.end_model_run(model_dir=persistent_model_dir, elapsed_seconds=elapsed)

        final_best = persistent_model_dir / "weights" / "best.pt"
        final_last = persistent_model_dir / "weights" / "last.pt"
        artifact_names = build_artifact_names(
            project_name=pipeline_cfg.project.name,
            weights_filename=spec.weights,
            model_key=spec.key,
            experiment_id=exp_id,
            imgsz=pipeline_cfg.training.imgsz,
            hw_arch=pipeline_cfg.export.target_hw_arch,
        )
        canonical_best: Path | None = None
        if final_best.exists():
            canonical_best = persistent_model_dir / "weights" / artifact_names.best_pt
            shutil.copy2(final_best, canonical_best)
            logger.info("Saved auto-named weight: %s", canonical_best.name)

        write_run_state(
            persistent_model_dir,
            {
                "model_key": spec.key,
                "display_name": spec.display_name,
                "weights_init": spec.weights,
                "status": "completed",
                "dataset_sha256": dataset_sha256,
                "elapsed_seconds": round(elapsed, 2),
                "best_weights": str(final_best) if final_best.exists() else None,
                "canonical_best_weights": str(canonical_best) if canonical_best else None,
            },
        )
        record_team_ledger(
            runs_root=persistent_exp_dir.parent,
            experiment_id=exp_id,
            stage=f"train:{spec.key}",
            status="completed",
            hw_arch=pipeline_cfg.export.target_hw_arch,
            dataset_sha256=dataset_sha256,
            notes=canonical_best.name if canonical_best else "",
        )

        summaries.append(
            ModelTrainSummary(
                model_key=spec.key,
                display_name=spec.display_name,
                status="completed",
                best_weights=final_best if final_best.exists() else None,
                last_weights=final_last if final_last.exists() else None,
                run_dir=persistent_model_dir,
                elapsed_seconds=round(elapsed, 2),
                dataset_sha256=dataset_sha256,
            )
        )

        del model
        _clear_gpu_memory()

    return summaries
