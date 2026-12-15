"""Tests for privacy-guarded MLflow tracker, DVC leak blocker, and independent ON/OFF/AUTO toggles."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from atflower.config import DvcConfig, TrackingConfig
from atflower.tracking.dvc_helper import (
    configure_dvc_dagshub_auth,
    resolve_dvc_config,
    run_dvc_sync,
    validate_dvc_no_dataset_leak,
)
from atflower.tracking.mlflow_tracker import (
    ATFlowerMLflowTracker,
    is_safe_mlflow_artifact,
    resolve_mlflow_config,
)


def _load_hygiene_module(repo_root: Path):
    spec = importlib.util.spec_from_file_location(
        "check_repo_hygiene", repo_root / "scripts" / "check_repo_hygiene.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mlflow_privacy_artifact_filter_blocks_all_flower_photos_and_labels() -> None:
    # MUST ALLOW: pure statistical charts & JSON/CSV/YAML reports
    assert is_safe_mlflow_artifact(Path("diagnostics/01_class_balance_and_augment.png")) is True
    assert is_safe_mlflow_artifact(Path("diagnostics/02_anomaly_and_bbox_diagnostics.png")) is True
    assert is_safe_mlflow_artifact(Path("diagnostics/03_good_vs_bad_and_online_policy.png")) is True
    assert is_safe_mlflow_artifact(Path("reports/model_comparison.png")) is True
    assert is_safe_mlflow_artifact(Path("reports/comparison_summary.json")) is True
    assert is_safe_mlflow_artifact(Path("diagnostics/pretrain_health_report.json")) is True
    assert is_safe_mlflow_artifact(Path("runs/yolov8/results.csv")) is True

    # MUST BLOCK: real flower photos, preview grids, Ultralytics batch grids, labels, and archives!
    assert is_safe_mlflow_artifact(Path("diagnostics/augment_preview_grid.png")) is False
    assert is_safe_mlflow_artifact(Path("runs/yolov8/train_batch0.jpg")) is False
    assert is_safe_mlflow_artifact(Path("runs/yolov8/val_batch0_labels.jpg")) is False
    assert is_safe_mlflow_artifact(Path("data/prepared/images/train/flower1.jpg")) is False
    assert is_safe_mlflow_artifact(Path("data/prepared/labels/train/flower1.txt")) is False
    assert is_safe_mlflow_artifact(Path("data/prepared/hailo_calib/flower1.jpg")) is False
    assert is_safe_mlflow_artifact(Path("02_prepared/atflower_prepared_bundle.tar")) is False


def test_mlflow_and_dvc_independent_toggles_via_colab_env(monkeypatch, tmp_path: Path) -> None:
    for k in (
        "ENABLE_MLFLOW",
        "ATFLOWER_ENABLE_MLFLOW",
        "DAGSHUB_TOKEN",
        "MLFLOW_TRACKING_PASSWORD",
        "MLFLOW_TRACKING_URI",
        "ENABLE_DVC",
        "ATFLOWER_ENABLE_DVC",
        "DVC_AUTO_PUSH",
    ):
        monkeypatch.delenv(k, raising=False)

    t_cfg = TrackingConfig()
    d_cfg = DvcConfig()

    # 1. Default auto MLflow without token -> disabled cleanly; DVC default -> off
    r_mlf_auto = resolve_mlflow_config(t_cfg)
    assert r_mlf_auto.enabled is False
    r_dvc_off = resolve_dvc_config(d_cfg)
    assert r_dvc_off.enabled is False

    # 2. Setting DAGSHUB_TOKEN enables MLflow in 'auto' mode, while explicit 'off' overrides token!
    monkeypatch.setenv("DAGSHUB_TOKEN", "fake_dagshub_tok_12345")
    r_mlf_dagshub = resolve_mlflow_config(t_cfg, explicit_mode="auto")
    assert r_mlf_dagshub.enabled is True
    assert r_mlf_dagshub.is_remote_dagshub is True
    assert r_mlf_dagshub.tracking_uri == "https://dagshub.com/SatangThevalue/atflower.mlflow"

    r_mlf_forced_off = resolve_mlflow_config(t_cfg, explicit_mode="off")
    assert r_mlf_forced_off.enabled is False

    # 3. MLflow 'on' without token -> fail-safe local file store fallback
    monkeypatch.delenv("DAGSHUB_TOKEN", raising=False)
    r_mlf_local = resolve_mlflow_config(t_cfg, explicit_mode="on", local_fallback_dir=tmp_path / "mlruns")
    assert r_mlf_local.enabled is True
    assert r_mlf_local.tracking_uri is not None and r_mlf_local.tracking_uri.startswith("file://")

    # 4. DVC 'auto' follows ENABLE_DVC env var independently of MLflow
    monkeypatch.setenv("ENABLE_DVC", "true")
    monkeypatch.setenv("DVC_AUTO_PUSH", "true")
    r_dvc_auto = resolve_dvc_config(d_cfg, explicit_mode="auto")
    assert r_dvc_auto.enabled is True
    assert r_dvc_auto.auto_push is True
    assert resolve_dvc_config(d_cfg, explicit_mode="off").enabled is False


def test_dvc_repo_config_and_privacy_leak_blocker(repo_root: Path, tmp_path: Path) -> None:
    # 1. Real repository dvc.yaml & .dvc/config MUST pass zero-dataset-leak audit
    assert (repo_root / "dvc.yaml").exists()
    assert (repo_root / ".dvc" / "config").exists()
    assert (repo_root / ".dvcignore").exists()
    dvc_cfg_text = (repo_root / ".dvc" / "config").read_text(encoding="utf-8")
    assert "dagshub.com/SatangThevalue/atflower.dvc" in dvc_cfg_text
    assert "password" not in dvc_cfg_text.lower()
    assert validate_dvc_no_dataset_leak(repo_root) == []

    # 2. Simulated leak in dvc.yaml (data/processed or images/) MUST be caught & block run_dvc_sync!
    leaky_repo = tmp_path / "leaky_repo"
    leaky_repo.mkdir()
    (leaky_repo / "dvc.yaml").write_text(
        yaml.safe_dump({"stages": {"bad": {"cmd": "echo", "outs": ["data/prepared/images", "data/prepared/labels"]}}}),
        encoding="utf-8",
    )
    violations = validate_dvc_no_dataset_leak(leaky_repo)
    assert len(violations) == 2

    dvc_on = resolve_dvc_config(DvcConfig(), explicit_mode="on")
    with pytest.raises(RuntimeError, match="BLOCKED DVC operation"):
        run_dvc_sync(leaky_repo, dvc_on, action="push")

    # 3. Private DVC auth writes `.dvc/config.local` (never `.dvc/config`) and hygiene blocks it!
    dvc_with_tok = resolve_dvc_config(DvcConfig(), explicit_mode="on")
    object.__setattr__(dvc_with_tok, "token", "tok_test_abc")
    local_cfg = configure_dvc_dagshub_auth(leaky_repo, dvc_with_tok)
    assert local_cfg is not None and local_cfg.name == "config.local"

    hygiene = _load_hygiene_module(repo_root)
    bad_mlruns = tmp_path / "mlruns" / "0" / "meta.yaml"
    bad_mlruns.parent.mkdir(parents=True)
    bad_mlruns.write_text("id: 0\n", encoding="utf-8")
    bad_local = tmp_path / ".dvc" / "config.local"
    bad_local.parent.mkdir(parents=True)
    bad_local.write_text("password = secret\n", encoding="utf-8")
    h_violations = hygiene.check_repo_hygiene(tmp_path, explicit_files=[bad_mlruns, bad_local])
    joined = "\n".join(h_violations)
    assert "[FORBIDDEN_DIR] mlruns/" in joined
    assert "[SECRET_FILE] .dvc/config.local" in joined


def test_mlflow_tracker_noop_when_off_and_blocks_photos_when_on(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DAGSHUB_TOKEN", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    # Off mode is strictly No-Op
    tracker_off = ATFlowerMLflowTracker(
        tracking_cfg=TrackingConfig(),
        experiment_id="exp_off_test",
        explicit_mode="off",
    )
    assert tracker_off.enabled is False
    assert tracker_off.log_safe_artifact(tmp_path / "any.json") is False

    # Prepare mock diagnostic files (1 safe JSON, 1 safe chart, 1 FORBIDDEN photo preview grid)
    diag = tmp_path / "diagnostics"
    diag.mkdir()
    (diag / "pretrain_health_report.json").write_text('{"overall_status": "PASS"}', encoding="utf-8")
    (diag / "01_class_balance_and_augment.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (diag / "augment_preview_grid.png").write_bytes(b"\x89PNG\r\n\x1a\nFLOWER")

    # Even if mlflow is installed or not installed, log_safe_artifact MUST refuse augment_preview_grid.png
    tracker_on = ATFlowerMLflowTracker(
        tracking_cfg=TrackingConfig(),
        experiment_id="exp_on_test",
        explicit_mode="on",
        local_fallback_dir=tmp_path / "mlruns",
    )
    assert tracker_on.log_safe_artifact(diag / "augment_preview_grid.png") is False
    tracker_on.end_parent_run()


def test_mlflow_experiment_name_auto_resolution_priority(monkeypatch) -> None:
    for k in ("MLFLOW_EXPERIMENT_NAME", "CUSTOM_EXPERIMENT_ID", "ATFLOWER_EXPERIMENT_ID"):
        monkeypatch.delenv(k, raising=False)

    cfg_auto = TrackingConfig()
    assert cfg_auto.experiment_name == "auto"

    # 4. Fallback when nothing is set
    r4 = resolve_mlflow_config(cfg_auto, explicit_mode="off")
    assert r4.experiment_name == "ATFlower-MultiYOLO-EdibleFlowers"
    assert r4.experiment_name_source == "default_fallback"

    # 3. Active EXPERIMENT_ID used automatically when CUSTOM_EXPERIMENT_ID is empty
    r3 = resolve_mlflow_config(cfg_auto, explicit_mode="off", experiment_id="exp_20261215_205500_s_hailo10h_satang_7c5596")
    assert r3.experiment_name == "exp_20261215_205500_s_hailo10h_satang_7c5596"
    assert r3.experiment_name_source == "active_experiment_id"

    # 2. CUSTOM_EXPERIMENT_ID from Colab Env/Secrets takes precedence over auto experiment_id
    monkeypatch.setenv("CUSTOM_EXPERIMENT_ID", "atflower_edible_v1")
    r2 = resolve_mlflow_config(cfg_auto, explicit_mode="off", experiment_id="exp_other")
    assert r2.experiment_name == "atflower_edible_v1"
    assert r2.experiment_name_source == "env:CUSTOM_EXPERIMENT_ID"

    # 1. Explicit MLFLOW_EXPERIMENT_NAME overrides CUSTOM_EXPERIMENT_ID
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "CustomOverrideExp")
    r1 = resolve_mlflow_config(cfg_auto, explicit_mode="off", experiment_id="exp_other")
    assert r1.experiment_name == "CustomOverrideExp"
    assert r1.experiment_name_source == "env:MLFLOW_EXPERIMENT_NAME"

    # Static config name is respected when MLFLOW_EXPERIMENT_NAME is unset
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    cfg_static = TrackingConfig(experiment_name="MyStaticExp")
    r_static = resolve_mlflow_config(cfg_static, explicit_mode="off", experiment_id="exp_other")
    assert r_static.experiment_name == "MyStaticExp"
    assert r_static.experiment_name_source == "config:tracking.experiment_name"
