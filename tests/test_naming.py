"""Tests for automatic experiment IDs, canonical artifact filenames, and multi-user team ledger."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from atflower.naming import (
    build_artifact_names,
    find_latest_experiment_id,
    generate_experiment_id,
    record_team_ledger,
    resolve_experiment_id,
    sanitize_slug,
)


def test_generate_experiment_id_and_canonical_names() -> None:
    dt = datetime(2026, 12, 13, 19, 45, 0, tzinfo=timezone.utc)
    exp_id = generate_experiment_id(
        model_scale="s",
        hw_arch="hailo8",
        dataset_sha256="415e99bd44c522deb72761d8",
        operator="Satang.User@gmail.com",
        now_utc=dt,
    )
    assert exp_id == "exp_20261213_194500_s_hailo8_satang_user_415e99"

    names = build_artifact_names(
        project_name="atflower",
        weights_filename="yolo26s.pt",
        model_key="yolo26",
        experiment_id=exp_id,
        imgsz=640,
        hw_arch="hailo8",
    )
    assert names.best_pt == f"atflower_yolo26s_{exp_id}_best.pt"
    assert names.onnx == f"atflower_yolo26s_{exp_id}_img640.onnx"
    assert names.hef == f"atflower_yolo26s_{exp_id}_img640_hailo8.hef"
    assert names.alls == f"atflower_yolo26s_{exp_id}_hailo8.alls"


def test_resolve_resume_latest_and_team_ledger(tmp_path: Path) -> None:
    runs = tmp_path / "03_runs"
    exp_done = runs / "exp_20261213_100000_s_hailo8_alice_111111"
    exp_wip = runs / "exp_20261213_110000_s_hailo8_bob_111111"

    for key in ("yolov8", "yolo11", "yolo26"):
        d = exp_done / key
        d.mkdir(parents=True)
        (d / "run_state.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")

    (exp_wip / "yolov8").mkdir(parents=True)
    (exp_wip / "yolov8" / "run_state.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")

    # resume_latest picks the incomplete experiment automatically
    resumed = resolve_experiment_id(mode="resume_latest", runs_root=runs)
    assert resumed == exp_wip.name

    # find_latest_experiment_id picks newest folder for Gradio UI
    assert find_latest_experiment_id(runs_root=runs) == exp_wip.name

    # Team ledger upserts cleanly without duplicates
    ledger = record_team_ledger(
        runs_root=runs,
        experiment_id=exp_wip.name,
        stage="prepare",
        status="ready",
        operator="bob",
        model_scale="s",
        hw_arch="hailo8",
        dataset_sha256="415e99bd44c5",
    )
    record_team_ledger(
        runs_root=runs,
        experiment_id=exp_wip.name,
        stage="evaluate",
        status="completed",
        winner_model="yolo26",
    )
    with ledger.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["operator"] == "bob"
    assert rows[0]["stage"] == "evaluate"
    assert rows[0]["winner_model"] == "yolo26"
    assert sanitize_slug("  ") == "team"


def test_get_colab_or_env_priority_and_detect_operator(monkeypatch) -> None:
    from atflower import naming

    monkeypatch.delenv("OPERATOR_NAME", raising=False)
    monkeypatch.delenv("ATFLOWER_OPERATOR", raising=False)
    monkeypatch.setattr(naming, "_try_colab_secret", lambda k: "secret_satang" if k == "OPERATOR_NAME" else None)

    # 1. Colab secret used when form & os.environ are empty
    val, src = naming.get_colab_or_env(("OPERATOR_NAME", "ATFLOWER_OPERATOR"))
    assert val == "secret_satang"
    assert src == "colab_secret:OPERATOR_NAME"
    assert naming.detect_operator_tag() == "secret_satang"

    # 2. os.environ overrides Colab secret
    monkeypatch.setenv("OPERATOR_NAME", "env_alice")
    val2, src2 = naming.get_colab_or_env(("OPERATOR_NAME", "ATFLOWER_OPERATOR"))
    assert val2 == "env_alice"
    assert src2 == "env:OPERATOR_NAME"
    assert naming.detect_operator_tag() == "env_alice"

    # 3. Explicit form value overrides os.environ and Colab secret
    val3, src3 = naming.get_colab_or_env(("OPERATOR_NAME",), explicit="form_bob")
    assert val3 == "form_bob"
    assert src3 == "form"
