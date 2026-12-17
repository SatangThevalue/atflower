"""Tests for authoritative configs/classes.txt, YAML configs, and Repo Hygiene Guardrail."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from atflower.config import (
    ExportConfig,
    load_class_registry,
    load_colab_drive_config,
    load_models_config,
    load_pipeline_config,
)


def _load_hygiene_module(repo_root: Path):
    spec = importlib.util.spec_from_file_location(
        "check_repo_hygiene", repo_root / "scripts" / "check_repo_hygiene.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_authoritative_classes_exact_order(repo_root: Path) -> None:
    reg = load_class_registry(repo_root / "configs" / "classes.txt")
    assert reg.num_classes == 11
    assert reg.id_to_name(0) == "0: background"
    assert reg.is_background_class(0) is True
    assert len(reg.active_class_ids) == 10
    assert reg.id_to_name(1) == "1: marigold_good"
    assert reg.id_to_name(2) == "2: marigold_bad"
    assert reg.id_to_name(9) == "9: pansy_good"
    assert reg.id_to_name(10) == "10: pansy_bad"

    # Remap checks: leading number == exact YOLO Master ID (0..10)
    assert reg.resolve_label("0: marigold_good") == 1
    assert reg.resolve_label("10: pansy_bad") == 10
    assert reg.is_good_class(1) is True
    assert reg.is_bad_class(2) is True
    assert reg.is_bad_class(10) is True
    assert reg.is_good_class(0) is False
    assert reg.is_bad_class(0) is False

    with pytest.raises(ValueError, match="Unknown class label"):
        reg.resolve_label("99: unknown_rose")


def test_configs_validate_cleanly(repo_root: Path) -> None:
    p_cfg = load_pipeline_config(repo_root / "configs" / "pipeline.yaml")
    m_cfg = load_models_config(repo_root / "configs" / "models.yaml")
    d_cfg = load_colab_drive_config(repo_root / "configs" / "colab_drive.yaml")

    assert p_cfg.export.dynamic is False
    assert p_cfg.export.imgsz == 640
    assert [m.key for m in m_cfg.enabled_models()] == ["yolov8", "yolo11", "yolo26"]
    assert d_cfg.drive.folders.raw_processed == "01_raw_processed"
    assert d_cfg.drive.folders.hailo_wheels == "99_tools/hailo_wheels"

    with pytest.raises(ValueError, match="static input shapes"):
        ExportConfig(dynamic=True)


def test_repo_hygiene_blocks_binaries_and_secrets(repo_root: Path, tmp_path: Path) -> None:
    hygiene = _load_hygiene_module(repo_root)

    # 1. Clean code file passes
    good_py = tmp_path / "hello.py"
    good_py.write_text("print('ok')\n", encoding="utf-8")
    assert hygiene.check_repo_hygiene(tmp_path, explicit_files=[good_py]) == []

    # 2. Binary weights, data dir, and secrets must fail
    bad_pt = tmp_path / "best.pt"
    bad_pt.write_bytes(b"fake-pt")
    bad_hef = tmp_path / "yolo26.hef"
    bad_hef.write_bytes(b"fake-hef")
    bad_data = tmp_path / "data" / "sample.txt"
    bad_data.parent.mkdir(parents=True)
    bad_data.write_text("oops", encoding="utf-8")
    bad_env = tmp_path / ".env"
    fake_token = "ghp_" + "x" * 28
    bad_env.write_text(f"TOKEN={fake_token}\n", encoding="utf-8")

    violations = hygiene.check_repo_hygiene(
        tmp_path, explicit_files=[bad_pt, bad_hef, bad_data, bad_env]
    )
    joined = "\n".join(violations)
    assert "[FORBIDDEN_EXT] best.pt" in joined
    assert "[FORBIDDEN_EXT] yolo26.hef" in joined
    assert "[FORBIDDEN_DIR] data/sample.txt" in joined
    assert "[SECRET_FILE] .env" in joined
    assert "[SECRET_TOKEN] .env" in joined


def test_logging_level_controls_debug_output(tmp_path: Path, capsys) -> None:
    import logging

    from atflower.logging_utils import get_logger, setup_logging

    log_file = tmp_path / "debug.log"
    try:
        # Default INFO level must NOT emit DEBUG noise to stdout, while file still captures DEBUG
        setup_logging(level="INFO", log_file=log_file)
        log = get_logger("atflower.test_mod")
        log.debug("hidden_debug_msg")
        log.info("visible_info_msg")
        captured = capsys.readouterr()
        assert "hidden_debug_msg" not in captured.out
        assert "visible_info_msg" in captured.out
        assert "hidden_debug_msg" in log_file.read_text(encoding="utf-8")

        # Switching to DEBUG emits DEBUG messages cleanly to stdout
        setup_logging(level="DEBUG")
        log.debug("now_visible_debug_msg")
        captured2 = capsys.readouterr()
        assert "now_visible_debug_msg" in captured2.out
    finally:
        logging.getLogger("atflower").handlers.clear()


def test_models_registry_with_scale(repo_root: Path) -> None:
    m_cfg = load_models_config(repo_root / "configs" / "models.yaml")
    nano = m_cfg.with_scale("n")
    assert [m.weights for m in nano.enabled_models()] == ["yolov8n.pt", "yolo11n.pt", "yolo26n.pt"]
    small = m_cfg.with_scale("s")
    assert [m.weights for m in small.enabled_models()] == ["yolov8s.pt", "yolo11s.pt", "yolo26s.pt"]
    medium = m_cfg.with_scale("m")
    assert [m.weights for m in medium.enabled_models()] == ["yolov8m.pt", "yolo11m.pt", "yolo26m.pt"]
    large = m_cfg.with_scale("l")
    assert [m.weights for m in large.enabled_models()] == ["yolov8l.pt", "yolo11l.pt", "yolo26l.pt"]


def test_all_notebook_atflower_imports_exist(repo_root: Path) -> None:
    """Ensure every `from atflower... import ...` in Colab notebooks resolves cleanly."""
    import ast
    import importlib
    import json

    nb_files = sorted((repo_root / "notebooks").glob("*.ipynb"))
    assert nb_files
    for nb_path in nb_files:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            lines = [ln for ln in cell.get("source", []) if not ln.lstrip().startswith(("!", "%"))]
            tree = ast.parse("".join(lines))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("atflower"):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        assert hasattr(mod, alias.name), (
                            f"{nb_path.name} cell[{idx}]: missing '{alias.name}' in '{node.module}'"
                        )
