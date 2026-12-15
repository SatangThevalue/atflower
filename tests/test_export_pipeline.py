"""Tests for per-version ONNX & Hailo HEF export specifications, .alls scripts, and manifests."""

from __future__ import annotations

from pathlib import Path

import yaml

from atflower.config import load_class_registry, load_models_config, load_pipeline_config
from atflower.export.hailo_kit import write_compile_all_hef_script, write_model_metadata_yaml
from atflower.export.hef_exporter import find_hailo_dfc_wheel, generate_alls_script
from atflower.export.onnx_exporter import build_onnx_export_kwargs


def test_per_version_onnx_and_alls_generation(repo_root: Path, tmp_path: Path) -> None:
    p_cfg = load_pipeline_config(repo_root / "configs" / "pipeline.yaml")
    m_cfg = load_models_config(repo_root / "configs" / "models.yaml")
    reg = load_class_registry(repo_root / "configs" / "classes.txt")

    entries = []
    for spec in m_cfg.enabled_models():
        onnx_kwargs = build_onnx_export_kwargs(p_cfg.export, spec)
        assert onnx_kwargs["dynamic"] is False
        assert onnx_kwargs["opset"] == 12
        assert onnx_kwargs["imgsz"] == 640
        assert onnx_kwargs["nms"] is False

        model_dir = tmp_path / spec.key
        alls_path = generate_alls_script(spec, p_cfg.export, model_dir)
        assert alls_path.exists()
        alls_text = alls_path.read_text(encoding="utf-8")
        if spec.key == "yolo26":
            assert "precision_mode=a8_w8" in alls_text

        meta_path = write_model_metadata_yaml(
            model_export_dir=model_dir,
            model_key=spec.key,
            display_name=spec.display_name,
            architecture=spec.architecture,
            hw_arch=p_cfg.export.target_hw_arch,
            imgsz=p_cfg.export.imgsz,
            registry=reg,
            best_count_conf=0.30,
            hailo_int8_conf=0.25,
        )
        meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
        assert meta["nc"] == 10
        assert meta["names"][0] == "1: marigold_good"
        assert meta["names"][1] == "2: marigold_bad"
        assert meta["names"][9] == "10: pansy_bad"
        assert meta["recommended_hailo_int8_conf"] == 0.25

        entries.append(
            {
                "model_key": spec.key,
                "onnx_path": str(model_dir / f"{spec.key}.onnx"),
                "alls_path": str(alls_path),
            }
        )

    script = write_compile_all_hef_script(
        exp_exports_dir=tmp_path,
        model_entries=entries,
        calib_dir=tmp_path / "hailo_calib",
        hw_arch="hailo8",
        imgsz=640,
    )
    text = script.read_text(encoding="utf-8")
    assert "yolov8" in text and "yolo11" in text and "yolo26" in text


def test_find_hailo_dfc_wheel(tmp_path: Path) -> None:
    wheels = tmp_path / "hailo_wheels"
    wheels.mkdir()
    assert find_hailo_dfc_wheel(wheels) is None

    w1 = wheels / "hailo_dataflow_compiler-3.30.0-py3-none-linux_x86_64.whl"
    w2 = wheels / "hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl"
    w1.write_bytes(b"w1")
    w2.write_bytes(b"w2")
    assert find_hailo_dfc_wheel(wheels) == w2
