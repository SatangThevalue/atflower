"""Tests for per-version ONNX, NCNN, Hailo-10H HEF export specifications, .alls scripts, and RPi 5 zip bundles."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import yaml

from atflower.config import load_class_registry, load_models_config, load_pipeline_config
from atflower.export.hailo_kit import (
    package_rpi5_deployment_bundle,
    select_stratified_parity_samples,
    write_compile_all_hef_script,
    write_model_metadata_yaml,
)
from atflower.export.hef_exporter import (
    find_hailo_dfc_wheel,
    generate_alls_script,
    inspect_hailo_dfc_wheel,
)
from atflower.export.onnx_exporter import build_onnx_export_kwargs, compare_primary_outputs
from atflower.ui.hailo_runtime import decode_hailo_outputs


def test_per_version_onnx_alls_and_portable_compile_script(repo_root: Path, tmp_path: Path) -> None:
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
        alls_path = generate_alls_script(
            spec,
            p_cfg.export,
            model_dir,
            num_classes=reg.num_classes,
            score_threshold=0.25,
        )
        assert alls_path.exists()
        alls_text = alls_path.read_text(encoding="utf-8")
        if spec.key == "yolo26":
            assert "precision_mode=a8_w8" in alls_text
            assert "nms_postprocess" not in alls_text
        else:
            assert "nms_postprocess(" in alls_text
            assert "classes=11" in alls_text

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
        assert meta["nc"] == 11
        assert meta["names"][0] == "0: background"
        assert meta["names"][1] == "1: marigold_good"
        assert meta["names"][10] == "10: pansy_bad"
        assert meta["recommended_hailo_int8_conf"] == 0.25

        # Intentionally pass a Colab-like path in entries to prove compile_all_hef.sh strips it!
        entries.append(
            {
                "model_key": spec.key,
                "onnx_path": f"/content/drive/MyDrive/fake/{spec.key}/atflower_{spec.key}s_exp1_img640.onnx",
                "alls_path": f"/content/drive/MyDrive/fake/{spec.key}/atflower_{spec.key}s_exp1_hailo10h.alls",
                "best_count_conf": 0.30,
                "recommended_hailo_int8_conf": 0.25,
            }
        )

    script = write_compile_all_hef_script(
        exp_exports_dir=tmp_path,
        model_entries=entries,
        hw_arch="hailo10h",
        imgsz=640,
        num_classes=11,
    )
    text = script.read_text(encoding="utf-8")
    assert "SCRIPT_DIR=" in text
    assert "/content/" not in text
    assert "--classes 11" in text
    assert "yolov8" in text and "yolo11" in text and "yolo26" in text


def test_hailo_dfc_wheel_version_compatibility(tmp_path: Path) -> None:
    wheels = tmp_path / "hailo_wheels"
    wheels.mkdir()
    assert find_hailo_dfc_wheel(wheels, "hailo10h") is None

    w3 = wheels / "hailo_dataflow_compiler-3.31.0-py3-none-linux_x86_64.whl"
    w5 = wheels / "hailo_dataflow_compiler-5.1.1-py3-none-linux_x86_64.whl"
    w3.write_bytes(b"w3")
    w5.write_bytes(b"w5")

    # Hailo-10H strictly requires DFC v5.x (rejects v3.x)
    assert inspect_hailo_dfc_wheel(w5, "hailo10h").compatible is True
    assert inspect_hailo_dfc_wheel(w3, "hailo10h").compatible is False
    assert find_hailo_dfc_wheel(wheels, "hailo10h") == w5

    # Hailo-8/8L strictly requires DFC v3.x (rejects v5.x)
    assert inspect_hailo_dfc_wheel(w3, "hailo8").compatible is True
    assert inspect_hailo_dfc_wheel(w5, "hailo8").compatible is False
    assert find_hailo_dfc_wheel(wheels, "hailo8") == w3


def test_stratified_parity_sample_selection(tmp_path: Path) -> None:
    test_dir = tmp_path / "test_imgs"
    test_dir.mkdir()
    # Create 5 images of 10_pansy_bad (would dominate plain sorted()[:5]) + 1 each of 4 other classes
    for i in range(5):
        (test_dir / f"10_pansy_bad__img{i}.jpg").write_bytes(b"jpg")
    for cls_prefix in ("1_marigold_good", "3_dianthus_good", "5_beautiful_dianthus_good", "7_persian_violet_good"):
        (test_dir / f"{cls_prefix}__img0.jpg").write_bytes(b"jpg")

    picked = select_stratified_parity_samples(test_dir, limit=5)
    prefixes = {p.stem.split("__")[0] for p in picked}
    assert len(picked) == 5
    assert len(prefixes) == 5  # All 5 distinct flower classes represented!


def test_package_rpi5_deployment_bundle_user_agnostic(repo_root: Path, tmp_path: Path) -> None:
    exp_id = "exp_20261217_s_hailo10h"
    exp_dir = tmp_path / exp_id
    entries = []
    for k in ("yolov8", "yolo11", "yolo26"):
        mdir = exp_dir / k
        ncnn_dir = mdir / f"atflower_{k}s_{exp_id}_img640_ncnn_model"
        ncnn_dir.mkdir(parents=True)
        (mdir / f"atflower_{k}s_{exp_id}_img640.onnx").write_bytes(b"onnx")
        (mdir / f"atflower_{k}s_{exp_id}_img640_hailo10h.hef").write_bytes(b"hef")
        (mdir / f"atflower_{k}s_{exp_id}_img640_hailo10h.har").write_bytes(b"huge_har_should_skip")
        (mdir / "metadata.yaml").write_text("nc: 11\n", encoding="utf-8")
        (ncnn_dir / "model.ncnn.param").write_text("param\n", encoding="utf-8")
        (ncnn_dir / "model.ncnn.bin").write_bytes(b"bin")
        entries.append(
            {
                "model_key": k,
                "onnx_path": str(mdir / f"atflower_{k}s_{exp_id}_img640.onnx"),
                "alls_path": str(mdir / f"{k}.alls"),
                "ncnn_status": "exported",
                "ncnn_dir": str(ncnn_dir),
                "hef_status": "compiled_dfc",
                "hef_path": str(mdir / f"atflower_{k}s_{exp_id}_img640_hailo10h.hef"),
                "best_count_conf": 0.30,
                "recommended_hailo_int8_conf": 0.25,
            }
        )

    write_compile_all_hef_script(exp_dir, entries, hw_arch="hailo10h", imgsz=640, num_classes=11)
    (exp_dir / "deployment_manifest.json").write_text("{}", encoding="utf-8")

    zip_path = package_rpi5_deployment_bundle(
        exp_exports_dir=exp_dir,
        exp_id=exp_id,
        hw_arch="hailo10h",
        exported_entries=entries,
        repo_root=repo_root,
        bundle_models="all",
        winner_key="yolov8",
    )
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    # Every file sits cleanly under <exp_id>/ (user-agnostic unzip into ~/atflower_device/models/)
    assert all(n.startswith(f"{exp_id}/") for n in names)
    assert f"{exp_id}/README_RPI5_QUICKSTART.txt" in names
    assert f"{exp_id}/compile_all_hef.sh" in names
    assert f"{exp_id}/configs/classes.txt" in names
    assert f"{exp_id}/edge_rpi5/setup_rpi5.sh" in names
    assert f"{exp_id}/edge_rpi5/install_autostart_rpi5.sh" in names
    assert f"{exp_id}/edge_rpi5/health_check_rpi5.sh" in names
    assert f"{exp_id}/yolov8/atflower_yolov8s_{exp_id}_img640_hailo10h.hef" in names
    assert f"{exp_id}/yolo26/atflower_yolo26s_{exp_id}_img640_ncnn_model/model.ncnn.bin" in names
    # Intermediate .har must NOT bloat the Pi 5 zip
    assert not any(n.endswith(".har") for n in names)


def test_decode_hailo_outputs_formats() -> None:
    # 1. Hailo NMS-by-class format (normalized ymin, xmin, ymax, xmax, score)
    nms_out = [np.empty((0, 5), dtype=np.float32) for _ in range(11)]
    nms_out[1] = np.array([[0.1, 0.2, 0.5, 0.6, 0.88]], dtype=np.float32)
    dets = decode_hailo_outputs(
        outputs={"yolov8_nms": nms_out},
        orig_w=640,
        orig_h=640,
        input_size=640,
        scale=1.0,
        pad=(0, 0),
        conf_thr=0.25,
    )
    assert len(dets) == 1
    assert dets[0][0] == 1 and abs(dets[0][1] - 0.88) < 1e-4

    # 2. YOLO26 end-to-end (1, N, 6) format [x1, y1, x2, y2, score, cls]
    e2e = np.array([[[10.0, 20.0, 110.0, 120.0, 0.77, 9.0]]], dtype=np.float32)
    dets2 = decode_hailo_outputs(
        outputs={"yolo26_out": e2e},
        orig_w=640,
        orig_h=640,
        input_size=640,
        scale=1.0,
        pad=(0, 0),
        conf_thr=0.25,
    )
    assert len(dets2) == 1
    assert dets2[0][0] == 9 and abs(dets2[0][1] - 0.77) < 1e-4


def test_compare_primary_outputs_handles_yolo26_end2end_shapes() -> None:
    # Exact shape match (YOLOv8 / YOLO11)
    a = np.ones((1, 15, 10), dtype=np.float32)
    b = a + 0.005
    exact = compare_primary_outputs(a, b)
    assert exact is not None
    assert abs(exact[0] - 0.005) < 1e-5

    # End-to-end differing top-K cap (YOLO26 PyTorch 300 vs ONNX 1000)
    pt_e2e = np.zeros((1, 300, 6), dtype=np.float32)
    ort_e2e = np.zeros((1, 1000, 6), dtype=np.float32)
    pt_e2e[0, 0] = [10.0, 20.0, 100.0, 120.0, 0.92, 1.0]
    ort_e2e[0, 5] = [10.01, 20.0, 100.0, 120.0, 0.92, 1.0]
    e2e_cmp = compare_primary_outputs(pt_e2e, ort_e2e)
    assert e2e_cmp is not None
    assert abs(e2e_cmp[0] - 0.01) < 1e-4
