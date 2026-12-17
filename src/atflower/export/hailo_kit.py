"""
Unified Per-Version Export Orchestrator (`.onnx` + ARM64 `NCNN` + Hailo `.hef` + 1-File RPi 5 Bundle).

Produces a portable, self-contained export bundle per experiment:
  exports/<experiment_id>/
    ├── yolov8/  (.onnx, *_ncnn_model/, *_hailo10h.hef, *.alls, metadata.yaml, parity_report.json)
    ├── yolo11/  (.onnx, *_ncnn_model/, *_hailo10h.hef, *.alls, metadata.yaml, parity_report.json)
    ├── yolo26/  (.onnx, *_ncnn_model/, *_hailo10h.hef, *.alls, metadata.yaml, parity_report.json)
    ├── compile_all_hef.sh                      # 100% portable relative-path SCRIPT_DIR compiler script
    ├── deployment_manifest.json                # Full manifest + relative paths + calibrated conf
    └── atflower_rpi5_deploy_<exp_id>.zip       # User-agnostic 1-file zip (unpacks into <exp_id>/ under ~/atflower_device/models/)
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from atflower.config import (
    ClassRegistry,
    ModelsRegistryConfig,
    PipelineConfig,
    load_class_registry,
    resolve_project_path,
)
from atflower.export.hef_exporter import compile_model_to_hef
from atflower.export.onnx_exporter import export_model_to_ncnn, export_model_to_onnx
from atflower.logging_utils import get_logger
from atflower.naming import build_artifact_names, record_team_ledger
from atflower.training.drive_sync import ensure_data_yaml_path, stage_dataset_to_local_ssd, sync_directory

logger = get_logger(__name__)


def _load_evaluation_context(reports_exp_dir: Path) -> tuple[dict[str, dict[str, float]], str | None]:
    """Load per-model calibrated thresholds and the Stage 3 recommended winner key."""
    summary_path = reports_exp_dir / "comparison_summary.json"
    if not summary_path.exists():
        return {}, None
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        out: dict[str, dict[str, float]] = {}
        for m in data.get("models", []):
            out[m["model_key"]] = {
                "best_count_conf": float(m["counting"]["best_count_conf"]),
                "recommended_hailo_int8_conf": float(m["counting"]["recommended_hailo_int8_conf"]),
            }
        winner = data.get("recommended_winner")
        return out, str(winner) if winner else None
    except Exception:
        return {}, None


def select_stratified_parity_samples(test_images_dir: Path, limit: int = 5) -> list[Path]:
    """
    Pick up to `limit` test images distributed across distinct flower class prefixes
    (e.g. `1_marigold_good__...`, `3_dianthus_good__...`, `10_pansy_bad__...`)
    so ONNX parity testing covers multiple species rather than a single class.
    """
    if not test_images_dir.is_dir() or limit <= 0:
        return []
    all_imgs = sorted(
        p for p in test_images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not all_imgs:
        return []

    buckets: dict[str, list[Path]] = defaultdict(list)
    for img in all_imgs:
        prefix = img.stem.split("__", 1)[0] if "__" in img.stem else img.stem[:12]
        buckets[prefix].append(img)

    selected: list[Path] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < limit:
        added_any = False
        for k in keys:
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def write_model_metadata_yaml(
    model_export_dir: Path,
    model_key: str,
    display_name: str,
    architecture: str,
    hw_arch: str,
    imgsz: int,
    registry: ClassRegistry,
    best_count_conf: float,
    hailo_int8_conf: float,
) -> Path:
    """Write authoritative per-model `metadata.yaml` (strictly referencing `configs/classes.txt`)."""
    meta = {
        "model_key": model_key,
        "display_name": display_name,
        "architecture": architecture,
        "target_hw_arch": hw_arch,
        "imgsz": [imgsz, imgsz],
        "nc": registry.num_classes,
        "names": registry.as_yolo_names_dict(),
        "best_count_conf": round(best_count_conf, 4),
        "recommended_hailo_int8_conf": round(hailo_int8_conf, 4),
    }
    meta_path = model_export_dir / "metadata.yaml"
    meta_path.write_text(
        yaml.safe_dump(meta, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return meta_path


def write_compile_all_hef_script(
    exp_exports_dir: Path,
    model_entries: list[dict[str, Any]],
    hw_arch: str,
    imgsz: int,
    num_classes: int = 11,
) -> Path:
    """
    Write a 100% portable bash script (strictly relative to `SCRIPT_DIR`, zero `/content/` paths!)
    to compile all 3 `.onnx` models to Hailo `.hef` on any x86_64 Linux / WSL2 / Colab DFC host.
    """
    lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated by ATFlower — Portable Hailo .hef Compiler Script (YOLOv8, YOLO11, YOLO26)",
        "# Run inside your Hailo Dataflow Compiler v5.x (for Hailo-10H) x86_64 Linux / WSL2 / Colab venv.",
        "# Usage: bash compile_all_hef.sh [CALIB_DIR] [HW_ARCH] [REPO_ROOT]",
        "set -euo pipefail",
        "",
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
        'CALIB_DIR="${1:-${SCRIPT_DIR}/../../02_prepared_dataset/hailo_calib}"',
        f'HW_ARCH="${{2:-{hw_arch}}}"',
        'REPO_ROOT="${3:-$(pwd)}"',
        "",
        'COMPILER_PY="${SCRIPT_DIR}/edge_rpi5/compile_hef_dfc.py"',
        'if [[ ! -f "${COMPILER_PY}" ]]; then',
        '  COMPILER_PY="${REPO_ROOT}/edge_rpi5/compile_hef_dfc.py"',
        "fi",
        'if [[ ! -f "${COMPILER_PY}" ]]; then',
        '  echo "ERROR: Could not locate edge_rpi5/compile_hef_dfc.py. Pass REPO_ROOT as arg 3." >&2',
        "  exit 1",
        "fi",
        "",
    ]
    for entry in model_entries:
        k = entry["model_key"]
        onnx_name = Path(entry["onnx_path"]).name
        alls_name = Path(entry["alls_path"]).name
        hef_stem = Path(onnx_name).stem
        lines.extend(
            [
                f'echo "=== Compiling {k} -> {k}/{hef_stem}_${{HW_ARCH}}.hef (hw=${{HW_ARCH}}) ==="',
                'python3 "${COMPILER_PY}" \\',
                f'  --onnx "${{SCRIPT_DIR}}/{k}/{onnx_name}" \\',
                f'  --model-name "{k}" \\',
                '  --hw-arch "${HW_ARCH}" \\',
                '  --calib-dir "${CALIB_DIR}" \\',
                f'  --alls "${{SCRIPT_DIR}}/{k}/{alls_name}" \\',
                f'  --output-hef "${{SCRIPT_DIR}}/{k}/{hef_stem}_${{HW_ARCH}}.hef" \\',
                f"  --imgsz {imgsz} \\",
                f"  --classes {num_classes} \\",
                "  --save-har",
                "",
            ]
        )
    lines.append('echo "All YOLO versions compiled successfully!"')

    script_path = exp_exports_dir / "compile_all_hef.sh"
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return script_path


def _build_rpi5_quickstart_readme(
    exp_id: str,
    hw_arch: str,
    entries: list[dict[str, Any]],
    winner_key: str | None,
) -> str:
    winner_note = f"Stage 3 Winner: {winner_key}" if winner_key else "All exported YOLO versions included"
    lines = [
        f"ATFlower — Raspberry Pi 5 + AI HAT+ 2 ({hw_arch}) Deployment Bundle",
        f"Experiment ID : {exp_id}",
        f"Recommendation: {winner_note}",
        "Official Pi AI Docs: https://www.raspberrypi.com/documentation/computers/ai.html",
        "",
        "========================================================================",
        "1. UNPACK ON RASPBERRY PI 5 (USER-AGNOSTIC — NO USERNAME HARDCODED)",
        "========================================================================",
        "  mkdir -p ~/atflower_device/{models,config,logs}",
        f"  unzip -o atflower_rpi5_deploy_{exp_id}.zip -d ~/atflower_device/models/",
        "",
        "2. CLONE CODE & RUN 1-COMMAND SETUP (FIRST TIME ONLY)",
        "========================================================================",
        "  git clone https://github.com/SatangThevalue/atflower.git ~/atflower_device/app",
        "  cd ~/atflower_device/app",
        "  bash edge_rpi5/setup_rpi5.sh",
        "  bash edge_rpi5/health_check_rpi5.sh",
        "",
        "3. LAUNCH 7-INCH DSI TOUCHSCREEN KIOSK UI (800x480)",
        "========================================================================",
        "  bash edge_rpi5/launch_kiosk_7inch.sh",
        "  # Or enable automatic startup on power-on:",
        "  bash edge_rpi5/install_autostart_rpi5.sh",
        "",
        "4. LIGHTWEIGHT OPENCV HUD MODE (AUTO-SELECTS BEST MODEL: .hef -> NCNN -> ONNX)",
        "========================================================================",
        "  ~/atflower_device/app/.venv/bin/python edge_rpi5/flower_counter_rpi5.py \\",
        "      --auto-model ~/atflower_device/models --source 0 --fullscreen",
        "",
        "5. INCLUDED MODELS & CALIBRATED CONFIDENCE THRESHOLDS",
        "========================================================================",
    ]
    for e in entries:
        hef_label = Path(e["hef_path"]).name if e.get("hef_path") else f"({e.get('hef_status')})"
        ncnn_label = Path(e["ncnn_dir"]).name if e.get("ncnn_dir") else f"({e.get('ncnn_status')})"
        lines.append(
            f"  - {e['model_key']:6s} | best_conf={e['best_count_conf']:.2f} | "
            f"hailo_conf={e['recommended_hailo_int8_conf']:.2f} | "
            f"NCNN={ncnn_label} | HEF={hef_label}"
        )
    lines.append("")
    return "\n".join(lines)


def package_rpi5_deployment_bundle(
    exp_exports_dir: Path,
    exp_id: str,
    hw_arch: str,
    exported_entries: list[dict[str, Any]],
    repo_root: Path,
    bundle_models: str = "all",
    winner_key: str | None = None,
) -> Path:
    """
    Create a single user-agnostic `atflower_rpi5_deploy_<exp_id>.zip` where all files live under
    top-level `<exp_id>/`, so `unzip -o atflower_rpi5_deploy_*.zip -d ~/atflower_device/models/`
    unpacks cleanly without ever overwriting other teammates' or scales' models.
    """
    selected_entries = exported_entries
    if bundle_models == "winner_only" and winner_key:
        matched = [e for e in exported_entries if e["model_key"] == winner_key]
        if matched:
            selected_entries = matched

    zip_path = exp_exports_dir / f"atflower_rpi5_deploy_{exp_id}.zip"
    quickstart_text = _build_rpi5_quickstart_readme(exp_id, hw_arch, selected_entries, winner_key)
    quickstart_file = exp_exports_dir / "README_RPI5_QUICKSTART.txt"
    quickstart_file.write_text(quickstart_text, encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Per-model artifacts (yolov8/, yolo11/, yolo26/)
        for entry in selected_entries:
            mk = entry["model_key"]
            model_dir = exp_exports_dir / mk
            if not model_dir.is_dir():
                continue
            for file_path in sorted(model_dir.rglob("*")):
                if not file_path.is_file():
                    continue
                # Skip huge intermediate .har files inside the Pi 5 deployment zip
                if file_path.suffix.lower() == ".har":
                    continue
                arcname = f"{exp_id}/{mk}/{file_path.relative_to(model_dir).as_posix()}"
                zf.write(file_path, arcname)

        # 2. Top-level manifest, portable compile script, and quickstart
        for top_name in ("deployment_manifest.json", "compile_all_hef.sh", "README_RPI5_QUICKSTART.txt"):
            p = exp_exports_dir / top_name
            if p.is_file():
                zf.write(p, f"{exp_id}/{top_name}")

        # 3. Authoritative classes.txt + edge_rpi5 helper scripts
        classes_src = repo_root / "configs" / "classes.txt"
        if classes_src.is_file():
            zf.write(classes_src, f"{exp_id}/configs/classes.txt")

        edge_dir = repo_root / "edge_rpi5"
        if edge_dir.is_dir():
            for script_name in (
                "flower_counter_rpi5.py",
                "compile_hef_dfc.py",
                "setup_rpi5.sh",
                "launch_kiosk_7inch.sh",
                "install_autostart_rpi5.sh",
                "health_check_rpi5.sh",
            ):
                sp = edge_dir / script_name
                if sp.is_file():
                    zf.write(sp, f"{exp_id}/edge_rpi5/{script_name}")

    return zip_path


def export_all_versions(
    pipeline_cfg: PipelineConfig,
    models_cfg: ModelsRegistryConfig,
    prepared_dir: Path | None = None,
    runs_root: Path | None = None,
    exports_root: Path | None = None,
    reports_root: Path | None = None,
    wheels_dir: Path | None = None,
    local_staging_dir: Path | None = None,
    base_dir: Path | None = None,
    mlflow_tracker: Any | None = None,
) -> dict[str, Any]:
    """
    Export all trained YOLO versions (YOLOv8, YOLO11, YOLO26) to static `.onnx` + ARM64 `NCNN` +
    Hailo `.hef`, write portable `compile_all_hef.sh` & `deployment_manifest.json`, and package
    a single user-agnostic `atflower_rpi5_deploy_<exp_id>.zip`.
    """
    root = base_dir or Path.cwd()
    persistent_prepared = prepared_dir or resolve_project_path(pipeline_cfg.dataset.prepared_dir, root)
    resolved_prepared = persistent_prepared
    if local_staging_dir is not None:
        resolved_prepared = stage_dataset_to_local_ssd(persistent_prepared, local_staging_dir)
    resolved_classes = resolve_project_path(pipeline_cfg.dataset.classes_file, root)
    registry = load_class_registry(resolved_classes)

    exp_id = pipeline_cfg.project.experiment_id
    exp_runs_dir = (runs_root / exp_id) if runs_root else resolve_project_path(f"runs/{exp_id}", root)
    exp_exports_dir = (
        (exports_root / exp_id) if exports_root else resolve_project_path(f"exports/{exp_id}", root)
    )
    exp_reports_dir = (
        (reports_root / exp_id) if reports_root else resolve_project_path(f"reports/{exp_id}", root)
    )
    exp_exports_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = ensure_data_yaml_path(resolved_prepared)
    calib_dir = resolved_prepared / "hailo_calib"
    persistent_calib_dir = persistent_prepared / "hailo_calib"
    test_images = select_stratified_parity_samples(
        resolved_prepared / "images" / "test",
        limit=pipeline_cfg.export.parity_sample_images,
    )
    calibrated_map, winner_key = _load_evaluation_context(exp_reports_dir)

    exported_entries: list[dict[str, Any]] = []
    for spec in models_cfg.enabled_models():
        best_pt = exp_runs_dir / spec.key / "weights" / "best.pt"
        if not best_pt.exists():
            logger.warning("Skipping '%s' — missing trained weights at %s", spec.key, best_pt)
            continue

        model_out_dir = (
            (local_staging_dir / "exports" / exp_id / spec.key)
            if local_staging_dir is not None
            else (exp_exports_dir / spec.key)
        )
        persistent_model_out_dir = exp_exports_dir / spec.key
        model_out_dir.mkdir(parents=True, exist_ok=True)
        persistent_model_out_dir.mkdir(parents=True, exist_ok=True)
        artifact_names = build_artifact_names(
            project_name=pipeline_cfg.project.name,
            weights_filename=spec.weights,
            model_key=spec.key,
            experiment_id=exp_id,
            imgsz=pipeline_cfg.export.imgsz,
            hw_arch=pipeline_cfg.export.target_hw_arch,
        )

        cal = calibrated_map.get(spec.key, {})
        best_conf = float(cal.get("best_count_conf", 0.25))
        hailo_conf = float(
            cal.get(
                "recommended_hailo_int8_conf",
                round(max(0.05, best_conf + spec.hailo_export.int8_conf_offset), 4),
            )
        )

        logger.info("Exporting '%s' -> static ONNX (%s)...", spec.display_name, artifact_names.onnx)
        onnx_res = export_model_to_onnx(
            weights_pt=best_pt,
            output_dir=model_out_dir,
            export_cfg=pipeline_cfg.export,
            model_spec=spec,
            sample_images=test_images,
            output_filename=artifact_names.onnx,
        )

        ncnn_dirname = f"{Path(artifact_names.onnx).stem}_ncnn_model"
        logger.info("Exporting '%s' -> ARM64 NCNN (%s)...", spec.display_name, ncnn_dirname)
        ncnn_res = export_model_to_ncnn(
            weights_pt=best_pt,
            output_dir=model_out_dir,
            export_cfg=pipeline_cfg.export,
            model_spec=spec,
            output_dirname=ncnn_dirname,
        )

        logger.info("Compiling '%s' -> Hailo .hef (%s)...", spec.display_name, artifact_names.hef)
        hef_res = compile_model_to_hef(
            weights_pt=best_pt,
            onnx_path=onnx_res.onnx_path,
            data_yaml=data_yaml,
            calib_dir=calib_dir,
            output_dir=model_out_dir,
            export_cfg=pipeline_cfg.export,
            model_spec=spec,
            wheels_dir=wheels_dir,
            repo_root=root,
            hef_filename=artifact_names.hef,
            alls_filename=artifact_names.alls,
            num_classes=registry.num_classes,
            score_threshold=hailo_conf,
        )

        meta_path = write_model_metadata_yaml(
            model_export_dir=model_out_dir,
            model_key=spec.key,
            display_name=spec.display_name,
            architecture=spec.architecture,
            hw_arch=pipeline_cfg.export.target_hw_arch,
            imgsz=pipeline_cfg.export.imgsz,
            registry=registry,
            best_count_conf=best_conf,
            hailo_int8_conf=hailo_conf,
        )

        # Sync final clean artifacts from Local SSD back to Shared Drive 04_exports/
        if model_out_dir.resolve() != persistent_model_out_dir.resolve():
            sync_directory(model_out_dir, persistent_model_out_dir)

        final_onnx = persistent_model_out_dir / onnx_res.onnx_path.name
        final_hef = (persistent_model_out_dir / hef_res.hef_path.name) if hef_res.hef_path else None
        final_hailo_dir = (
            (persistent_model_out_dir / hef_res.hailo_model_dir.name) if hef_res.hailo_model_dir else None
        )
        final_ncnn_dir = (
            (persistent_model_out_dir / ncnn_res.ncnn_dir.name) if ncnn_res.ncnn_dir else None
        )
        final_alls = persistent_model_out_dir / hef_res.alls_path.name
        final_meta = persistent_model_out_dir / meta_path.name

        exported_entries.append(
            {
                "model_key": spec.key,
                "display_name": spec.display_name,
                "architecture": spec.architecture,
                "weights_pt": str(best_pt),
                "onnx_path": str(final_onnx),
                "onnx_size_mb": onnx_res.size_mb,
                "onnx_input_shape": onnx_res.input_shape,
                "onnx_output_shapes": onnx_res.output_shapes,
                "onnx_parity": onnx_res.parity_report,
                "ncnn_status": ncnn_res.status,
                "ncnn_dir": str(final_ncnn_dir) if final_ncnn_dir else None,
                "ncnn_size_mb": ncnn_res.size_mb,
                "ncnn_message": ncnn_res.message,
                "hef_status": hef_res.status,
                "hef_path": str(final_hef) if final_hef else None,
                "hailo_model_dir": str(final_hailo_dir) if final_hailo_dir else None,
                "hef_message": hef_res.message,
                "alls_path": str(final_alls),
                "metadata_yaml": str(final_meta),
                "relative_paths": {
                    "onnx": f"{spec.key}/{final_onnx.name}",
                    "ncnn_dir": f"{spec.key}/{final_ncnn_dir.name}" if final_ncnn_dir else None,
                    "hef": f"{spec.key}/{final_hef.name}" if final_hef else None,
                    "hailo_model_dir": f"{spec.key}/{final_hailo_dir.name}" if final_hailo_dir else None,
                    "alls": f"{spec.key}/{final_alls.name}",
                    "metadata_yaml": f"{spec.key}/{final_meta.name}",
                },
                "best_count_conf": best_conf,
                "recommended_hailo_int8_conf": hailo_conf,
                "notes": spec.hailo_export.notes,
            }
        )

    compile_script = write_compile_all_hef_script(
        exp_exports_dir=exp_exports_dir,
        model_entries=exported_entries,
        hw_arch=pipeline_cfg.export.target_hw_arch,
        imgsz=pipeline_cfg.export.imgsz,
        num_classes=registry.num_classes,
    )

    manifest: dict[str, Any] = {
        "experiment_id": exp_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_hw_arch": pipeline_cfg.export.target_hw_arch,
        "imgsz": pipeline_cfg.export.imgsz,
        "recommended_winner": winner_key,
        "authoritative_classes": registry.as_yolo_names_dict(),
        "calib_dir": str(persistent_calib_dir),
        "compile_all_hef_script": compile_script.name,
        "rpi5_bundle_zip": None,
        "models": exported_entries,
    }
    manifest_path = exp_exports_dir / "deployment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if pipeline_cfg.export.build_rpi5_bundle and exported_entries:
        logger.info("Packaging 1-file Raspberry Pi 5 deployment bundle (.zip)...")
        zip_path = package_rpi5_deployment_bundle(
            exp_exports_dir=exp_exports_dir,
            exp_id=exp_id,
            hw_arch=pipeline_cfg.export.target_hw_arch,
            exported_entries=exported_entries,
            repo_root=root,
            bundle_models=pipeline_cfg.export.rpi5_bundle_models,
            winner_key=winner_key,
        )
        manifest["rpi5_bundle_zip"] = str(zip_path)
        manifest["rpi5_bundle_size_mb"] = round(zip_path.stat().st_size / (1024 * 1024), 2)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("RPi 5 Deployment Bundle ready: %s (%.2f MB)", zip_path, manifest["rpi5_bundle_size_mb"])

    if runs_root is not None:
        hef_ok = sum(1 for e in exported_entries if e.get("hef_path"))
        ncnn_ok = sum(1 for e in exported_entries if e.get("ncnn_status") == "exported")
        record_team_ledger(
            runs_root=runs_root,
            experiment_id=exp_id,
            stage="export",
            status="completed",
            hw_arch=pipeline_cfg.export.target_hw_arch,
            notes=f"{len(exported_entries)} ONNX, {ncnn_ok} NCNN, {hef_ok} HEF",
        )
    if mlflow_tracker is not None and getattr(mlflow_tracker, "enabled", False):
        mlflow_tracker.log_export_stage(manifest, exports_dir=exp_exports_dir)
    return manifest
