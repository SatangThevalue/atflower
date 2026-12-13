"""
Per-Version Hailo `.hef` Compiler & Model-Script Generator (YOLOv8, YOLO11, YOLO26).

Execution strategy:
  1. Generates version-specific Hailo `.alls` optimization script (handling YOLO26's
     `a8_w8` attention matmul constraint + standard normalization for YOLOv8/YOLO11).
  2. Auto-detects Hailo DFC either already installed in the current Python environment,
     inside `export.hailo_dfc_venv`, or as a `hailo_dataflow_compiler-*.whl` inside
     `<DRIVE_ROOT>/99_tools/hailo_wheels/`.
  3. Compiles `.hef` cleanly inside an isolated venv (so DFC deps never break Colab PyTorch/Gradio):
     - Primary: Ultralytics native `YOLO(best_pt).export(format="hailo", name=hw_arch, ...)`
     - Fallback: `edge_rpi5/compile_hef_dfc.py` using `hailo_sdk_client.ClientRunner` + `.alls` + `hailo_calib/`.
  4. If no DFC wheel is available yet, gracefully writes ready-to-run shell commands so the
     pipeline never crashes and `.onnx` + `hailo_calib/` are ready immediately.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from atflower.config import ExportConfig, ModelSpec
from atflower.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class HefExportResult:
    model_key: str
    hw_arch: str
    status: str  # "compiled_ultralytics" | "compiled_dfc" | "pending_dfc_wheel" | "failed"
    hef_path: Path | None
    alls_path: Path
    message: str


def find_hailo_dfc_wheel(wheels_dir: Path | None) -> Path | None:
    """Locate the newest `hailo_dataflow_compiler-*.whl` inside `99_tools/hailo_wheels/`."""
    if wheels_dir is None or not wheels_dir.exists():
        return None
    matches = sorted(wheels_dir.glob("hailo_dataflow_compiler*.whl"))
    return matches[-1] if matches else None


def generate_alls_script(
    model_spec: ModelSpec,
    export_cfg: ExportConfig,
    output_dir: Path,
    alls_filename: str | None = None,
) -> Path:
    """Write a version-specific Hailo Model Optimization Script (`.alls`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# ATFlower Hailo Model Script for {model_spec.display_name} ({model_spec.architecture})",
        f"# Target HW Architecture: {export_cfg.target_hw_arch}",
        f"model_optimization_flavor(optimization_level={model_spec.hailo_export.optimization_level}, "
        f"compression_level={model_spec.hailo_export.compression_level})",
    ]
    lines.extend(model_spec.hailo_export.alls_extra_lines)
    alls_path = output_dir / (alls_filename or f"{model_spec.key}_{export_cfg.target_hw_arch}.alls")
    alls_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return alls_path


def _resolve_dfc_python(
    export_cfg: ExportConfig,
    wheels_dir: Path | None,
    repo_root: Path,
) -> tuple[Path | None, str]:
    """Return `(python_executable, source_note)` that has `hailo_sdk_client` available."""
    # 1. Check dedicated isolated DFC venv first
    venv_python = Path(export_cfg.hailo_dfc_venv) / "bin" / "python"
    if venv_python.exists() and _can_import_hailo(venv_python):
        return venv_python, f"isolated venv ({venv_python})"

    # 2. Check current Python environment
    if _can_import_hailo(Path(sys.executable)):
        return Path(sys.executable), "current python environment"

    # 3. Auto-bootstrap isolated venv if wheel exists in Shared Drive `99_tools/hailo_wheels/`
    wheel = find_hailo_dfc_wheel(wheels_dir)
    if wheel is not None:
        installer = repo_root / "scripts" / "install_hailo_dfc_venv.sh"
        if installer.exists():
            logger.info("Bootstrapping isolated Hailo DFC venv from %s...", wheel.name)
            res = subprocess.run(
                ["bash", str(installer), str(wheel), export_cfg.hailo_dfc_venv],
                capture_output=True,
                text=True,
            )
            logger.debug("Hailo DFC installer rc=%d stdout=%s", res.returncode, res.stdout[-400:])
            if res.returncode == 0 and venv_python.exists() and _can_import_hailo(venv_python):
                return venv_python, f"bootstrapped venv from {wheel.name}"
            return None, f"Failed bootstrapping Hailo DFC venv: {res.stderr[-500:]}"

    return None, (
        "Hailo Dataflow Compiler (hailo_sdk_client) not installed and no "
        "hailo_dataflow_compiler-*.whl found in 99_tools/hailo_wheels/."
    )


def _can_import_hailo(python_bin: Path) -> bool:
    try:
        res = subprocess.run(
            [str(python_bin), "-c", "import hailo_sdk_client"],
            capture_output=True,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def compile_model_to_hef(
    weights_pt: Path,
    onnx_path: Path,
    data_yaml: Path,
    calib_dir: Path,
    output_dir: Path,
    export_cfg: ExportConfig,
    model_spec: ModelSpec,
    wheels_dir: Path | None = None,
    repo_root: Path | None = None,
    hef_filename: str | None = None,
    alls_filename: str | None = None,
) -> HefExportResult:
    """Compile a single YOLO version (YOLOv8 / YOLO11 / YOLO26) to Hailo `.hef`."""
    root = repo_root or Path.cwd()
    alls_path = generate_alls_script(model_spec, export_cfg, output_dir, alls_filename=alls_filename)
    hw_arch = export_cfg.target_hw_arch
    target_hef = output_dir / (hef_filename or f"{model_spec.key}_{hw_arch}.hef")

    if not export_cfg.compile_hef:
        return HefExportResult(
            model_key=model_spec.key,
            hw_arch=hw_arch,
            status="pending_dfc_wheel",
            hef_path=None,
            alls_path=alls_path,
            message="export.compile_hef is false; generated .alls script for offline compilation.",
        )

    dfc_python, info = _resolve_dfc_python(export_cfg, wheels_dir, root)
    if dfc_python is None:
        return HefExportResult(
            model_key=model_spec.key,
            hw_arch=hw_arch,
            status="pending_dfc_wheel",
            hef_path=None,
            alls_path=alls_path,
            message=info,
        )

    backend = model_spec.hailo_export.backend

    # Primary: Ultralytics native `format="hailo"` (supports YOLOv8, YOLO11, YOLO26)
    if backend in ("ultralytics_first", "ultralytics_only"):
        py_snippet = (
            "from ultralytics import YOLO; "
            f"m = YOLO({str(weights_pt)!r}); "
            f"out = m.export(format='hailo', name={hw_arch!r}, imgsz={export_cfg.imgsz}, data={str(data_yaml)!r}); "
            "print('EXPORTED_HAILO_PATH::', out)"
        )
        res = subprocess.run([str(dfc_python), "-c", py_snippet], capture_output=True, text=True)
        if res.returncode == 0:
            found_hef = _locate_exported_hef(weights_pt.parent, res.stdout)
            if found_hef is not None and found_hef.exists():
                shutil.copy2(found_hef, target_hef)
                # Copy Ultralytics metadata.yaml alongside if present
                meta_yaml = found_hef.parent / "metadata.yaml"
                if meta_yaml.exists():
                    shutil.copy2(meta_yaml, output_dir / "ultralytics_hailo_metadata.yaml")
                return HefExportResult(
                    model_key=model_spec.key,
                    hw_arch=hw_arch,
                    status="compiled_ultralytics",
                    hef_path=target_hef,
                    alls_path=alls_path,
                    message=f"Compiled via Ultralytics format='hailo' ({info}).",
                )
        if backend == "ultralytics_only":
            return HefExportResult(
                model_key=model_spec.key,
                hw_arch=hw_arch,
                status="failed",
                hef_path=None,
                alls_path=alls_path,
                message=f"Ultralytics Hailo export failed: {res.stderr[-600:]}",
            )

    # Fallback / DFC-Direct: edge_rpi5/compile_hef_dfc.py using hailo_sdk_client.ClientRunner
    dfc_script = root / "edge_rpi5" / "compile_hef_dfc.py"
    if not dfc_script.exists():
        return HefExportResult(
            model_key=model_spec.key,
            hw_arch=hw_arch,
            status="failed",
            hef_path=None,
            alls_path=alls_path,
            message=f"Missing fallback DFC script at {dfc_script}",
        )

    cmd = [
        str(dfc_python),
        str(dfc_script),
        "--onnx",
        str(onnx_path),
        "--model-name",
        model_spec.key,
        "--hw-arch",
        hw_arch,
        "--calib-dir",
        str(calib_dir),
        "--alls",
        str(alls_path),
        "--output-hef",
        str(target_hef),
        "--imgsz",
        str(export_cfg.imgsz),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and target_hef.exists():
        return HefExportResult(
            model_key=model_spec.key,
            hw_arch=hw_arch,
            status="compiled_dfc",
            hef_path=target_hef,
            alls_path=alls_path,
            message=f"Compiled via Hailo DFC ClientRunner ({info}).",
        )

    return HefExportResult(
        model_key=model_spec.key,
        hw_arch=hw_arch,
        status="failed",
        hef_path=None,
        alls_path=alls_path,
        message=f"DFC compilation failed: {(res.stderr or res.stdout)[-600:]}",
    )


def _locate_exported_hef(search_root: Path, stdout: str) -> Path | None:
    for line in reversed(stdout.splitlines()):
        if "EXPORTED_HAILO_PATH::" in line:
            candidate = Path(line.split("EXPORTED_HAILO_PATH::", 1)[1].strip())
            if candidate.is_file() and candidate.suffix == ".hef":
                return candidate
            if candidate.is_dir():
                hefs = sorted(candidate.rglob("*.hef"))
                if hefs:
                    return hefs[-1]
    hefs = sorted(search_root.rglob("*.hef"))
    return hefs[-1] if hefs else None
