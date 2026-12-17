"""
Per-Version Hailo `.hef` Compiler & Model-Script Generator (YOLOv8, YOLO11, YOLO26).

Execution strategy:
  1. Validates Hailo DFC wheel compatibility against `target_hw_arch`:
     - `hailo10h` / `hailo15h` / `hailo15l` (AI HAT+ 2) strictly require DFC **v5.x**.
     - `hailo8` / `hailo8l` strictly require DFC **v3.x**.
  2. Generates version-specific Hailo `.alls` optimization script:
     - `yolov8` / `yolo11`: normalization + `nms_postprocess(meta_arch=yolov8, ..., classes=11)`
     - `yolo26`: normalization + `quantization_param({*matmul*}, precision_mode=a8_w8)` (native NMS-free head)
  3. Compiles `.hef` inside an isolated Python 3.10–3.12 venv (provisioned via `uv` on Colab Python 3.13):
     - Primary: Ultralytics native `YOLO(best_pt).export(format="hailo", name=hw_arch, ...)`
       (preserves both standalone `.hef` AND the `*_hailo_model/` folder with Ultralytics `metadata.yaml`)
     - Fallback: `edge_rpi5/compile_hef_dfc.py` using `hailo_sdk_client.ClientRunner` + auto `end_node_names` + `.alls` + `hailo_calib/`.
  4. If no compatible DFC wheel is available yet, gracefully writes ready-to-run portable shell commands
     so the pipeline never crashes and `.onnx` + ARM64 `NCNN` + `hailo_calib/` are ready immediately.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from atflower.config import ExportConfig, ModelSpec
from atflower.logging_utils import get_logger

logger = get_logger(__name__)

_WHEEL_VERSION_RE = re.compile(r"hailo_dataflow_compiler-([0-9]+(?:\.[0-9]+)*)")


@dataclass(frozen=True)
class HailoWheelInspection:
    wheel_path: Path
    version: str
    major_version: int | None
    target_hw_arch: str
    compatible: bool
    reason: str


@dataclass(frozen=True)
class HefExportResult:
    model_key: str
    hw_arch: str
    status: str  # "compiled_ultralytics" | "compiled_dfc" | "pending_dfc_wheel" | "incompatible_dfc_wheel" | "failed"
    hef_path: Path | None
    alls_path: Path
    message: str
    hailo_model_dir: Path | None = None


def inspect_hailo_dfc_wheel(wheel_path: Path, target_hw_arch: str) -> HailoWheelInspection:
    """Validate whether a Hailo DFC `.whl` major version matches the target chip architecture."""
    name = wheel_path.name
    m = _WHEEL_VERSION_RE.search(name)
    if not m:
        return HailoWheelInspection(
            wheel_path=wheel_path,
            version="unknown",
            major_version=None,
            target_hw_arch=target_hw_arch,
            compatible=True,
            reason=f"Could not parse DFC version from '{name}'; proceeding with caution.",
        )

    version = m.group(1)
    major = int(version.split(".", 1)[0])
    arch_low = target_hw_arch.lower()

    if arch_low.startswith(("hailo10", "hailo15")):
        if major >= 5:
            return HailoWheelInspection(
                wheel_path=wheel_path,
                version=version,
                major_version=major,
                target_hw_arch=target_hw_arch,
                compatible=True,
                reason=f"Compatible DFC v{version} wheel for {target_hw_arch} (requires DFC v5.x).",
            )
        return HailoWheelInspection(
            wheel_path=wheel_path,
            version=version,
            major_version=major,
            target_hw_arch=target_hw_arch,
            compatible=False,
            reason=(
                f"Incompatible DFC wheel '{name}' (v{version}) for '{target_hw_arch}'! "
                "Raspberry Pi AI HAT+ 2 (Hailo-10H) strictly requires Hailo DFC v5.x "
                "(matching `hailortcli --version` on Pi 5), NOT DFC v3.x (Hailo-8/8L)."
            ),
        )

    if arch_low.startswith("hailo8"):
        if major < 5:
            return HailoWheelInspection(
                wheel_path=wheel_path,
                version=version,
                major_version=major,
                target_hw_arch=target_hw_arch,
                compatible=True,
                reason=f"Compatible DFC v{version} wheel for {target_hw_arch} (requires DFC v3.x).",
            )
        return HailoWheelInspection(
            wheel_path=wheel_path,
            version=version,
            major_version=major,
            target_hw_arch=target_hw_arch,
            compatible=False,
            reason=(
                f"Incompatible DFC wheel '{name}' (v{version}) for '{target_hw_arch}'! "
                "Hailo-8 / Hailo-8L requires Hailo DFC v3.x (not v5.x)."
            ),
        )

    return HailoWheelInspection(
        wheel_path=wheel_path,
        version=version,
        major_version=major,
        target_hw_arch=target_hw_arch,
        compatible=True,
        reason=f"DFC v{version} selected for {target_hw_arch}.",
    )


def find_hailo_dfc_wheel(
    wheels_dir: Path | None,
    target_hw_arch: str | None = None,
) -> Path | None:
    """Locate the newest (and preferably arch-compatible) `hailo_dataflow_compiler-*.whl`."""
    if wheels_dir is None or not wheels_dir.exists():
        return None
    matches = sorted(wheels_dir.glob("hailo_dataflow_compiler*.whl"))
    if not matches:
        return None
    if target_hw_arch:
        compatible = [w for w in matches if inspect_hailo_dfc_wheel(w, target_hw_arch).compatible]
        if compatible:
            return compatible[-1]
    return matches[-1]


def generate_alls_script(
    model_spec: ModelSpec,
    export_cfg: ExportConfig,
    output_dir: Path,
    alls_filename: str | None = None,
    num_classes: int = 11,
    score_threshold: float = 0.20,
    nms_iou_threshold: float = 0.50,
) -> Path:
    """Write a version-specific Hailo Model Optimization Script (`.alls`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# ATFlower Hailo Model Script for {model_spec.display_name} ({model_spec.architecture})",
        f"# Target HW Architecture: {export_cfg.target_hw_arch} | Authoritative nc={num_classes}",
        f"model_optimization_flavor(optimization_level={model_spec.hailo_export.optimization_level}, "
        f"compression_level={model_spec.hailo_export.compression_level})",
    ]
    lines.extend(model_spec.hailo_export.alls_extra_lines)

    # YOLOv8 & YOLO11 use anchor-free heads needing HailoRT NMS post-processing in DFC fallback;
    # YOLO26 uses a native end-to-end NMS-free head (no DFL / no NMS postprocess layer).
    is_nms_free = model_spec.family.lower() == "yolo26" or "nms_free" in model_spec.architecture.lower()
    has_nms_line = any("nms_postprocess" in line for line in lines)
    if not is_nms_free and not has_nms_line:
        lines.append(
            f"nms_postprocess(meta_arch=yolov8, engine=cpu, "
            f"image_dims=[{export_cfg.imgsz}, {export_cfg.imgsz}], "
            f"classes={num_classes}, "
            f"score_threshold={round(max(0.05, score_threshold), 3)}, "
            f"nms_iou_threshold={round(nms_iou_threshold, 2)})"
        )

    alls_path = output_dir / (alls_filename or f"{model_spec.key}_{export_cfg.target_hw_arch}.alls")
    alls_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return alls_path


def _resolve_dfc_python(
    export_cfg: ExportConfig,
    wheels_dir: Path | None,
    repo_root: Path,
) -> tuple[Path | None, str, str]:
    """
    Return `(python_executable, source_note, failure_status)`.
    `failure_status` is `"pending_dfc_wheel"` | `"incompatible_dfc_wheel"` | `"failed"`.
    """
    # 1. Check dedicated isolated DFC venv first
    venv_python = Path(export_cfg.hailo_dfc_venv) / "bin" / "python"
    if venv_python.exists() and _can_import_hailo(venv_python):
        return venv_python, f"isolated venv ({venv_python})", "ok"

    # 2. Check current Python environment
    if _can_import_hailo(Path(sys.executable)):
        return Path(sys.executable), "current python environment", "ok"

    # 3. Auto-bootstrap isolated venv if wheel exists in Shared Drive `99_tools/hailo_wheels/`
    wheel = find_hailo_dfc_wheel(wheels_dir, target_hw_arch=export_cfg.target_hw_arch)
    if wheel is not None:
        inspection = inspect_hailo_dfc_wheel(wheel, export_cfg.target_hw_arch)
        if not inspection.compatible:
            logger.error("[Hailo DFC] %s", inspection.reason)
            return None, inspection.reason, "incompatible_dfc_wheel"

        installer = repo_root / "scripts" / "install_hailo_dfc_venv.sh"
        if installer.exists():
            logger.info(
                "Bootstrapping isolated Hailo DFC venv (Python 3.10–3.12 via uv) from %s...",
                wheel.name,
            )
            res = subprocess.run(
                ["bash", str(installer), str(wheel), export_cfg.hailo_dfc_venv, export_cfg.target_hw_arch],
                capture_output=True,
                text=True,
            )
            logger.debug("Hailo DFC installer rc=%d stdout=%s", res.returncode, res.stdout[-400:])
            if res.returncode == 0 and venv_python.exists() and _can_import_hailo(venv_python):
                return venv_python, f"bootstrapped venv from {wheel.name}", "ok"
            return None, f"Failed bootstrapping Hailo DFC venv: {(res.stderr or res.stdout)[-600:]}", "failed"

    expected_ver = "5.x" if export_cfg.target_hw_arch.startswith(("hailo10", "hailo15")) else "3.x"
    return (
        None,
        (
            f"Hailo Dataflow Compiler (hailo_sdk_client) not installed and no "
            f"hailo_dataflow_compiler-{expected_ver}-*.whl found in 99_tools/hailo_wheels/. "
            "Use ARM64 NCNN (_ncnn_model/) on Pi 5 today, then upload DFC v5.x wheel in Cell 8.0 to compile .hef."
        ),
        "pending_dfc_wheel",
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
    num_classes: int = 11,
    score_threshold: float = 0.20,
) -> HefExportResult:
    """Compile a single YOLO version (YOLOv8 / YOLO11 / YOLO26) to Hailo `.hef`."""
    root = repo_root or Path.cwd()
    alls_path = generate_alls_script(
        model_spec=model_spec,
        export_cfg=export_cfg,
        output_dir=output_dir,
        alls_filename=alls_filename,
        num_classes=num_classes,
        score_threshold=score_threshold,
    )
    hw_arch = export_cfg.target_hw_arch
    target_hef = output_dir / (hef_filename or f"{model_spec.key}_{hw_arch}.hef")
    target_hailo_dir = output_dir / f"{target_hef.stem}_hailo_model"

    if not export_cfg.compile_hef:
        return HefExportResult(
            model_key=model_spec.key,
            hw_arch=hw_arch,
            status="pending_dfc_wheel",
            hef_path=None,
            alls_path=alls_path,
            message="export.compile_hef is false; generated .alls script for offline compilation.",
        )

    dfc_python, info, fail_status = _resolve_dfc_python(export_cfg, wheels_dir, root)
    if dfc_python is None:
        return HefExportResult(
            model_key=model_spec.key,
            hw_arch=hw_arch,
            status=fail_status,
            hef_path=None,
            alls_path=alls_path,
            message=info,
        )

    backend = model_spec.hailo_export.backend

    # Primary: Ultralytics native `format="hailo"` (supports YOLOv8, YOLO11, YOLO26 on Hailo-10H)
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
                # Preserve full Ultralytics `*_hailo_model/` directory (`.hef` + Ultralytics `metadata.yaml`)
                saved_hailo_dir: Path | None = None
                if found_hef.parent.is_dir() and (found_hef.parent / "metadata.yaml").exists():
                    if target_hailo_dir.exists():
                        shutil.rmtree(target_hailo_dir)
                    shutil.copytree(found_hef.parent, target_hailo_dir)
                    shutil.copy2(found_hef.parent / "metadata.yaml", output_dir / "ultralytics_hailo_metadata.yaml")
                    saved_hailo_dir = target_hailo_dir
                return HefExportResult(
                    model_key=model_spec.key,
                    hw_arch=hw_arch,
                    status="compiled_ultralytics",
                    hef_path=target_hef,
                    alls_path=alls_path,
                    message=f"Compiled via Ultralytics format='hailo' ({info}).",
                    hailo_model_dir=saved_hailo_dir,
                )
        if backend == "ultralytics_only":
            return HefExportResult(
                model_key=model_spec.key,
                hw_arch=hw_arch,
                status="failed",
                hef_path=None,
                alls_path=alls_path,
                message=f"Ultralytics Hailo export failed: {(res.stderr or res.stdout)[-600:]}",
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
        "--classes",
        str(num_classes),
        "--save-har",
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
