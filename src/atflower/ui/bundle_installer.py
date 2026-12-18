"""
Safe In-UI Model Bundle (.zip) Installer, Bundle Deleter & LAN Device Telemetry for Raspberry Pi 5.

Designed so operators/technicians can update models, delete old bundles to free MicroSD space,
and monitor Raspberry Pi 5 + AI HAT+ 2 health directly from any browser on the local LAN
(`http://<pi5-ip>:7860`) without SSH or terminal commands.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from atflower.logging_utils import get_logger
from atflower.ui.hailo_runtime import has_hailo_device

logger = get_logger(__name__)

_SAFE_BUNDLE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_ALLOWED_EXTS = {
    ".onnx",
    ".hef",
    ".pt",
    ".param",
    ".bin",
    ".alls",
    ".yaml",
    ".yml",
    ".json",
    ".txt",
    ".csv",
    ".sh",
    ".py",
}
_MODEL_DIR_KEYS = {"yolov8", "yolo11", "yolo26"}


@dataclass(frozen=True)
class InstalledBundleInfo:
    bundle_name: str
    path: Path
    size_mb: float
    hef_count: int
    ncnn_count: int
    onnx_count: int
    pt_count: int


@dataclass(frozen=True)
class BundleInstallResult:
    success: bool
    bundle_name: str
    installed_dir: Path | None
    size_mb: float
    hef_count: int
    ncnn_count: int
    onnx_count: int
    pt_count: int
    message: str


@dataclass(frozen=True)
class BundleDeleteResult:
    success: bool
    bundle_name: str
    freed_mb: float
    message: str


def sanitize_bundle_name(raw_name: str) -> str:
    """Sanitize a bundle folder or zip stem into a safe single-segment directory name."""
    name = (raw_name or "").strip()
    for prefix in ("atflower_rpi5_deploy_", "atflower_deploy_"):
        if name.lower().startswith(prefix):
            name = name[len(prefix) :]
    cleaned = _SAFE_BUNDLE_RE.sub("_", name).strip("._-")
    return cleaned[:64] or "uploaded_bundle"


def _count_bundle_models(root: Path) -> tuple[int, int, int, int]:
    hef_n = sum(1 for p in root.rglob("*.hef") if p.is_file())
    ncnn_n = sum(1 for p in root.rglob("*_ncnn_model") if p.is_dir())
    onnx_n = sum(1 for p in root.rglob("*.onnx") if p.is_file())
    pt_n = sum(1 for p in root.rglob("*.pt") if p.is_file())
    return hef_n, ncnn_n, onnx_n, pt_n


def _dir_size_mb(root: Path) -> float:
    total_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total_bytes / (1024 * 1024), 2)


def list_installed_bundles(models_root: Path | None) -> list[InstalledBundleInfo]:
    """List installed model bundle directories directly under `models_root` (`~/atflower_device/models/`)."""
    if models_root is None or not models_root.is_dir():
        return []

    bundles: list[InstalledBundleInfo] = []
    for child in sorted(models_root.iterdir()):
        if not child.is_dir() or child.name.startswith((".", "_")):
            continue
        hef_n, ncnn_n, onnx_n, pt_n = _count_bundle_models(child)
        if hef_n + ncnn_n + onnx_n + pt_n == 0 and not (child / "deployment_manifest.json").is_file():
            continue
        bundles.append(
            InstalledBundleInfo(
                bundle_name=child.name,
                path=child,
                size_mb=_dir_size_mb(child),
                hef_count=hef_n,
                ncnn_count=ncnn_n,
                onnx_count=onnx_n,
                pt_count=pt_n,
            )
        )
    return bundles


def install_model_bundle_zip(
    zip_path: Path,
    models_root: Path,
    max_uncompressed_mb: float = 2048.0,
    min_free_headroom_mb: float = 300.0,
) -> BundleInstallResult:
    """
    Safely validate and atomically extract an uploaded ATFlower `.zip` model bundle into `models_root`.

    Security & reliability checks:
      - Rejects Zip-Slip (`..`, leading `/` or `\\`, drive letters) and symbolic links
      - Enforces extension allowlist & uncompressed size cap (`max_uncompressed_mb`)
      - Verifies free MicroSD disk space (`uncompressed + min_free_headroom_mb`)
      - Extracts into an isolated staging dir first, verifies at least 1 real model exists,
        then installs cleanly into `models_root/<bundle_name>`
    """
    if not zip_path or not zip_path.is_file():
        return BundleInstallResult(False, "", None, 0.0, 0, 0, 0, 0, "ไม่พบไฟล์ .zip ที่อัปโหลด")

    if not zipfile.is_zipfile(zip_path):
        return BundleInstallResult(False, "", None, 0.0, 0, 0, 0, 0, "ไฟล์ที่เลือกไม่ใช่ไฟล์ .zip ที่ถูกต้อง")

    models_root.mkdir(parents=True, exist_ok=True)
    models_root_resolved = models_root.resolve()
    max_bytes = int(max_uncompressed_mb * 1024 * 1024)
    headroom_bytes = int(min_free_headroom_mb * 1024 * 1024)

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if not infos:
            return BundleInstallResult(False, "", None, 0.0, 0, 0, 0, 0, "ไฟล์ .zip ว่างเปล่า ไม่มีข้อมูลด้านใน")

        total_uncompressed = 0
        safe_entries: list[zipfile.ZipInfo] = []
        for info in infos:
            fname = info.filename
            if fname.startswith("__MACOSX/") or Path(fname).name == ".DS_Store":
                continue

            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                return BundleInstallResult(
                    False, "", None, 0.0, 0, 0, 0, 0, f"ปฏิเสธไฟล์ .zip: พบ Symlink ที่ไม่อนุญาต ({fname})"
                )

            normalized = fname.replace("\\", "/")
            if normalized.startswith("/") or re.match(r"^[a-zA-Z]:", normalized):
                return BundleInstallResult(
                    False, "", None, 0.0, 0, 0, 0, 0, f"ปฏิเสธไฟล์ .zip: พบพาธผิดกฎหมาย ({fname})"
                )
            parts = [p for p in normalized.split("/") if p and p != "."]
            if any(p == ".." for p in parts):
                return BundleInstallResult(
                    False, "", None, 0.0, 0, 0, 0, 0, f"ปฏิเสธไฟล์ .zip: ตรวจพบ Zip-Slip ({fname})"
                )

            if not info.is_dir():
                ext = Path(normalized).suffix.lower()
                if ext and ext not in _ALLOWED_EXTS:
                    continue
                total_uncompressed += int(info.file_size)
                if total_uncompressed > max_bytes:
                    return BundleInstallResult(
                        False,
                        "",
                        None,
                        0.0,
                        0,
                        0,
                        0,
                        0,
                        f"ปฏิเสธไฟล์ .zip: ขนาดหลังแตกเกินกำหนด ({max_uncompressed_mb:.0f} MB)",
                    )
            safe_entries.append(info)

        try:
            free_bytes = shutil.disk_usage(models_root_resolved).free
            if free_bytes < total_uncompressed + headroom_bytes:
                need_mb = (total_uncompressed + headroom_bytes) / (1024 * 1024)
                free_mb = free_bytes / (1024 * 1024)
                return BundleInstallResult(
                    False,
                    "",
                    None,
                    0.0,
                    0,
                    0,
                    0,
                    0,
                    f"พื้นที่ MicroSD ไม่พอ! ต้องการอย่างน้อย {need_mb:.0f} MB แต่เหลือ {free_mb:.0f} MB — กรุณาลบโมเดลเก่าก่อน",
                )
        except OSError:
            pass

        tmp_dir: Path | None = Path(tempfile.mkdtemp(prefix="._atflower_stage_", dir=str(models_root_resolved)))
        try:
            tmp_resolved = tmp_dir.resolve()
            for info in safe_entries:
                rel = info.filename.replace("\\", "/").lstrip("/")
                if not rel:
                    continue
                dest = (tmp_resolved / rel).resolve()
                if not dest.is_relative_to(tmp_resolved):
                    return BundleInstallResult(
                        False, "", None, 0.0, 0, 0, 0, 0, f"ปฏิเสธไฟล์ .zip: พาธหลุดนอกโฟลเดอร์ ({info.filename})"
                    )
                if info.is_dir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src, dest.open("wb") as out:
                        shutil.copyfileobj(src, out, length=1024 * 1024)

            top_items = [p for p in tmp_resolved.iterdir() if not p.name.startswith(".")]
            if len(top_items) == 1 and top_items[0].is_dir() and top_items[0].name.lower() not in _MODEL_DIR_KEYS:
                source_bundle_dir = top_items[0]
                bundle_name = sanitize_bundle_name(top_items[0].name)
            else:
                source_bundle_dir = tmp_resolved
                bundle_name = sanitize_bundle_name(zip_path.stem)

            hef_n, ncnn_n, onnx_n, pt_n = _count_bundle_models(source_bundle_dir)
            if hef_n + ncnn_n + onnx_n + pt_n == 0:
                return BundleInstallResult(
                    False,
                    "",
                    None,
                    0.0,
                    0,
                    0,
                    0,
                    0,
                    "ไม่พบไฟล์โมเดล (.hef / *_ncnn_model / .onnx / .pt) ภายในไฟล์ .zip นี้ — ยกเลิกการติดตั้งแล้ว",
                )

            final_dir = (models_root_resolved / bundle_name).resolve()
            if not final_dir.is_relative_to(models_root_resolved) or final_dir == models_root_resolved:
                return BundleInstallResult(False, "", None, 0.0, 0, 0, 0, 0, "ชื่อแพ็กเกจปลายทางไม่ถูกต้อง")

            replaced = final_dir.exists()
            if replaced:
                shutil.rmtree(final_dir)
            if source_bundle_dir == tmp_resolved:
                shutil.move(str(tmp_resolved), str(final_dir))
                tmp_dir = None  # Moved cleanly to final_dir; do NOT remove anything in finally
            else:
                shutil.move(str(source_bundle_dir), str(final_dir))

            size_mb = _dir_size_mb(final_dir)
            action_th = "อัปเดตทับแพ็กเกจเดิม" if replaced else "ติดตั้งแพ็กเกจใหม่"
            msg = (
                f"[สำเร็จ] {action_th} `{bundle_name}` ({size_mb:.1f} MB) — "
                f"HEF: {hef_n} | NCNN: {ncnn_n} | ONNX: {onnx_n} | PT: {pt_n}"
            )
            logger.info("[BundleInstaller] %s -> %s", msg, final_dir)
            return BundleInstallResult(
                success=True,
                bundle_name=bundle_name,
                installed_dir=final_dir,
                size_mb=size_mb,
                hef_count=hef_n,
                ncnn_count=ncnn_n,
                onnx_count=onnx_n,
                pt_count=pt_n,
                message=msg,
            )
        finally:
            if (
                tmp_dir is not None
                and tmp_dir.exists()
                and tmp_dir.parent.resolve() == models_root_resolved
                and tmp_dir.name.startswith("._atflower_stage_")
            ):
                shutil.rmtree(tmp_dir, ignore_errors=True)


def delete_installed_bundle(bundle_name: str, models_root: Path | None) -> BundleDeleteResult:
    """Safely delete a direct child model bundle folder inside `models_root`."""
    if models_root is None or not models_root.is_dir():
        return BundleDeleteResult(False, bundle_name, 0.0, "ไม่พบโฟลเดอร์เก็บโมเดลหลัก")
    clean = (bundle_name or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean or clean in {".", ".."}:
        return BundleDeleteResult(False, clean, 0.0, f"ชื่อแพ็กเกจไม่ปลอดภัย: '{clean}'")

    target = (models_root / clean).resolve()
    root_res = models_root.resolve()
    if not target.is_relative_to(root_res) or target == root_res or target.parent != root_res:
        return BundleDeleteResult(False, clean, 0.0, "ปฏิเสธการลบ: พาธไม่อยู่ภายใต้โฟลเดอร์โมเดลโดยตรง")
    if not target.is_dir():
        return BundleDeleteResult(False, clean, 0.0, f"ไม่พบแพ็กเกจโมเดล '{clean}'")

    freed_mb = _dir_size_mb(target)
    shutil.rmtree(target)
    msg = f"[ลบแล้ว] ลบแพ็กเกจ `{clean}` เรียบร้อย (คืนพื้นที่ {freed_mb:.1f} MB)"
    logger.info("[BundleInstaller] %s", msg)
    return BundleDeleteResult(True, clean, freed_mb, msg)


def _detect_lan_ipv4() -> str:
    """Best-effort local LAN IPv4 address (no internet traffic sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except Exception:
        pass
    try:
        res = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2)
        if res.returncode == 0:
            for tok in res.stdout.strip().split():
                if "." in tok and not tok.startswith("127."):
                    return tok
    except Exception:
        pass
    return "127.0.0.1"


def get_device_lan_telemetry(models_root: Path | None = None, port: int = 7860) -> dict[str, Any]:
    """Gather live Raspberry Pi 5 / Host LAN URL, disk free space, CPU temperature, PSU & Hailo status."""
    ip = _detect_lan_ipv4()
    hostname = socket.gethostname()
    lan_url = f"http://{ip}:{port}"
    mdns_url = f"http://{hostname}.local:{port}"

    disk_target = models_root if (models_root and models_root.exists()) else Path.home()
    try:
        du = shutil.disk_usage(disk_target)
        free_gb = round(du.free / (1024**3), 1)
        total_gb = round(du.total / (1024**3), 1)
    except OSError:
        free_gb, total_gb = 0.0, 0.0

    cpu_temp_c: float | None = None
    tz = Path("/sys/class/thermal/thermal_zone0/temp")
    if tz.is_file():
        try:
            cpu_temp_c = round(int(tz.read_text(encoding="utf-8").strip()) / 1000.0, 1)
        except Exception:
            pass

    throttle_str = "N/A"
    if shutil.which("vcgencmd"):
        try:
            res = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2)
            if res.returncode == 0:
                throttle_str = res.stdout.strip()
        except Exception:
            pass

    return {
        "lan_ip": ip,
        "hostname": hostname,
        "lan_url": lan_url,
        "mdns_url": mdns_url,
        "disk_free_gb": free_gb,
        "disk_total_gb": total_gb,
        "cpu_temp_c": cpu_temp_c,
        "throttle": throttle_str,
        "has_hailo": has_hailo_device(),
        "models_root": str(models_root) if models_root else str(Path.cwd() / "exports"),
        "pid": os.getpid(),
    }
