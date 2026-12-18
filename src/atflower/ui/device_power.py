"""
Safe Raspberry Pi 5 Kiosk Exit, Reboot, and Shutdown Controls for 7-inch DSI Touchscreen.

Designed for keyboard-less Raspberry Pi 5 kiosk operation while strictly protecting
developer PCs and Google Colab sessions from accidental reboot/shutdown commands.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from atflower.logging_utils import get_logger

logger = get_logger(__name__)

_DEFAULT_DEVICE_ROOT = Path.home() / "atflower_device"
_DEFAULT_KIOSK_PID_FILE = _DEFAULT_DEVICE_ROOT / "logs" / "kiosk_browser.pid"
_KIOSK_PROFILE_MARKER = "atflower_device/kiosk_profile"


@dataclass(frozen=True)
class DeviceActionResult:
    success: bool
    action: str
    message: str


def get_default_kiosk_pid_file(dispatch_log_dir: Path | None = None) -> Path:
    """Resolve the PID file written by `launch_kiosk_7inch.sh` / `open_kiosk_browser.sh`."""
    if dispatch_log_dir is not None:
        candidate = dispatch_log_dir / "kiosk_browser.pid"
        if candidate.exists():
            return candidate
    env_root = os.environ.get("ATFLOWER_DEVICE_ROOT", "").strip()
    if env_root:
        return Path(env_root) / "logs" / "kiosk_browser.pid"
    return _DEFAULT_KIOSK_PID_FILE


def is_raspberry_pi_edge(model_file: Path = Path("/proc/device-tree/model")) -> bool:
    """Return True only on an actual Raspberry Pi board (or explicit env opt-in)."""
    if os.environ.get("ATFLOWER_ALLOW_POWER_CONTROL", "").strip() == "1":
        return True
    try:
        if model_file.is_file():
            raw = model_file.read_bytes().decode("utf-8", errors="ignore").lower()
            return "raspberry pi" in raw
    except OSError:
        pass
    return False


def _run_delayed_command(
    commands: list[list[str]],
    delay_sec: float,
    runner: Callable[..., Any] | None = None,
) -> None:
    exec_fn = runner or subprocess.run

    def _worker() -> None:
        if delay_sec > 0:
            time.sleep(delay_sec)
        for cmd in commands:
            try:
                res = exec_fn(cmd, check=False, capture_output=True, text=True)
                rc = getattr(res, "returncode", 0)
                if rc == 0:
                    return
                logger.warning("[DevicePower] Command %s exited with code %s", cmd, rc)
            except Exception as exc:
                logger.warning("[DevicePower] Command %s failed: %s", cmd, exc)

    if delay_sec <= 0:
        _worker()
    else:
        threading.Thread(target=_worker, name="atflower-device-power", daemon=True).start()


def exit_kiosk_browser(
    pid_file: Path | None = None,
    kill_fn: Callable[[int, int], None] | None = None,
    runner: Callable[..., Any] | None = None,
) -> DeviceActionResult:
    """
    Gracefully close ONLY the ATFlower Chromium Kiosk window so the user returns
    to the Raspberry Pi Desktop (without closing unrelated browsers or stopping `atflower-ui`).
    """
    target_pid_file = pid_file or get_default_kiosk_pid_file()
    do_kill = kill_fn or os.kill
    exec_fn = runner or subprocess.run

    closed_via_pid = False
    if target_pid_file.is_file():
        try:
            pid_text = target_pid_file.read_text(encoding="utf-8").strip()
            pid = int(pid_text)
            if pid > 1 and pid != os.getpid():
                do_kill(pid, signal.SIGTERM)
                closed_via_pid = True
                logger.info("[DevicePower] Sent SIGTERM to ATFlower kiosk browser PID %s", pid)
        except ProcessLookupError:
            logger.info("[DevicePower] Stale kiosk PID file %s (process already exited).", target_pid_file)
        except Exception as exc:
            logger.warning("[DevicePower] Could not terminate PID from %s: %s", target_pid_file, exc)
        finally:
            try:
                target_pid_file.unlink(missing_ok=True)
            except OSError:
                pass

    if closed_via_pid:
        return DeviceActionResult(
            success=True,
            action="exit_kiosk",
            message=(
                "[สำเร็จ] ปิดหน้าจอเต็มเรียบร้อย — กำลังกลับไปยังหน้า Desktop ของ Raspberry Pi 5 "
                "(แตะไอคอน ATFlower Kiosk บน Desktop เพื่อเปิดกลับมาได้ตลอด)"
            ),
        )

    # Fallback: match ONLY Chromium launched with ATFlower's dedicated kiosk profile directory
    if shutil.which("pkill"):
        try:
            res = exec_fn(
                ["pkill", "-TERM", "-f", _KIOSK_PROFILE_MARKER],
                check=False,
                capture_output=True,
                text=True,
            )
            if getattr(res, "returncode", 1) == 0:
                return DeviceActionResult(
                    success=True,
                    action="exit_kiosk",
                    message=(
                        "[สำเร็จ] ปิดหน้าต่าง ATFlower Kiosk เรียบร้อย — กลับสู่หน้า Desktop แล้ว "
                        "(แตะไอคอน ATFlower Kiosk บน Desktop เพื่อเปิดใหม่ได้ตลอด)"
                    ),
                )
        except Exception as exc:
            logger.warning("[DevicePower] pkill fallback failed: %s", exc)

    return DeviceActionResult(
        success=False,
        action="exit_kiosk",
        message=(
            "[แจ้งเตือน] ไม่พบหน้าต่าง Chromium Kiosk ที่เปิดจากสคริปต์ Pi 5 "
            "(หากเปิดผ่านเบราว์เซอร์คอมพ์/มือถือในวงแลน สามารถปิดแท็บนี้ได้เลย)"
        ),
    )


def reboot_device(
    delay_sec: float = 1.5,
    runner: Callable[..., Any] | None = None,
) -> DeviceActionResult:
    """Safely reboot Raspberry Pi 5 after a short delay (strictly blocked on non-Pi hosts)."""
    if not is_raspberry_pi_edge():
        return DeviceActionResult(
            success=False,
            action="reboot",
            message="[ป้องกันปลอดภัย] ปุ่มรีสตาร์ตทำงานเฉพาะบน Raspberry Pi 5 เท่านั้น (ไม่สั่งรีบูตเครื่องคอมพ์พัฒนา / Colab)",
        )

    commands = [
        ["systemctl", "reboot"],
        ["sudo", "-n", "systemctl", "reboot"],
        ["sudo", "-n", "reboot"],
    ]
    logger.warning("[DevicePower] Scheduling Raspberry Pi 5 reboot in %.1fs...", delay_sec)
    _run_delayed_command(commands, delay_sec=delay_sec, runner=runner)
    return DeviceActionResult(
        success=True,
        action="reboot",
        message="[กำลังรีสตาร์ต] Raspberry Pi 5 จะรีบูตภายใน 2 วินาที และเปิดเข้าหน้า ATFlower อัตโนมัติหลังบูตเสร็จ",
    )


def shutdown_device(
    delay_sec: float = 1.5,
    runner: Callable[..., Any] | None = None,
) -> DeviceActionResult:
    """Safely power off Raspberry Pi 5 after flushing MicroSD buffers (blocked on non-Pi hosts)."""
    if not is_raspberry_pi_edge():
        return DeviceActionResult(
            success=False,
            action="shutdown",
            message="[ป้องกันปลอดภัย] ปุ่มปิดเครื่องทำงานเฉพาะบน Raspberry Pi 5 เท่านั้น (ไม่สั่งปิดเครื่องคอมพ์พัฒนา / Colab)",
        )

    commands = [
        ["systemctl", "poweroff"],
        ["sudo", "-n", "systemctl", "poweroff"],
        ["sudo", "-n", "poweroff"],
    ]
    logger.warning("[DevicePower] Scheduling Raspberry Pi 5 safe shutdown in %.1fs...", delay_sec)
    _run_delayed_command(commands, delay_sec=delay_sec, runner=runner)
    return DeviceActionResult(
        success=True,
        action="shutdown",
        message=(
            "[กำลังปิดเครื่องปลอดภัย] ระบบกำลังบันทึกข้อมูลลง MicroSD Card และปิดเครื่องใน 2 วินาที — "
            "กรุณารอจนไฟ LED สีเขียวบนบอร์ด Pi 5 ดับสนิทก่อนถอดปลั๊ก USB-C"
        ),
    )
