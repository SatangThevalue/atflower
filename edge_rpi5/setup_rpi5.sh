#!/usr/bin/env bash
# =============================================================================
# ATFlower — 1-Command Setup & Hardware Verification for Raspberry Pi 5 + AI HAT+ 2
# Aligned with official Raspberry Pi AI Documentation:
#   https://www.raspberrypi.com/documentation/computers/ai.html
#
# User-agnostic standard layout under ~/atflower_device/:
#   ~/atflower_device/app/      (this repository + .venv with --system-site-packages)
#   ~/atflower_device/models/   (unzip any atflower_rpi5_deploy_<exp_id>.zip here!)
#   ~/atflower_device/config/   (api_settings.json, chmod 600)
#   ~/atflower_device/logs/     (dispatch_log.csv + service logs)
#
# Usage:
#   cd ~/atflower_device/app
#   bash edge_rpi5/setup_rpi5.sh
# =============================================================================
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE_ROOT="${ATFLOWER_DEVICE_ROOT:-${HOME}/atflower_device}"
VENV_DIR="${APP_DIR}/.venv"

echo "============================================================================"
echo " ATFlower — Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) Setup"
echo " Official Reference: https://www.raspberrypi.com/documentation/computers/ai.html"
echo "============================================================================"
echo "App Dir    : ${APP_DIR}"
echo "Device Root: ${DEVICE_ROOT}"
echo ""

# 1. Create standard user-agnostic directories
mkdir -p "${DEVICE_ROOT}/models" "${DEVICE_ROOT}/config" "${DEVICE_ROOT}/logs"

# 2. Check Architecture & OS Release
ARCH="$(uname -m)"
echo "[1/7] Architecture: ${ARCH}"
if [[ "${ARCH}" != "aarch64" ]]; then
    echo "  [WARN] Expected aarch64 (Raspberry Pi OS 64-bit), detected '${ARCH}'."
fi
if [[ -f /etc/os-release ]]; then
    # shellcheck disable=SC1091
    source /etc/os-release
    echo "  OS: ${PRETTY_NAME:-unknown} (codename=${VERSION_CODENAME:-unknown})"
fi

# 3. Check 27W Power Supply / Throttling & PCIe Gen 3
echo "[2/7] Checking Power (27W 5V/5A PSU) & PCIe Gen 3..."
if command -v vcgencmd >/dev/null 2>&1; then
    THROTTLED="$(vcgencmd get_throttled 2>/dev/null || echo 'unknown')"
    echo "  ${THROTTLED}"
    if [[ "${THROTTLED}" != "throttled=0x0" ]]; then
        echo "  [WARN] Non-zero throttle flags detected! Use the official 27W (5V/5A) USB-C PSU + Active Cooler."
    fi
fi
BOOT_CFG="/boot/firmware/config.txt"
if [[ -f "${BOOT_CFG}" ]]; then
    if grep -Eq '^\s*dtparam=pciex1_gen=3' "${BOOT_CFG}"; then
        echo "  [OK] PCIe Gen 3 enabled in ${BOOT_CFG}"
    else
        echo "  [WARN] PCIe Gen 3 not found in ${BOOT_CFG}."
        echo "         Enable via: sudo raspi-config -> Advanced Options -> PCIe Speed -> Gen 3"
        echo "         (or add 'dtparam=pciex1' and 'dtparam=pciex1_gen=3' then sudo reboot)"
    fi
fi

# 4. Check AI HAT+ 2 (Hailo-10H) driver stack & conflict guard against hailo-all
echo "[3/7] Checking AI HAT+ 2 (Hailo-10H) Drivers & Version Parity..."
if dpkg -s hailo-all >/dev/null 2>&1; then
    echo "  [ERROR] Conflicting package 'hailo-all' (for Hailo-8/8L) is installed!"
    echo "          AI HAT+ 2 (Hailo-10H) CANNOT co-exist with 'hailo-all'."
    echo "          Fix: sudo apt purge -y hailo-all && sudo apt autoremove -y && sudo apt install -y dkms hailo-h10-all && sudo reboot"
    exit 1
fi

if dpkg -s hailo-h10-all >/dev/null 2>&1 || dpkg -s h10-hailort >/dev/null 2>&1; then
    echo "  [OK] Hailo-10H runtime package detected (h10-hailort / hailo-h10-all)."
else
    echo "  [WARN] 'hailo-h10-all' is NOT installed yet!"
    echo "         Run the official Raspberry Pi AI HAT+ 2 commands:"
    echo "           sudo apt update && sudo apt full-upgrade -y"
    echo "           sudo rpi-eeprom-update -a"
    echo "           sudo apt install -y dkms && sudo apt install -y hailo-h10-all"
    echo "           sudo reboot"
fi

if [[ -e /dev/hailo0 ]]; then
    echo "  [OK] /dev/hailo0 device node present."
else
    echo "  [WARN] /dev/hailo0 not detected yet (check PCIe ribbon/HAT seating & reboot after hailo-h10-all)."
fi

if command -v hailortcli >/dev/null 2>&1; then
    HAILORT_VER="$(hailortcli --version 2>/dev/null | head -n 1 || echo 'unknown')"
    echo "  ★ HailoRT Version on THIS Pi 5: ${HAILORT_VER}"
    echo "    -> When downloading Hailo Dataflow Compiler (DFC) from Hailo Developer Zone,"
    echo "       pick the matching 5.x Major.Minor version (e.g. hailo_dataflow_compiler-5.x.x-*.whl)!"
    hailortcli fw-control identify 2>/dev/null || echo "  [WARN] hailortcli fw-control identify returned non-zero (check NPU / reboot)."
fi

if systemctl is-active --quiet hailo-ollama 2>/dev/null; then
    echo "  [WARN] 'hailo-ollama' service is ACTIVE and may lock /dev/hailo0 (HAILO_OUT_OF_PHYSICAL_DEVICES)!"
    echo "         Disable it before running ATFlower YOLO: sudo systemctl disable --now hailo-ollama"
fi

# 5. Check ZW LRCP FHD USB Camera (/dev/video*)
echo "[4/7] Checking ZW LRCP FHD USB Camera..."
if ls /dev/video* >/dev/null 2>&1; then
    echo "  [OK] Video devices found: $(ls /dev/video* | tr '\n' ' ')"
    if command -v v4l2-ctl >/dev/null 2>&1; then
        v4l2-ctl --list-devices 2>/dev/null | head -n 12 || true
    fi
else
    echo "  [WARN] No /dev/video* device found. Connect the ZW LRCP FHD USB camera."
fi

# 6. Create Python venv WITH --system-site-packages (CRITICAL for python3-h10-hailort!)
echo "[5/7] Setting up Python venv with --system-site-packages at ${VENV_DIR}..."
if [[ -f "${VENV_DIR}/pyvenv.cfg" ]] && grep -q "include-system-site-packages = false" "${VENV_DIR}/pyvenv.cfg"; then
    echo "  [INFO] Existing venv does not include system-site-packages (blocks hailo_platform); recreating..."
    rm -rf "${VENV_DIR}"
fi
if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip setuptools wheel

echo "[6/7] Installing ATFlower + Gradio UI + ARM64 NCNN dependencies..."
pip install -e "${APP_DIR}[ml,ui]"
pip install ncnn || echo "  [WARN] Could not install optional 'ncnn' wheel; ONNX/Hailo remain available."
if command -v apt-get >/dev/null 2>&1 && ! dpkg -s fonts-noto-color-emoji >/dev/null 2>&1; then
    echo "  [INFO] Installing optional color emoji font (fonts-noto-color-emoji)..."
    sudo apt-get install -y fonts-noto-color-emoji >/dev/null 2>&1 || true
fi

echo "[7/7] Verifying Python runtime imports..."
python -c "
import atflower, cv2, gradio, ultralytics
print('  [OK] Core imports: atflower, cv2, gradio, ultralytics')
try:
    import hailo_platform
    print('  [OK] hailo_platform (Hailo-10H NPU SDK) importable!')
except Exception as e:
    print('  [INFO] hailo_platform not available yet (normal before installing hailo-h10-all):', e)
try:
    import ncnn
    print('  [OK] ncnn (ARM64 Pi 5 fast CPU backend) importable!')
except Exception as e:
    print('  [INFO] ncnn not available:', e)
"

echo ""
echo "============================================================================"
echo " Setup Complete!"
echo " Next Steps:"
echo "   1. Copy atflower_rpi5_deploy_<exp_id>.zip and unzip into: ${DEVICE_ROOT}/models/"
echo "      unzip -o atflower_rpi5_deploy_*.zip -d ${DEVICE_ROOT}/models/"
echo "   2. Run full 10-point health check:"
echo "      bash ${APP_DIR}/edge_rpi5/health_check_rpi5.sh"
echo "   3. Launch 7-inch DSI Touchscreen Kiosk UI (800x480):"
echo "      bash ${APP_DIR}/edge_rpi5/launch_kiosk_7inch.sh"
echo "   4. Enable automatic start on power-on:"
echo "      bash ${APP_DIR}/edge_rpi5/install_autostart_rpi5.sh"
echo "============================================================================"
