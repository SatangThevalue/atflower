#!/usr/bin/env bash
# =============================================================================
# ATFlower — 10-Point Health Check for Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H)
# Checks OS/EEPROM, 27W PSU/Thermal, PCIe Gen 3, hailo-h10-all vs hailo-all,
# /dev/hailo0 + HailoRT version, hailo-ollama lock, ZW LRCP FHD USB camera,
# .venv Python imports, MicroSD free space, and Kiosk UI / Models status.
#
# Usage:
#   bash edge_rpi5/health_check_rpi5.sh [MODELS_DIR] [PORT]
# =============================================================================
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE_ROOT="${ATFLOWER_DEVICE_ROOT:-${HOME}/atflower_device}"
MODELS_DIR="${1:-${DEVICE_ROOT}/models}"
PORT="${2:-7860}"
VENV_PY="${APP_DIR}/.venv/bin/python"

PASS=0
WARN=0
FAIL=0

ok()   { echo "  [PASS] $*"; PASS=$((PASS + 1)); }
warn() { echo "  [WARN] $*"; WARN=$((WARN + 1)); }
fail() { echo "  [FAIL] $*"; FAIL=$((FAIL + 1)); }

echo "============================================================================"
echo " ATFlower — Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) 10-Point Health Check"
echo "============================================================================"

# 1. OS & Architecture
echo "[1/10] OS & Architecture"
if [[ "$(uname -m)" == "aarch64" ]]; then
    OS_NAME="$(grep '^PRETTY_NAME=' /etc/os-release 2>/dev/null | cut -d= -f2- | tr -d '"' || echo 'Linux aarch64')"
    ok "64-bit ARM64 detected (${OS_NAME})"
else
    warn "Architecture is $(uname -m) (expected aarch64 on Raspberry Pi 5)"
fi

# 2. Power Supply (27W 5V/5A) & Thermal
echo "[2/10] 27W PSU & Thermal Status"
if command -v vcgencmd >/dev/null 2>&1; then
    THR="$(vcgencmd get_throttled 2>/dev/null || echo 'unknown')"
    TEMP="$(vcgencmd measure_temp 2>/dev/null || echo 'unknown')"
    if [[ "${THR}" == "throttled=0x0" ]]; then
        ok "Power & thermal healthy (${THR}, ${TEMP})"
    else
        warn "Throttling/Undervoltage flag seen (${THR}, ${TEMP}) — verify official 27W 5V/5A PSU + Active Cooler"
    fi
else
    warn "vcgencmd not available on this host"
fi

# 3. PCIe Gen 3 Configuration
echo "[3/10] PCIe Gen 3 Setting"
if [[ -f /boot/firmware/config.txt ]] && grep -Eq '^\s*dtparam=pciex1_gen=3' /boot/firmware/config.txt; then
    ok "dtparam=pciex1_gen=3 enabled in /boot/firmware/config.txt"
else
    warn "dtparam=pciex1_gen=3 not set in /boot/firmware/config.txt (use sudo raspi-config -> PCIe Speed -> Gen 3)"
fi

# 4. hailo-h10-all vs hailo-all Conflict Guard
echo "[4/10] Hailo-10H Driver Packages"
if dpkg -s hailo-all >/dev/null 2>&1; then
    fail "Conflicting 'hailo-all' (Hailo-8/8L) installed! Purge it and install 'dkms hailo-h10-all'."
elif dpkg -s hailo-h10-all >/dev/null 2>&1 || dpkg -s h10-hailort >/dev/null 2>&1; then
    ok "Hailo-10H stack installed (no hailo-all conflict)"
else
    warn "hailo-h10-all not installed yet (NCNN CPU fallback can still run)"
fi

# 5. /dev/hailo0 & HailoRT Version
echo "[5/10] Hailo-10H NPU Hardware & HailoRT Version"
if [[ -e /dev/hailo0 ]]; then
    VER="$(hailortcli --version 2>/dev/null | head -n 1 || echo 'hailortcli unavailable')"
    ok "/dev/hailo0 ready | ${VER}"
    if command -v hailortcli >/dev/null 2>&1; then
        hailortcli fw-control identify 2>/dev/null | grep -E 'Device Architecture|Firmware Version' | sed 's/^/         /' || true
    fi
else
    warn "/dev/hailo0 not present (NPU unavailable; ARM64 NCNN fallback mode active)"
fi

# 6. hailo-ollama NPU Lock Check
echo "[6/10] NPU Exclusive Lock Check (hailo-ollama)"
if systemctl is-active --quiet hailo-ollama 2>/dev/null; then
    fail "'hailo-ollama' is running and may lock /dev/hailo0! Run: sudo systemctl disable --now hailo-ollama"
else
    ok "No hailo-ollama lock detected"
fi

# 7. ZW LRCP FHD USB Camera
echo "[7/10] ZW LRCP FHD USB Camera (/dev/video*)"
if ls /dev/video* >/dev/null 2>&1; then
    ok "Camera device(s) detected: $(ls /dev/video* | head -n 4 | tr '\n' ' ')"
else
    warn "No /dev/video* detected — plug in ZW LRCP FHD USB camera"
fi

# 8. Python Virtual Environment (--system-site-packages) & Imports
echo "[8/10] Python .venv & Packages"
if [[ -x "${VENV_PY}" ]]; then
    if grep -q "include-system-site-packages = true" "${APP_DIR}/.venv/pyvenv.cfg" 2>/dev/null; then
        ok ".venv configured with --system-site-packages"
    else
        warn ".venv missing --system-site-packages (cannot see system python3-h10-hailort!)"
    fi
    "${VENV_PY}" -c "
import atflower, cv2, gradio, ultralytics
mods = ['atflower', 'cv2', 'gradio', 'ultralytics']
for opt in ('hailo_platform', 'ncnn', 'onnxruntime'):
    try:
        __import__(opt)
        mods.append(opt)
    except Exception:
        pass
print('         Importable:', ', '.join(mods))
" || fail "Core Python imports failed inside ${VENV_PY}"
else
    fail "Missing .venv at ${APP_DIR}/.venv — run: bash edge_rpi5/setup_rpi5.sh"
fi

# 9. MicroSD Disk Space & Models Inventory
echo "[9/10] MicroSD Free Space & Models under ${MODELS_DIR}"
AVAIL_GB="$(df -BG "${HOME}" | awk 'NR==2 {gsub("G","",$4); print $4}')"
if [[ -n "${AVAIL_GB}" && "${AVAIL_GB}" -ge 4 ]]; then
    ok "MicroSD free space: ${AVAIL_GB} GB"
else
    warn "Low MicroSD free space: ${AVAIL_GB:-unknown} GB (< 4 GB)"
fi
if [[ -d "${MODELS_DIR}" ]]; then
    HEF_N="$(find "${MODELS_DIR}" -maxdepth 4 -name '*.hef' 2>/dev/null | wc -l)"
    NCNN_N="$(find "${MODELS_DIR}" -maxdepth 4 -type d -name '*_ncnn_model' 2>/dev/null | wc -l)"
    ONNX_N="$(find "${MODELS_DIR}" -maxdepth 4 -name '*.onnx' 2>/dev/null | wc -l)"
    if (( HEF_N + NCNN_N + ONNX_N > 0 )); then
        ok "Models discovered -> HEF: ${HEF_N}, NCNN: ${NCNN_N}, ONNX: ${ONNX_N}"
    else
        warn "No models found in ${MODELS_DIR} yet (unzip atflower_rpi5_deploy_<exp_id>.zip into ${MODELS_DIR})"
    fi
else
    warn "Models directory does not exist yet: ${MODELS_DIR}"
fi

# 10. ATFlower UI Service & HTTP Port
echo "[10/10] ATFlower UI Service (http://127.0.0.1:${PORT})"
if curl -sSf "http://127.0.0.1:${PORT}" >/dev/null 2>&1; then
    ok "ATFlower UI is LIVE at http://127.0.0.1:${PORT}"
elif systemctl is-active --quiet atflower-ui 2>/dev/null; then
    warn "atflower-ui.service is active but port ${PORT} is still starting up"
else
    warn "ATFlower UI is not running right now (start with launch_kiosk_7inch.sh or install_autostart_rpi5.sh)"
fi

echo "============================================================================"
echo " Summary: PASS=${PASS} | WARN=${WARN} | FAIL=${FAIL}"
echo "============================================================================"
if (( FAIL > 0 )); then
    exit 1
fi
