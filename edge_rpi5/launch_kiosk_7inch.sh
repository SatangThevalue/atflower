#!/usr/bin/env bash
# =============================================================================
# Launch ATFlower 7-inch DSI Touchscreen Kiosk UI (800x480) on Raspberry Pi 5 + AI HAT+ 2.
# User-agnostic defaults: scans ~/atflower_device/models (or ./exports) automatically
# so every model version (YOLOv8, YOLO11, YOLO26 across .hef / NCNN / ONNX) appears in the UI!
#
# Usage:
#   bash edge_rpi5/launch_kiosk_7inch.sh [MODELS_DIR] [PORT] [--local-only] [--windowed]
#
# By default binds to 0.0.0.0:7860 so you can manage models (.zip upload/delete),
# API settings, and device health from any computer/phone on the same LAN.
# Pass --local-only to restrict binding to 127.0.0.1.
# Pass --windowed to open Chromium in normal windowed mode (shows OS taskbar & X button).
# =============================================================================
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE_ROOT="${ATFLOWER_DEVICE_ROOT:-${HOME}/atflower_device}"
BIND_HOST="${ATFLOWER_HOST:-0.0.0.0}"
WINDOW_MODE="kiosk"

POSITIONAL=()
for arg in "$@"; do
    case "${arg}" in
        --local-only)
            BIND_HOST="127.0.0.1"
            ;;
        --windowed)
            WINDOW_MODE="windowed"
            ;;
        *)
            POSITIONAL+=("${arg}")
            ;;
    esac
done

if [[ "${#POSITIONAL[@]}" -ge 1 && -n "${POSITIONAL[0]}" ]]; then
    MODELS_DIR="${POSITIONAL[0]}"
elif [[ -d "${DEVICE_ROOT}/models" ]]; then
    MODELS_DIR="${DEVICE_ROOT}/models"
else
    MODELS_DIR="${APP_DIR}/exports"
fi

PORT="${POSITIONAL[1]:-${ATFLOWER_PORT:-7860}}"
URL="http://127.0.0.1:${PORT}"
LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
CONFIG_FILE="${DEVICE_ROOT}/config/api_settings.json"
LOGS_DIR="${DEVICE_ROOT}/logs"
mkdir -p "${DEVICE_ROOT}/config" "${LOGS_DIR}"

if [[ -x "${APP_DIR}/.venv/bin/atflower" ]]; then
    ATFLOWER_BIN="${APP_DIR}/.venv/bin/atflower"
elif command -v atflower >/dev/null 2>&1; then
    ATFLOWER_BIN="$(command -v atflower)"
else
    echo "ERROR: 'atflower' command not found. Run 'bash edge_rpi5/setup_rpi5.sh' first." >&2
    exit 1
fi

echo "[ATFlower Kiosk] Starting Gradio 7-inch (800x480) UI on ${BIND_HOST}:${PORT}"
if [[ "${BIND_HOST}" == "0.0.0.0" && -n "${LAN_IP}" ]]; then
    echo "[ATFlower Kiosk] LAN Management URL: http://${LAN_IP}:${PORT}  (or http://$(hostname).local:${PORT})"
    echo "[ATFlower Kiosk] Default Admin PIN : 0000 (editable in Settings)"
fi
echo "[ATFlower Kiosk] Models Dir: ${MODELS_DIR} | Config: ${CONFIG_FILE}"

"${ATFLOWER_BIN}" \
    --config "${APP_DIR}/configs/pipeline.yaml" \
    ui \
    --mode kiosk_7inch \
    --host "${BIND_HOST}" \
    --port "${PORT}" \
    --exports-dir "${MODELS_DIR}" \
    --api-settings-file "${CONFIG_FILE}" \
    --dispatch-log-dir "${LOGS_DIR}" &
UI_PID=$!

cleanup() {
    kill "${UI_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 45); do
    if curl -sSf "${URL}" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

BROWSER="$(command -v chromium || command -v chromium-browser || true)"
if [[ -n "${BROWSER}" ]]; then
    KIOSK_PROFILE="${DEVICE_ROOT}/kiosk_profile"
    PID_FILE="${LOGS_DIR}/kiosk_browser.pid"
    mkdir -p "${KIOSK_PROFILE}"
    EXTRA_FLAGS=(--user-data-dir="${KIOSK_PROFILE}")
    if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
        EXTRA_FLAGS+=(--ozone-platform=wayland --enable-features=UseOzonePlatform)
    fi
    if [[ "${WINDOW_MODE}" == "windowed" ]]; then
        EXTRA_FLAGS+=(--app="${URL}/?__theme=dark")
    else
        EXTRA_FLAGS+=(--kiosk "${URL}/?__theme=dark")
    fi
    "${BROWSER}" \
        --window-size=800,480 \
        --noerrdialogs \
        --disable-infobars \
        --disable-session-crashed-bubble \
        "${EXTRA_FLAGS[@]}" &
    BROWSER_PID=$!
    echo "${BROWSER_PID}" > "${PID_FILE}"
    wait "${BROWSER_PID}" || true
    rm -f "${PID_FILE}"
else
    echo "[ATFlower Kiosk] Browser not found — open ${URL} manually. Press Ctrl+C to stop."
    wait "${UI_PID}"
fi
