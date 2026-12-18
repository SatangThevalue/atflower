#!/usr/bin/env bash
# =============================================================================
# ATFlower — Install / Uninstall Turnkey Autostart on Raspberry Pi 5 (7-inch 800x480)
#
# Sets up 2 coordinated layers so powering on the Raspberry Pi 5 boots straight
# into the ATFlower 7-inch DSI Touchscreen Inspection & API Dispatch UI:
#   Layer 1: systemd service (/etc/systemd/system/atflower-ui.service, Restart=always)
#   Layer 2: Chromium Kiosk (800x480) via ~/.config/labwc/autostart (Wayland)
#            and ~/.config/autostart/atflower-kiosk.desktop (X11/LXDE fallback)
#
# User-agnostic paths (NO hardcoded operator username):
#   Code  : ~/atflower_device/app
#   Models: ~/atflower_device/models
#   Config: ~/atflower_device/config/api_settings.json
#   Logs  : ~/atflower_device/logs
#
# Usage:
#   bash edge_rpi5/install_autostart_rpi5.sh               # Install & enable autostart (LAN 0.0.0.0:7860)
#   bash edge_rpi5/install_autostart_rpi5.sh --local-only  # Install with 127.0.0.1 only
#   bash edge_rpi5/install_autostart_rpi5.sh --uninstall   # Disable & remove autostart
# =============================================================================
set -euo pipefail

ACTION="install"
BIND_HOST="${ATFLOWER_HOST:-0.0.0.0}"
for arg in "$@"; do
    case "${arg}" in
        --uninstall|uninstall)
            ACTION="uninstall"
            ;;
        --local-only)
            BIND_HOST="127.0.0.1"
            ;;
    esac
done

PORT="${ATFLOWER_PORT:-7860}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEVICE_ROOT="${ATFLOWER_DEVICE_ROOT:-${HOME}/atflower_device}"
MODELS_DIR="${DEVICE_ROOT}/models"
CONFIG_FILE="${DEVICE_ROOT}/config/api_settings.json"
LOGS_DIR="${DEVICE_ROOT}/logs"
SERVICE_NAME="atflower-ui.service"
SERVICE_PATH="/etc/systemd/system/${SERVICE_NAME}"
KIOSK_HELPER="${DEVICE_ROOT}/open_kiosk_browser.sh"
LABWC_AUTOSTART="${HOME}/.config/labwc/autostart"
DESKTOP_AUTOSTART="${HOME}/.config/autostart/atflower-kiosk.desktop"
DESKTOP_SHORTCUT="${HOME}/Desktop/ATFlower_Kiosk.desktop"
RUN_USER="${USER:-$(id -un)}"

if [[ "${ACTION}" == "uninstall" ]]; then
    echo "[ATFlower Autostart] Disabling and removing autostart configuration..."
    sudo systemctl disable --now "${SERVICE_NAME}" 2>/dev/null || true
    sudo rm -f "${SERVICE_PATH}"
    sudo systemctl daemon-reload
    rm -f "${DESKTOP_AUTOSTART}" "${DESKTOP_SHORTCUT}" "${KIOSK_HELPER}" "${LOGS_DIR}/kiosk_browser.pid"
    if [[ -f "${LABWC_AUTOSTART}" ]]; then
        grep -v "open_kiosk_browser.sh" "${LABWC_AUTOSTART}" > "${LABWC_AUTOSTART}.tmp" || true
        mv "${LABWC_AUTOSTART}.tmp" "${LABWC_AUTOSTART}"
    fi
    echo "[ATFlower Autostart] Uninstalled cleanly."
    exit 0
fi

VENV_BIN="${APP_DIR}/.venv/bin/atflower"
if [[ ! -x "${VENV_BIN}" ]]; then
    echo "ERROR: ${VENV_BIN} not found. Run 'bash edge_rpi5/setup_rpi5.sh' first!" >&2
    exit 1
fi

mkdir -p "${MODELS_DIR}" "${DEVICE_ROOT}/config" "${LOGS_DIR}"
mkdir -p "${HOME}/.config/labwc" "${HOME}/.config/autostart"

echo "[1/3] Installing systemd service: ${SERVICE_PATH} (user=${RUN_USER})..."
sudo tee "${SERVICE_PATH}" >/dev/null <<EOF
[Unit]
Description=ATFlower Edible Flower Counting & Quality Inspection UI (7-inch Kiosk)
After=network-online.target multi-user.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
WorkingDirectory=${APP_DIR}
Environment=PYTHONUNBUFFERED=1
ExecStart=${VENV_BIN} --config ${APP_DIR}/configs/pipeline.yaml ui --mode kiosk_7inch --host ${BIND_HOST} --port ${PORT} --exports-dir ${MODELS_DIR} --api-settings-file ${CONFIG_FILE} --dispatch-log-dir ${LOGS_DIR}
Restart=always
RestartSec=3
StandardOutput=append:${LOGS_DIR}/atflower_ui.log
StandardError=append:${LOGS_DIR}/atflower_ui.log

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}"

echo "[2/3] Writing 7-inch (800x480) Chromium Kiosk browser launcher: ${KIOSK_HELPER}..."
cat > "${KIOSK_HELPER}" <<EOF
#!/usr/bin/env bash
# Wait for local ATFlower UI server, then open fullscreen 800x480 Chromium Kiosk
URL="http://127.0.0.1:${PORT}"
for _ in \$(seq 1 60); do
    if curl -sSf "\${URL}" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

BROWSER="\$(command -v chromium || command -v chromium-browser || true)"
if [[ -z "\${BROWSER}" ]]; then
    echo "[ATFlower Kiosk] Chromium not found." >&2
    exit 1
fi

KIOSK_PROFILE="${DEVICE_ROOT}/kiosk_profile"
PID_FILE="${LOGS_DIR}/kiosk_browser.pid"
mkdir -p "\${KIOSK_PROFILE}"

EXTRA_FLAGS=(--user-data-dir="\${KIOSK_PROFILE}")
if [[ -n "\${WAYLAND_DISPLAY:-}" ]]; then
    EXTRA_FLAGS+=(--ozone-platform=wayland --enable-features=UseOzonePlatform)
fi

echo "\$\$" > "\${PID_FILE}"
exec "\${BROWSER}" \\
    "\${EXTRA_FLAGS[@]}" \\
    --kiosk \\
    --window-size=800,480 \\
    --noerrdialogs \\
    --disable-infobars \\
    --disable-session-crashed-bubble \\
    --check-for-update-interval=31536000 \\
    --autoplay-policy=no-user-gesture-required \\
    "\${URL}/?__theme=dark"
EOF
chmod +x "${KIOSK_HELPER}"

echo "[3/3] Registering Desktop Autostart (Wayland labwc + X11 .desktop + Desktop Shortcut)..."
if [[ ! -f "${LABWC_AUTOSTART}" ]] || ! grep -q "open_kiosk_browser.sh" "${LABWC_AUTOSTART}"; then
    echo "${KIOSK_HELPER} &" >> "${LABWC_AUTOSTART}"
fi

cat > "${DESKTOP_AUTOSTART}" <<EOF
[Desktop Entry]
Type=Application
Name=ATFlower 7-inch Kiosk UI
Comment=Auto-launch ATFlower 800x480 Flower Inspection UI
Exec=${KIOSK_HELPER}
Terminal=false
X-GNOME-Autostart-enabled=true
EOF

if [[ -d "${HOME}/Desktop" ]]; then
    cp "${DESKTOP_AUTOSTART}" "${DESKTOP_SHORTCUT}"
    chmod +x "${DESKTOP_SHORTCUT}"
fi

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || true)"
echo ""
echo "============================================================================"
echo " ATFlower Autostart Installed Successfully!"
echo " - Service status : sudo systemctl status ${SERVICE_NAME}"
echo " - Live logs      : journalctl -u ${SERVICE_NAME} -f"
echo " - Bind Address   : ${BIND_HOST}:${PORT}"
if [[ "${BIND_HOST}" == "0.0.0.0" && -n "${LAN_IP}" ]]; then
echo " - LAN Web UI     : http://${LAN_IP}:${PORT}  (or http://$(hostname).local:${PORT})"
echo " - Default PIN    : 0000 (for .zip upload / model delete / settings)"
fi
echo " - Models folder  : ${MODELS_DIR} (user-agnostic!)"
echo " - Reminder       : Enable Desktop Autologin via 'sudo raspi-config'"
echo "                    (System Options -> Boot / Auto Login -> Desktop Autologin)"
echo " - To test now    : sudo reboot"
echo " - To uninstall   : bash ${APP_DIR}/edge_rpi5/install_autostart_rpi5.sh --uninstall"
echo "============================================================================"
