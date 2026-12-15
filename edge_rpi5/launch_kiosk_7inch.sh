#!/usr/bin/env bash
# Launch ATFlower 7-inch DSI Touchscreen Kiosk UI (800x480) on Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H).
# Usage: bash edge_rpi5/launch_kiosk_7inch.sh [EXPERIMENT_ID] [PORT]
set -euo pipefail

EXP_ID="${1:-flower_count_v1}"
PORT="${2:-7860}"
URL="http://127.0.0.1:${PORT}"

echo "[ATFlower Kiosk] Starting Gradio 7-inch (800x480) UI on ${URL} (exp=${EXP_ID})..."
atflower ui \
  --mode kiosk_7inch \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --runs-dir "./runs/${EXP_ID}" \
  --exports-dir "./exports/${EXP_ID}" \
  --reports-dir "./reports/${EXP_ID}" &
UI_PID=$!

cleanup() {
  kill "${UI_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 30); do
  if curl -sSf "${URL}" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if command -v chromium-browser >/dev/null 2>&1; then
  chromium-browser --kiosk --window-size=800,480 --noerrdialogs --disable-infobars "${URL}"
elif command -v chromium >/dev/null 2>&1; then
  chromium --kiosk --window-size=800,480 --noerrdialogs --disable-infobars "${URL}"
else
  echo "[ATFlower Kiosk] Browser not found — open ${URL} manually. Press Ctrl+C to stop."
  wait "${UI_PID}"
fi
