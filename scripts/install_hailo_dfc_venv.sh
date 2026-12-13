#!/usr/bin/env bash
# =============================================================================
# ATFlower — Isolated Hailo Dataflow Compiler (DFC) Virtual Environment Setup
# Creates a dedicated Python venv so Hailo DFC's pinned numpy/matplotlib versions
# NEVER conflict with Colab's PyTorch, Ultralytics, or Gradio packages.
#
# Usage:
#   bash scripts/install_hailo_dfc_venv.sh <wheel_path> [venv_dir]
# =============================================================================
set -euo pipefail

WHEEL_PATH="${1:-}"
VENV_DIR="${2:-/content/hailo_dfc_venv}"

if [[ -z "${WHEEL_PATH}" || ! -f "${WHEEL_PATH}" ]]; then
    echo "ERROR: Hailo DFC wheel not found: '${WHEEL_PATH}'" >&2
    echo "Download hailo_dataflow_compiler-*.whl from Hailo Developer Zone and place it in <DRIVE_ROOT>/99_tools/hailo_wheels/." >&2
    exit 1
fi

ARCH="$(uname -m)"
if [[ "${ARCH}" != "x86_64" ]]; then
    echo "ERROR: Hailo Dataflow Compiler requires x86_64 Linux (detected: ${ARCH})." >&2
    exit 1
fi

# Prefer Python 3.10 if installed (common Hailo DFC wheel target), fallback to python3
PYTHON_BIN="$(command -v python3.10 || command -v python3)"
echo "[ATFlower Hailo Venv] Using Python: ${PYTHON_BIN} -> ${VENV_DIR}"

if [[ ! -d "${VENV_DIR}" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip setuptools wheel

# Install graphviz system dep silently if apt-get exists and graphviz is missing
if command -v apt-get >/dev/null 2>&1 && ! command -v dot >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq graphviz graphviz-dev >/dev/null 2>&1 || true
fi

echo "[ATFlower Hailo Venv] Installing Hailo DFC wheel: ${WHEEL_PATH}"
pip install --no-cache-dir "${WHEEL_PATH}"
pip install --no-cache-dir ultralytics onnx onnxruntime PyYAML Pillow

echo "[ATFlower Hailo Venv] Verifying Hailo SDK import..."
python -c "import hailo_sdk_client; print('Hailo SDK OK:', getattr(hailo_sdk_client, '__version__', 'installed'))"
echo "[ATFlower Hailo Venv] Ready at ${VENV_DIR}"
