#!/usr/bin/env bash
# =============================================================================
# ATFlower — Isolated Hailo Dataflow Compiler (DFC) Virtual Environment Setup
# Solves Colab Python 3.13 vs Hailo DFC v5.x (Python 3.10–3.12) automatically
# via `uv`, keeping DFC dependencies completely isolated from Colab PyTorch/Gradio.
#
# Usage:
#   bash scripts/install_hailo_dfc_venv.sh <wheel_path> [venv_dir] [target_hw_arch]
# =============================================================================
set -euo pipefail

WHEEL_PATH="${1:-}"
VENV_DIR="${2:-/content/hailo_dfc_venv}"
TARGET_HW_ARCH="${3:-hailo10h}"

if [[ -z "${WHEEL_PATH}" || ! -f "${WHEEL_PATH}" ]]; then
    echo "ERROR: Hailo DFC wheel not found: '${WHEEL_PATH}'" >&2
    echo "Download hailo_dataflow_compiler-5.x.x-py3-none-linux_x86_64.whl (for Hailo-10H) from" >&2
    echo "https://hailo.ai/developer-zone/software-downloads/ and place it in <DRIVE_ROOT>/99_tools/hailo_wheels/." >&2
    exit 1
fi

ARCH="$(uname -m)"
if [[ "${ARCH}" != "x86_64" ]]; then
    echo "ERROR: Hailo Dataflow Compiler requires x86_64 Linux (detected: ${ARCH})." >&2
    exit 1
fi

WHEEL_NAME="$(basename "${WHEEL_PATH}")"

# Validate DFC major version vs target_hw_arch (DFC 5.x for hailo10h/15, DFC 3.x for hailo8/8l)
if [[ "${WHEEL_NAME}" =~ hailo_dataflow_compiler-([0-9]+)\. ]]; then
    DFC_MAJOR="${BASH_REMATCH[1]}"
    if [[ "${TARGET_HW_ARCH}" == hailo10* || "${TARGET_HW_ARCH}" == hailo15* ]]; then
        if (( DFC_MAJOR < 5 )); then
            echo "ERROR: Incompatible DFC wheel '${WHEEL_NAME}' (v${DFC_MAJOR}.x) for target '${TARGET_HW_ARCH}'!" >&2
            echo "Raspberry Pi AI HAT+ 2 (Hailo-10H) strictly requires Hailo DFC v5.x (not v3.x)." >&2
            exit 2
        fi
    elif [[ "${TARGET_HW_ARCH}" == hailo8* ]]; then
        if (( DFC_MAJOR >= 5 )); then
            echo "ERROR: Incompatible DFC wheel '${WHEEL_NAME}' (v${DFC_MAJOR}.x) for target '${TARGET_HW_ARCH}'!" >&2
            echo "Hailo-8 / Hailo-8L strictly requires Hailo DFC v3.x (not v5.x)." >&2
            exit 2
        fi
    fi
fi

# Detect required Python version from wheel ABI tag (default 3.11 for py3-none wheels)
TARGET_PY="3.11"
if [[ "${WHEEL_NAME}" == *"cp310"* ]]; then
    TARGET_PY="3.10"
elif [[ "${WHEEL_NAME}" == *"cp311"* ]]; then
    TARGET_PY="3.11"
elif [[ "${WHEEL_NAME}" == *"cp312"* ]]; then
    TARGET_PY="3.12"
fi

echo "[ATFlower Hailo Venv] Target HW=${TARGET_HW_ARCH}, Wheel=${WHEEL_NAME}, Target Python=${TARGET_PY}"

# Check if existing venv has an unsupported Python (e.g. 3.13) and recreate cleanly if needed
if [[ -x "${VENV_DIR}/bin/python" ]]; then
    EXISTING_PY="$("${VENV_DIR}/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' 2>/dev/null || echo "")"
    if [[ "${EXISTING_PY}" != "3.10" && "${EXISTING_PY}" != "3.11" && "${EXISTING_PY}" != "3.12" ]]; then
        echo "[ATFlower Hailo Venv] Existing venv uses unsupported Python '${EXISTING_PY}'; recreating with Python ${TARGET_PY}..."
        rm -rf "${VENV_DIR}"
    fi
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    PYTHON_BIN="$(command -v "python${TARGET_PY}" || command -v python3.11 || command -v python3.10 || command -v python3.12 || true)"
    if [[ -n "${PYTHON_BIN}" ]]; then
        echo "[ATFlower Hailo Venv] Creating venv with system ${PYTHON_BIN} -> ${VENV_DIR}"
        "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    else
        echo "[ATFlower Hailo Venv] No local Python 3.10–3.12 found (e.g. Colab Python 3.13). Provisioning Python ${TARGET_PY} via uv..."
        if ! command -v uv >/dev/null 2>&1; then
            python3 -m pip install --quiet --no-cache-dir uv
        fi
        uv venv --python "${TARGET_PY}" --seed "${VENV_DIR}"
    fi
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
echo "[ATFlower Hailo Venv] Active Python: $(python --version)"
pip install --quiet --upgrade pip setuptools wheel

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
