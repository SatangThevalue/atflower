#!/usr/bin/env bash
# Configure private DagsHub DVC Remote auth into gitignored `.dvc/config.local` (chmod 600).
# Usage:
#   DAGSHUB_USERNAME=SatangThevalue DAGSHUB_TOKEN=<token> bash scripts/setup_dvc_dagshub.sh
set -euo pipefail

USER_VAL="${DAGSHUB_USERNAME:-${MLFLOW_TRACKING_USERNAME:-SatangThevalue}}"
TOKEN_VAL="${DAGSHUB_TOKEN:-${MLFLOW_TRACKING_PASSWORD:-}}"
REMOTE_URL="${DVC_REMOTE_URL:-https://dagshub.com/SatangThevalue/atflower.dvc}"

if [[ -z "${TOKEN_VAL}" ]]; then
  echo "ERROR: Please set DAGSHUB_TOKEN environment variable first (never commit tokens to Git)."
  exit 1
fi

mkdir -p .dvc
cat > .dvc/config.local <<EOF
['remote "origin"']
    url = ${REMOTE_URL}
    auth = basic
    user = ${USER_VAL}
    password = ${TOKEN_VAL}
EOF
chmod 600 .dvc/config.local
echo "Configured private DagsHub DVC auth -> .dvc/config.local (chmod 600, gitignored)."
