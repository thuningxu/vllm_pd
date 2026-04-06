#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

activate_venv

"${VENV_DIR}/bin/python" app/lmcache_cpu_reuse_test.py \
  --host 127.0.0.1 \
  --port "${LMCACHE_PORT}"
