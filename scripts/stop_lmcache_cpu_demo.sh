#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

PID_FILE="${RUN_DIR}/lmcache.pid"

if [[ ! -f "${PID_FILE}" ]]; then
  echo "LMCache CPU offload demo is not running."
  exit 0
fi

pid="$(<"${PID_FILE}")"
if kill -0 "${pid}" >/dev/null 2>&1; then
  kill -- "-${pid}" >/dev/null 2>&1 || kill "${pid}" >/dev/null 2>&1 || true
  echo "Stopped LMCache CPU offload demo (group ${pid})."
else
  echo "LMCache CPU offload demo process ${pid} was already stopped."
fi

rm -f "${PID_FILE}"
