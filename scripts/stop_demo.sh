#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

stop_pid_file() {
  local pid_file="$1"
  local label="$2"

  if [[ ! -f "${pid_file}" ]]; then
    return
  fi

  local pid
  pid="$(<"${pid_file}")"
  if kill -0 "-${pid}" >/dev/null 2>&1 || kill -0 "${pid}" >/dev/null 2>&1; then
    kill "-${pid}" >/dev/null 2>&1 || kill "${pid}" >/dev/null 2>&1 || true
    for _ in {1..30}; do
      if ! kill -0 "-${pid}" >/dev/null 2>&1 && ! kill -0 "${pid}" >/dev/null 2>&1; then
        break
      fi
      sleep 1
    done
    if kill -0 "-${pid}" >/dev/null 2>&1 || kill -0 "${pid}" >/dev/null 2>&1; then
      kill -9 "-${pid}" >/dev/null 2>&1 || kill -9 "${pid}" >/dev/null 2>&1 || true
    fi
    echo "Stopped ${label} (group ${pid})."
  fi

  rm -f "${pid_file}"
}

stop_pid_file "${RUN_DIR}/proxy.pid" "proxy"
stop_pid_file "${RUN_DIR}/decode.pid" "decode"
stop_pid_file "${RUN_DIR}/prefill.pid" "prefill"
