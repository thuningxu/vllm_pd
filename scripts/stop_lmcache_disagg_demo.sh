#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

stop_pid_group() {
  local pid_file="$1"
  if ! is_pid_running "${pid_file}"; then
    return 1
  fi
  local pid
  pid="$(<"${pid_file}")"
  kill -- "-${pid}" >/dev/null 2>&1 || kill "${pid}" >/dev/null 2>&1 || true
  rm -f "${pid_file}"
}

stopped=0
for pid_file in \
  "${RUN_DIR}/lmcache_proxy.pid" \
  "${RUN_DIR}/lmcache_decode.pid" \
  "${RUN_DIR}/lmcache_prefill.pid"; do
  if stop_pid_group "${pid_file}"; then
    stopped=1
  fi
done

if [[ "${stopped}" -eq 1 ]]; then
  echo "Stopped LMCache disaggregated demo."
else
  echo "LMCache disaggregated demo is not running."
fi
