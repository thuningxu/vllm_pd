#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

show_status() {
  local pid_file="$1"
  local label="$2"
  if is_pid_running "${pid_file}"; then
    echo "${label}: running (pid $(<"${pid_file}"))"
  else
    echo "${label}: stopped"
  fi
}

show_status "${RUN_DIR}/prefill.pid" "prefill"
show_status "${RUN_DIR}/decode.pid" "decode"
show_status "${RUN_DIR}/proxy.pid" "proxy"

echo
echo "Configured ports:"
echo "  proxy=${PROXY_PORT}"
echo "  prefill=${PREFILL_PORT}"
echo "  decode=${DECODE_PORT}"
echo "  kv_proxy=${KV_PROXY_PORT}"
echo "  prefill_kv=${PREFILL_KV_PORT}"
echo "  decode_kv=${DECODE_KV_PORT}"
