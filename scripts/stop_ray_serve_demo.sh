#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

PID_FILE="${RUN_DIR}/ray_serve_demo.pid"
stopped_any=0

if is_pid_running "${PID_FILE}"; then
  pid="$(<"${PID_FILE}")"
  kill -- "-${pid}" >/dev/null 2>&1 || kill "${pid}" >/dev/null 2>&1 || true
  stopped_any=1
fi

rm -f "${PID_FILE}"

pkill -f "app/ray_lmcache_serve.py --host 127.0.0.1 --port ${RAY_SERVE_PORT}" >/dev/null 2>&1 || true
pkill -f "ray::ServeReplica:ray_lmcache_demo:" >/dev/null 2>&1 || true
pkill -f "ray::ProxyActor" >/dev/null 2>&1 || true
pkill -f "VLLM::EngineCore" >/dev/null 2>&1 || true

sleep 2

pgrep -f "app/ray_lmcache_serve.py --host 127.0.0.1 --port ${RAY_SERVE_PORT}" | xargs -r kill -9 >/dev/null 2>&1 || true
pgrep -f "ray::ServeReplica:ray_lmcache_demo:" | xargs -r kill -9 >/dev/null 2>&1 || true
pgrep -f "ray::ProxyActor" | xargs -r kill -9 >/dev/null 2>&1 || true
pgrep -f "VLLM::EngineCore" | xargs -r kill -9 >/dev/null 2>&1 || true

if [[ -x "${VENV_DIR}/bin/ray" ]]; then
  "${VENV_DIR}/bin/ray" stop --force >/dev/null 2>&1 || true
fi

sleep 2

if [[ "${stopped_any}" -eq 0 ]]; then
  echo "Ray Serve demo was not tracked by PID file. Attempted best-effort cleanup."
else
  echo "Stopped Ray Serve demo."
fi
