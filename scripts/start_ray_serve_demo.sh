#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

required_cmd ss
required_cmd nohup
required_cmd setsid
check_gpus
activate_venv

assert_port_free "${RAY_SERVE_PORT}"
assert_port_free "${RAY_LMCACHE_PD_PROXY_ZMQ_PORT}"
assert_port_free "${RAY_LMCACHE_PD_DECODE_INIT_PORT}"
assert_port_free "${RAY_LMCACHE_PD_DECODE_ALLOC_PORT}"

PID_FILE="${RUN_DIR}/ray_serve_demo.pid"
if is_pid_running "${PID_FILE}"; then
  echo "Ray Serve demo is already running. Use scripts/stop_ray_serve_demo.sh first." >&2
  exit 1
fi

cd "${ROOT_DIR}"
nohup setsid env PYTHONHASHSEED=0 "${VENV_DIR}/bin/python" app/ray_lmcache_serve.py \
  --host 127.0.0.1 \
  --port "${RAY_SERVE_PORT}" \
  --proxy-zmq-port "${RAY_LMCACHE_PD_PROXY_ZMQ_PORT}" \
  --decode-init-port "${RAY_LMCACHE_PD_DECODE_INIT_PORT}" \
  --decode-alloc-port "${RAY_LMCACHE_PD_DECODE_ALLOC_PORT}" \
  > "${LOG_DIR}/ray_serve.log" 2>&1 &
echo $! > "${PID_FILE}"

wait_for_http_or_pid "http://127.0.0.1:${RAY_SERVE_PORT}/healthz" "${PID_FILE}" 1800 || {
  ./scripts/stop_ray_serve_demo.sh
  exit 1
}

echo "Ray Serve LMCache demo is ready."
echo "Ingress: http://127.0.0.1:${RAY_SERVE_PORT}"
