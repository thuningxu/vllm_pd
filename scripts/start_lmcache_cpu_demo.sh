#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

required_cmd ss
required_cmd curl
required_cmd nohup
required_cmd setsid
required_cmd nvidia-smi
activate_venv

assert_port_free "${LMCACHE_PORT}"

LMCACHE_PID_FILE="${RUN_DIR}/lmcache.pid"
if is_pid_running "${LMCACHE_PID_FILE}"; then
  echo "LMCache CPU offload demo is already running. Use scripts/stop_lmcache_cpu_demo.sh first." >&2
  exit 1
fi

cd "${ROOT_DIR}"

CONFIG_PATH="${ROOT_DIR}/configs/lmcache-cpu-offload.yaml"
export LMCACHE_CONFIG_FILE="${CONFIG_PATH}"

nohup setsid env \
  CUDA_VISIBLE_DEVICES="${LMCACHE_GPU}" \
  LMCACHE_CONFIG_FILE="${CONFIG_PATH}" \
  "${VENV_DIR}/bin/vllm" serve "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${LMCACHE_PORT}" \
  --enforce-eager \
  --max-model-len "${LMCACHE_MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
  > "${LOG_DIR}/lmcache.log" 2>&1 &
echo $! > "${LMCACHE_PID_FILE}"

wait_for_http_or_pid "http://127.0.0.1:${LMCACHE_PORT}/v1/models" "${LMCACHE_PID_FILE}" 1800 || {
  ./scripts/stop_lmcache_cpu_demo.sh
  exit 1
}

echo "LMCache CPU offload demo is ready."
echo "Server: http://127.0.0.1:${LMCACHE_PORT}"
