#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

required_cmd ss
required_cmd curl
required_cmd nohup
required_cmd setsid
check_gpus
activate_venv

assert_port_free "${LMCACHE_PD_PROXY_PORT}"
assert_port_free "${LMCACHE_PD_PREFILL_PORT}"
assert_port_free "${LMCACHE_PD_DECODE_PORT}"
assert_port_free "${LMCACHE_PD_PROXY_ZMQ_PORT}"
assert_port_free "${LMCACHE_PD_DECODE_INIT_PORT}"
assert_port_free "${LMCACHE_PD_DECODE_ALLOC_PORT}"

PREFILL_PID_FILE="${RUN_DIR}/lmcache_prefill.pid"
DECODE_PID_FILE="${RUN_DIR}/lmcache_decode.pid"
PROXY_PID_FILE="${RUN_DIR}/lmcache_proxy.pid"

if is_pid_running "${PREFILL_PID_FILE}" || is_pid_running "${DECODE_PID_FILE}" || is_pid_running "${PROXY_PID_FILE}"; then
  echo "An LMCache disaggregated demo process is already running. Use scripts/stop_lmcache_disagg_demo.sh first." >&2
  exit 1
fi

LM_KV_PREFILL='{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_producer","kv_connector_extra_config":{"discard_partial_chunks":false,"lmcache_rpc_port":"producer1"}}'
LM_KV_DECODE='{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_consumer","kv_connector_extra_config":{"discard_partial_chunks":false,"lmcache_rpc_port":"consumer1"}}'

cd "${ROOT_DIR}"

PYTHONHASHSEED=0 \
nohup setsid env CUDA_VISIBLE_DEVICES="${LMCACHE_PD_PREFILL_GPU}" \
  UCX_TLS=cuda_ipc,cuda_copy,tcp \
  UCX_NET_DEVICES=all \
  LMCACHE_USE_EXPERIMENTAL=True \
  VLLM_ENABLE_V1_MULTIPROCESSING=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn \
  LMCACHE_CONFIG_FILE="${ROOT_DIR}/configs/lmcache-prefiller-config.yaml" \
  "${VENV_DIR}/bin/vllm" serve "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${LMCACHE_PD_PREFILL_PORT}" \
  --enforce-eager \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-transfer-config "${LM_KV_PREFILL}" \
  > "${LOG_DIR}/lmcache_prefill.log" 2>&1 &
echo $! > "${PREFILL_PID_FILE}"

PYTHONHASHSEED=0 \
nohup setsid env CUDA_VISIBLE_DEVICES="${LMCACHE_PD_DECODE_GPU}" \
  UCX_TLS=cuda_ipc,cuda_copy,tcp \
  UCX_NET_DEVICES=all \
  LMCACHE_USE_EXPERIMENTAL=True \
  VLLM_ENABLE_V1_MULTIPROCESSING=1 \
  VLLM_WORKER_MULTIPROC_METHOD=spawn \
  LMCACHE_CONFIG_FILE="${ROOT_DIR}/configs/lmcache-decoder-config.yaml" \
  "${VENV_DIR}/bin/vllm" serve "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${LMCACHE_PD_DECODE_PORT}" \
  --enforce-eager \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-transfer-config "${LM_KV_DECODE}" \
  > "${LOG_DIR}/lmcache_decode.log" 2>&1 &
echo $! > "${DECODE_PID_FILE}"

wait_for_http_or_pid "http://127.0.0.1:${LMCACHE_PD_PREFILL_PORT}/v1/models" "${PREFILL_PID_FILE}" 1800 || {
  ./scripts/stop_lmcache_disagg_demo.sh
  exit 1
}
wait_for_http_or_pid "http://127.0.0.1:${LMCACHE_PD_DECODE_PORT}/v1/models" "${DECODE_PID_FILE}" 1800 || {
  ./scripts/stop_lmcache_disagg_demo.sh
  exit 1
}

PYTHONHASHSEED=0 \
nohup setsid "${VENV_DIR}/bin/python" app/lmcache_pd_proxy.py \
  --host 127.0.0.1 \
  --port "${LMCACHE_PD_PROXY_PORT}" \
  --prefiller-hosts 127.0.0.1 \
  --prefiller-ports "${LMCACHE_PD_PREFILL_PORT}" \
  --decoder-hosts 127.0.0.1 \
  --decoder-ports "${LMCACHE_PD_DECODE_PORT}" \
  --decoder-init-ports "${LMCACHE_PD_DECODE_INIT_PORT}" \
  --decoder-alloc-ports "${LMCACHE_PD_DECODE_ALLOC_PORT}" \
  --proxy-host 127.0.0.1 \
  --proxy-port "${LMCACHE_PD_PROXY_ZMQ_PORT}" \
  > "${LOG_DIR}/lmcache_proxy.log" 2>&1 &
echo $! > "${PROXY_PID_FILE}"

wait_for_http_or_pid "http://127.0.0.1:${LMCACHE_PD_PROXY_PORT}/healthz" "${PROXY_PID_FILE}" 120 || {
  ./scripts/stop_lmcache_disagg_demo.sh
  exit 1
}

echo "LMCache disaggregated demo is ready."
echo "Proxy:   http://127.0.0.1:${LMCACHE_PD_PROXY_PORT}"
echo "Prefill: http://127.0.0.1:${LMCACHE_PD_PREFILL_PORT}"
echo "Decode:  http://127.0.0.1:${LMCACHE_PD_DECODE_PORT}"
