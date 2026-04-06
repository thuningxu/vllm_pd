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

assert_port_free "${PROXY_PORT}"
assert_port_free "${PREFILL_PORT}"
assert_port_free "${DECODE_PORT}"
assert_port_free "${PREFILL_KV_PORT}"
assert_port_free "${DECODE_KV_PORT}"

PREFILL_PID_FILE="${RUN_DIR}/prefill.pid"
DECODE_PID_FILE="${RUN_DIR}/decode.pid"
PROXY_PID_FILE="${RUN_DIR}/proxy.pid"

if is_pid_running "${PREFILL_PID_FILE}" || is_pid_running "${DECODE_PID_FILE}" || is_pid_running "${PROXY_PID_FILE}"; then
  echo "A demo process is already running. Use scripts/stop_demo.sh first." >&2
  exit 1
fi

NIXL_KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_load_failure_policy":"fail"}'

cd "${ROOT_DIR}"

nohup setsid env CUDA_VISIBLE_DEVICES="${PREFILL_GPU}" \
  UCX_NET_DEVICES=all \
  VLLM_NIXL_SIDE_CHANNEL_HOST="${VLLM_HOST_IP}" \
  VLLM_NIXL_SIDE_CHANNEL_PORT="${PREFILL_KV_PORT}" \
  "${VENV_DIR}/bin/vllm" serve "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${PREFILL_PORT}" \
  --enforce-eager \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-transfer-config "${NIXL_KV_CONFIG}" \
  > "${LOG_DIR}/prefill.log" 2>&1 &
echo $! > "${PREFILL_PID_FILE}"

nohup setsid env CUDA_VISIBLE_DEVICES="${DECODE_GPU}" \
  UCX_NET_DEVICES=all \
  VLLM_NIXL_SIDE_CHANNEL_HOST="${VLLM_HOST_IP}" \
  VLLM_NIXL_SIDE_CHANNEL_PORT="${DECODE_KV_PORT}" \
  "${VENV_DIR}/bin/vllm" serve "${MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${DECODE_PORT}" \
  --enforce-eager \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-transfer-config "${NIXL_KV_CONFIG}" \
  > "${LOG_DIR}/decode.log" 2>&1 &
echo $! > "${DECODE_PID_FILE}"

wait_for_http_or_pid "http://127.0.0.1:${PREFILL_PORT}/v1/models" "${PREFILL_PID_FILE}" 1800 || {
  ./scripts/stop_demo.sh
  exit 1
}
wait_for_http_or_pid "http://127.0.0.1:${DECODE_PORT}/v1/models" "${DECODE_PID_FILE}" 1800 || {
  ./scripts/stop_demo.sh
  exit 1
}

nohup setsid "${VENV_DIR}/bin/python" app/nixl_proxy.py \
  --host 127.0.0.1 \
  --port "${PROXY_PORT}" \
  --prefiller-hosts 127.0.0.1 \
  --prefiller-ports "${PREFILL_PORT}" \
  --decoder-hosts 127.0.0.1 \
  --decoder-ports "${DECODE_PORT}" \
  > "${LOG_DIR}/proxy.log" 2>&1 &
echo $! > "${PROXY_PID_FILE}"

wait_for_http_or_pid "http://127.0.0.1:${PROXY_PORT}/healthz" "${PROXY_PID_FILE}" 120 || {
  ./scripts/stop_demo.sh
  exit 1
}

echo "Demo is ready."
echo "Proxy:   http://127.0.0.1:${PROXY_PORT}"
echo "Prefill: http://127.0.0.1:${PREFILL_PORT}"
echo "Decode:  http://127.0.0.1:${DECODE_PORT}"
