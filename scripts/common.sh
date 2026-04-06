#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/demo.env"

if [[ -f "${ENV_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
fi

: "${MODEL_NAME:=openai/gpt-oss-20b}"
: "${PREFILL_GPU:=0}"
: "${DECODE_GPU:=1}"
: "${VLLM_HOST_IP:=127.0.0.1}"
: "${PROXY_PORT:=8000}"
: "${PREFILL_PORT:=8100}"
: "${DECODE_PORT:=8200}"
: "${KV_PROXY_PORT:=30001}"
: "${PREFILL_KV_PORT:=14579}"
: "${DECODE_KV_PORT:=14580}"
: "${LMCACHE_PORT:=8300}"
: "${LMCACHE_GPU:=0}"
: "${LMCACHE_PD_PROXY_PORT:=9100}"
: "${LMCACHE_PD_PREFILL_PORT:=7100}"
: "${LMCACHE_PD_DECODE_PORT:=7200}"
: "${LMCACHE_PD_PREFILL_GPU:=0}"
: "${LMCACHE_PD_DECODE_GPU:=1}"
: "${LMCACHE_PD_PROXY_ZMQ_PORT:=7500}"
: "${LMCACHE_PD_DECODE_INIT_PORT:=7300}"
: "${LMCACHE_PD_DECODE_ALLOC_PORT:=7400}"
: "${RAY_SERVE_PORT:=9400}"
: "${RAY_LMCACHE_PD_PROXY_ZMQ_PORT:=17500}"
: "${RAY_LMCACHE_PD_DECODE_INIT_PORT:=17300}"
: "${RAY_LMCACHE_PD_DECODE_ALLOC_PORT:=17400}"
: "${GPU_MEMORY_UTILIZATION:=0.82}"
: "${MAX_MODEL_LEN:=4096}"
: "${LMCACHE_MAX_MODEL_LEN:=32768}"
: "${LMCACHE_CPU_OFFLOAD_GB:=8}"
: "${LOG_DIR:=logs}"
: "${RUN_DIR:=run}"
: "${VENV_DIR:=.venv}"

LOG_DIR="${ROOT_DIR}/${LOG_DIR}"
RUN_DIR="${ROOT_DIR}/${RUN_DIR}"
VENV_DIR="${ROOT_DIR}/${VENV_DIR}"

mkdir -p "${LOG_DIR}" "${RUN_DIR}"

required_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Missing required command: ${cmd}" >&2
    exit 1
  fi
}

require_venv() {
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Missing virtual environment at ${VENV_DIR}. Run scripts/setup_host.sh first." >&2
    exit 1
  fi
}

activate_venv() {
  require_venv
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
}

assert_port_free() {
  local port="$1"
  if ss -ltn "( sport = :${port} )" | tail -n +2 | grep -q .; then
    echo "Port ${port} is already in use." >&2
    exit 1
  fi
}

wait_for_http() {
  local url="$1"
  local timeout="${2:-300}"
  local start_ts
  start_ts="$(date +%s)"
  until curl -fsS "${url}" >/dev/null 2>&1; do
    if (( "$(date +%s)" - start_ts >= timeout )); then
      echo "Timed out waiting for ${url}" >&2
      exit 1
    fi
    sleep 2
  done
}

wait_for_http_or_pid() {
  local url="$1"
  local pid_file="$2"
  local timeout="${3:-300}"
  local start_ts
  start_ts="$(date +%s)"
  until curl -fsS "${url}" >/dev/null 2>&1; do
    if ! is_pid_running "${pid_file}"; then
      echo "Process from ${pid_file} exited before ${url} became ready." >&2
      return 1
    fi
    if (( "$(date +%s)" - start_ts >= timeout )); then
      echo "Timed out waiting for ${url}" >&2
      return 1
    fi
    sleep 2
  done
}

check_gpus() {
  required_cmd nvidia-smi
  local count
  count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  if (( count < 2 )); then
    echo "Expected at least 2 GPUs, found ${count}." >&2
    exit 1
  fi
}

is_pid_running() {
  local pid_file="$1"
  [[ -f "${pid_file}" ]] || return 1
  local pid
  pid="$(<"${pid_file}")"
  kill -0 "${pid}" >/dev/null 2>&1
}
