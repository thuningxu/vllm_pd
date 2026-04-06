#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}"

export UV_CACHE_DIR="${ROOT_DIR}/.uv-cache"
export HF_HOME="${ROOT_DIR}/.hf"
mkdir -p "${UV_CACHE_DIR}" "${HF_HOME}"

required_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Missing required command: ${cmd}" >&2
    exit 1
  fi
}

required_cmd uv
required_cmd python3

if [[ ! -d .venv ]]; then
  uv venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

uv pip install --upgrade pip setuptools wheel
uv pip install quart aiohttp httpx fastapi uvicorn 'ray[serve]' huggingface_hub hf-transfer msgpack nixl lmcache
uv pip install vllm --torch-backend=auto

echo
echo "Host setup complete."
echo "If Hugging Face access is required in your environment, run:"
echo "  source .venv/bin/activate && hf auth login"
