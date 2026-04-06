#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1091
source "$(cd "$(dirname "$0")" && pwd)/common.sh"

required_cmd curl

curl -sS "http://127.0.0.1:${PROXY_PORT}/v1/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"${MODEL_NAME}"'",
    "prompt": "Write two concise sentences explaining what disaggregated prefill/decode does.",
    "max_tokens": 64,
    "temperature": 0
  }'

echo
