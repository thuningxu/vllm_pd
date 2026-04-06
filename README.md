# vLLM Disaggregated Prefill/Decode Demo

This directory contains host-side demos for running `openai/gpt-oss-20b` with
vLLM, LMCache, and Ray Serve on one machine with two NVIDIA GPUs.

The repo currently includes three working paths:

- raw vLLM disaggregated prefill/decode with a local NIXL proxy
- LMCache disaggregated prefill/decode with a local proxy
- in-process Ray Serve orchestration with LMCache prefill/decode deployments

The setup uses:

- GPU 0 for the prefill vLLM server
- GPU 1 for the decode vLLM server
- either a local proxy or a Ray Serve ingress that sends each request through
  prefill first, then forwards decode
- the current vLLM `NixlConnector` and LMCache PD flows

## Request flow

```text
client
  |
  | POST /v1/completions
  v
nixl_proxy.py
  |
  | 1. send prefill request with max_tokens=1 and kv_transfer_params
  v
prefill vLLM on :8100 (GPU 0)
  |
  | 2. compute prompt KV and return kv_transfer_params
  v
nixl_proxy.py
  |
  | 3. forward original decode request plus returned kv_transfer_params
  v
decode vLLM on :8200 (GPU 1)
  |
  | 4. NIXL inside vLLM pulls remote KV from the prefill worker
  |    and continues generation on GPU 1
  v
client
```

The proxy does not move KV tensors itself. It only passes `kv_transfer_params`
from the prefill response to the decode request. The actual transfer is done by
vLLM's `NixlConnector` inside the two backend servers.

## Files

- `demo.env`: editable defaults for ports, GPUs, and memory limits
- `app/nixl_proxy.py`: proxy that orchestrates prefill then decode
- `scripts/setup_host.sh`: creates a local virtualenv and installs dependencies
- `scripts/start_demo.sh`: starts prefill, decode, and proxy processes
- `scripts/status_demo.sh`: shows process status and configured ports
- `scripts/test_demo.sh`: sends a sample completion request to the proxy
- `scripts/stop_demo.sh`: stops all demo processes

## Default ports

- proxy API: `8000`
- prefill API: `8100`
- decode API: `8200`
- prefill NIXL side channel: `14579`
- decode NIXL side channel: `14580`

The start script checks these ports before launching.

## 1. Install dependencies

```bash
./scripts/setup_host.sh
```

If your Hugging Face environment requires auth:

```bash
source .venv/bin/activate
hf auth login
```

## 2. Start the demo

```bash
./scripts/start_demo.sh
```

This creates:

- `logs/prefill.log`
- `logs/decode.log`
- `logs/proxy.log`
- `run/*.pid`

Check status at any time:

```bash
./scripts/status_demo.sh
```

## 3. Send a test request

```bash
./scripts/test_demo.sh
```

You can also call the proxy directly:

```bash
curl -sS http://127.0.0.1:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openai/gpt-oss-20b",
    "prompt": "San Francisco is a",
    "max_tokens": 32,
    "temperature": 0
  }'
```

## 4. Stop the demo

```bash
./scripts/stop_demo.sh
```

## LMCache CPU Offload Demo

This repo also includes a separate single-server LMCache demo that offloads KV
cache to CPU memory on one GPU. This is useful for learning LMCache behavior
without combining it with disaggregated prefill/decode.

Files:

- `configs/lmcache-cpu-offload.yaml`: LMCache config for CPU RAM offload
- `scripts/start_lmcache_cpu_demo.sh`: starts one vLLM server with LMCache
- `scripts/stop_lmcache_cpu_demo.sh`: stops the LMCache demo
- `scripts/test_lmcache_cpu_demo.sh`: sends the same long prompt twice

Start it with:

```bash
./scripts/start_lmcache_cpu_demo.sh
```

Then run the repeat-prefix test:

```bash
./scripts/test_lmcache_cpu_demo.sh
```

Stop it with:

```bash
./scripts/stop_lmcache_cpu_demo.sh
```

Watch `logs/lmcache.log` for LMCache activity while the test runs.

## LMCache Disaggregated Demo

This repo also includes a subprocess-based LMCache prefill/decode demo. It is
useful if you want to study LMCache PD behavior without bringing Ray Serve into
the setup.

Files:

- `app/lmcache_pd_proxy.py`: local proxy for the LMCache PD flow
- `configs/lmcache-prefiller-config.yaml`: LMCache sender config
- `configs/lmcache-decoder-config.yaml`: LMCache receiver config
- `scripts/start_lmcache_disagg_demo.sh`: starts prefill, decode, and proxy
- `scripts/stop_lmcache_disagg_demo.sh`: stops the LMCache PD demo

Start it with:

```bash
./scripts/start_lmcache_disagg_demo.sh
```

Send a test request:

```bash
./.venv/bin/python app/generate_load.py \
  --host 127.0.0.1 \
  --port 9100 \
  --requests 1 \
  --concurrency 1 \
  --prompt-repetitions 160 \
  --max-tokens 256 \
  --unique-prefix
```

Stop it with:

```bash
./scripts/stop_lmcache_disagg_demo.sh
```

Watch `logs/lmcache_prefill.log`, `logs/lmcache_decode.log`, and
`logs/lmcache_proxy.log` for the handoff.

## Ray Serve In-Process Demo

This repo also includes an in-process Ray Serve version of the LMCache
disaggregated prefill/decode flow. This is the clean "one job" orchestration
path:

- one Ray Serve application
- one ingress deployment acting as the router
- one prefill deployment with an in-process vLLM engine on GPU 0
- one decode deployment with an in-process vLLM engine on GPU 1

Files:

- `app/ray_lmcache_serve.py`: Ray Serve app with ingress, prefill, and decode deployments
- `scripts/start_ray_serve_demo.sh`: starts the Ray Serve application on `:9400`
- `scripts/stop_ray_serve_demo.sh`: stops the Ray Serve application and Ray runtime

Request flow:

```text
client
  |
  | POST /v1/completions
  v
Ray Serve ingress on :9400
  |
  | 1. call prefill deployment on GPU 0
  v
PrefillDeployment
  |
  | 2. vLLM + LMCache produce prompt KV
  | 3. LMCache sends a PD-ready notification back to ingress
  v
Ray Serve ingress
  |
  | 4. call decode deployment on GPU 1 with the same disagg_spec
  v
DecodeDeployment
  |
  | 5. LMCache/NIXL pull the remote KV and continue generation
  v
client
```

Start it with:

```bash
./scripts/start_ray_serve_demo.sh
```

Health check:

```bash
curl -sS http://127.0.0.1:9400/healthz
```

Test request:

```bash
./.venv/bin/python app/generate_load.py \
  --host 127.0.0.1 \
  --port 9400 \
  --requests 1 \
  --concurrency 1 \
  --prompt-repetitions 120 \
  --max-tokens 128 \
  --unique-prefix
```

The response includes `ray_metadata` so you can see the split:

- `decode_gpu_ids`: decode deployment GPU assignment
- `prefill_ms`: prefill stage wall time
- `decode_ms`: decode stage wall time

Stop it with:

```bash
./scripts/stop_ray_serve_demo.sh
```

Watch `logs/ray_serve.log` for Ray Serve, vLLM, and LMCache activity.

## Tuning notes

- `MAX_MODEL_LEN=32768` is the current checked-in default for a pair of 24 GB L4s on this machine.
- `GPU_MEMORY_UTILIZATION=0.82` is also conservative. If startup succeeds with margin, raise it gradually.
- If a server fails to start, check the matching file under `logs/`.
- Disaggregated prefill is an experimental vLLM feature. Expect interface churn across vLLM versions.

## Upstream basis

This scaffold follows the vLLM disaggregated prefill example flow and the GPT-OSS vLLM install guidance:

- vLLM disaggregated prefilling docs
- vLLM `NixlConnector` usage guide
- vLLM GPT-OSS recipe using `uv pip install vllm --torch-backend=auto`

## Compatibility note

The current vLLM GPT-OSS recipe says support for Ada Lovelace is still being actively worked on. Since NVIDIA L4 is an Ada GPU, treat this demo as a best-effort setup rather than a guaranteed path.
