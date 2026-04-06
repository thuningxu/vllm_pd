#!/usr/bin/env python3
import argparse
import asyncio
import os
import signal
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import msgspec
import ray
import yaml
import zmq
from fastapi import FastAPI, HTTPException, Request
from lmcache.v1.storage_backend.pd_backend import PDMsg, ProxyNotif as LMCacheProxyNotif
from ray import serve
from ray.serve.handle import DeploymentHandle
from vllm import AsyncLLMEngine, SamplingParams
from vllm.config.kv_transfer import KVTransferConfig
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind

ROOT_DIR = Path(__file__).resolve().parent.parent

# This is the "Option 1" architecture: one Ray Serve application with three
# deployments. Prefill and decode each own an in-process AsyncLLMEngine, and
# the ingress deployment replaces the old external proxy by coordinating the
# LMCache PD handoff between them.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ray Serve LMCache disaggregated demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("RAY_SERVE_PORT", "9400")))
    parser.add_argument(
        "--proxy-zmq-port",
        type=int,
        default=int(os.environ.get("RAY_LMCACHE_PD_PROXY_ZMQ_PORT", "17500")),
    )
    parser.add_argument(
        "--decode-init-port",
        type=int,
        default=int(os.environ.get("RAY_LMCACHE_PD_DECODE_INIT_PORT", "17300")),
    )
    parser.add_argument(
        "--decode-alloc-port",
        type=int,
        default=int(os.environ.get("RAY_LMCACHE_PD_DECODE_ALLOC_PORT", "17400")),
    )
    return parser.parse_args()


def make_sampling_params(payload: dict[str, Any], kv_transfer_params: dict[str, Any], max_tokens: int) -> SamplingParams:
    return SamplingParams(
        n=int(payload.get("n", 1)),
        temperature=float(payload.get("temperature", 1.0)),
        top_p=float(payload.get("top_p", 1.0)),
        top_k=int(payload.get("top_k", 0)),
        min_p=float(payload.get("min_p", 0.0)),
        max_tokens=max_tokens,
        stop=payload.get("stop"),
        presence_penalty=float(payload.get("presence_penalty", 0.0)),
        frequency_penalty=float(payload.get("frequency_penalty", 0.0)),
        repetition_penalty=float(payload.get("repetition_penalty", 1.0)),
        seed=payload.get("seed"),
        ignore_eos=bool(payload.get("ignore_eos", False)),
        output_kind=RequestOutputKind.FINAL_ONLY,
        extra_args={"kv_transfer_params": kv_transfer_params},
    )


def output_to_choice(output: RequestOutput) -> dict[str, Any]:
    completion = output.outputs[0]
    return {
        "index": completion.index,
        "text": completion.text,
        "logprobs": completion.logprobs,
        "finish_reason": completion.finish_reason,
        "stop_reason": completion.stop_reason,
        "token_ids": None,
        "prompt_logprobs": None,
        "prompt_token_ids": None,
    }


def output_to_response(output: RequestOutput, public_request_id: str) -> dict[str, Any]:
    prompt_tokens = len(output.prompt_token_ids or [])
    completion_tokens = len(output.outputs[0].token_ids)
    return {
        "id": f"cmpl-{public_request_id}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": os.environ.get("MODEL_NAME", "openai/gpt-oss-20b"),
        "choices": [output_to_choice(output)],
        "service_tier": None,
        "system_fingerprint": None,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": None,
        },
        "kv_transfer_params": None,
    }

class ProxyNotifServer:
    def __init__(self, host: str, port: int):
        self._context = zmq.Context.instance()
        self._socket = self._context.socket(zmq.PULL)
        self._socket.bind(f"tcp://{host}:{port}")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._waiters: dict[str, asyncio.Future[None]] = {}

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._thread = threading.Thread(target=self._run, name="ray-lmcache-pd-notif", daemon=True)
        self._thread.start()

    async def register(self, request_id: str) -> asyncio.Future[None]:
        future = asyncio.get_running_loop().create_future()
        with self._lock:
            self._waiters[request_id] = future
        return future

    def remove(self, request_id: str) -> None:
        with self._lock:
            self._waiters.pop(request_id, None)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._socket.close(linger=0)

    def _resolve(self, request_id: str) -> None:
        with self._lock:
            future = self._waiters.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result(None)

    def _run(self) -> None:
        poller = zmq.Poller()
        poller.register(self._socket, zmq.POLLIN)
        while not self._stop.is_set():
            events = dict(poller.poll(timeout=250))
            if self._socket not in events:
                continue
            payload = self._socket.recv()
            # LMCache notifies the router when the producer has published the
            # prompt KV and the consumer can start its pull.
            message = msgspec.msgpack.decode(payload, type=PDMsg)
            if isinstance(message, LMCacheProxyNotif) and self._loop is not None:
                self._loop.call_soon_threadsafe(self._resolve, message.req_id)


class LMCacheEngineMixin:
    def _init_engine(
        self,
        role: str,
        device_index: int,
        config: dict[str, Any],
        kv_transfer_config: KVTransferConfig,
    ) -> None:
        # Each Serve replica owns one GPU-specific vLLM engine. We pin with
        # CUDA_VISIBLE_DEVICES before constructing AsyncLLMEngine so the
        # worker subprocesses inherit the intended device assignment.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device_index)
        self.gpu_ids = [device_index]
        self.role = role

        config_path = ROOT_DIR / "run" / f"ray_lmcache_{role}.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        os.environ["LMCACHE_USE_EXPERIMENTAL"] = "True"
        os.environ["LMCACHE_CONFIG_FILE"] = str(config_path)
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        engine_args = AsyncEngineArgs(
            model=os.environ.get("MODEL_NAME", "openai/gpt-oss-20b"),
            max_model_len=int(os.environ.get("MAX_MODEL_LEN", "32768")),
            gpu_memory_utilization=float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.82")),
            enforce_eager=True,
            kv_transfer_config=kv_transfer_config,
            enable_log_requests=False,
            disable_log_stats=False,
        )
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

    async def _run_request(self, prompt: str, sampling_params: SamplingParams, request_id: str) -> RequestOutput:
        final_output: RequestOutput | None = None
        async for output in self.engine.generate(prompt, sampling_params, request_id):
            final_output = output
        if final_output is None:
            raise RuntimeError("vLLM returned no output")
        return final_output


@serve.deployment(name="prefill", num_replicas=1, ray_actor_options={"num_cpus": 1})
class PrefillDeployment(LMCacheEngineMixin):
    def __init__(self, proxy_zmq_port: int, device_index: int):
        config = {
            "local_cpu": False,
            "max_local_cpu_size": 0,
            "max_local_disk_size": 0,
            "enable_pd": True,
            "transfer_channel": "nixl",
            "pd_role": "sender",
            "pd_proxy_host": "127.0.0.1",
            "pd_proxy_port": proxy_zmq_port,
            "pd_buffer_size": 1069547520,
            "pd_buffer_device": "cuda",
            "nixl_backends": ["UCX"],
        }
        kv_transfer_config = KVTransferConfig(
            kv_connector="LMCacheConnectorV1",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "discard_partial_chunks": False,
                "lmcache_rpc_port": "ray_producer",
            },
        )
        self._init_engine("prefill", device_index, config, kv_transfer_config)

    async def health(self) -> dict[str, Any]:
        return {"role": self.role, "gpu_ids": self.gpu_ids}

    async def prefill(self, prompt: str, sampling_payload: dict[str, Any], kv_transfer_params: dict[str, Any], request_id: str) -> dict[str, Any]:
        sampling_params = make_sampling_params(sampling_payload, kv_transfer_params, max_tokens=1)
        output = await self._run_request(prompt, sampling_params, f"{request_id}-prefill")
        return {
            "request_id": request_id,
            "prompt_tokens": len(output.prompt_token_ids or []),
            "gpu_ids": self.gpu_ids,
        }


@serve.deployment(name="decode", num_replicas=1, ray_actor_options={"num_cpus": 1})
class DecodeDeployment(LMCacheEngineMixin):
    def __init__(self, decode_init_port: int, decode_alloc_port: int, device_index: int):
        config = {
            "local_cpu": False,
            "max_local_cpu_size": 0,
            "max_local_disk_size": 0,
            "enable_pd": True,
            "transfer_channel": "nixl",
            "pd_role": "receiver",
            "pd_peer_host": "127.0.0.1",
            "pd_peer_init_port": [decode_init_port],
            "pd_peer_alloc_port": [decode_alloc_port],
            "pd_buffer_size": 1069547520,
            "pd_buffer_device": "cuda",
            "nixl_backends": ["UCX"],
        }
        kv_transfer_config = KVTransferConfig(
            kv_connector="LMCacheConnectorV1",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "discard_partial_chunks": False,
                "lmcache_rpc_port": "ray_consumer",
            },
        )
        self._init_engine("decode", device_index, config, kv_transfer_config)

    async def health(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "gpu_ids": self.gpu_ids,
        }

    async def decode(self, prompt: str, sampling_payload: dict[str, Any], kv_transfer_params: dict[str, Any], request_id: str) -> dict[str, Any]:
        max_tokens = int(sampling_payload.get("max_tokens", sampling_payload.get("max_completion_tokens", 16)))
        sampling_params = make_sampling_params(sampling_payload, kv_transfer_params, max_tokens=max_tokens)
        output = await self._run_request(prompt, sampling_params, f"{request_id}-decode")
        response = output_to_response(output, request_id)
        response["ray_metadata"] = {"decode_gpu_ids": self.gpu_ids}
        return response


app = FastAPI()


@serve.deployment(name="ingress", num_replicas=1)
@serve.ingress(app)
class IngressDeployment:
    def __init__(
        self,
        prefiller: DeploymentHandle,
        decoder: DeploymentHandle,
        proxy_zmq_port: int,
        decode_init_port: int,
        decode_alloc_port: int,
    ):
        self.prefiller = prefiller
        self.decoder = decoder
        self.proxy_zmq_port = proxy_zmq_port
        self.decode_init_port = decode_init_port
        self.decode_alloc_port = decode_alloc_port
        self.notifier = ProxyNotifServer("127.0.0.1", proxy_zmq_port)
        self.notifier.start(asyncio.get_running_loop())

    @app.on_event("shutdown")
    async def _shutdown(self) -> None:
        self.notifier.close()

    @app.get("/healthz")
    async def healthz(self) -> dict[str, Any]:
        prefill_health = await self.prefiller.health.remote()
        decode_health = await self.decoder.health.remote()
        return {
            "status": "ok",
            "prefill": prefill_health,
            "decode": decode_health,
        }

    @app.post("/v1/completions")
    async def completions(self, request: Request) -> dict[str, Any]:
        payload = await request.json()
        if payload.get("stream"):
            raise HTTPException(status_code=400, detail="stream=true is not supported in the Ray Serve demo")

        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise HTTPException(status_code=400, detail="prompt must be a non-empty string")

        request_id = str(uuid.uuid4())
        kv_transfer_params = {
            "disagg_spec": {
                "req_id": request_id,
                "receiver_host": "127.0.0.1",
                "receiver_init_port": [self.decode_init_port],
                "receiver_alloc_port": [self.decode_alloc_port],
            }
        }

        future = await self.notifier.register(request_id)
        prefill_started = time.perf_counter()
        # Stage 1: produce prompt KV on GPU 0 and publish LMCache PD metadata.
        await self.prefiller.prefill.remote(prompt, payload, kv_transfer_params, request_id)
        prefill_ms = (time.perf_counter() - prefill_started) * 1000.0
        # Wait until LMCache signals that the decode side can pull the KV.
        await asyncio.wait_for(future, timeout=120.0)

        decode_started = time.perf_counter()
        # Stage 2: GPU 1 pulls the remote KV via LMCache/NIXL and continues
        # generation inside the decode deployment.
        response = await self.decoder.decode.remote(prompt, payload, kv_transfer_params, request_id)
        response["ray_metadata"]["prefill_ms"] = round(prefill_ms, 2)
        response["ray_metadata"]["decode_ms"] = round((time.perf_counter() - decode_started) * 1000.0, 2)
        return response


def build_app(args: argparse.Namespace):
    prefiller = PrefillDeployment.bind(args.proxy_zmq_port, 0)
    decoder = DecodeDeployment.bind(args.decode_init_port, args.decode_alloc_port, 1)
    return IngressDeployment.bind(
        prefiller,
        decoder,
        args.proxy_zmq_port,
        args.decode_init_port,
        args.decode_alloc_port,
    )


def main() -> None:
    args = parse_args()

    ray.init(ignore_reinit_error=True)
    serve.start(http_options={"host": args.host, "port": args.port})
    serve.run(build_app(args), name="ray_lmcache_demo", route_prefix="/")

    stop_event = threading.Event()

    def handle_signal(signum, frame):  # type: ignore[no-untyped-def]
        stop_event.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    stop_event.wait()

    serve.shutdown()
    ray.shutdown()


if __name__ == "__main__":
    main()
