#!/usr/bin/env python3
import argparse
import asyncio
import itertools
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
import msgspec
import zmq
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from lmcache.v1.storage_backend.pd_backend import PDMsg, ProxyNotif


logger = logging.getLogger("lmcache_pd_proxy")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LMCache disaggregated prefill/decode proxy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--prefiller-hosts", nargs="+", default=["127.0.0.1"])
    parser.add_argument("--prefiller-ports", nargs="+", type=int, default=[7100])
    parser.add_argument("--decoder-hosts", nargs="+", default=["127.0.0.1"])
    parser.add_argument("--decoder-ports", nargs="+", type=int, default=[7200])
    parser.add_argument("--decoder-init-ports", nargs="+", type=int, default=[7300])
    parser.add_argument("--decoder-alloc-ports", nargs="+", type=int, default=[7400])
    parser.add_argument("--proxy-host", default="127.0.0.1")
    parser.add_argument("--proxy-port", type=int, default=7500)
    args = parser.parse_args()

    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    if len(args.decoder_hosts) != len(args.decoder_init_ports):
        raise ValueError("Number of decoder hosts must match number of decoder init ports")
    if len(args.decoder_hosts) != len(args.decoder_alloc_ports):
        raise ValueError("Number of decoder hosts must match number of decoder alloc ports")

    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(
        zip(
            args.decoder_hosts,
            args.decoder_ports,
            args.decoder_init_ports,
            args.decoder_alloc_ports,
        )
    )
    return args


global_args = parse_args()


class ProxyNotifServer:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.PULL)
        self.socket.bind(f"tcp://{host}:{port}")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._waiters: dict[str, asyncio.Future[None]] = {}

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._thread = threading.Thread(target=self._run, name="lmcache-pd-notif", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.socket.close(linger=0)

    async def register(self, request_id: str) -> asyncio.Future[None]:
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        with self._lock:
            self._waiters[request_id] = future
        return future

    def remove(self, request_id: str) -> None:
        with self._lock:
            self._waiters.pop(request_id, None)

    def _resolve(self, request_id: str) -> None:
        with self._lock:
            future = self._waiters.pop(request_id, None)
        if future is not None and not future.done():
            future.set_result(None)

    def _run(self) -> None:
        poller = zmq.Poller()
        poller.register(self.socket, zmq.POLLIN)
        while not self._stop.is_set():
            events = dict(poller.poll(timeout=250))
            if self.socket not in events:
                continue
            try:
                payload = self.socket.recv()
                message = msgspec.msgpack.decode(payload, type=PDMsg)
                if isinstance(message, ProxyNotif):
                    logger.info("request_id=%s lmcache_transfer_ready=true", message.req_id)
                    if self._loop is not None:
                        self._loop.call_soon_threadsafe(self._resolve, message.req_id)
            except Exception:
                logger.exception("failed to process LMCache proxy notification")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prefill_clients = []
    app.state.decode_clients = []

    for idx, (host, port) in enumerate(global_args.prefiller_instances):
        app.state.prefill_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=f"http://{host}:{port}/v1",
                    limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
                ),
                "host": host,
                "port": port,
                "id": idx,
            }
        )

    for idx, (host, port, init_port, alloc_port) in enumerate(global_args.decoder_instances):
        app.state.decode_clients.append(
            {
                "client": httpx.AsyncClient(
                    timeout=None,
                    base_url=f"http://{host}:{port}/v1",
                    limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
                ),
                "host": host,
                "port": port,
                "init_port": init_port,
                "alloc_port": alloc_port,
                "id": idx,
            }
        )

    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))
    app.state.notifier = ProxyNotifServer(global_args.proxy_host, global_args.proxy_port)
    app.state.notifier.start(asyncio.get_running_loop())
    yield

    app.state.notifier.close()
    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()
    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


app = FastAPI(lifespan=lifespan)


def get_next_client(app: FastAPI, service_type: str) -> dict[str, Any]:
    if service_type == "prefill":
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    if service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    raise ValueError(f"Unknown service type: {service_type}")


def build_kv_transfer_params(request_id: str, decode_client: dict[str, Any]) -> dict[str, Any]:
    return {
        "disagg_spec": {
            "req_id": request_id,
            "receiver_host": decode_client["host"],
            "receiver_init_port": [decode_client["init_port"]],
            "receiver_alloc_port": [decode_client["alloc_port"]],
        }
    }


async def send_prefill_request(
    client_info: dict[str, Any],
    endpoint: str,
    req_data: dict[str, Any],
    request_id: str,
) -> httpx.Response:
    prefill_req = dict(req_data)
    prefill_req["stream"] = False
    prefill_req["max_tokens"] = 1
    if "max_completion_tokens" in prefill_req:
        prefill_req["max_completion_tokens"] = 1
    if "stream_options" in prefill_req:
        del prefill_req["stream_options"]
    headers = {"X-Request-Id": request_id}
    response = await client_info["client"].post(endpoint, json=prefill_req, headers=headers)
    response.raise_for_status()
    await response.aread()
    return response


async def stream_decode_response(
    client_info: dict[str, Any],
    endpoint: str,
    req_data: dict[str, Any],
    request_id: str,
):
    headers = {"X-Request-Id": request_id}
    async with client_info["client"].stream("POST", endpoint, json=req_data, headers=headers) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            yield chunk


async def handle_request(api: str, request: Request):
    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())
        prefill_client = get_next_client(request.app, "prefill")
        decode_client = get_next_client(request.app, "decode")
        kv_transfer_params = build_kv_transfer_params(request_id, decode_client)

        prefill_req = dict(req_data)
        prefill_req["kv_transfer_params"] = kv_transfer_params
        decode_req = dict(req_data)
        decode_req["kv_transfer_params"] = kv_transfer_params

        notif_future = await request.app.state.notifier.register(request_id)

        prefill_start = time.perf_counter()
        response = await send_prefill_request(prefill_client, api, prefill_req, request_id)
        prefill_http_ms = (time.perf_counter() - prefill_start) * 1000.0
        await response.aclose()

        wait_start = time.perf_counter()
        await asyncio.wait_for(notif_future, timeout=120.0)
        transfer_wait_ms = (time.perf_counter() - wait_start) * 1000.0

        logger.info(
            "request_id=%s prefill=%s:%s decode=%s:%s prefill_http_ms=%.2f transfer_wait_ms=%.2f kv_transfer_params=%s",
            request_id,
            prefill_client["host"],
            prefill_client["port"],
            decode_client["host"],
            decode_client["port"],
            prefill_http_ms,
            transfer_wait_ms,
            kv_transfer_params,
        )

        async def generate():
            decode_start = time.perf_counter()
            first_chunk = True
            chunk_count = 0
            async for chunk in stream_decode_response(decode_client, api, decode_req, request_id):
                if first_chunk:
                    logger.info(
                        "request_id=%s decode=%s:%s decode_ttfb_ms=%.2f",
                        request_id,
                        decode_client["host"],
                        decode_client["port"],
                        (time.perf_counter() - decode_start) * 1000.0,
                    )
                    first_chunk = False
                chunk_count += 1
                yield chunk
            logger.info(
                "request_id=%s decode=%s:%s decode_stream_ms=%.2f chunks=%d",
                request_id,
                decode_client["host"],
                decode_client["port"],
                (time.perf_counter() - decode_start) * 1000.0,
                chunk_count,
            )

        return StreamingResponse(generate(), media_type="application/json")
    except Exception as exc:
        request.app.state.notifier.remove(locals().get("request_id", ""))
        logger.exception("proxy request failed")
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await handle_request("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await handle_request("/chat/completions", request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
