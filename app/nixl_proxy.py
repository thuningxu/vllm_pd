#!/usr/bin/env python3
import argparse
import itertools
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


logger = logging.getLogger("nixl_proxy")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def summarize_kv_transfer_params(kv_transfer_params: dict[str, Any]) -> dict[str, Any]:
    summary = dict(kv_transfer_params)
    remote_block_ids = kv_transfer_params.get("remote_block_ids")
    if isinstance(remote_block_ids, list):
        block_group_sizes = [len(group) for group in remote_block_ids if isinstance(group, list)]
        summary["remote_block_group_sizes"] = block_group_sizes
        summary["remote_block_ids_sample"] = [
            group[:8] for group in remote_block_ids[:2] if isinstance(group, list)
        ]
        summary.pop("remote_block_ids", None)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NIXL disaggregated prefill/decode proxy")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prefiller-hosts", nargs="+", default=["127.0.0.1"])
    parser.add_argument("--prefiller-ports", nargs="+", type=int, default=[8100])
    parser.add_argument("--decoder-hosts", nargs="+", default=["127.0.0.1"])
    parser.add_argument("--decoder-ports", nargs="+", type=int, default=[8200])
    args = parser.parse_args()
    if len(args.prefiller_hosts) != len(args.prefiller_ports):
        raise ValueError("Number of prefiller hosts must match number of prefiller ports")
    if len(args.decoder_hosts) != len(args.decoder_ports):
        raise ValueError("Number of decoder hosts must match number of decoder ports")
    args.prefiller_instances = list(zip(args.prefiller_hosts, args.prefiller_ports))
    args.decoder_instances = list(zip(args.decoder_hosts, args.decoder_ports))
    return args


global_args = parse_args()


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

    for idx, (host, port) in enumerate(global_args.decoder_instances):
        app.state.decode_clients.append(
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

    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))
    yield

    for client_info in app.state.prefill_clients:
        await client_info["client"].aclose()
    for client_info in app.state.decode_clients:
        await client_info["client"].aclose()


app = FastAPI(lifespan=lifespan)


def get_next_client(app: FastAPI, service_type: str) -> dict:
    if service_type == "prefill":
        client_idx = next(app.state.prefill_iterator)
        return app.state.prefill_clients[client_idx]
    if service_type == "decode":
        client_idx = next(app.state.decode_iterator)
        return app.state.decode_clients[client_idx]
    raise ValueError(f"Unknown service type: {service_type}")


async def send_request_to_service(client_info: dict, endpoint: str, req_data: dict, request_id: str):
    prefill_req = req_data.copy()
    # Tell the prefill worker to prepare KV state for a remote decode worker.
    # The actual transfer is not done by this proxy; vLLM's NIXL connector
    # handles it once the decode worker receives the returned metadata.
    prefill_req["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    # Prefill only needs to process the prompt and return transfer metadata,
    # so we cap generation to a single token and disable streaming here.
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


async def stream_service_response(client_info: dict, endpoint: str, req_data: dict, request_id: str):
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
        # Step 1: send the request to the prefill worker. This computes prompt
        # KV on GPU 0 and returns kv_transfer_params in the JSON response.
        prefill_start = time.perf_counter()
        response = await send_request_to_service(prefill_client, api, req_data, request_id)
        prefill_ms = (time.perf_counter() - prefill_start) * 1000.0
        prefill_json = response.json()
        await response.aclose()

        kv_transfer_params = prefill_json.get("kv_transfer_params", {})
        if kv_transfer_params:
            # Step 2: attach the prefill worker's transfer metadata to the
            # decode request. The decode-side vLLM server uses this to fetch
            # remote KV via NIXL from the prefill worker.
            req_data["kv_transfer_params"] = kv_transfer_params
            logger.info(
                "request_id=%s kv_transfer_params=%s",
                request_id,
                summarize_kv_transfer_params(kv_transfer_params),
            )

        decode_client = get_next_client(request.app, "decode")
        logger.info(
            "request_id=%s prefill=%s:%s decode=%s:%s prefill_ms=%.2f",
            request_id,
            prefill_client["host"],
            prefill_client["port"],
            decode_client["host"],
            decode_client["port"],
            prefill_ms,
        )

        async def generate():
            decode_start = time.perf_counter()
            first_chunk = True
            chunk_count = 0
            # The proxy only forwards the decode request. Once this POST reaches
            # the decode worker, vLLM/NIXL performs the actual KV transfer and
            # generation on the decode GPU.
            async for chunk in stream_service_response(decode_client, api, req_data, request_id):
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
        logger.exception("proxy request failed")
        return JSONResponse({"error": str(exc)}, status_code=500)


@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await handle_request("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await handle_request("/chat/completions", request)


@app.get("/healthz")
async def healthz():
    return {
        "status": "ok",
        "prefill_instances": len(app.state.prefill_clients),
        "decode_instances": len(app.state.decode_clients),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=global_args.host, port=global_args.port)
