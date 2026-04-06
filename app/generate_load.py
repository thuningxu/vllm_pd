#!/usr/bin/env python3
import argparse
import asyncio
import json
import random
import statistics
import time
import uuid

import aiohttp


def build_prompt(repetitions: int, request_id: int, unique_prefix: bool) -> str:
    block = (
        "You are analyzing a large technical design document. "
        "Summarize the architecture, identify risks, compare tradeoffs, "
        "and produce a migration plan with milestones, testing strategy, "
        "rollback criteria, and capacity estimates. "
        "Use precise reasoning and preserve important details.\n"
    )
    prefix = ""
    if unique_prefix:
        nonce = uuid.uuid4().hex
        random_number = random.randint(10**15, 10**16 - 1)
        prefix = (
            f"{random_number}\n"
            f"Request nonce: {nonce}. "
            f"Treat this as a unique document fingerprint for request {request_id}.\n"
        )
    return prefix + "\n".join(block for _ in range(repetitions))


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt_repetitions: int,
    max_tokens: int,
    request_id: int,
    unique_prefix: bool,
) -> dict:
    prompt = build_prompt(prompt_repetitions, request_id, unique_prefix)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    start = time.perf_counter()
    async with session.post(url, json=payload) as resp:
        body = await resp.text()
    elapsed = time.perf_counter() - start
    return {
        "request_id": request_id,
        "status": resp.status,
        "elapsed_s": round(elapsed, 2),
        "body": body,
    }


async def worker(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt_repetitions: int,
    max_tokens: int,
    jobs: list[int],
    unique_prefix: bool,
) -> list[dict]:
    results = []
    for request_id in jobs:
        results.append(
            await one_request(
                session,
                url,
                model,
                prompt_repetitions,
                max_tokens,
                request_id,
                unique_prefix,
            )
        )
    return results


def chunk_jobs(total: int, concurrency: int) -> list[list[int]]:
    buckets = [[] for _ in range(concurrency)]
    for idx in range(total):
        buckets[idx % concurrency].append(idx + 1)
    return [bucket for bucket in buckets if bucket]


async def main_async(args: argparse.Namespace) -> None:
    url = f"http://{args.host}:{args.port}/v1/completions"
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks = [
            worker(
                session,
                url,
                args.model,
                args.prompt_repetitions,
                args.max_tokens,
                jobs,
                args.unique_prefix,
            )
            for jobs in chunk_jobs(args.requests, args.concurrency)
        ]
        nested_results = await asyncio.gather(*tasks)
    results = [item for sublist in nested_results for item in sublist]
    elapsed = [r["elapsed_s"] for r in results if r["status"] == 200]
    print(json.dumps({"url": url, "requests": results}, indent=2))
    if elapsed:
        print(
            json.dumps(
                {
                    "successful_requests": len(elapsed),
                    "min_s": min(elapsed),
                    "p50_s": round(statistics.median(elapsed), 2),
                    "max_s": max(elapsed),
                },
                indent=2,
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate long-prompt load.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--prompt-repetitions", type=int, default=1200)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--timeout-s", type=int, default=3600)
    parser.add_argument("--unique-prefix", action="store_true", default=True)
    parser.add_argument("--no-unique-prefix", dest="unique_prefix", action="store_false")
    return parser.parse_args()


def main() -> None:
    asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    main()
