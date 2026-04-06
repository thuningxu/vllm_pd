#!/usr/bin/env python3
import argparse
import json
import time

import requests


def build_prompt(repetitions: int) -> str:
    block = (
        "You are analyzing a large technical design document. "
        "Summarize the architecture, identify risks, compare tradeoffs, "
        "and produce a migration plan with milestones, testing strategy, "
        "rollback criteria, and capacity estimates. "
        "Use precise reasoning and preserve important details.\n"
    )
    return "".join(block for _ in range(repetitions))


def one_request(url: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": "openai/gpt-oss-20b",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    start = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=3600)
    elapsed = round(time.perf_counter() - start, 2)
    body = resp.json()
    return {
        "status": resp.status_code,
        "elapsed_s": elapsed,
        "usage": body.get("usage"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the same long prompt twice against LMCache CPU offload.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--prompt-repetitions", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/v1/completions"
    prompt = build_prompt(args.prompt_repetitions)
    first = one_request(url, prompt, args.max_tokens)
    second = one_request(url, prompt, args.max_tokens)
    print(json.dumps({"first": first, "second": second}, indent=2))


if __name__ == "__main__":
    main()
