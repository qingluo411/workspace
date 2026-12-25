"""Measure cold long prompts with exact token counts on a Qwen4 V1 server."""

import argparse
import json
import random
import re
import time
from pathlib import Path

import requests


def metrics(url):
    response = requests.get(url + "/metrics", timeout=10)
    response.raise_for_status()
    result = {}
    for metric in (
        "spec_decode_num_drafts",
        "spec_decode_num_accepted_tokens",
        "spec_decode_num_draft_tokens",
        "prefix_cache_hits",
        "prefix_cache_queries",
        "generation_tokens",
    ):
        match = re.search(
            r"^vllm:" + metric + r"_total\{[^}]*\} ([0-9.eE+-]+)",
            response.text,
            re.MULTILINE,
        )
        if not match:
            raise RuntimeError(f"missing server metric {metric}")
        result[metric] = int(float(match[1]))
    for metric in (
        "time_to_first_token_seconds",
        "request_decode_time_seconds",
        "request_prefill_time_seconds",
    ):
        match = re.search(
            r"^vllm:" + metric + r"_sum\{[^}]*\} ([0-9.eE+-]+)",
            response.text,
            re.MULTILINE,
        )
        if match:
            result[metric] = float(match[1])
    return result


def prompt(size, lane, seed):
    # Vary the first block across sizes, lanes, and concurrency levels.
    # Keep the synthetic prompt suffix fixed for comparison across runs.
    rng = random.Random(seed * 1000000 + size * 10 + lane)
    head = [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        974,
        13,
        248046,
        198,
        248045,
        846,
        198,
    ]
    tail = [2014, 4202, 369, 50245, 13, 1473] * 5 + [4202]
    return (
        head
        + [rng.randrange(300, 50000) for _ in range(size - len(head) - len(tail))]
        + tail
    )


def run(args, n, count, steps):
    prompts = [prompt(n, i, args.seed + count) for i in range(count)]
    body = {
        "model": "Qwen4-35B-A3B",
        "prompt": prompts if count > 1 else prompts[0],
        "temperature": 0,
        "max_tokens": steps,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    before = metrics(args.url)
    start = time.monotonic()
    tokens, times, texts = ([[] for _ in prompts] for _ in range(3))
    usage = None
    done = False
    print(time.strftime("%H:%M:%S"), "start", n, count, steps, flush=True)
    with requests.post(
        args.url + "/v1/completions", json=body, stream=True, timeout=(15, args.timeout)
    ) as response:
        if not response.ok:
            raise RuntimeError(response.text[:800])
        for line in response.iter_lines(chunk_size=65536):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                done = True
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                i = choice["index"]
                texts[i].append(choice.get("text") or "")
                ids = choice.get("token_ids") or []
                if ids:
                    tokens[i].extend(ids)
                    times[i].append([time.monotonic() - start, len(ids)])
    elapsed = time.monotonic() - start
    after = metrics(args.url)
    delta = {k: v - before[k] for k, v in after.items()}
    if (
        not done
        or not usage
        or usage["prompt_tokens"] != n * count
        or usage["completion_tokens"] != steps * count
        or any(len(t) != steps for t in tokens)
    ):
        raise RuntimeError((done, usage, [len(t) for t in tokens]))
    ttft = [t[0][0] for t in times]
    duration = max(t[-1][0] for t in times) - min(ttft)
    text = ["".join(t) for t in texts]
    row = dict(
        n=n,
        c=count,
        steps=steps,
        seed=args.seed,
        e2e=elapsed,
        ttft=ttft,
        total_tps=count * steps / elapsed,
        output_window_tps=count * (steps - 1) / duration,
        tpot_ms=[(t[-1][0] - t[0][0]) * 1000 / (steps - 1) for t in times],
        acceptance=delta["spec_decode_num_accepted_tokens"]
        / max(1, delta["spec_decode_num_draft_tokens"]),
        **delta,
    )
    print(time.strftime("%H:%M:%S"), json.dumps(row), flush=True)
    path = args.out / f"c{count}-n{n}.json"
    path.write_text(
        json.dumps(
            dict(row, tokens=tokens, times=times, text=text, usage=usage),
            ensure_ascii=False,
        )
    )
    if delta["prefix_cache_hits"] or delta["generation_tokens"] != steps * count:
        raise RuntimeError("cache hit or unrelated traffic detected")
    if any(re.search(r"[!！]{8,}|\bnan\b", t, re.IGNORECASE) for t in text):
        raise RuntimeError("check abnormal output in " + str(path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:19926")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--concurrency", type=int, nargs="+", choices=[1, 4], default=[1])
    p.add_argument(
        "--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768, 65536]
    )
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    models = requests.get(args.url + "/v1/models", timeout=10)
    models.raise_for_status()
    limit = next(
        m["max_model_len"] for m in models.json()["data"] if m["id"] == "Qwen4-35B-A3B"
    )
    if max(args.lengths) + args.steps > limit:
        p.error(f"input and output exceed server limit {limit}")
    if min(args.lengths) < 128 or args.steps < 2:
        p.error("need prompts of at least 128 tokens and 2 or more output tokens")
    for count in args.concurrency:
        for n in args.lengths:
            if (args.out / f"c{count}-n{n}.json").exists():
                p.error("choose a fresh output directory")
            run(args, n, count, args.steps)


if __name__ == "__main__":
    main()
