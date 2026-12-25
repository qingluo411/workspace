"""Four independent Qwen4 SSE requests with one deterministic 64K shared prefix."""

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import requests
from bench_long_inputs import metrics, prompt

N = 65536
C = 4
MODEL = "Qwen4-35B-A3B"


def make_ids(common, seed, iteration, lane):
    fork = 1 + iteration * C + lane
    tail = prompt(N, lane, seed + fork)[len(common) :]
    tail[0] = 50000 + fork
    return common + tail


def request(url, ids, steps, barrier=None):
    body = {
        "model": MODEL,
        "prompt": ids,
        "max_tokens": steps,
        "temperature": 0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if barrier is not None:
        barrier.wait(20)
    start = time.monotonic()
    tokens, times, text = [], [], []
    done = False
    usage = None
    with requests.post(
        url + "/v1/completions", json=body, stream=True, timeout=(10, 900)
    ) as resp:
        if not resp.ok:
            raise RuntimeError(resp.text[:500])
        for line in resp.iter_lines(chunk_size=65536):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                done = True
                break
            item = json.loads(line[6:])
            if "error" in item:
                raise RuntimeError(item["error"])
            if item.get("usage"):
                usage = item["usage"]
            for choice in item["choices"]:
                text.append(choice.get("text") or "")
                new = choice.get("token_ids") or []
                if new:
                    times.append((time.monotonic() - start, len(new)))
                    tokens.extend(new)
    end = time.monotonic()
    if (
        not done
        or not usage
        or usage["prompt_tokens"] != len(ids)
        or usage["completion_tokens"] != steps
        or len(tokens) != steps
    ):
        raise RuntimeError((done, usage, len(tokens)))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        raise RuntimeError("Start the server with --enable-prompt-tokens-details")
    return {
        "start": start,
        "end": end,
        "ttft": times[0][0],
        "elapsed": end - start,
        "tpot_ms": 1000 * (times[-1][0] - times[0][0]) / max(1, steps - 1),
        "cached": cached,
        "usage": usage,
        "tokens": tokens,
        "times": times,
        "text": "".join(text),
    }


def warmup(url, out, common, extra):
    start = metrics(url)
    row = request(url, common + [51000] * extra, 1)
    row["metrics_delta"] = {k: v - start[k] for k, v in metrics(url).items()}
    (out / "warmup.json").write_text(json.dumps(row, ensure_ascii=False))
    print("warmup", row["usage"], round(row["elapsed"], 2), flush=True)


def run_batch(url, out, common, seed, iteration, steps):
    ids = [make_ids(common, seed, iteration, i) for i in range(C)]
    shared = len(common)
    if len({row[shared] for row in ids}) != C or any(
        len(row) != N or row[:shared] != common for row in ids
    ):
        raise RuntimeError("invalid prompt split")
    before = metrics(url)
    gate = threading.Barrier(C)
    with ThreadPoolExecutor(C) as pool:
        requests_ = [pool.submit(request, url, row, steps, gate) for row in ids]
        rows = [r.result() for r in requests_]
    delta = {k: v - before[k] for k, v in metrics(url).items()}
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    hits = [r["cached"] for r in rows]
    first = [r["ttft"] for r in rows]
    record = {
        "iteration": iteration,
        "shared": shared,
        "seed": seed,
        "steps": steps,
        "cached": hits,
        "hit_rate": sum(hits) / (N * C),
        "ttft": first,
        "e2e": elapsed,
        "output_tps": steps * C / elapsed,
        "acceptance": delta["spec_decode_num_accepted_tokens"]
        / max(1, delta["spec_decode_num_draft_tokens"]),
        "metrics": delta,
    }
    path = out / f"round-{iteration}.json"
    path.write_text(json.dumps(dict(record, rows=rows), ensure_ascii=False))
    print(time.strftime("%H:%M:%S"), json.dumps(record), flush=True)
    if (
        sum(hits) != delta["prefix_cache_hits"]
        or delta["prefix_cache_queries"] != N * C
        or delta["generation_tokens"] != steps * C
    ):
        raise RuntimeError("server counters disagree with per-request usage")
    if any(
        r["cached"] > shared
        or re.search(r"[!！]{8,}|\bnan\b", r["text"], re.IGNORECASE)
        for r in rows
    ):
        raise RuntimeError("check shared prefix or abnormal output")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:19926")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--shared", type=int, default=round(0.97 * N))
    p.add_argument("--warm-extra", type=int, default=0)
    p.add_argument("--skip-warmup", action="store_true")
    p.add_argument("--first-round", type=int, default=0)
    p.add_argument(
        "--expected-cached",
        type=int,
        help="Require exactly this many cached tokens per request",
    )
    args = p.parse_args()
    if (
        not 0 < args.shared < N
        or not 1 <= args.steps <= 2048
        or args.rounds < 1
        or args.first_round < 0
        or not 0 <= args.warm_extra < N - args.shared
    ):
        p.error("check prompt length, output budget and round count")
    args.out.mkdir(parents=True, exist_ok=True)
    if list(args.out.glob("round-*.json")) or (
        (args.out / "warmup.json").exists() and not args.skip_warmup
    ):
        p.error("choose a fresh results directory")
    if (
        args.expected_cached is not None
        and not 0 <= args.expected_cached <= args.shared
    ):
        p.error("expected cached tokens must be within the common prefix")
    model_list = requests.get(args.url + "/v1/models", timeout=10)
    model_list.raise_for_status()
    limit = next(
        m["max_model_len"] for m in model_list.json()["data"] if m["id"] == MODEL
    )
    if limit < N + args.steps:
        p.error(f"server length {limit} cannot fit {N} input plus {args.steps} output")
    common = prompt(N, 0, args.seed)[: args.shared]
    if not args.skip_warmup:
        warmup(args.url, args.out, common, args.warm_extra)
    records = []
    for i in range(args.first_round, args.first_round + args.rounds):
        row = run_batch(args.url, args.out, common, args.seed, i, args.steps)
        if (
            args.expected_cached is not None
            and row["cached"] != [args.expected_cached] * C
        ):
            raise RuntimeError(f"unexpected per-request hits {row['cached']}")
        records.append(row)
    summary = {
        "rounds": len(records),
        "shared_tokens": len(common),
        "shared_fraction": len(common) / N,
        "cached_per_request": [r["cached"] for r in records],
        "median_hit_rate": median(r["hit_rate"] for r in records),
        "median_output_tps": median(r["output_tps"] for r in records),
        "median_batch_seconds": median(r["e2e"] for r in records),
        "median_last_ttft": median(max(r["ttft"]) for r in records),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
