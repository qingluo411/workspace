"""Client-side, fixed-output SSE benchmarks. Preserve individual event timings."""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def spec_totals(text):
    counts = {}
    for line in text.splitlines():
        for name in ("drafts", "draft_tokens", "accepted_tokens"):
            if line.startswith(f"vllm:spec_decode_num_{name}_total" + "{"):
                counts[name] = counts.get(name, 0) + int(float(line.split()[-1]))
    if set(counts) != {"drafts", "draft_tokens", "accepted_tokens"}:
        raise RuntimeError("missing speculative decoding counters")
    return counts


def get_totals(url):
    reply = requests.get(url + "/metrics", timeout=10)
    reply.raise_for_status()
    return spec_totals(reply.text)


def check_output(root, n, tokens, chunks):
    text = "".join(chunks)
    if "!!!!!" in text.replace("！", "!"):
        with (root / "abnormal.jsonl").open("a") as f:
            print(json.dumps({"n": n, "tokens": tokens, "text": text}), file=f)
        raise RuntimeError("abnormal exclamation sequence in SSE result")


def run(root, url, model):
    ids = json.loads((root.parent / "R1-retrieval/cases.json").read_text())[1]["ids"]
    rounds = int(os.environ.get("Q_ROUNDS", "3"))
    reps = int(os.environ.get("Q_REPS", "32"))
    warm = int(os.environ.get("Q_WARM", "5"))
    steps = int(os.environ.get("Q_OUTPUT", "128"))

    measure_spec = int(os.getenv("Q_MTP", "0")) > 0
    (root / "workload.json").write_text(
        json.dumps(
            {
                "input_ids_sha256": hashlib.sha256(
                    json.dumps(ids).encode()
                ).hexdigest(),
                "temperature": 0,
                "ignore_eos": True,
                "steps": steps,
                "warm": warm,
                "rounds": rounds,
                "reps": reps,
            },
            indent=2,
        )
    )

    def request(n, gate):
        body = {
            "model": model,
            "prompt": ids[:n],
            "temperature": 0,
            "max_tokens": steps,
            "stream": True,
            "stream_options": {"include_usage": True},
            "ignore_eos": True,
            "return_token_ids": True,
        }
        gate.wait(timeout=10)
        started = time.perf_counter()
        timestamps = []
        chunks = []
        tokens = []
        usage = None
        done = False
        with requests.post(
            url + "/v1/completions", json=body, stream=True, timeout=240
        ) as response:
            if response.status_code != 200:
                raise ValueError(response.text[:600])
            for event in response.iter_lines(chunk_size=1):
                if not event.startswith(b"data: "):
                    continue
                if event == b"data: [DONE]":
                    done = True
                    break
                obj = json.loads(event[6:])
                now = time.perf_counter()
                if obj.get("usage"):
                    usage = obj["usage"]
                for choice in obj.get("choices", []):
                    chunks.append(choice.get("text") or "")
                    new = choice.get("token_ids") or []
                    tokens.extend(new)
                    timestamps.extend([now] * len(new))
        end = time.perf_counter()
        check_output(root, n, tokens, chunks)
        if not done or len(tokens) != steps or usage["completion_tokens"] != steps:
            raise RuntimeError((done, len(tokens), usage))
        return {
            "start": started,
            "end": end,
            "first": timestamps[0],
            "last": timestamps[-1],
            "ttft": timestamps[0] - started,
            "tpot": (timestamps[-1] - timestamps[0]) / (steps - 1),
            "e2e": end - started,
            "count": len(tokens),
            "tokens": tokens,
        }

    lengths = json.loads(os.getenv("Q_LENGTHS", "[128,1024,2048,3968]"))
    levels = json.loads(os.getenv("Q_CONCURRENCY", "[1,2,4]"))
    if (
        not lengths
        or not levels
        or steps < 2
        or not (rounds > 0 and reps > 0 and warm >= 0)
    ):
        raise ValueError("invalid benchmark dimensions")
    if any(
        type(c) is not int or not 1 <= c <= int(os.getenv("Q_MAX_SEQS", "4"))
        for c in levels
    ):
        raise ValueError("concurrency exceeds server slots")
    if any(type(n) is not int or not 0 < n <= len(ids) for n in lengths):
        raise ValueError("prompt shorter than the requested length")
    with ThreadPoolExecutor(max(levels)) as pool:
        for n in lengths:
            for c in levels:
                assert n + steps <= 4096 and reps % c == 0
                for i in range(-warm, rounds * reps // c):
                    if i == 0 and measure_spec:
                        before = get_totals(url)
                    gate = threading.Barrier(c)
                    futures = [pool.submit(request, n, gate) for _ in range(c)]
                    rows = [f.result() for f in futures]
                    start = min(r["start"] for r in rows)
                    end = max(r["end"] for r in rows)
                    record = {
                        "n": n,
                        "parallel": c,
                        "round": i * c // reps,
                        "batch": i,
                        "duration": end - start,
                        "rows": rows,
                    }
                    with (root / "sse.jsonl").open("a") as stream:
                        print(json.dumps(record), file=stream)
                    print("benchmark", n, c, i, round(end - start, 3), flush=True)
                if measure_spec:
                    after = get_totals(url)
                    delta = {k: after[k] - before[k] for k in before}
                    if not (
                        0 <= delta["accepted_tokens"] <= delta["draft_tokens"]
                        and delta["drafts"] > 0
                    ):
                        raise RuntimeError(f"bad speculative metrics {delta}")
                    with (root / "acceptance-http.jsonl").open("a") as f:
                        print(
                            json.dumps(
                                {
                                    "input": n,
                                    "concurrency": c,
                                    "before": before,
                                    "after": after,
                                    **delta,
                                }
                            ),
                            file=f,
                        )
