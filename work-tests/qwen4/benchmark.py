"""Client-side, fixed-output SSE benchmarks. Preserve individual event timings."""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def run(root, url, model):
    ids = json.loads((root.parent / "R1-retrieval/cases.json").read_text())[1]["ids"]
    rounds = int(os.environ.get("Q_ROUNDS", "3"))
    reps = int(os.environ.get("Q_REPS", "32"))
    warm = int(os.environ.get("Q_WARM", "5"))
    steps = int(os.environ.get("Q_OUTPUT", "128"))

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
                    new = choice.get("token_ids") or []
                    tokens.extend(new)
                    timestamps.extend([now] * len(new))
        end = time.perf_counter()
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

    with ThreadPoolExecutor(4) as pool:
        for n in json.loads(os.getenv("Q_LENGTHS", "[128,1024,2048,3968]")):
            for c in json.loads(os.getenv("Q_CONCURRENCY", "[1,2,4]")):
                assert n + steps <= 4096 and reps % c == 0
                for i in range(-warm, rounds * reps // c):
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
