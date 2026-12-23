"""Short, untimed Qwen4 HTTP probes for graph boundaries and repeated slot use.

Run next to the extracted CI client, for example
    python framework_probes.py perf out --mode mtp2 --c 4 --framework mtp
Add --then-bench to keep the service for the normal timed workload. The probes
finish before the warmups. They are not included in performance counters.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def run(folder, url, model, c, depth):
    from perf import IDS

    def request(n, steps, gate):
        ids = (IDS * (1 + n // len(IDS)))[:n]
        gate.wait(timeout=30)
        r = requests.post(
            url + "/v1/completions",
            json={
                "model": model,
                "prompt": ids,
                "temperature": 0,
                "max_tokens": steps,
                "ignore_eos": True,
                "return_token_ids": True,
            },
            timeout=360,
        )
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        tokens = choice["token_ids"]
        if (
            data["usage"]["prompt_tokens"] != n
            or len(tokens) != steps
            or data["usage"]["completion_tokens"] != steps
            or "!!!!!" in choice["text"].replace("！", "!")
            or any(i < 0 for i in tokens)
        ):
            raise ValueError(data)
        return {"n": n, "tokens": tokens, "text": choice["text"]}

    cases = [
        (128, 48, c),
        (128, 32, 1),
        (128, 32, 2),
        (128, 64, c),
        (2048, 16, 1),
        (2051, 12, 1),
        (2052, 12, 1),
        (3968, 16, 1),
        (128, 32, 1),
    ]
    results = []
    with (
        ThreadPoolExecutor(max_workers=max(2, c)) as pool,
        (Path(folder) / "probes.jsonl").open("x") as out,
    ):
        for n, steps, batch in cases:
            gate = threading.Barrier(batch)
            futures = [pool.submit(request, n, steps, gate) for _ in range(batch)]
            rows = [f.result() for f in futures]
            results.append(rows)
            print(
                json.dumps(
                    {"depth": depth, "batch": batch, "rows": rows}, ensure_ascii=False
                ),
                file=out,
                flush=True,
            )
            print("probe", n, steps, batch, flush=True)
    if results[1][0]["tokens"] != results[-1][0]["tokens"]:
        raise ValueError("single-request output changed after sparse slot reuse")
    return {
        "probe_cases": len(cases),
        "probe_requests": sum(map(len, results)),
        "slot_reuse": True,
    }


def main():
    import runpy
    import sys

    root = Path.cwd()
    if not (root / "ci.py").is_file() or not (root / "perf.py").is_file():
        raise SystemExit("run in a directory with the extracted Qwen4 CI client")
    if sys.argv[1:2] != ["perf"]:
        raise SystemExit("expected perf OUTPUT --mode MODE --c COUNT [--then-bench]")
    sys.path.insert(0, str(root))
    import perf

    timed = "--then-bench" in sys.argv
    if timed:
        sys.argv.remove("--then-bench")
    original = perf.run

    def combined(folder, url, model, c, depth):
        counts = run(folder, url, model, c, depth)
        if timed:
            counts.update(original(folder, url, model, c, depth))
        return counts

    perf.run = combined
    try:
        runpy.run_path(str(root / "ci.py"), run_name="__main__")
    finally:
        perf.run = original


if __name__ == "__main__":
    main()
