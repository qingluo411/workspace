"""Reasoning-text probe: dice/coin competition problem (expected answer 754).

Sends the fixed prompt N times concurrently and reports completion tokens,
whether the derivation reaches the known answer, and whether a final
``\\boxed{...}`` was emitted.  GLM-5.3-Flash at temperature 0 tends to keep
self-verifying after reaching 754, so a bare ``max_tokens`` run often ends with
``finish_reason=length`` and no boxed output -- that is model behaviour, not a
serving fault.

Usage:
  python run_dice_reasoning_probe_20261202.py [--n 8] [--max-tokens 3000]
                                             [--base-url http://127.0.0.1:18005]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import pathlib
import re
import time
import urllib.request

PROMPT = (pathlib.Path(__file__).parent / "prompts" / "dice_probability_754.txt").read_text().strip()
EXPECTED = "754"


def ask(base_url: str, max_tokens: int):
    body = json.dumps(
        {
            "model": "GLM-5.3-Flash-Mix",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.load(resp)
    choice = data["choices"][0]
    return choice["message"]["content"], data["usage"], choice.get("finish_reason")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    args = ap.parse_args()

    t0 = time.time()
    with cf.ThreadPoolExecutor(args.n) as ex:
        results = list(ex.map(lambda _: ask(args.base_url, args.max_tokens), range(args.n)))
    elapsed = time.time() - t0
    total = sum(usage["completion_tokens"] for _txt, usage, _fin in results)
    print(f"elapsed {elapsed:.1f}s  completion_tokens={total}  "
          f"out_tput={total / elapsed:.1f} tok/s")

    boxed = correct = 0
    for i, (text, usage, finish) in enumerate(results):
        found = re.findall(r"\\boxed\{([^}]*)\}", text)
        answer = found[-1].strip() if found else None
        reaches = EXPECTED in text
        boxed += answer is not None
        correct += bool(answer and EXPECTED in answer)
        print(f"[{i}] ct={usage['completion_tokens']:5d} finish={finish:6s} "
              f"boxed={answer!r} mentions_answer={reaches}")
    print(f"boxed {boxed}/{args.n}, boxed=={EXPECTED} {correct}/{args.n}")


if __name__ == "__main__":
    main()
