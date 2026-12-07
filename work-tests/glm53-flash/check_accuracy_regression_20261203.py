"""Golden-output regression probe for kernel bisection.

Runs a fixed set of real-text prompts (built from repository docs with the GLM
tokenizer) and records, per request, the generated token strings plus their
logprobs. Two modes:

  --save base.json   record a baseline (run on a known-good kernel)
  --compare base.json [--tol 1e-3]  diff against it; exits 1 on divergence

C1 is the primary signal (batch composition fixed, so runs are comparable);
--c8 adds a batched pass whose token strings must also match exactly.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request

from transformers import AutoTokenizer

MODEL = "/data/models/GLM-5.3-Flash-Mix"
TOK = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)


def build_prompts():
    root = pathlib.Path("/root/workspace/work-docs")
    files = sorted(p for p in root.rglob("*.md") if p.stat().st_size > 6000)
    buf = ""
    for f in files:
        buf += "\n\n" + f.read_text(errors="ignore")
        if len(buf) > 60000:
            break
    ids = TOK(buf, add_special_tokens=False).input_ids
    prompts = []
    for i, n in enumerate((1500, 1500, 1500, 4000, 4000, 4000)):
        start = i * 5000
        prompts.append(TOK.decode(ids[start:start + n]))
    return prompts


def ask(base_url, prompt, max_tokens=48):
    body = json.dumps({
        "model": "GLM-5.3-Flash-Mix",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 5,
    }).encode()
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        data = json.load(resp)
    choice = data["choices"][0]
    toks, lps = [], []
    for step in choice["logprobs"]["content"]:
        toks.append(step["token"])
        lps.append(max(t["logprob"] for t in step["top_logprobs"]))
    return {"tokens": toks, "logprobs": lps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--save")
    ap.add_argument("--compare")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--c8", action="store_true")
    args = ap.parse_args()

    prompts = build_prompts()
    results = []
    for p in prompts:
        results.append(ask(args.base_url, p))
    out = {"c1": results}
    if args.c8:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            out["c8"] = list(ex.map(lambda p: ask(args.base_url, p), prompts))

    if args.save:
        pathlib.Path(args.save).write_text(json.dumps(out))
        print(f"saved {args.save}: {len(results)} prompts")
        return 0

    base = json.loads(pathlib.Path(args.compare).read_text())
    bad = 0
    for section in ("c1", "c8"):
        if section not in out or section not in base:
            continue
        for i, (a, b) in enumerate(zip(out[section], base[section])):
            if a["tokens"] != b["tokens"]:
                first = next((k for k, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
                lo = max(0, (first or 0) - 3)
                print(f"[{section}#{i}] TOKEN DIVERGENCE at {first}: "
                      f"{a['tokens'][lo:lo+8]} vs {b['tokens'][lo:lo+8]}")
                bad += 1
                continue
            d = max(abs(x - y) for x, y in zip(a["logprobs"], b["logprobs"]))
            if d > args.tol:
                print(f"[{section}#{i}] LOGPROB DRIFT {d:.5f} > {args.tol}")
                bad += 1
    print("RESULT:", "MATCH" if bad == 0 else f"{bad} MISMATCH")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
