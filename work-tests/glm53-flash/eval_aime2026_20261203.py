"""AIME 2026 accuracy eval against a running GLM-5.3-Flash service.

Reads data/aime2026/train.parquet (30 problems), sends greedy chat requests with
a concurrent client, extracts \\boxed{...} (falls back to the last integer) and
compares against the reference answer.

  --out run.json     write per-question results + summary
  --compare ref.json  diff per-question correctness against a previous run;
                      exits 1 if any question flips correct->wrong

Per-question fields include finish_reason, completion tokens, latency and the
boxed/extracted answer, so a run can be inspected after the fact.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq

DEFAULT_DATA = "/root/workspace/data/aime2026/train.parquet"
INSTRUCTION = ("Please reason step by step, and put your final answer within "
               "\\boxed{}.")


def load_problems(path, limit=None):
    rows = pq.read_table(path).to_pylist()
    rows.sort(key=lambda r: r["problem_idx"])
    if limit:
        rows = rows[:limit]
    return rows


def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth, start = 1, i
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[start:i - 1] if depth == 0 else None


INT_RE = re.compile(r"-?\d[\d,]*")


def normalize(ans):
    if ans is None:
        return None
    ans = ans.replace("\\!", "").replace("\\,", "").replace("$", "")
    ans = ans.replace("{,}", "").replace(",", "").strip()
    m = INT_RE.findall(ans)
    if not m:
        return None
    return int(m[-1])


def ask(base_url, model, prompt, max_tokens, temperature, retries=2):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=7200) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(5 * (attempt + 1))
    raise last


def run_one(args, row):
    t0 = time.time()
    reply = ask(args.base_url, args.model, row["problem"] + "\n\n" + INSTRUCTION,
                args.max_tokens, args.temperature)
    dt = time.time() - t0
    choice = reply["choices"][0]
    content = choice["message"].get("content") or ""
    reasoning = choice["message"].get("reasoning_content") or ""
    text = reasoning + "\n" + content if reasoning else content
    boxed = extract_boxed(text)
    got = normalize(boxed if boxed is not None else text)
    want = normalize(str(row["answer"]))
    usage = reply.get("usage", {})
    return {
        "problem_idx": row["problem_idx"],
        "want": want,
        "got": got,
        "boxed": boxed,
        "correct": got == want,
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "latency_s": round(dt, 2),
        "content_tail": content[-1500:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--model", default="GLM-5.3-Flash-Mix")
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--c", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out")
    ap.add_argument("--tag", default="")
    ap.add_argument("--compare")
    args = ap.parse_args()

    rows = load_problems(args.data, args.limit)
    if args.ids:
        want = {int(x) for x in args.ids.split(",") if x.strip()}
        rows = [r for r in rows if r["problem_idx"] in want]
        missing = want - {r["problem_idx"] for r in rows}
        if missing:
            print(f"unknown ids: {sorted(missing)}")
    print(f"{len(rows)} problems, c={args.c}, max_tokens={args.max_tokens}", flush=True)

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(args.c) as ex:
        futs = {ex.submit(run_one, args, r): r for r in rows}
        for k, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            ok = sum(r["correct"] for r in results)
            print(f"[{k:2d}/{len(rows)}] #{res['problem_idx']:2d} "
                  f"got={res['got']} want={res['want']} "
                  f"{'OK ' if res['correct'] else 'BAD'} "
                  f"{res['completion_tokens']}tok {res['latency_s']}s "
                  f"| acc {ok}/{k}", flush=True)

    results.sort(key=lambda r: r["problem_idx"])
    wall = time.time() - t0
    n_ok = sum(r["correct"] for r in results)
    toks = sum(r["completion_tokens"] or 0 for r in results)
    summary = {
        "tag": args.tag,
        "n": len(results),
        "correct": n_ok,
        "accuracy": round(n_ok / len(results), 4),
        "wall_s": round(wall, 1),
        "completion_tokens": toks,
        "tok_per_s": round(toks / wall, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)

    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps(
            {"summary": summary, "results": results}, indent=1))
        print(f"wrote {args.out}")

    if args.compare:
        base = json.loads(pathlib.Path(args.compare).read_text())
        bmap = {r["problem_idx"]: r for r in base["results"]}
        flips = [r for r in results
                 if bmap.get(r["problem_idx"], {}).get("correct") and not r["correct"]]
        for r in flips:
            print(f"FLIP #{r['problem_idx']}: was OK -> now got={r['got']} "
                  f"want={r['want']} ({r['finish_reason']})")
        print(f"REGRESSED {len(flips)} question(s) vs {args.compare}")
        return 1 if flips else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
