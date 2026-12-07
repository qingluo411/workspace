"""Teacher-forced logprob probe: a noise-robust numeric fingerprint.

Greedy token equality is useless on this stack (same build re-runs diverge),
but the *sum of prompt logprobs* over a fixed long continuation averages out
tiny per-token noise. Each prompt is sent with `prompt_logprobs=1` and
max_tokens=1, so a single forward prints the logprob of every prompt token.

  --save base.json   record fingerprint (run on a known-good build, R repeats)
  --compare base.json  per-prompt delta vs baseline, flagged at 4 sigma

Also reports the first sampled token + its top-5 logprobs, which exercises the
first decode step (KDA recurrent state after prefill).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import urllib.request

from transformers import AutoTokenizer

MODEL = "/data/models/GLM-5.3-Flash-Mix"
TOK = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

CONT = (
    "\n\nSolution. Let the required quantity be x. We first rewrite the "
    "expression in terms of smaller pieces and check the boundary cases. "
    "Substituting the values from the problem statement gives a linear "
    "relation whose coefficient can be read off directly. After simplifying "
    "we obtain x = 2^7 * 3^2, and since the question asks for the remainder "
    "modulo 1000, the answer is 128 + 72 = 200. Double-checking the algebra "
    "confirms that no sign error was introduced along the way, so the final "
    "value is consistent with the two independent estimates above."
)


def build_prompts():
    root = pathlib.Path("/root/workspace/work-docs")
    files = sorted(p for p in root.rglob("*.md") if p.stat().st_size > 6000)
    buf = ""
    for f in files:
        buf += "\n\n" + f.read_text(errors="ignore")
        if len(buf) > 50000:
            break
    ids = TOK(buf, add_special_tokens=False).input_ids
    out = []
    for i, n in enumerate((1200, 1200, 3000, 3000)):
        text = TOK.decode(ids[i * 6000:i * 6000 + n])
        out.append(text + CONT)
    return out


def ask(base_url, prompt):
    body = json.dumps({
        "model": "GLM-5.3-Flash-Mix",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 1,
        "temperature": 0,
        "prompt_logprobs": 1,
        "logprobs": True,
        "top_logprobs": 5,
    }).encode()
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        data = json.load(resp)
    ch = data["choices"][0]
    plp = ch.get("prompt_logprobs") or []
    lps = []
    for entry in plp:
        if not entry:
            continue
        lps.append(max(v["logprob"] for v in entry.values()))
    # skip the template head; the tail is the fixed continuation
    tail = lps[-200:] if len(lps) > 260 else lps[40:]
    total = sum(tail)
    gen = ch.get("logprobs") or {}
    gtok = None
    gtop = []
    if gen.get("content"):
        first = gen["content"][0]
        gtok = first["token"]
        gtop = [(t["token"], round(t["logprob"], 5)) for t in first["top_logprobs"]]
    return {"prompt_tokens": len(lps), "tail_logprob_sum": total,
            "tail_logprob_mean": total / max(1, len(tail)),
            "first_token": gtok, "first_top5": gtop}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args = ap.parse_args()

    prompts = build_prompts()
    runs = []
    for i, p in enumerate(prompts):
        rs = [ask(args.base_url, p) for _ in range(args.repeats)]
        sums = [r["tail_logprob_sum"] for r in rs]
        mean = statistics.mean(sums)
        sd = statistics.pstdev(sums)
        runs.append({"idx": i, "sums": sums, "mean": mean, "sd": sd,
                     "first_tokens": [r["first_token"] for r in rs],
                     "first_top5": rs[0]["first_top5"]})
        print(f"p{i}: mean={mean:.4f} sd={sd:.4f} ntok={rs[0]['prompt_tokens']} "
              f"first={[r['first_token'] for r in rs]}", flush=True)

    if args.save:
        pathlib.Path(args.save).write_text(json.dumps({"runs": runs}))
        print("saved", args.save)
        return 0

    base = json.loads(pathlib.Path(args.compare).read_text())["runs"]
    worst = 0.0
    for cur, ref in zip(runs, base):
        sd = max(ref["sd"], 1e-6)
        z = abs(cur["mean"] - ref["mean"]) / sd
        worst = max(worst, z)
        print(f"p{cur['idx']}: delta={cur['mean'] - ref['mean']:+.4f} "
              f"(ref sd {ref['sd']:.4f}) z={z:.1f}")
    print(f"max z={worst:.1f} -> {'MATCH' if worst < 4 else 'DIVERGENT'}")
    return 0 if worst < 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())
