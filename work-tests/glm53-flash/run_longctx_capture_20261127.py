"""Send long-context prompts and save the full model output.

Two prompt sources:
  --dataset random : reproduce vLLM's RandomDataset token sequence exactly
                     ((offset + index + arange(input_len)) % vocab_size)
  --dataset real   : a jsonl of {"prompt": ...} rows (see
                     make_real_long_prompts_20261127.py)

Outputs JSON with prompt token ids, generated token ids, text, logprobs and
simple degeneration statistics, so the long-context output can be inspected
and diffed against a no-MTP run.
"""
import argparse
import collections
import concurrent.futures
import json
import pathlib
import sys
import time
import urllib.request

sys.path.insert(0, "/root/workspace/vllm")


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def random_prompts(tokenizer, input_len, num_prompts, seed):
    from vllm.benchmarks.datasets.datasets import RandomDataset

    ds = RandomDataset(random_seed=seed)
    reqs = ds.sample(
        tokenizer=tokenizer,
        num_requests=num_prompts,
        input_len=input_len,
        output_len=1,
        range_ratio=0.0,
    )
    return [(r.prompt, r.prompt_len) for r in reqs]


def real_prompts(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                rows.append((r["prompt"], r.get("prompt_len")))
    return rows


def degeneration(text):
    toks = text.split()
    if not toks:
        return {"chars": 0, "top_token_share": 0.0, "longest_run": 0}
    counts = collections.Counter(toks)
    top_share = counts.most_common(1)[0][1] / len(toks)
    longest = run = 1
    for prev, cur in zip(toks, toks[1:]):
        run = run + 1 if cur == prev else 1
        longest = max(longest, run)
    return {
        "chars": len(text),
        "top_token_share": round(top_share, 4),
        "longest_run": longest,
    }


def send_one(base_url, model, prompt_ids, max_tokens, ignore_eos, timeout,
             chat_text=None):
    if chat_text is not None:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": chat_text}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_p": 1,
            "logprobs": True,
            "top_logprobs": 1,
            "ignore_eos": ignore_eos,
        }
    else:
        body = {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": max_tokens,
            "temperature": 0,
            "top_p": 1,
            "logprobs": 5,
            "ignore_eos": ignore_eos,
            "add_special_tokens": False,
        }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions" if chat_text is not None else f"{base_url}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code}: {body}") from None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--model", default="GLM-5.3-Flash-Mix")
    ap.add_argument("--tokenizer", default="/data/models/GLM-5.3-Flash-Mix")
    ap.add_argument("--dataset", choices=["random", "real"], default="random")
    ap.add_argument("--data-path", default=None)
    ap.add_argument("--input-len", type=int, default=32768)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--num-prompts", type=int, default=1)
    ap.add_argument("--max-concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    if args.dataset == "random":
        prompts = random_prompts(tok, args.input_len, args.num_prompts, args.seed)
    else:
        if not args.data_path:
            raise SystemExit("--data-path is required for --dataset real")
        prompts = real_prompts(args.data_path)

    jobs = []
    for idx, (text, plen) in enumerate(prompts):
        ids = tok(text, add_special_tokens=False).input_ids
        jobs.append((idx, text, ids))

    def run(job):
        idx, text, ids = job
        t0 = time.time()
        r = send_one(
            args.base_url, args.model, ids, args.output_len,
            args.ignore_eos, args.timeout,
            chat_text=text if args.chat else None,
        )
        out = r["choices"][0]
        if args.chat:
            msg = out["message"]
            gen_text = msg.get("content") or ""
            lp = out.get("logprobs") or {}
            lp = {"tokens": [x.get("token") for x in (lp.get("content") or [])],
                  "token_logprobs": [x.get("logprob") for x in (lp.get("content") or [])]}
        else:
            gen_text = out["text"]
            lp = out.get("logprobs") or {}
        return {
            "chat": args.chat,
            "index": idx,
            "prompt_chars": len(text),
            "prompt_tokens": len(ids),
            "prompt_head_ids": ids[:8],
            "prompt_tail_ids": ids[-8:],
            "elapsed_s": round(time.time() - t0, 3),
            "text": gen_text,
            "output_token_ids": lp.get("tokens"),
            "output_token_logprobs": lp.get("token_logprobs"),
            "finish_reason": out.get("finish_reason"),
            "usage": r.get("usage"),
            "degeneration": degeneration(gen_text),
        }

    results = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.max_concurrency
    ) as pool:
        for res in pool.map(run, jobs):
            tag = res["index"]
            print(
                f"[{tag}] prompt_tokens={res['prompt_tokens']} "
                f"out_tokens={len(res['output_token_ids'] or [])} "
                f"finish={res['finish_reason']} deg={res['degeneration']}",
                flush=True,
            )
            print(f"[{tag}] text={res['text'][:300]!r}", flush=True)
            results.append(res)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
