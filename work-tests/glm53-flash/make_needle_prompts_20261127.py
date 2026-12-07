"""Build long real-text prompts with a needle and a tail question.

Used to test whether a long-context request still produces a logically correct
answer (needle retrieval), independent of the synthetic `random` dataset.
"""
import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, "/root/workspace/vllm")
from transformers import AutoTokenizer

ROOT = pathlib.Path("/root/workspace")
NEEDLE = "【重要标记】本次验证的通行码是 QX7-4821-KM，请务必记住。"
QUESTION = "请只回答：上文提到的本次验证的通行码是什么？"


def collect_text_files():
    files = []
    for pattern in ("work-docs/**/*.md", "work-tests/**/*.md", "*.md"):
        files.extend(ROOT.glob(pattern))
    seen = set()
    out = []
    for p in sorted(files):
        if p in seen or not p.is_file():
            continue
        seen.add(p)
        out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/data/models/GLM-5.3-Flash-Mix")
    ap.add_argument("--output", required=True)
    ap.add_argument("--input-len", type=int, default=261000)
    ap.add_argument("--num-prompts", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--needle-depth", type=float, default=0.5)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    files = collect_text_files()
    rng = random.Random(args.seed)

    body_budget = args.input_len - len(
        tok(QUESTION, add_special_tokens=False).input_ids
    ) - 64
    rows = []
    for i in range(args.num_prompts):
        rng.shuffle(files)
        chunks = []
        ntok = 0
        for p in files:
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            chunks.append(f"\n\n# {p.relative_to(ROOT)}\n\n{text}")
            ntok = len(tok("\n".join(chunks), add_special_tokens=False).input_ids)
            if ntok >= body_budget:
                break
        ids = tok("\n".join(chunks), add_special_tokens=False).input_ids[:body_budget]
        text = tok.decode(ids)
        insert_at = int(len(text) * args.needle_depth)
        text = text[:insert_at] + "\n\n" + NEEDLE + "\n\n" + text[insert_at:]
        prompt = text + "\n\n" + QUESTION
        prompt_ids = tok(prompt, add_special_tokens=False).input_ids
        rows.append({"prompt": prompt, "prompt_len": len(prompt_ids),
                     "needle": NEEDLE})
        print(f"prompt {i}: tokens={len(prompt_ids)} chars={len(prompt)}", flush=True)

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
