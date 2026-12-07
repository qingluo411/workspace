"""Build fixed real-text long prompts for MTP acceptance A/B tests.

The vLLM `random` benchmark dataset synthesizes token ids as a near-monotonic
arithmetic sequence, which long-context MTP can predict almost perfectly.  This
helper concatenates real repository docs into fixed 32K-token prompts so the
same server shape can be measured on non-synthetic text.
"""
import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, "/root/workspace/vllm")
from transformers import AutoTokenizer

ROOT = pathlib.Path("/root/workspace")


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
    ap.add_argument("--input-len", type=int, default=32768)
    ap.add_argument("--num-prompts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    files = collect_text_files()
    rng = random.Random(args.seed)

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
            if ntok >= args.input_len:
                break
        if ntok < args.input_len:
            raise RuntimeError(f"only collected {ntok} tokens for prompt {i}")
        ids = tok("\n".join(chunks), add_special_tokens=False).input_ids[: args.input_len]
        text = tok.decode(ids)
        actual = len(tok(text, add_special_tokens=False).input_ids)
        rows.append({"prompt": text, "output_tokens": 512})
        print(f"prompt {i}: files={len(chunks)} raw={ntok} kept={actual}", flush=True)

    out = pathlib.Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
