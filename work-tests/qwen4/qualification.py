"""Replay the exact frozen T1/T2 inputs, including the 4096th processed row."""

import json
import time
from pathlib import Path


def replay(model, args):
    from vllm import SamplingParams

    root = Path(args.run)
    fixed = root.parent / "M1-preflight/cases2"

    def generate(tag, prompts, limit, natural):
        params = SamplingParams(
            temperature=0, max_tokens=limit, ignore_eos=not natural, logprobs=5
        )
        started = time.monotonic()
        records = model.generate(
            [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
        )
        elapsed = time.monotonic() - started
        rows = []
        for prompt, record in zip(prompts, records, strict=True):
            out = record.outputs[0]
            assert list(record.prompt_token_ids) == prompt
            assert out.finish_reason in ("stop", "length") and out.token_ids
            rows.append(
                {
                    "length": len(prompt),
                    "ids": list(out.token_ids),
                    "text": out.text,
                    "stop": out.finish_reason,
                    "cached": record.num_cached_tokens,
                    "scores": [
                        {str(k): v.logprob for k, v in scores.items()}
                        for scores in out.logprobs
                    ],
                }
            )
        with (root / "qualification.jsonl").open("a") as f:
            print(
                json.dumps(
                    {"tag": tag, "elapsed": elapsed, "rows": rows},
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                file=f,
            )
        print(
            "replay", tag, round(elapsed, 3), [len(r["ids"]) for r in rows], flush=True
        )
        return rows

    t1 = json.loads((fixed / "T1.json").read_text())
    assert len(t1) == 40 and args.length >= 4097
    for i in range(0, len(t1), 2):
        n = t1[i]["n"]
        size = min(5, args.length - n)
        a = generate(f"single-{n}", t1[i]["batch"], size, False)[0]
        b = generate(f"mixed-{n}", t1[i + 1]["batch"], size, False)[1]
        print("paired", n, a["ids"] == b["ids"], a["ids"], b["ids"], flush=True)
    t2 = json.loads((fixed / "T2.json").read_text())
    for i in range(0, 64, 4):
        batch = t2[i : i + 4]
        output = generate(f"free-{i}", [row["ids"] for row in batch], 64, True)
        for r, p in zip(batch, output, strict=True):
            ref = json.loads((root.parent / "R1-T2" / f"{r['id']}.json").read_text())
            ids = [x["top5"][0] for x in ref["tokens"]]
            end = next(
                (j + 1 for j, t in enumerate(ids) if t in (248044, 248046)), len(ids)
            )
            first = next(
                (j for j, (x, y) in enumerate(zip(ids[:end], p["ids"])) if x != y),
                min(len(p["ids"]), end),
            )
            print(
                "free", r["id"], first, end, p["stop"], repr(p["text"][:52]), flush=True
            )
