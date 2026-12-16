"""Replay fixed prefixes, then exercise boundaries, repeats and mixed batches."""

import json
import os
import time


def run_suite(model, args):
    from vllm import SamplingParams

    root = args.run.parent
    cases = root / "M1-preflight/cases2"
    rows = json.loads((cases / "T2.json").read_text())

    def generate(label, batch, steps, teacher=False):
        p = SamplingParams(
            temperature=0,
            max_tokens=steps,
            ignore_eos=True,
            logprobs=5,
            prompt_logprobs=5 if teacher else None,
        )
        start = time.monotonic()
        outs = model.generate(
            [{"prompt_token_ids": ids} for ids in batch], p, use_tqdm=False
        )
        result = []
        for o in outs:
            item = o.outputs[0]
            record = {
                "ids": list(item.token_ids),
                "stop": item.finish_reason,
                "text": item.text,
                "cached": o.num_cached_tokens,
            }
            if teacher:
                prompt = o.prompt_logprobs[-32:]
                assert len(prompt) == 32 and all(prompt)
                record["probs"] = [
                    {k: float(v.logprob) for k, v in d.items()} for d in prompt
                ]
            result.append(record)
        elapsed = time.monotonic() - start
        with (args.run / "suite.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "label": label,
                        "n": [len(b) for b in batch],
                        "elapsed": elapsed,
                        "rows": result,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
        print(
            "suite", label, round(elapsed, 3), repr(result[0]["text"][:45]), flush=True
        )
        return result

    if os.getenv("Q_SUITE", "all") in ("teacher", "all"):
        width = int(os.environ.get("Q_WIDTH", "4"))
        for i in range(0, len(rows), width):
            batch = []
            for row in rows[i : i + width]:
                ref = json.loads((root / "R1-T2" / f"{row['id']}.json").read_text())
                assert row["ids"] == ref["input_ids"]
                batch.append(row["ids"] + [t["top5"][0] for t in ref["tokens"]])
            generate(f"teacher-{i}", batch, 1, True)
    if os.getenv("Q_SUITE", "all") in ("boundary", "all"):
        r = rows[3]["ids"]
        for i in range(3):
            generate(f"cold-{i}", [r[:2048], rows[0]["ids"]], 32)
        for n in (
            1,
            2,
            3,
            4,
            5,
            255,
            256,
            257,
            511,
            512,
            513,
            2047,
            2048,
            2049,
            2050,
            2051,
            2052,
            2053,
            3968,
            4095,
        ):
            prompt = (r * 2)[:n]
            generate(f"boundary-{n}", [prompt], min(8, 4096 - n))
            generate(
                f"mixed-{n}", [rows[1]["ids"], prompt, rows[2]["ids"]], min(8, 4096 - n)
            )
        for n in (128, 1024, 2048, 3968):
            generate(f"capacity-{n}", [(r * 2)[:n]], 128)
        generate("concurrent4", [x["ids"] for x in rows[3:16:4]], 32)
