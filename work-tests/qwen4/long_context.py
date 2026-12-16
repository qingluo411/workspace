"""Long-context code retrieval, raw completion and replay, with exact input lengths."""

import json
import os
import re
import time


def run(model, args):
    from vllm import SamplingParams

    tok = model.get_tokenizer()
    entries = json.loads((args.run.parent / "M1-preflight/cases2/T3.json").read_text())
    for index, item in enumerate(entries):
        if index % 4 >= int(os.environ.get("Q_LONG_N", "4")):
            continue
        n = item["n"]
        if n > args.length:
            continue
        ids = item["ids"]
        if os.environ.get("Q_LONG_CHAT") == "1":
            # Use plain body tokens and explicitly verify equivalent native chat encoding.
            def encode(body):
                return tok.apply_chat_template(
                    [{"role": "user", "content": tok.decode(body)}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=False,
                    reasoning_effort="off",
                    tools=[],
                )

            raw = ids
            ids = encode(raw)
            for _ in range(4):
                extra = len(ids) - (n - 128)
                if not extra:
                    break
                pos = len(raw) // 2
                raw = (
                    raw[: pos - extra] + raw[pos:]
                    if extra > 0
                    else raw[:pos] + [16] * (-extra) + raw[pos:]
                )
                ids = encode(raw)
        else:
            ids = ids[: len(ids) // 2 - 96] + ids[len(ids) // 2 :]
        assert len(ids) == n - 128
        assert item["key"] in tok.decode(ids)
        (args.run / f"case-{index:02}.json").write_text(json.dumps(ids))

        def query(label, ids=ids, index=index, n=n, item=item):
            steps = int(os.environ.get("Q_LONG_STEPS", "24"))
            start = time.monotonic()
            p = SamplingParams(temperature=0, max_tokens=steps)
            o = model.generate([{"prompt_token_ids": ids}], p, use_tqdm=False)[0]
            t = o.outputs[0]
            row = {
                "case": index,
                "n": n,
                "label": label,
                "input": len(ids),
                "dt": time.monotonic() - start,
                "start": start,
                "end": time.monotonic(),
                "output": list(t.token_ids),
                "text": t.text,
                "key": item["key"],
                "correct": bool(
                    re.search(r"(?<!\d)" + item["key"] + r"(?!\d)", t.text)
                ),
                "cached": o.num_cached_tokens,
                "stop": t.finish_reason,
            }
            with (args.run / "long.jsonl").open("a") as stream:
                print(json.dumps(row, ensure_ascii=False), file=stream)
            print(
                "long",
                index,
                n,
                label,
                row["correct"],
                row["cached"],
                round(row["dt"], 2),
                repr(t.text)[:70],
                flush=True,
            )
            return row

        if args.prefix:
            model.reset_prefix_cache()
        cold = query("cold")
        if args.prefix:
            hot = query("hot")
            if not hot["cached"] or cold["output"] != hot["output"]:
                print("replay mismatch", index, flush=True)
