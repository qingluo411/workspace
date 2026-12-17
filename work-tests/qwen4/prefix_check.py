"""Check align restoration at block edges, signed suffixes and true sparse prompts."""

import json
import os
import time


def run(model, args):
    from vllm import SamplingParams

    if os.getenv("Q_PREFIX_TRACE"):
        from prefix_trace import install

        model.collective_rpc(install, args=(str(args.run),))
    base = json.loads((args.run.parent / "M1-preflight/cases2/T2.json").read_text())[3][
        "ids"
    ]
    base = base * 3

    def query(name, ids):
        p = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        start = time.monotonic()
        o = model.generate([{"prompt_token_ids": ids}], p, use_tqdm=False)[0]
        row = {
            "name": name,
            "length": len(ids),
            "cached": o.num_cached_tokens,
            "ids": list(o.outputs[0].token_ids),
            "dt": time.monotonic() - start,
        }
        with (args.run / "prefix.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print("prefix result", row, flush=True)
        return row

    for n in (511, 512, 513, 1025, 2052, 2165, 3968):
        ids = base[:n]
        model.reset_prefix_cache()
        cold = query("cold", ids)
        hot = query("hot", ids)
        assert cold["cached"] == 0
        assert hot["cached"] < n
        # EAGLE requires a lookahead block and discards the last match.
        if n > (1024 if os.getenv("Q_MTP") else 512):
            assert hot["cached"] > 0
        assert cold["ids"] == hot["ids"], (cold, hot)
        if n in (1025, 2165):
            new = ids[:-1] + [25]
            partial = query("partial", new)
            model.reset_prefix_cache()
            single = query("suffix-cold", new)
            assert partial["cached"] > 0 and partial["ids"] == single["ids"]
