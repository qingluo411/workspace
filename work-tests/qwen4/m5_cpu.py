"""Independent CPU-only one-factor runs. All compare to the frozen R1-T2, never replace it."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from m5_paths import read
from official import load
from torch.nn import functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


def patch_experts(net, policy, count, enabled):
    """Use HF's own code and change only one arithmetic operation in it."""
    for layer in net.model.layers:
        module = layer.mlp.experts
        base = module.forward
        shape = module.gate_up_proj.shape[1:]
        assert tuple(shape) == (1024, 2048)

        def changed(x, ids, weights, base=base, shape=shape):
            if not enabled[0]:
                return base(x, ids, weights)
            if policy == "sum32":
                # HF uses zeros_like(hidden_states) for this single accumulator.
                orig = torch.zeros_like

                def as_float(t, *args, **kwargs):
                    if t is x:
                        count["accumulators"] += 1
                        return orig(t, dtype=torch.float32)
                    return orig(t, *args, **kwargs)

                torch.zeros_like = as_float
                try:
                    out = base(x, ids, weights)
                    assert out.dtype == torch.float32
                    return out.to(x.dtype)
                finally:
                    torch.zeros_like = orig
            original = F.linear

            def pad(t, w, bias=None):
                if len(t) == 1 and w.shape == shape:
                    count["padded"] += 1
                    return original(torch.cat((t, torch.zeros_like(t))), w, bias)[:1]
                return original(t, w, bias)

            F.linear = pad
            try:
                return base(x, ids, weights)
            finally:
                F.linear = original

        module.forward = changed


def patch_decay(count):
    base = hf.torch_chunk_gated_delta_rule

    def rounded(q, k, v, g, beta, *args, **kwargs):
        assert beta.dtype == torch.bfloat16 and g.dtype == torch.float32
        count["chunk"] += 1
        count["rounded"] += int((g != g.bfloat16()).sum())
        count["items"] += g.numel()
        return base(q, k, v, g.bfloat16().float(), beta, *args, **kwargs)

    hf.torch_chunk_gated_delta_rule = rounded


@torch.inference_mode()
def main(args):
    args.dest.mkdir()
    mode = "uncut" if args.mode == "aligned" else args.mode
    plan = json.loads((args.root / mode / "plan.json").read_text())
    if args.mode == "aligned":
        for entry in plan:
            n = len(entry["ids"])
            entry["ends"] = [*range(512, n, 512), n]
    model = load(args.model)
    count = Counter()
    enabled = [False]
    if args.effect in ("pad", "sum32"):
        patch_experts(model, args.effect, count, enabled)
    elif args.effect == "g":
        patch_decay(count)
    results = {}
    for e in plan:
        name = e["name"]
        n = len(e["ids"])
        if (args.long and n < 2052) or (args.cases and name not in args.cases):
            continue
        seq = e["ids"] + e["labels"][:-1]
        start = 0
        cache = None
        out = []
        count.clear()
        t = time.monotonic()
        for end in e["ends"] + list(range(n + 1, len(seq) + 1)):
            enabled[0] = end <= n or args.effect == "sum32"
            y = model(
                input_ids=torch.tensor([seq[start:end]]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = y.cache
            if end >= n:
                out.append(y.logits[0, -1].float().clone())
            start = end
        logits = torch.stack(out)
        if args.effect == "sum32":
            assert count["accumulators"] == (len(e["ends"]) + 31) * 40
        elif args.effect == "g":
            assert count["chunk"] == 30 * len(e["ends"]) and count["rounded"] > 0
        elif args.effect == "pad":
            assert count["padded"] > 0
        base = read(args.root.parent / "runs" / "R1-T2" / f"{name}.pt")
        assert logits.shape == base.shape and logits.isfinite().all()
        target = torch.tensor(e["labels"])
        delta = (
            (base.log_softmax(1) - logits.log_softmax(1))
            .gather(1, target[:, None])
            .abs()
        )
        report = {
            "counts": dict(count),
            "misses": int((base.argmax(1) != logits.argmax(1)).sum()),
            "mae": float(delta.mean()),
            "seconds": round(time.monotonic() - t, 2),
        }
        results[name] = report
        print(name, report, flush=True)
        torch.save(logits, args.dest / f"{name}.pt")
        (args.dest / "summary.json").write_text(json.dumps(results, indent=2))
    (args.dest / "config.json").write_text(json.dumps(vars(args), default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--mode", choices=("matched", "uncut", "aligned"), default="uncut")
    p.add_argument("--effect", choices=("pad", "g", "sum32", "control"), required=True)
    p.add_argument("--long", action="store_true")
    p.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    p.add_argument("--cases", nargs="+")
    main(p.parse_args())
