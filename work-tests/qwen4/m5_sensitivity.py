"""Small, deterministic interventions in an otherwise unmodified CPU HF forward.

Uses identical IDs for every contrast. The intervention sees only local tensors,
never a reference route, logit or outcome. No hooks are installed on TYD.
"""

import argparse
import time
from pathlib import Path

import torch
from m5_paths import read
from m5_report import load_json, require, save
from official import load


def one_ulp(x):
    """Move the dominant channel towards zero by one step of its actual dtype."""
    if x.dtype != torch.bfloat16 or len(x.shape) != 2 or not x.isfinite().all():
        raise ValueError("expected finite BF16 rows")
    idx = x.abs().argmax(-1, keepdim=True)
    old = x.gather(1, idx)
    if (old == 0).any():
        raise ValueError("no nonzero activation")
    return x.scatter(1, idx, torch.nextafter(old, torch.zeros_like(old)))


class Intervention:
    def __init__(self, mode):
        self.mode = mode
        self.reset()

    def reset(self):
        self.calls = 0
        self.changed = 0
        self.gap = None
        self.max_rel = 0.0
        self.sources = []

    def attention(self, mod, args, result):
        self.calls += 1
        if self.mode == "once" and self.calls != 1:
            return
        altered = result.clone()
        y = altered[0]
        start = len(y) - 1 if self.mode == "once" else 0
        base = y[start:]
        out = one_ulp(base)
        self.changed += int((base != out).sum())
        self.max_rel = max(
            self.max_rel,
            float(
                (
                    (base.float() - out.float()).norm(dim=-1)
                    / base.float().norm(dim=-1)
                ).max()
            ),
        )
        self.sources.append(int((base != out).any(-1).sum()))
        base.copy_(out)
        return altered

    def gate(self, module, args, result):
        self.calls += 1
        if self.calls != 1:
            return
        x, w, ids = result
        first = x[0].float()
        ordered = first.argsort(descending=True, stable=True)[:8]
        # Exactly one input token and one legal replacement. The probability at
        # that rank is identical, so weights and all other slots stay as-is.
        remove = [j for j, v in enumerate(ids[0].tolist()) if v not in ordered.tolist()]
        add = [v for v in ordered.tolist() if v not in ids[0].tolist()]
        require(
            len(remove) == len(add) == 1, "expected one tied swap at template start"
        )
        j = remove[0]
        old = int(ids[0, j])
        self.gap = float(first[old] - first[add[0]])
        require(self.gap == 0, "expert choices not exchangeable")
        self.sources = [old, add[0]]
        self.changed = 1
        new = ids.clone()
        new[0, j] = add[0]
        return x, w, new


@torch.inference_mode()
def main(args):
    args.dest.mkdir()
    plan = load_json(args.root / "uncut/plan.json")
    net = load(args.model)
    probe = Intervention(args.mode)
    layer = net.model.layers[0]
    if args.mode == "swap":
        layer.mlp.gate.register_forward_hook(probe.gate)
    elif args.mode in ("once", "each"):
        layer.linear_attn.register_forward_hook(probe.attention)
    save(
        args.dest / "params.json",
        {"mode": args.mode, "threads": torch.get_num_threads(), "model": args.model},
    )
    stats = {}
    for e in plan:
        name = e["name"]
        n = len(e["ids"])
        labels = e["labels"]
        ref = args.root.parent / "runs" / "R1-T2"
        raw = load_json(ref / f"{name}.json")
        require(
            raw["input_ids"] == e["ids"]
            and [r["top5"][0] for r in raw["tokens"]] == labels,
            "teacher plan",
        )
        probe.reset()
        cache = None
        outputs = []
        start = time.monotonic()
        for i in range(32):
            seq = e["ids"] if i == 0 else [labels[i - 1]]
            y = net(
                input_ids=torch.tensor([seq]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            outputs.append(y.logits[0, -1].float().clone())
            cache = y.cache
        got = torch.stack(outputs)
        gold = read(ref / f"{name}.pt")
        require(torch.isfinite(got).all() and got.shape == gold.shape, "invalid scores")
        require(probe.calls == (0 if args.mode == "control" else 32), "hook count")
        require(
            probe.changed
            == {"swap": 1, "once": 1, "each": n + 31, "control": 0}[args.mode],
            "intervention size",
        )
        if args.mode == "control":
            require(torch.equal(gold, got), "control mismatch")
        torch.save(got, args.dest / f"{name}.pt")
        stats[name] = {
            "calls": probe.calls,
            "changed": probe.changed,
            "sources": probe.sources,
            "gap": probe.gap,
            "injected_max_l2": probe.max_rel,
            "identical": int((got == gold).all(1).sum()),
            "mismatch": int((got.argmax(1) != gold.argmax(1)).sum()),
            "seconds": round(time.monotonic() - start, 3),
        }
        print(
            name,
            stats[name]["mismatch"],
            stats[name]["identical"],
            probe.max_rel,
            stats[name]["seconds"],
            flush=True,
        )
        save(args.dest / "summary.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    p.add_argument("--mode", choices=("control", "once", "each", "swap"), required=True)
    main(p.parse_args())
