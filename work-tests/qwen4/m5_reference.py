"""Independent HF trace for the original uncut and matched-cut R1 decodes."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from margin_trace import plan
from official import load


def read(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def capture(model, records, offset, full):
    def store(i, key, x):
        x = x.detach().reshape(-1, x.shape[-1])
        start = (
            offset[0] if not full and key not in ("router", "indices", "weights") else 0
        )
        if start < len(x):
            records[i, key].append(x[start:].clone())

    def tap(i, key):
        def hook(module, args, kwargs, result):
            if key in ("attn", "mlp"):
                x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                store(i, key + "_in", x)
            if key == "router":
                store(i, "weights", result[1])
                store(i, "indices", result[2].short())
            if key == "qsa":
                # Only save the nontrivial rows of the sparse selection.
                start = max(0, 2051 - offset[1])
                qsa = result[0, start:, :2048:4]
                if len(qsa):
                    records[i, key].append((qsa // 4).short().clone())
                return
            store(i, key, result[0] if isinstance(result, tuple) else result)

        return hook

    for i, layer in enumerate(model.layers):
        attn = getattr(layer, "linear_attn", None) or layer.self_attn
        for key, module in (
            ("attn", attn),
            ("mlp", layer.mlp),
            ("out", layer),
            ("router", layer.mlp.gate),
        ):
            module.register_forward_hook(tap(i, key), with_kwargs=True)
        if hasattr(attn, "indexer"):
            attn.indexer.register_forward_hook(tap(i, "qsa"), with_kwargs=True)
    model.hyper_connection_mixer.register_forward_hook(
        tap(40, "mixer"), with_kwargs=True
    )


@torch.inference_mode()
def run(args):
    entries = plan(args.runs / "M11-wheel-incremental-00")
    assert len(entries) == 64
    if args.mode == "uncut":
        for entry in entries:
            entry["ends"] = [len(entry["ids"])]
    ref = args.runs / ("R1-T2" if args.mode == "uncut" else "R1-decode-matched")
    root = args.dest
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(entries))
    model = load(args.model)
    print(
        "config",
        model.config.norm_topk_prob,
        model.config.output_gate_type,
        torch.get_num_threads(),
        flush=True,
    )
    records = defaultdict(list)
    offset = [0, 0]
    capture(model.model, records, offset, args.full)
    for entry in sorted(
        entries,
        key=lambda e: (
            e["name"] not in ("0-00", "1-15"),
            not e["steps"],
            -len(e["ids"]),
        ),
    ):
        name, ids = entry["name"], entry["ids"]
        if args.cases and name not in args.cases:
            continue
        if args.mode == "matched" and len(entry["ends"]) == 1 and args.reuse:
            for extension in ("routes", "trace"):
                path = f"{name}.{extension}.pt"
                (root / path).symlink_to((args.reuse / path).resolve(strict=True))
            continue
        t = time.monotonic()
        records.clear()
        outputs = []
        seq = ids + entry["labels"][:-1]
        start = 0
        cache = None
        for end in entry["ends"] + list(range(len(ids) + 1, len(seq) + 1)):
            offset[:] = [max(0, len(ids) - 1 - start), start]
            out = model(
                input_ids=torch.tensor([seq[start:end]]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = out.cache
            if end >= len(ids):
                outputs.append(out.logits[0, -1].float().clone())
            start = end
        logits = torch.stack(outputs)
        original = read(ref / f"{name}.pt")
        delta = (logits - original).abs()
        print(
            name,
            "max",
            float(delta.max()),
            "nonzero",
            int(delta.count_nonzero()),
            "seconds",
            round(time.monotonic() - t, 2),
            flush=True,
        )
        if not torch.equal(logits, original):
            torch.save(logits, root / f"{name}.failed.pt")
            raise ValueError(f"{name} failed reference reproduction")
        trace = {
            f"{i:02}-{key}": torch.cat(items) for (i, key), items in records.items()
        }
        idx = torch.stack([trace[f"{i:02}-indices"] for i in range(40)])
        assert idx.shape == (40, len(seq), 8) and trace["40-mixer"].shape[0] == (
            len(seq) if args.full else 32
        )
        if args.mode == "matched" or len(entry["ends"]) == 1 and len(ids) < 2052:
            assert torch.equal(
                idx, read(args.runs / "R1-margin-00" / f"{name}.routes.pt")
            )
        for i in range(3, 40, 4):
            if len(seq) >= 2052:
                groups = trace[f"{i:02}-qsa"]
                assert groups.shape == (len(seq) - 2051, 512) and groups.min() >= 0
        torch.save(trace, root / f"{name}.trace.pt")
        torch.save(idx, root / f"{name}.routes.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    ap.add_argument("--mode", choices=("uncut", "matched"), default="uncut")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--reuse", type=Path)
    run(ap.parse_args())
