"""Collect matched decoder boundaries at fixed high-margin failures. No logits edits."""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import torch


def plan(source):
    cuts = defaultdict(list)
    for i, end, n in re.findall(
        r"Chunked prefill progress: request (\d+)-\w+: (\d+)/(\d+) tokens",
        (source / "log").read_text(),
    ):
        cuts[int(i)].append(int(end))
    failures = defaultdict(list)
    for row in json.loads((source / "decode-diff.json").read_text()):
        if not row["hit"] and row["margin"] >= 1:
            failures[row["case"]].append(row["step"])
    assert len(cuts) == 64 and failures
    entries = []
    for i, path in enumerate(sorted((source.parent / "R1-T2").glob("?-??.json"))):
        case = json.loads(path.read_text())
        ids = case["input_ids"]
        labels = [t["top5"][0] for t in case["tokens"]]
        assert cuts[i][-1] == len(ids) and sorted(set(cuts[i])) == cuts[i]
        entries.append(
            {
                "name": path.stem,
                "ends": cuts[i],
                "ids": ids,
                "labels": labels,
                "steps": failures.get(path.stem, []),
            }
        )
    return entries


def instrument(model, current, routes=None):
    def take(tag, tensor):
        for group, row in current:
            group[tag] = (
                tensor.detach().reshape(-1, tensor.shape[-1])[row].cpu().clone()
            )

    def output(tag):
        def record(module, args, result):
            if current:
                take(tag, result[0] if isinstance(result, tuple) else result)
            if routes is not None and tag.endswith("router"):
                routes[int(tag[:2])].append(result[2].detach().short().clone())

        return record

    def inputs(tag):
        def record(module, args, kwargs):
            if current:
                x = kwargs.get("hidden_states")
                if x is None:
                    x = (
                        args[1]
                        if tag.endswith("attn_in")
                        and hasattr(module, "q_size")
                        and hasattr(model, "requests")
                        else args[0]
                    )
                take(tag, x)

        return record

    for i, layer in enumerate(model.layers):
        attn = getattr(layer, "linear_attn", None) or layer.self_attn
        for label, block in [("attn", attn), ("mlp", layer.mlp)]:
            block.register_forward_pre_hook(
                inputs(f"{i:02}-{label}_in"), with_kwargs=True
            )
            block.register_forward_hook(output(f"{i:02}-{label}"))
        layer.mlp.gate.register_forward_hook(output(f"{i:02}-router"), prepend=True)
        layer.register_forward_hook(output(f"{i:02}-out"))


def device(model, dest, source):
    entries = plan(source)
    dest.mkdir()
    current = []
    pending = []
    instrument(model, current)
    if os.environ.get("Q_TRACE_BINDING"):
        trace_binding(current, dest)

    def before(module, args, kwargs):
        current.clear()
        pending.clear()
        rows = kwargs.get("segments") or (args[4] if len(args) > 4 else None)
        for req, a, b, start, tokens, _ in rows or []:
            entry = entries[int(req.split("-")[0])]
            inputs = entry["ids"] + entry["labels"][:-1]
            assert args[0][a:b].tolist() == inputs[start : start + b - a]
            for step in entry["steps"]:
                pos = len(entry["ids"]) - 1 + step - start
                if 0 <= pos < b - a:
                    record = {}
                    current.append((record, a + pos))
                    pending.append((record, dest / f"{entry['name']}_{step:02}.pt"))

    def after(module, args, result):
        for record, path in pending:
            assert (
                len(record) == (320 if os.environ.get("Q_TRACE_BINDING") else 240)
                and not path.exists()
            ), (path, len(record))
            torch.save(record, path)
        pending.clear()
        current.clear()

    model.register_forward_pre_hook(before, with_kwargs=True)
    model.register_forward_hook(after)


@torch.inference_mode()
def reference(dest, source, all_cases=False):
    from official import load

    entries = plan(source)
    (dest / "plan.json").write_text(json.dumps(entries))
    model = load("/data/models/Qwen4-35B-A3B")
    current = []
    routes = defaultdict(list)
    instrument(model.model, current, routes)
    for entry in sorted(entries, key=lambda e: (not e["steps"], -len(e["ids"]))):
        name, ids, steps = entry["name"], entry["ids"], entry["steps"]
        if not steps and not all_cases:
            continue
        target = dest / f"{name}.routes.pt"
        if target.exists():
            continue
        begin = time.monotonic()
        reference = torch.load(
            source.parent / "R1-decode-matched" / f"{name}.pt",
            map_location="cpu",
            weights_only=True,
        )
        seq = ids + entry["labels"][:-1]
        cache, start = None, 0
        routes.clear()
        records = {}
        deltas = []
        for end in entry["ends"] + list(range(len(ids) + 1, len(seq) + 1)):
            current.clear()
            step = end - len(ids)
            if step in steps:
                records[step] = {}
                current.append((records[step], -1))
            y = model(
                input_ids=torch.tensor([seq[start:end]]),
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            cache = y.cache
            if step >= 0:
                deltas.append(
                    float((y.logits[0, -1].float() - reference[step]).abs().max())
                )
            start = end
        for step, record in records.items():
            assert len(record) == 240, (name, step, len(record))
            torch.save(record, dest / f"{name}_{step:02}.pt")
        data = torch.stack([torch.cat(routes[i]) for i in range(40)])
        assert data.shape == (40, len(seq), 8), data.shape
        print(
            name,
            steps,
            "max HF logit change",
            max(deltas),
            "seconds",
            round(time.monotonic() - begin, 2),
            flush=True,
        )
        torch.save(data, target)


def replay_routes(model, ref):
    """Causal ablation only. Mask the device's logits to HF's experts, keeping DLC weights."""
    entries = json.loads((ref / "plan.json").read_text())
    routes = {}
    current = []

    def prepare(module, args, kwargs):
        current.clear()
        rows = kwargs.get("segments") or (args[4] if len(args) > 4 else None)
        for req, a, b, start, tokens, _ in rows or []:
            entry = entries[int(req.split("-")[0])]
            seq = entry["ids"] + entry["labels"][:-1]
            assert args[0][a:b].tolist() == seq[start : start + b - a]
            name = entry["name"]
            if name not in routes:
                routes[name] = torch.load(
                    ref / f"{name}.routes.pt", map_location="cpu", weights_only=True
                )
            current.append(routes[name][:, start : start + b - a])

    def restrict(i):
        def mask(module, args, result):
            if not current:
                return
            raw = result[0] if isinstance(result, tuple) else result
            cpu = raw.cpu()
            choices = torch.cat([r[i] for r in current]).long()
            assert tuple(choices.shape) == (cpu.shape[0], 8)
            masked = (
                torch.full_like(cpu, -1e4)
                .scatter_(1, choices, cpu.gather(1, choices))
                .to(raw.device)
            )
            return (masked, *result[1:]) if isinstance(result, tuple) else masked

        return mask

    model.register_forward_pre_hook(prepare, with_kwargs=True)
    for i, layer in enumerate(model.layers):
        layer.mlp.gate.register_forward_hook(restrict(i))


def trace_binding(current, dest):
    """Leave model output on the original path, duplicate a launch to inspect the scratch tensors."""
    assert os.environ.get("VLLM_USE_DLC_COL_MAJOR_MATMUL", "0") == "0"
    torch.ops.load_library(os.environ["Q_TRACE_BINDING"])
    original = torch.dlc_vllm_fused_moe

    def mirror(*args):
        actual = original(*args)
        if current:
            result, indices, weights = torch.ops.qwen4_diagnostic.traced(*args)
            matches = torch.equal(actual.cpu(), result.cpu())
            for group, row in current:
                layer = sum(k.endswith("-router") for k in group) - 1
                assert 0 <= layer < 40 and f"{layer:02}-indices" not in group
                group[f"{layer:02}-indices"] = indices[row].cpu().clone()
                group[f"{layer:02}-weights"] = weights[row].cpu().clone()
            with (dest / "mirror.jsonl").open("a") as out:
                print(json.dumps([layer, len(actual), len(current), matches]), file=out)
        return actual

    torch.dlc_vllm_fused_moe = mirror


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    reference(args.dest, args.source, args.all)
