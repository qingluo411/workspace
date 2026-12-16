"""HF-only ablations. Round recurrent state at the API boundary, never inside a kernel."""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from official import load


@torch.inference_mode()
def run(root, source, round_state, stable_ties=False):
    base = source.parent
    cuts = {}
    for index, end, length in re.findall(
        r"Chunked prefill progress: request (\d+)-\w+: (\d+)/(\d+) tokens",
        (source / "log").read_text(),
    ):
        cuts.setdefault(int(index), []).append((int(end), int(length)))
    assert len(cuts) == 64
    model = load("/data/models/Qwen4-35B-A3B")
    if stable_ties:

        def prefer_low_index(module, args, result):
            logits, scores, native_ids = result
            prob = logits.float().softmax(-1)
            ordered = prob.argsort(dim=-1, descending=True, stable=True)[
                :, : module.top_k
            ]
            # Keep HF's exact order on rows whose expert set did not change.
            changed = (ordered.sort(-1).values != native_ids.sort(-1).values).any(-1)
            if not changed.any():
                return result
            selected = torch.where(changed[:, None], ordered, native_ids)
            values = prob.gather(1, selected)
            values /= values.sum(-1, keepdim=True)
            return (
                logits,
                torch.where(changed[:, None], values.to(scores.dtype), scores),
                selected,
            )

        for layer in model.model.layers:
            layer.mlp.gate.register_forward_hook(prefer_low_index)
        print(
            "CPU ablation: prefer smaller expert ID at the top-8 boundary", flush=True
        )
    errors = json.loads((source / "decode-diff.json").read_text())
    worst = {}
    for x in errors:
        if not x["hit"]:
            worst[x["case"]] = max(worst.get(x["case"], 0), x["margin"])
    cases = sorted((base / "R1-T2").glob("?-??.json"))
    for i, path in sorted(
        enumerate(cases), key=lambda item: -worst.get(item[1].stem, 0)
    ):
        target = root / path.with_suffix(".pt").name
        if target.is_file():
            continue
        t = time.monotonic()
        ref = json.loads(path.read_text())
        ids = ref["input_ids"]
        labels = [x["top5"][0] for x in ref["tokens"]]
        stops = [e for e, n in cuts[i]]
        assert (
            stops[-1] == len(ids)
            and all(n == len(ids) for e, n in cuts[i])
            and sorted(set(stops)) == stops
        )
        if not round_state and not stable_ties and len(stops) == 1:
            # Same call sequence, checkpoint and continuation as the original R1.
            import shutil

            shutil.copyfile(path.with_suffix(".pt"), target)
            continue
        cache = None
        out = []
        start = 0
        count = 0
        seq = ids + labels[:-1]
        for end in stops + list(range(len(ids) + 1, len(seq) + 1)):
            part = torch.tensor([seq[start:end]])
            y = model(input_ids=part, cache=cache, use_cache=True, logits_to_keep=1)
            cache = y.cache
            if round_state:
                count = 0
                for layer in cache.layers:
                    for value in getattr(layer, "recurrent_states", {}).values():
                        if value is not None:
                            assert value.dtype == torch.float32, value.dtype
                            value.copy_(value.bfloat16())
                            count += 1
                assert count == 30, count
            if end >= len(ids):
                out.append(y.logits[0, -1].float().clone())
            start = end
        scores = torch.stack(out)
        assert len(scores) == 32 and torch.isfinite(scores).all()
        torch.save(scores, target)
        print(
            "case",
            path.stem,
            "cuts",
            stops,
            "rounded layers",
            count,
            "matched",
            int((scores.argmax(1) == torch.tensor(labels)).sum()),
            "elapsed",
            round(time.monotonic() - t, 3),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--round-state", action="store_true")
    p.add_argument("--stable-ties", action="store_true")
    args = p.parse_args()
    run(args.root, args.source, args.round_state, args.stable_ties)
