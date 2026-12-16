"""Teacher-force the independent HF model against its own incremental outputs."""

import argparse
import json
from pathlib import Path

import torch
from official import load


@torch.inference_mode()
def run(network, source, dest, budget):
    refs = sorted(source.glob("?-??.json"))
    assert len(refs) == 64
    for path in refs:
        if (dest / path.name).exists():
            continue
        ref = json.loads(path.read_text())
        ids = ref["input_ids"]
        targets = [t["top5"][0] for t in ref["tokens"]]
        x = torch.tensor([ids + targets[:-1]])
        cache = None
        outputs = []
        for start in range(0, x.size(1), budget):
            xx = x[:, start : start + budget]
            n = min(xx.size(1), start + xx.size(1) - len(ids) + 1)
            y = network(
                input_ids=xx, cache=cache, use_cache=True, logits_to_keep=max(1, n)
            )
            cache = y.cache
            if n > 0:
                outputs.append(y.logits[0].float())
        logits = torch.cat(outputs)
        assert len(logits) == len(targets) and torch.isfinite(logits).all()
        scores = logits.log_softmax(-1)
        vals, idx = scores.topk(5)
        rows = []
        for i, target in enumerate(targets):
            prob = dict(zip(idx[i].tolist(), vals[i].tolist()))
            prob[target] = scores[i, target].item()
            rows.append(prob)
        torch.save(logits, dest / path.with_suffix(".pt").name)
        (dest / path.name).write_text(json.dumps({"probs": rows}, allow_nan=False))
        print(
            path.stem,
            len(ids),
            (idx[:, 0] != torch.tensor(targets)).sum().item(),
            flush=True,
        )
        if all((dest / p.name).exists() for p in refs):
            break
    with (dest / "suite.jsonl").open("w") as stream:
        for i in range(0, len(refs), 4):
            rows = [json.loads((dest / p.name).read_text()) for p in refs[i : i + 4]]
            print(json.dumps(dict(label=f"teacher-{i}", rows=rows)), file=stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--budget", type=int, default=512)
    args = p.parse_args()
    model = load("/data/models/Qwen4-35B-A3B")
    run(model, args.run.parent / "R1-T2", args.run, args.budget)
