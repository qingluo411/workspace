"""Independent greedy HF protocol oracle on the actual HTTP prompt IDs."""

import argparse
import json
from pathlib import Path

import torch
from official import load


@torch.inference_mode()
def run(source, output):
    model = load("/data/models/Qwen4-35B-A3B")
    data = [
        json.loads(t)
        for t in (source / "protocol-generated.jsonl").read_text().splitlines()
    ]
    assert len({r["name"] for r in data}) == len(data)
    for row in reversed(data):
        x = torch.tensor([row["prompt"]])
        cache = None
        ids, margins = [], []
        for _ in range(384):
            response = model(input_ids=x, cache=cache, use_cache=True, logits_to_keep=1)
            cache = response.cache
            logits = response.logits[0, -1].float()
            assert torch.isfinite(logits).all()
            top = logits.topk(2).values
            token = int(logits.argmax())
            ids.append(token)
            margins.append(float(top[0] - top[1]))
            if token in (248044, 248046):
                break
            x = torch.tensor([[token]])
        target = row["output"]
        first = next(
            (i for i, (a, b) in enumerate(zip(ids, target)) if a != b),
            min(len(ids), len(target)),
        )
        record = {
            "name": row["name"],
            "prompt": row["prompt"],
            "ids": ids,
            "margins": margins,
            "stop": ids[-1] in (248044, 248046),
            "same": target == ids,
            "first_diff": None if target == ids else first,
        }
        with (output / "reference.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print(
            row["name"],
            len(ids),
            record["same"],
            record["first_diff"],
            ids[-6:],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assert not (args.output / "reference.jsonl").exists()
    run(args.source, args.output)
