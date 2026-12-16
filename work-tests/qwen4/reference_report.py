"""Quantify scheduled HF, rounded-state HF and device drift on identical prefixes."""

import json
import sys
from pathlib import Path

import torch


def report(root):
    names = ["R1-T2", "R1-decode-matched", "R1-decode-bf16", root.name]
    data = []
    for f in sorted(root.glob("?-??.pt")):
        parts = [root.parent / d / f.name for d in names]
        if not all(p.exists() for p in parts):
            continue
        x = [
            torch.load(p, map_location="cpu", weights_only=True).float() for p in parts
        ]
        assert all(y.shape == x[0].shape and torch.isfinite(y).all() for y in x)
        target = torch.tensor(
            [
                t["top5"][0]
                for t in json.loads(parts[0].with_suffix(".json").read_text())["tokens"]
            ]
        )
        pred = torch.stack([y.argmax(1) for y in x], 1)
        lp = torch.stack(
            [y.log_softmax(-1).gather(1, target[:, None]).flatten() for y in x], 1
        )
        v = x[0].topk(2, -1).values
        for j in range(32):
            data.append(
                {
                    "case": f.stem,
                    "step": j,
                    "long": int(f.stem[-2:]) % 4 == 3,
                    "margin": float(v[j, 0] - v[j, 1]),
                    "argmax": pred[j].tolist(),
                    "target_logp": lp[j].tolist(),
                }
            )
    assert len(data) == 2048, len(data)
    for subset, samples in [
        ("all", data),
        ("short", [d for d in data if not d["long"]]),
        ("long", [d for d in data if d["long"]]),
    ]:
        for i, j in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)):
            hit = sum(d["argmax"][i] == d["argmax"][j] for d in samples) / len(samples)
            mae = sum(
                abs(d["target_logp"][i] - d["target_logp"][j]) for d in samples
            ) / len(samples)
            print(
                subset, names[i], names[j], len(samples), round(hit, 6), round(mae, 6)
            )
    high = [d for d in data if d["margin"] >= 1 and d["argmax"][0] != d["argmax"][3]]
    print(
        "high-margin",
        len(high),
        "matched schedule agrees with device",
        sum(d["argmax"][1] == d["argmax"][3] for d in high),
        "rounded agrees",
        sum(d["argmax"][2] == d["argmax"][3] for d in high),
        "both references agree with original",
        sum(len(set(d["argmax"][:3])) == 1 for d in high),
    )
    (root / "reference-ablation.json").write_text(
        json.dumps({"order": names, "positions": data}, allow_nan=False)
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
