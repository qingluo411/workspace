"""Compare unmodified, same-prefix decode logits with an independent HF reference."""

import json
import sys
from pathlib import Path

import torch


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True).float()


def evaluate(root):
    rows = []
    base = root.parent
    for path in sorted(root.glob("?-??.pt")):
        ref = load(base / "R1-T2" / path.name)
        target = torch.tensor(
            [
                t["top5"][0]
                for t in json.loads(
                    (base / "R1-T2" / path.with_suffix(".json").name).read_text()
                )["tokens"]
            ]
        )
        dev = load(path)
        assert dev.shape == ref.shape and len(dev) == 32 and torch.isfinite(dev).all()
        calibrated = load(base / "R1-matched" / path.name)
        v, idx = ref.topk(5, 1)
        pred = dev.argmax(1)
        chosen = ref.argmax(1)
        alternative = calibrated.argmax(1)
        logs = (
            (dev.log_softmax(1) - ref.log_softmax(1))
            .gather(1, target[:, None])
            .abs()
            .flatten()
        )
        centered = dev - dev.mean(1, keepdim=True)
        origin = ref - ref.mean(1, keepdim=True)
        rel = (centered - origin).norm(dim=1) / origin.norm(dim=1).clamp_min(1e-8)
        for t in range(32):
            rows.append(
                {
                    "case": path.stem,
                    "step": t,
                    "long": int(path.stem[-2:]) % 4 == 3,
                    "gold": int(chosen[t]),
                    "target": int(target[t]),
                    "got": int(pred[t]),
                    "ref_prefill": int(alternative[t]),
                    "margin": float(v[t, 0] - v[t, 1]),
                    "hit": bool(chosen[t] == pred[t]),
                    "tie_hit": bool(ref[t, pred[t]] == v[t, 0]),
                    "top5": bool(pred[t] in idx[t]),
                    "logprob_abs": float(logs[t]),
                    "relative": float(rel[t]),
                }
            )
    assert rows
    for name, group in [
        ("all", rows),
        ("short", [r for r in rows if not r["long"]]),
        ("long", [r for r in rows if r["long"]]),
    ]:
        if not group:
            continue
        stats = {
            k: round(sum(r[k] for r in group) / len(group), 6)
            for k in ("hit", "tie_hit", "top5", "logprob_abs", "relative")
        }
        wrong = [r for r in group if not r["hit"]]
        print(
            name,
            len(group),
            stats,
            "wrong margin>=1",
            sum(r["margin"] >= 1 for r in wrong),
        )
    for row in sorted([r for r in rows if not r["hit"]], key=lambda r: -r["margin"])[
        :8
    ]:
        print(row)
    (root / "decode-diff.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
