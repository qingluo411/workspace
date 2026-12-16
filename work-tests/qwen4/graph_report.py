"""Compare raw pre-sampling logits and check whether graph replay actually ran."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch


def report(eager, graph, count, require_replay):
    for field in ("base", "engine", "tree", "devices", "args"):
        assert (eager / field).read_bytes() == (graph / field).read_bytes(), field
    names = sorted(p.name for p in eager.glob("?-??.pt"))
    assert len(names) == count and names == sorted(
        p.name for p in graph.glob("?-??.pt")
    )
    text = (graph / "log").read_text()
    shapes = Counter(map(int, re.findall(r"Qwen4 graph replay (\d+) \d+ live", text)))
    fallbacks = text.count("Qwen4 graph fallback")
    rows = []
    for name in names:
        a, b = [
            torch.load(run / name, map_location="cpu", weights_only=True)
            for run in (eager, graph)
        ]
        assert (
            a.shape == b.shape
            and a.shape[0] == 32
            and a.isfinite().all()
            and b.isfinite().all()
        )
        diff = (a - b).abs().amax(-1)
        rows.append(
            {
                "name": name,
                "changed_logits": int((diff > 0).sum()),
                "max": float(diff.max()),
                "changed_predictions": int((a.argmax(1) != b.argmax(1)).sum()),
            }
        )
    data = {
        "shapes": dict(shapes),
        "fallbacks": fallbacks,
        "positions": count * 32,
        "changed_logits": sum(x["changed_logits"] for x in rows),
        "changed_predictions": sum(x["changed_predictions"] for x in rows),
        "max_diff": max(x["max"] for x in rows),
    }
    print(eager.name, graph.name, data, flush=True)
    (graph / "graph-diff.json").write_text(
        json.dumps({**data, "cases": rows}, indent=2)
    )
    if require_replay:
        assert sum(shapes.values()) > 0
    assert not data["changed_logits"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("eager", type=Path)
    p.add_argument("graph", type=Path)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--require-replay", action="store_true")
    args = p.parse_args()
    report(args.eager, args.graph, args.count, args.require_replay)
