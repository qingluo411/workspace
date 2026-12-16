"""Compare the two wheel trees on fixed T2, boundary and natural generation."""

import argparse
import json
from pathlib import Path

import torch


def check(old, new, old_free, new_free):
    for pair in ((old, new), (old_free, new_free)):
        for name in ("engine", "base", "args", "devices"):
            assert (pair[0] / name).read_bytes() == (pair[1] / name).read_bytes(), name
        for root in pair:
            assert (root / "SHA256SUMS").is_file()
    for fixed, free in ((old, old_free), (new, new_free)):
        assert (fixed / "tree").read_bytes() == (free / "tree").read_bytes()
    expected = {f"{i}-{j:02}.pt" for i in range(4) for j in range(16)}
    for root in (old, new):
        assert {p.name for p in root.glob("?-??.pt")} == expected
    positions = changed = 0
    for name in sorted(expected):
        x, y = [
            torch.load(r / name, weights_only=True, map_location="cpu")
            for r in (old, new)
        ]
        assert (
            x.shape == y.shape
            and len(x) == 32
            and x.isfinite().all()
            and y.isfinite().all()
        )
        positions += len(x)
        changed += int((x != y).any(dim=-1).sum())
    left, right = [
        list(map(json.loads, (r / "qualification.jsonl").read_text().splitlines()))
        for r in (old_free, new_free)
    ]
    assert len(left) == len(right) == 56
    samples = 0
    failures = []
    score_diffs = 0
    for a, b in zip(left, right, strict=True):
        assert a["tag"] == b["tag"]
        for i, (u, v) in enumerate(zip(a["rows"], b["rows"], strict=True)):
            samples += 1
            if any(
                u[key] != v[key] for key in ("length", "ids", "stop", "text", "cached")
            ):
                failures.append((a["tag"], i))
            score_diffs += int(u["scores"] != v["scores"])
    result = {
        "old": old.name,
        "new": new.name,
        "positions": positions,
        "logits_diff": changed,
        "samples": samples,
        "output_diffs": failures,
        "score_diffs": score_diffs,
    }
    (new / "equivalence.json").write_text(json.dumps(result, indent=2))
    print(result)
    assert positions == 2048 and not changed and not failures and not score_diffs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    base = p.parse_args().runs
    check(
        base / "M11-wheel-incremental-00",
        base / "M11-selective-incremental-00",
        base / "M11-wheel-qualification-00",
        base / "M11-selective-qualify-00",
    )
