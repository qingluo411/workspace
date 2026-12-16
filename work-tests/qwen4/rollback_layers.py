"""Find the first changed submodule when only rejected speculative IDs differ."""

import json
import sys
from pathlib import Path

import torch


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def run(root, depth):
    rows = []
    for rank in range(4):
        for k in range(depth):
            pair = [
                read(root / "rollback" / f"s{depth}k{k}v{v}-tp{rank}-layers.pt")
                for v in (0, 1)
            ]
            for pos in range(k + 1):
                a, b = [entry[pos] for entry in pair]
                assert len(a) == len(b) == 240
                changes = []
                for key, x in a.items():
                    y = b[key]
                    if not torch.equal(x, y):
                        changes.append(
                            (
                                key,
                                int((x != y).sum()),
                                float(
                                    (x.float() - y.float()).norm()
                                    / x.float().norm().clamp_min(1e-8)
                                ),
                            )
                        )
                rows.append([rank, k, pos, changes])
                if rank == 0:
                    print(
                        "depth",
                        depth,
                        "k",
                        k,
                        "accepted row",
                        pos,
                        "changed",
                        len(changes),
                        "first",
                        changes[:2],
                    )
    (root / "layers-diff.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
