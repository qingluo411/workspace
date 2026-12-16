"""Compare committed TP4 state with a fresh target and with a different rejected tail."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch


def compare(left, right):
    def read(p):
        return torch.load(p, weights_only=True, map_location="cpu")

    summary = defaultdict(list)
    for rank in range(4):

        def load(path, rank=rank):
            base = Path(f"{path}-tp{rank}")
            result = read(base.with_suffix(".pt"))
            if rank == 0:
                result["logits"] = read(base.with_suffix(".logits"))
            return result

        a, b = load(left), load(right)
        assert a.keys() == b.keys()
        assert torch.equal(a["tokens"], b["tokens"])
        for key, x in a.items():
            y = b[key]
            assert x.shape == y.shape and x.isfinite().all() and y.isfinite().all()
            error = float(
                (x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-8)
            )
            summary[key.split("-")[0]].append((error, rank, key, torch.equal(x, y)))
    return {
        k: {
            "worst": max(rows),
            "tensors": len(rows),
            "different": sum(not r[-1] for r in rows),
        }
        for k, rows in summary.items()
    }


def run(ref, other):
    plans = [
        json.loads(line)
        for line in (other / "rollback/cases.jsonl").read_text().splitlines()
    ]
    depth = int(plans[0][0]["name"][1])
    assert depth in (1, 2, 3) and len(plans) == 2 * depth + 1
    rows = []
    for k in range(depth + 1):
        base = f"s{depth}k{k}v"
        plan, ids = next((p, x) for p, x in plans if p["name"] == base + "0")
        start = plan["n"] + 1 + k
        a = other / f"rollback/{base}0-{start}"
        data = {
            "depth": depth,
            "accepted_drafts": k,
            "committed": k + 1,
            "next_input": ids[k + 1],
            "position": start,
            "vs_target": compare(a, ref / f"rollback/s0k0v0-{start}"),
        }
        if k < depth:
            b = other / f"rollback/{base}1-{start}"
            data["vs_changed_rejection"] = compare(a, b)
            _, second = next((p, x) for p, x in plans if p["name"] == base + "1")
            data["same_output"] = ids == second
        rows.append(data)
        print(
            "S",
            depth,
            "k",
            k,
            "different after rejection",
            sum(r["different"] for r in data.get("vs_changed_rejection", {}).values()),
            "relative to target",
            {key: round(r["worst"][0], 6) for key, r in data["vs_target"].items()},
        )
    (other / "rollback-summary.json").write_text(json.dumps(rows, indent=2))
    assert all(
        row.get("same_output", True)
        and all(
            not v["different"] for v in row.get("vs_changed_rejection", {}).values()
        )
        for row in rows
    )


if __name__ == "__main__":
    for path in sys.argv[2:]:
        run(Path(sys.argv[1]), Path(path))
