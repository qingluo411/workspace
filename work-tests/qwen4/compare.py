"""Compare captured component outputs and one greedy replay against HF."""

import json
import sys
from pathlib import Path

import torch


def metrics(x, y):
    x = x.double().flatten()
    y = y.double().flatten()
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    diff = (x - y).abs()
    return [
        round(float(a), 7)
        for a in (
            torch.nn.functional.cosine_similarity(x, y, dim=0),
            diff.norm() / y.norm().clamp(min=1e-8),
            diff.max(),
            diff.quantile(0.99),
        )
    ]


def compare(run):
    ref = run.parent / "R1-trace" / "layers"

    def read(p):
        return torch.load(p, map_location="cpu", weights_only=True).float()

    report = []
    for name in ["embed"] + [
        f"{i}_{op}"
        for i in range(40)
        for op in ("ple", "linear_attn", "self_attn", "mlp", "out")
    ]:
        path = run / "layers" / (name + ".pt")
        if not path.exists():
            continue
        y = read(ref / path.name)
        x = read(path)
        if name == "1_ple":
            y = (y.bfloat16() + read(ref / "0_out.pt").bfloat16()).float()
        report.append([name, *metrics(x, y)])
    with (run / "diff.tsv").open("w") as file:
        print("layer", "cos", "relative L2", "max", "p99", sep="\t", file=file)
        for row in report:
            print(*row, sep="\t", file=file)
    for row in report[:14] + report[-3:]:
        print(*row)
    if (run / "result.json").exists():
        r = json.loads((run.parent / "R1-00" / "sequence.json").read_text())["tokens"]
        cand = json.loads((run / "result.json").read_text())[0]
        ids = [t["top5"][0] for t in r]
        matched = [a == b for a, b in zip(ids, cand["ids"])]
        print("greedy", sum(matched), len(matched), repr(cand["text"]))
        if False in matched:
            print("first divergence", matched.index(False))


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
