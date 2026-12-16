"""Compare raw centered vocabulary scores and recompute target logprobs on CPU."""

import json
import sys
from pathlib import Path

import torch


def run(root):
    parts = {}
    for path in (root / "logits").glob("*.pt"):
        req = int(path.stem.split("-")[0])
        parts.setdefault(req, []).append(path)
    out = []

    def load(f):
        return torch.load(f, weights_only=True, map_location="cpu").float()

    for i, files in sorted(parts.items()):
        name = f"{i // 16}-{i % 16:02}"
        gold = load(root.parent / "R1-T2" / f"{name}.pt")
        cal = load(root.parent / "R1-calibration" / f"{name}.pt")
        got = torch.cat(
            [load(f) for f in sorted(files, key=lambda f: int(f.stem.split("_")[-1]))]
        )
        if len(got) != len(gold):
            continue
        assert torch.isfinite(got).all()
        record = {"case": name}
        for label, x, y in [
            ("device", got, gold),
            ("reference", cal, gold),
            ("aligned", got, cal),
        ]:
            ref = y.argmax(1, keepdim=True)
            a = x - x.mean(1, keepdim=True)
            b = y - y.mean(1, keepdim=True)
            delta = (x.log_softmax(1) - y.log_softmax(1)).gather(1, ref).abs().flatten()
            record[label] = {
                "rel": ((a - b).norm(dim=1) / b.norm(dim=1)).tolist(),
                "mae": delta.tolist(),
                "wrong": (x.argmax(1) != ref.flatten()).tolist(),
            }
        out.append(record)
    for label in ("device", "reference", "aligned"):
        for tag, group in [
            ("all", out),
            ("short", [r for r in out if int(r["case"][-2:]) % 4 != 3]),
            ("long", [r for r in out if int(r["case"][-2:]) % 4 == 3]),
        ]:
            if group:
                print(
                    label,
                    tag,
                    len(group),
                    *[
                        round(
                            torch.tensor([r[label][k] for r in group])
                            .float()
                            .mean()
                            .item(),
                            6,
                        )
                        for k in ("rel", "mae", "wrong")
                    ],
                )
    (root / "logits-diff.json").write_text(json.dumps(out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
