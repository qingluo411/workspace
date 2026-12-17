"""Build a local, offline review of the M5 aggregates. No prompts, weights or logits."""

import argparse
import json
from pathlib import Path


def payload(report, walk):
    def read(path):
        return json.loads(path.read_text())

    summary = read(report / "summary.json")
    runs = read(report / "runs.json")
    scale = read(walk / "l2.json")
    high = read(report / "high.json")
    sample = read(walk / "walk.json")["base"]
    rows = []
    for name, r in high.items():
        h = sample[name]
        if r["ids"]["route"] != r["gold"]:
            raise ValueError(f"high-margin control changed at {name}")
        rows.append(
            [
                name,
                r["margin"],
                r["gold"],
                r["got"],
                h["first_route"],
                h["out_above"],
                int(h["hf_policy_recovers_here"]),
                int(r["after_stop"]),
            ]
        )
    if len(rows) != summary["base"]["all"]["high"]:
        raise ValueError("high margin coverage")
    return {
        "runs": [
            {
                "id": k,
                "source": runs["paths"][k],
                "role": runs["meta"][k]["role"],
                "score": {
                    s: [
                        round(v["top1"] * 100, 4),
                        round(v["mae"], 6),
                        v["high"],
                        v["wrong"],
                        v["rows"],
                    ]
                    for s, v in data.items()
                    if s != "vs_base"
                },
            }
            for k, data in summary.items()
            if k not in ("audit", "trace", "qsa_trace")
        ],
        "layers": {
            k: {
                m: [round(row["median"], 7) for row in d["layers"]]
                for m, d in group.items()
                if m != "mixer"
            }
            for k, group in scale.items()
        },
        "high": rows,
    }


def render(report, walk, out):
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(
        payload(report, walk), ensure_ascii=True, separators=(",", ":")
    ).replace("<", "\\u003c")
    if template.count("@@DATA@@") != 1:
        raise ValueError("template placeholder")
    out.write_text(template.replace("@@DATA@@", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("walk", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    render(a.report, a.walk, a.out)
