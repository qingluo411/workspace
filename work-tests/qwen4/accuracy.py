"""Report true teacher-forced denominators and high confidence errors."""

import json
import sys
from pathlib import Path


def summarize(run):
    data = [json.loads(line) for line in (run / "suite.jsonl").read_text().splitlines()]
    rows = []
    for item in data:
        if not item["label"].startswith("teacher-"):
            continue
        base = int(item["label"].split("-")[1])
        for j, pred in enumerate(item["rows"]):
            num = base + j
            name = f"{num // 16}-{num % 16:02}"
            ref = json.loads((run.parent / "R1-T2" / f"{name}.json").read_text())
            for t, (p, r) in enumerate(zip(pred["probs"], ref["tokens"], strict=True)):
                y = r["top5"][0]
                top = sorted(map(int, p), key=lambda k: -p[str(k)])[:5]
                rows.append(
                    {
                        "name": name,
                        "t": t,
                        "long": len(ref["input_ids"]) >= 2052,
                        "match": y == top[0],
                        "delta": abs(p[str(y)] - r["logp"][0]),
                        "gap": r["logp"][0] - r["logp"][1],
                        "recall": len(set(top) & set(r["top5"])) / 5,
                        "ref": y,
                        "got": top[0],
                    }
                )
    for name, subset in [
        ("all", rows),
        ("short", [x for x in rows if not x["long"]]),
        ("long", [x for x in rows if x["long"]]),
    ]:
        if not subset:
            continue
        bad = [x for x in subset if not x["match"]]
        print(
            name,
            len(subset),
            len(bad),
            "top1",
            1 - len(bad) / len(subset),
            "MAE",
            sum(x["delta"] for x in subset) / len(subset),
            "recall",
            sum(x["recall"] for x in subset) / len(subset),
            "worst",
            max(bad, key=lambda r: r["gap"], default=None),
        )
    if rows:
        (run / "accuracy.json").write_text(json.dumps(rows))
    by_name = {r["label"]: r["rows"] for r in data}
    for name, group in by_name.items():
        if name.startswith("mixed-"):
            single = by_name[name.replace("mixed-", "boundary-")][0]
            if group[1]["ids"] != single["ids"]:
                print("mixed batch difference", name)
    for i in range(1, 3):
        if f"cold-{i}" in by_name:
            print("cold repeat", i, by_name[f"cold-{i}"] == by_name["cold-0"])


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
