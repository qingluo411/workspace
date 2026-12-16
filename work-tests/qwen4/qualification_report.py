"""Report T1 first differences, T2 stops, and exact arithmetic without running output."""

import json
import re
import sys
from pathlib import Path


def report(root):
    groups = {
        row["tag"]: row["rows"]
        for row in map(
            json.loads, (root / "qualification.jsonl").read_text().splitlines()
        )
    }
    assert len(groups) == 56
    pairs = []
    free = []
    for label, rows in groups.items():
        if not label.startswith("single-"):
            continue
        n = int(label.split("-")[1])
        a, b = rows[0], groups[f"mixed-{n}"][1]
        assert a["length"] == b["length"] == n
        diff = next(
            (
                i
                for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True))
                if x != y
            ),
            None,
        )
        entry = {
            "input_tokens": n,
            "first_difference": diff,
            "matched": diff is None and a["stop"] == b["stop"],
        }
        if diff is not None:
            for key, row in [("single", a), ("mixed", b)]:
                scores = sorted(row["scores"][diff].items(), key=lambda x: -x[1])
                entry[key] = {"top3": scores[:3], "gap": scores[0][1] - scores[1][1]}
        pairs.append(entry)
    for i in range(64):
        name = f"{i // 16}-{i % 16:02}"
        r = groups[f"free-{i // 4 * 4}"][i % 4]
        ref = json.loads((root.parent / "R1-T2" / f"{name}.json").read_text())
        tokens = [t["top5"][0] for t in ref["tokens"]]
        stop = next(
            (j + 1 for j, t in enumerate(tokens) if t in (248044, 248046)), len(tokens)
        )
        entry = {
            "case": name,
            "stop": r["stop"],
            "through_reference": r["ids"][:stop] == tokens[:stop],
            "generated": len(r["ids"]),
            "reference_length": stop,
        }
        if i >= 48:
            a, b = 33 + i % 16, 17 + 2 * (i % 16)
            value = r["text"].strip()
            match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, re.DOTALL)
            try:
                parsed = json.loads(match[1] if match else value)
            except ValueError:
                parsed = None
            entry.update(
                arithmetic=parsed == {"product": a * b, "sum": a + b},
                bare_json=parsed is not None and not match,
            )
        free.append(entry)
    assert len(pairs) == 20
    print(
        "T1 exact",
        sum(p["matched"] for p in pairs),
        "mismatches",
        [p["input_tokens"] for p in pairs if not p["matched"]],
    )
    print(
        "T2 through-reference",
        sum(p["through_reference"] for p in free),
        "natural",
        sum(p["stop"] == "stop" for p in free),
    )
    print(
        "arithmetic",
        sum(p["arithmetic"] for p in free[48:]),
        "bare JSON",
        sum(p["bare_json"] for p in free[48:]),
    )
    (root / "qualification-summary.json").write_text(
        json.dumps({"pairs": pairs, "free": free}, indent=2)
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
