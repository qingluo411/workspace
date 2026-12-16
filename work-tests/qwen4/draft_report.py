"""Summarize real target and speculative runs without dropping short outputs."""

import json
import statistics
import sys
from pathlib import Path


def compare(base, run):
    def read(folder):
        return [
            json.loads(s) for s in (folder / "draft.jsonl").read_text().splitlines()
        ]

    ref = read(base)
    data = read(run)
    assert len(ref) == len(data) == 19
    exact = 0
    total = 0
    natural = 0
    emitted = 0
    seconds = 0
    failures = []
    for a, b in zip(ref, data, strict=True):
        assert (a["name"], a["lengths"]) == (b["name"], b["lengths"])
        if b["name"] != "warm":
            seconds += b["dt"]
        for i, (u, v) in enumerate(zip(a["outputs"], b["outputs"], strict=True)):
            total += 1
            if b["name"] != "warm":
                emitted += len(v["ids"])

            def stop(r):
                ids = r["ids"]
                end = next(
                    (j + 1 for j, x in enumerate(ids) if x in (248044, 248046)),
                    len(ids),
                )
                return ids[:end]

            natural += stop(u) == stop(v)
            same = u["ids"] == v["ids"] and u["finish"] == v["finish"]
            exact += same
            if not same:
                first = next(
                    (j for j, (x, y) in enumerate(zip(u["ids"], v["ids"])) if x != y),
                    min(len(u["ids"]), len(v["ids"])),
                )
                failures.append(
                    [
                        a["name"],
                        i,
                        first,
                        u["ids"][first : first + 2],
                        v["ids"][first : first + 2],
                    ]
                )
    stats = data[-1]["metrics"]
    accepted = stats.get("vllm:spec_decode_num_accepted_tokens", 0)
    drafted = stats.get("vllm:spec_decode_num_draft_tokens", 0)
    median = statistics.median(
        row["dt"] for row in data if row["name"].startswith("seq-")
    )
    result = {
        "run": run.name,
        "matched": exact,
        "total": total,
        "through_eos": natural,
        "accepted": accepted,
        "drafted": drafted,
        "ratio": accepted / drafted if drafted else None,
        "sequence_median_s": median,
        "sequence_tps": 64 / median,
        "mixed_corpus_tps": emitted / seconds,
        "tokens": emitted,
        "seconds": seconds,
        "failures": failures,
    }
    print(
        run.name,
        exact,
        total,
        natural,
        accepted,
        drafted,
        round(median, 3),
        round(64 / median, 2),
        round(emitted / seconds, 2),
        flush=True,
    )
    (run / "draft-comparison.json").write_text(json.dumps(result))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        compare(Path(sys.argv[1]), Path(p))
