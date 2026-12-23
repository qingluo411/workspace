"""Measure target replay spans by actual batch and width on isolated CI sites.

Run 'perf' in a framework_host_profile.py --device overlay with --c 4.
For the extra no-MTP control use a separate site, max-num-seqs 16 and all
capture sizes 1..16, with PROFILE_BATCHES=4,8,12,16. Keep the CI manifest
and workers under RUN/result and the instrumented worker files under
RUN/site/host. Run 'analyze RUN ...' from anywhere after shutdown.
"""

import json
import os
import runpy
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from framework_matrix import request


def run(folder, url, model, c, depth):
    import perf

    batches = list(map(int, os.getenv("PROFILE_BATCHES", "4,3,2,1").split(",")))
    with (folder / "requests.jsonl").open("x") as f:
        for batch in batches:
            for rep in range(2):
                result = request(url, model, [perf.IDS] * batch, 72)
                print(
                    json.dumps({"batch": batch, "rep": rep, **result}),
                    file=f,
                    flush=True,
                )
                if any(
                    "!!!!!" in r["text"].replace("！", "!") for r in result["outputs"]
                ):
                    raise ValueError("abnormal output")
                print(
                    "shape",
                    batch,
                    "rep",
                    rep,
                    "seconds",
                    round(result["elapsed"], 3),
                    flush=True,
                )
    return {"batches": batches, "reps": 2, "steps": 72}


def worker(folder, pid, width, batches):
    # Event stamps identify the matched host invocation, not a synchronized
    # device clock. Exclude prefill, sparse graphs, startup and draining rows.
    spans = {}
    for line in (folder / f"device-{pid}.jsonl").read_text().splitlines():
        step, tag, stamp, elapsed = json.loads(line)
        if tag == "target.replay":
            if step in spans or not 0 < elapsed < float("inf"):
                raise ValueError("invalid or duplicate target event")
            spans[step] = (stamp, elapsed)
    rows = {}
    for line in (folder / f"host-{pid}.jsonl").read_text().splitlines():
        row = json.loads(line)
        shape = row["target_shape"]
        if not shape:
            continue
        batch = shape["batch"]
        starts = shape["starts"]
        if (
            batch != row["batch"]
            or width != shape["width"]
            or len(starts) != batch
            or shape["tokens"] != batch * width
        ):
            raise ValueError("inconsistent target shape")
        if batch not in batches or min(starts) < 136 or max(starts) >= 192:
            continue
        step = row["step"]
        stamp, elapsed = spans[step]
        events = row["events"]
        if [t for k, t, _ in events if k == "target.replay"] != [stamp] or any(
            k == "sparse.prepare" for k, _, _ in events
        ):
            raise ValueError("unmatched or sparse step")
        rows[step] = (tuple(starts), elapsed)
    return rows


def analyze(runs):
    result = {}
    ref = None
    for root in runs:
        out = root / "result"
        meta = json.loads((out / "manifest.json").read_text())
        summary = json.loads((out / "summary.json").read_text())
        workers = json.loads((out / "workers.json").read_text())
        controls = (
            meta["model"],
            meta["revisions"],
            meta["context"],
            meta["flags"]["DLC_VISIBLE_DEVICES"],
            {Path(k).name: v for k, v in workers["libraries"].items()},
        )
        if ref is None:
            ref = controls
        if (
            controls != ref
            or len(set(workers["pids"])) != 4
            or summary["worker_grace_warning"]
        ):
            raise ValueError(f"incompatible run {root}")
        width = meta["depth"] + 1
        batches = summary["batches"]
        ranks = [
            worker(root / "site/host", pid, width, batches) for pid in workers["pids"]
        ]
        if any(r.keys() != ranks[0].keys() for r in ranks):
            raise ValueError("incomplete worker alignment")
        groups = defaultdict(list)
        for step in ranks[0]:
            starts = ranks[0][step][0]
            if any(r[step][0] != starts for r in ranks):
                raise ValueError("workers disagree about positions")
            groups[len(starts)].append([r[step][1] for r in ranks])
        if groups.keys() != set(batches):
            raise ValueError(f"missing shapes in {root}")
        result[root.name] = []
        for batch, values in sorted(groups.items()):
            # The four ranks executed one step. Report median rank span per
            # step, then the median across steps, keeping slowest ranks too.
            result[root.name].append(
                {
                    "B": batch,
                    "W": width,
                    "M": batch * width,
                    "steps": len(values),
                    "median_ms": median(map(median, values)),
                    "slowest_median_ms": median(map(max, values)),
                    "rank_medians_ms": list(map(median, zip(*values))),
                }
            )
    return result


if __name__ == "__main__":
    if sys.argv[1:2] == ["analyze"] and sys.argv[2:]:
        print(json.dumps(analyze([Path(p) for p in sys.argv[2:]]), indent=2))
    elif sys.argv[1:2] == ["perf"]:
        sys.path.insert(0, str(Path.cwd()))
        import perf

        perf.run = run
        runpy.run_path("ci.py", run_name="__main__")
    else:
        raise SystemExit(
            "expected perf OUTPUT --mode MODE --c 4 ... or analyze RUN ..."
        )
