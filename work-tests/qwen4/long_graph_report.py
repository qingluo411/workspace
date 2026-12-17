"""Check every long-prefix pair, graph coverage by length, and observed memory."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median


def evidence(run):
    config = json.loads((run / "effective.json").read_text())
    env = dict(
        s.split("=", 1) for s in (run / "env").read_text().splitlines() if "=" in s
    )
    log = (run / "log").read_text()
    if "all workers exited gracefully" not in log or re.search(
        r"Traceback \(most recent call last\)|DLC_ASSERT|Device assert|[!！]{5}", log
    ):
        raise ValueError("incomplete long run or device error")
    ends = [
        int(s)
        for s in re.findall(r"Qwen4 sparse graph replay \d+ \d+ live 1 end (\d+)", log)
    ]
    with (run / "hbm-samples.csv").open() as stream:
        hbm = [
            (
                float(r["perf_s"]),
                max(float(v) for k, v in r.items() if k.startswith("tyd")),
            )
            for r in csv.DictReader(stream)
        ]
    return config, env, ends, hbm


def collect(run):
    config, env, ends, hbm = evidence(run)
    programs = Counter(1 << (end - 1).bit_length() for end in ends)
    if not config["prefix"] or config["async_requested"] != config["async_effective"]:
        raise ValueError("expected align reuse and the selected scheduler")
    rows = {}
    for line in (run / "long.jsonl").read_text().splitlines():
        row = json.loads(line)
        i, mode = row["case"], row["label"]
        if (i, mode) in rows or not 0 <= i < 16 or mode not in ("cold", "hot"):
            raise ValueError("duplicate or invalid long row")
        length = 4096 << (i // 4)
        ids = json.loads((run / f"case-{i:02}.json").read_text())
        if not (
            length == row["n"] == len(ids) + 128 == row["input"] + 128
            and row["output"]
            and row["correct"]
            and row["dt"] > 0
            and re.search(r"(?<!\d)" + re.escape(row["key"]) + r"(?!\d)", row["text"])
            and not re.search(r"[!！]{5}", row["text"])
            and 0 <= row["cached"] < len(ids)
            and (mode == "hot") == bool(row["cached"])
        ):
            raise ValueError(f"invalid retrieval or reuse: {i}, {mode}")
        rows[i, mode] = row
    cases = int(env["Q_LONG_N"])
    expected = {
        (i, mode) for i in range(16) if i % 4 < cases for mode in ("cold", "hot")
    }
    if not 1 <= cases <= 4 or rows.keys() != expected:
        raise ValueError("missing long retrieval cases")
    result = []
    for j in range(4):
        length = 4096 << j
        cold = [rows[i, "cold"] for i in range(j * 4, j * 4 + cases)]
        hot = [rows[r["case"], "hot"] for r in cold]
        if any(
            (a["output"], a["stop"]) != (b["output"], b["stop"])
            for a, b in zip(cold, hot, strict=True)
        ):
            raise ValueError(f"cold/hot generation mismatch at {length}")
        if length <= int(env.get("QWEN4_SPARSE_GRAPH_MAX", 0)) and not programs[length]:
            raise ValueError(f"missing live sparse graph at {length}")
        values = [v for t, v in hbm if cold[0]["start"] <= t <= hot[-1]["end"]]
        result.append(
            {
                "length": length,
                "pairs": len(hot),
                "cold_s": round(median(r["dt"] for r in cold), 3),
                "hot_s": round(median(r["dt"] for r in hot), 3),
                "cached": sorted({r["cached"] for r in hot}),
                "replays_by_end": programs.get(length),
                "peak_mb": max(values),
            }
        )
    return rows, result


def continuation_report(run):
    """Audit 128-token cold continuations in a single 32K async graph session."""
    config, env, ends, hbm = evidence(run)
    lengths = (4096, 8192, 16384, 32768)
    if not (
        env.get("Q_LONG_CONTINUATION") == env.get("QWEN4_GRAPH_STATS") == "1"
        and int(env["QWEN4_SPARSE_GRAPH_MAX"]) == lengths[-1]
        and config["async_effective"]
        and config["async_requested"]
        and not config["prefix"]
        and not config["enforce_eager"]
        and config["cudagraph_mode"] == "FULL_DECODE_ONLY"
        and config["mtp_depth"] == 3
    ):
        raise ValueError("expected a 32K cold async MTP3 graph run")
    rows = [
        json.loads(line)
        for line in (run / "continuation.jsonl").read_text().splitlines()
    ]
    if [r["n"] for r in rows] != list(lengths):
        raise ValueError("incomplete or duplicated cold continuation")
    # With asynchronous decoding an in-flight validation can end a few positions
    # past the returned sequence. Those positions never count as output. The
    # physical limit for every request in this session is 32768, including drafts.
    by_length = {n: [] for n in lengths}
    for end in ends:
        n = next(
            (
                k
                for k in lengths
                if k - 128 < end <= min(k + 2 * config["mtp_depth"] + 1, lengths[-1])
            ),
            None,
        )
        if n is None:
            raise ValueError(f"unexpected sparse graph end {end}")
        by_length[n].append(end)
    result = []
    for r in rows:
        n = r["n"]
        ids = json.loads((run / f"continuation-{n}.json").read_text())
        memory = [v for t, v in hbm if r["start"] <= t <= r["end"]]
        if not (
            len(ids) == r["input"] == n - 128
            and len(r["output"]) == 128
            and r["stop"] == "length"
            and not r["cached"]
            and r["dt"] > 0
            and r["text"].splitlines()[:1] == [r["key"]]
            and not re.search(r"[!！]{5}|\ufffd", r["text"])
            and memory
            and max(memory) > 0
            and by_length[n]
        ):
            raise ValueError(f"invalid continuation or missing evidence at {n}")
        result.append(
            {
                "length": n,
                "input": len(ids),
                "output": len(r["output"]),
                "seconds": round(r["dt"], 3),
                "output_tok_s": round(128 / r["dt"], 3),
                "sparse_replays": len(by_length[n]),
                "last_graph_end": max(by_length[n]),
                "peak_mb": max(memory),
            }
        )
    data = {"run": run.name, "results": result}
    print(json.dumps(data))
    (run / "continuation-summary.json").write_text(json.dumps(data, indent=2))
    return data


def report(run, reference=None):
    rows, results = collect(run)
    data = {"run": run.name, "results": results}
    if reference:
        previous, _ = collect(reference)
        for key in previous:
            name = f"case-{key[0]:02}.json"
            if (
                key not in rows
                or (run / name).read_bytes() != (reference / name).read_bytes()
            ):
                raise ValueError(f"unpaired inputs {key}")
        data.update(
            reference=reference.name,
            compared=len(previous),
            matched=sum(
                (r["output"], r["stop"]) == (rows[k]["output"], rows[k]["stop"])
                for k, r in previous.items()
            ),
        )
    print(json.dumps(data))
    (run / "long-graph-summary.json").write_text(json.dumps(data, indent=2))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    if args.continuation:
        continuation_report(args.run)
    else:
        report(args.run, args.reference)
