"""Validate a full fixed-prefix M5 study without changing any scored runs.

Recompute the saved IDs and logprobs from raw logits, independently of summary
text. All reference-conditioned interventions are kept out of release gates.
"""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
from m5_paths import read

BASE = "M11-wheel-incremental-00"
RUNS = {
    "base": BASE,
    "trace": "M5d-trace-03",
    "route": "M5d-orig-route-00",
    "audit": "M5d-route-audit-00",
    "qsa_trace": "M5d-qsa-trace-00",
    "split_qsa": "M5d-qsa-split-01",
    **{
        k: f"M5d-{k}-00"
        for k in (
            "prefill",
            "decode",
            "gate",
            "scores",
            "qsa",
            "both",
            "split",
            "norm",
            "gate32",
            "mask",
            "fixed",
            "fixed-qsa",
            "fixed-gate32",
        )
    },
}
PAIRS = (
    ("base", "trace"),
    ("route", "audit"),
    ("qsa", "qsa_trace"),
    ("base", "mask"),
    ("base", "qsa"),
    ("split", "split_qsa"),
    ("fixed", "fixed-qsa"),
    ("route", "both"),
)
KEYS = tuple(f"{i}-{j:02}" for i in range(4) for j in range(16))


def load_json(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def key(row):
    return f"{row['case']}_{row['step']:02}"


def indexed(rows, names=KEYS):
    require(len(rows) == 32 * len(names), "incomplete or duplicate score rows")
    result = {key(row): row for row in rows}
    expected = {f"{name}_{i:02}" for name in names for i in range(32)}
    require(result.keys() == expected, "mismatched case/step keys")
    return result


def eos_flags(seq, eos):
    until = next((i for i, t in enumerate(seq) if t in eos), len(seq))
    return [i > until for i in range(len(seq))]


def summarize(group):
    n = len(group)
    require(n > 0, "empty group")
    wrong = [r for r in group if not r["hit"]]
    return {
        "rows": n,
        "wrong": len(wrong),
        "top1": (n - len(wrong)) / n,
        "top5": sum(r["top5"] for r in group) / n,
        "mae": math.fsum(r["logprob_abs"] for r in group) / n,
        "high": sum(r["margin"] >= 1 for r in wrong),
        "max_miss_margin": max((r["margin"] for r in wrong), default=None),
        "ref_tied": sum(r["margin"] == 0 for r in group),
        "miss_on_tie": sum(r["margin"] == 0 for r in wrong),
        "other_max": sum(r["tie_hit"] for r in wrong),
        "target_ne_gold": sum(r["target"] != r["gold"] for r in group),
    }


def transitions(before, after):
    require(before.keys() == after.keys(), "inconsistent ablation coverage")
    out = Counter()
    for k, x in before.items():
        y = after[k]
        require(
            all(
                x[a] == y[a]
                for a in (
                    "case",
                    "step",
                    "target",
                    "gold",
                    "margin",
                    "long",
                    "after_stop",
                )
            ),
            f"reference mismatch at {k}",
        )
        tag = (
            ("same_correct" if y["hit"] else "new")
            if x["hit"]
            else ("fixed" if y["hit"] else "remains")
        )
        out[tag] += 1
        if x["margin"] >= 1:
            out["high_" + tag] += 1
        out["changed_id"] += int(x["got"] != y["got"])
    return dict(out)


def validate_run(path, plan):
    require(
        {p.stem for p in path.glob("?-??.pt")} == set(KEYS), f"missing scores {path}"
    )
    env = dict(
        line.split("=", 1)
        for line in (path / "env").read_text().splitlines()
        if "=" in line
    )
    require(
        env.get("DLC_SYN_USE_SIM") == "0"
        and env.get("DLC_SKIP_VERSION_CHECK") == "0"
        and env.get("Q_FORCED") == "1",
        f"wrong device/teacher configuration {path}",
    )
    devices = (path / "devices").read_text().strip().split(",")
    require(
        len(set(devices)) == len(devices) == 4 and set(devices) <= set("01234567"),
        "TP4",
    )
    log = (path / "log").read_text()
    require(
        re.findall(r"^teacher (\d-\d\d) ", log, re.MULTILINE) == list(KEYS),
        f"incomplete teacher forcing {path}",
    )
    mode = env.get("Q_M5_STUDY")
    role = (
        "diagnostic"
        if mode not in (None, "candidate", "trace") or env.get("Q_ROUTE_REPLAY") == "1"
        else "candidate"
    )
    if path.name == BASE:
        role = "baseline"
    elif mode == "trace":
        role = "instrumented"
    info = {
        "devices": devices,
        "role": role,
        "tree": (path / "tree").read_text().strip(),
        "mode": mode,
        "flags": env.get("Q_M5_FLAGS", ""),
        "kernel": env.get("Q_M5_KERNEL"),
    }
    if path.name.startswith("M5d-"):
        cfg = load_json(path / "effective.json")
        require(
            cfg["max_num_batched_tokens"] == 512
            and not cfg["async_effective"]
            and cfg["enforce_eager"]
            and not cfg["prefix"]
            and cfg["cudagraph_mode"] == "NONE",
            "different batch/eager settings",
        )
    if info["kernel"]:
        for i in range(4):
            actual = Path((path / f"kernel-{i}").read_text())
            require(
                actual
                == Path(info["kernel"]) / "build/dlc_src/libcustom_dlc_perf_lib.so",
                f"unexpected library TP{i}",
            )
    if mode and mode not in ("candidate", "trace"):
        phase = env.get("Q_M5_PHASE", "all")
        sites = {k for k in env.get("Q_M5_SITE", "").split(",") if k}
        lo, hi = map(int, env.get("Q_M5_LAYERS", "0,40").split(","))
        tokens = sum(len(e["ids"]) + 31 for e in plan)
        n = {
            "all": tokens,
            "prompt": tokens - 31 * 64,
            "decode": 31 * 64,
            "past": tokens - 32 * 64,
            "scored": 32 * 64,
        }[phase]
        ne = 0 if mode == "qsa" else n * (hi - lo)
        nq = 0
        if mode in ("both", "qsa"):
            nq = sum(max(0, len(e["ids"]) + 31 - 2051) for e in plan) * sum(
                i % 4 == 3 for i in range(lo, hi)
            )
        for i in range(4):
            record = load_json(path / f"intervention-{i}.json")
            require(
                record.pop("rank") == i
                and record["mode"] == mode
                and record["phase"] == phase
                and record["layers"] == [lo, hi],
                "intervention identity",
            )
            require(
                record["positions"] == tokens
                and record["sparse_rows"] == nq
                and record.get("examined", ne) == ne,
                "intervention coverage",
            )
            require(
                record.get("sites", {}) == {k: 64 * 32 * (hi - lo) for k in sites},
                "incomplete branch intervention",
            )
            if mode in ("tie", "cross"):
                require(0 < record["expert_rows"] < ne, "missing conditional rows")
            else:
                require(record["expert_rows"] == ne, "incomplete expert intervention")
            require(
                i == 0 or info["intervention"] == record, "rank intervention mismatch"
            )
            info["intervention"] = record
    return info


def rows_for(name, labels, ref, dev, eos, long):
    require(
        dev.shape == ref.shape
        and ref.ndim == 2
        and len(ref) == len(labels) == 32
        and torch.isfinite(dev).all()
        and torch.isfinite(ref).all(),
        "bad logit tensor",
    )
    t = torch.tensor(labels)
    top, idx = ref.topk(5, 1)
    pred = dev.argmax(1)
    gold = ref.argmax(1)
    ar = torch.arange(32)
    require(
        torch.equal(ref[ar, t], top[:, 0]), f"teacher isn't a reference maximum {name}"
    )
    error = (dev.log_softmax(1)[ar, t] - ref.log_softmax(1)[ar, t]).abs()
    after = eos_flags(labels, eos)
    return [
        {
            "case": name,
            "step": j,
            "got": int(pred[j]),
            "gold": int(gold[j]),
            "target": int(t[j]),
            "hit": bool(pred[j] == gold[j]),
            "tie_hit": bool(ref[j, pred[j]] == top[j, 0]),
            "top5": bool((idx[j] == pred[j]).any()),
            "long": long,
            "after_stop": after[j],
            "margin": float(top[j, 0] - top[j, 1]),
            "logprob_abs": float(error[j]),
        }
        for j in range(32)
    ]


def check_saved(record, saved):
    for field, val in record.items():
        if field == "after_stop":
            continue
        if field == "logprob_abs":
            require(
                math.isclose(saved[field], val, abs_tol=2e-5),
                f"logprob mismatch {key(record)}",
            )
        else:
            require(
                saved[field] == val,
                f"{key(record)} {field} mismatch {saved[field]} != {val}",
            )


def first_change(left, right):
    for t in range(32):
        for i in range(40):
            for tag in (
                "attn_in",
                "attn",
                "mlp_in",
                "router",
                "indices",
                "weights",
                "mlp",
                "out",
            ):
                k = f"{i:02}-{tag}"
                x, y = left[k][t - 32], right[k][t - 32]
                if not torch.equal(x, y):
                    return {
                        "step": t,
                        "layer": i,
                        "stage": tag,
                        "max": float((x.float() - y.float()).abs().max()),
                    }
    return None


@torch.inference_mode()
def main(args):
    out = args.output
    out.mkdir()
    root = args.root
    runs = root.parent / "runs"
    paths = dict(RUNS)
    for extra in args.extra:
        name, source = extra.split("=", 1)
        require(
            name not in paths and Path(source).name == source,
            "duplicate label or invalid path",
        )
        paths[name] = source
    plan = load_json(root / "uncut/plan.json")
    require(
        [e["name"] for e in plan] == list(KEYS),
        "ordered complete 64-case plan required",
    )
    eos = set(load_json(args.model / "generation_config.json")["eos_token_id"])
    metadata = {k: validate_run(runs / src, plan) for k, src in paths.items()}
    save(out / "runs.json", {"paths": paths, "meta": metadata})
    seen = {
        k: indexed(load_json(runs / src / "decode-diff.json"))
        for k, src in paths.items()
        if (runs / src / "decode-diff.json").exists()
    }
    require(set(paths) - seen.keys() <= {"trace"}, "missing score_decode output")
    tables = {k: [] for k in paths}
    neighbors = {}
    pairs = {f"{a}--{b}": Counter() for a, b in PAIRS}
    for entry in plan:
        name = entry["name"]
        raw = load_json(runs / "R1-T2" / f"{name}.json")
        labels = [t["top5"][0] for t in raw["tokens"]]
        require(
            entry["ids"] == raw["input_ids"] and entry["labels"] == labels,
            f"invalid sequence for {name}",
        )
        long = len(entry["ids"]) >= 2052
        require(long == (int(name[-2:]) % 4 == 3), "length stratum mismatch")
        ref = read(runs / "R1-T2" / f"{name}.pt").float()
        logits = {}
        for k, source in paths.items():
            x = read(runs / source / f"{name}.pt").float()
            result = rows_for(name, labels, ref, x, eos, long)
            if k in seen:
                for row in result:
                    check_saved(row, seen[k][key(row)])
            tables[k].extend(result)
            logits[k] = x
        for a, b in PAIRS:
            before, after = logits[a], logits[b]
            counts = pairs[f"{a}--{b}"]
            kind = "long" if long else "short"
            counts[kind + "_positions"] += len(before)
            counts[kind + "_changed"] += int((before != after).any(1).sum())
            counts[kind + "_flips"] += int((before.argmax(1) != after.argmax(1)).sum())
        if not long:
            neighbors[name] = first_change(
                *(
                    read(runs / paths[k] / f"{name}.rank0.pt")
                    for k in ("trace", "qsa_trace")
                )
            )
        print(name, flush=True)
    for a, b in PAIRS[:4]:
        require(
            not any(v for k, v in pairs[f"{a}--{b}"].items() if k.endswith("_changed")),
            f"trace or padding perturbed outputs {a} {b}",
        )
    tables = {k: indexed(v) for k, v in tables.items()}
    summary = {}
    for label, table in tables.items():
        summary[label] = {}
        for group, include in (
            ("all", lambda x: True),
            ("short", lambda x: not x["long"]),
            ("long", lambda x: x["long"]),
            ("through_stop", lambda x: not x["after_stop"]),
            ("after_stop", lambda x: x["after_stop"]),
        ):
            entries = [r for r in table.values() if include(r)]
            summary[label][group] = summarize(entries)
        summary[label]["vs_base"] = transitions(tables["base"], table)
        print(label, summary[label]["all"], flush=True)
    high, remains = {}, {}
    for ident, base in tables["base"].items():
        record = dict(base)
        counts = load_json(args.counts / (base["case"] + ".json"))["orig_dev"]
        record["first"] = {k: v[base["step"]] for k, v in counts["first_layer"].items()}
        record["ids"] = {k: table[ident]["got"] for k, table in tables.items()}
        if base["margin"] >= 1 and not base["hit"]:
            high[ident] = record
        if not tables["route"][ident]["hit"]:
            remains[ident] = record
    save(out / "neighbors.json", neighbors)
    save(out / "pairs.json", pairs)
    save(out / "summary.json", summary)
    save(out / "high.json", high)
    save(out / "residual.json", remains)
    save(out / "positions.json", tables["base"])
    print(
        "trace first changes",
        Counter(v["stage"] if v else None for v in neighbors.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("counts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    p.add_argument("--extra", nargs="*", default=[])
    main(p.parse_args())
