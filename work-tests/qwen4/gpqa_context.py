"""Replay the complete GPQA set at a fixed total context size, one request per server."""

import argparse
import json
import time
from pathlib import Path

import requests
from gpqa_eval import (
    DEFAULT_SAMPLING_SEED,
    chat_input,
    check_response,
    digest,
    endpoint,
    generation_protocol,
    identity,
    load_cases,
    parse_answer,
    prompt,
    read_run,
    request,
    stored_protocol,
    summarize,
    validate_record,
    write_json,
)

CONTEXT = 65536
PROTOCOL = {
    "benchmark": "GPQA Diamond",
    "model": "Qwen4-35B-A3B",
    "shuffle_seed": 20261218,
    "prompt_protocol": "zero-shot closed-book, final answer marker",
}


def preflight(client, url, cases, prior):
    sizes = []
    for case, previous in zip(cases, prior, strict=True):
        if (
            previous["error"] is not None
            or identity(case)["prompt_sha256"] != previous["prompt_sha256"]
        ):
            raise ValueError("missing or mismatched reference")
        reply = client.post(
            endpoint(url, "/tokenize"),
            json={
                **chat_input(PROTOCOL["model"], prompt(case)),
                "add_generation_prompt": True,
            },
            timeout=60,
        )
        reply.raise_for_status()
        data = reply.json()
        n = data["count"]
        if (
            not 0 < n < CONTEXT
            or data["max_model_len"] != CONTEXT
            or n != previous["response"]["usage"]["prompt_tokens"]
        ):
            raise ValueError(
                f"unexpected template length or context at row {case['index']}"
            )
        sizes.append(n)
    return sizes


def check_item(row, case, n, *, expected_seed=None):
    budget = CONTEXT - n
    if row["max_tokens"] != budget or row["error"] is not None:
        raise ValueError("incomplete response or different output budget")
    validate_record(row, case, budget, expected_seed=expected_seed)
    check_response(row["response"], budget, n)
    if (
        row["response"]["finish_reason"] == "length"
        and row["response"]["usage"]["total_tokens"] != CONTEXT
    ):
        raise ValueError("early length stop")


def run(args, cases, prior, manifest):
    indices = list(range(args.shard, len(cases), args.shards))
    if not indices:
        raise ValueError("empty shard")
    dst = args.output
    with requests.Session() as client:
        sizes = preflight(client, args.url, cases, prior)
        print("preflight", len(cases), min(sizes), max(sizes), CONTEXT, flush=True)
        manifest.update(
            indices=indices,
            url=args.url,
            input_lengths=sizes,
            shard=args.shard,
            shards=args.shards,
        )
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / "manifest.json").exists():
            if json.loads((dst / "manifest.json").read_text()) != manifest:
                raise ValueError("cannot resume a different run")
        else:
            write_json(dst / "manifest.json", manifest)
        for i in indices:
            item = dst / f"{i:03}.json"
            seed = manifest["sampling_seed"] + i
            if item.is_file():
                check_item(
                    json.loads(item.read_text()), cases[i], sizes[i], expected_seed=seed
                )
                continue
            limit = CONTEXT - sizes[i]
            print("start", time.time(), i, limit, flush=True)
            started = time.monotonic()
            result = request(
                client, args.url, PROTOCOL["model"], prompt(cases[i]), limit, seed=seed
            )
            text = result["content"]
            prediction = parse_answer(text)
            row = {
                **identity(cases[i]),
                "max_tokens": limit,
                "response": result,
                "output": text,
                "error": None,
                "elapsed_s": round(time.monotonic() - started, 3),
                "predicted": prediction,
                "correct": prediction == cases[i]["answer"],
            }
            write_json(item, row)
            check_item(row, cases[i], sizes[i], expected_seed=seed)
            print(
                "completed",
                i,
                result["finish_reason"],
                result["usage"]["completion_tokens"],
                row["elapsed_s"],
                flush=True,
            )


def combine(args, cases, prior, manifest):
    items = {}
    seen = set()
    hashes = {}
    for source in args.combine:
        meta = json.loads((source / "manifest.json").read_text())
        if any(meta.get(key) != v for key, v in manifest.items()):
            raise ValueError("different protocol or script")
        if meta["shards"] != len(args.combine) or meta["shard"] in seen:
            raise ValueError("duplicate or missing shard")
        seen.add(meta["shard"])
        if meta["indices"] != list(range(meta["shard"], len(cases), len(args.combine))):
            raise ValueError("incorrect shard assignment")
        hashes[source.name] = digest(source / "manifest.json")
        for i in meta["indices"]:
            row = json.loads((source / f"{i:03}.json").read_text())
            n = prior[i]["response"]["usage"]["prompt_tokens"]
            if i in items or n != meta["input_lengths"][i]:
                raise ValueError("duplicate result or changed input length")
            check_item(row, cases[i], n, expected_seed=manifest["sampling_seed"] + i)
            items[i] = row
    rows = [items[i] for i in range(len(cases))]
    if len({r["response"]["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate response IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "manifest.json", {**manifest, "shard_manifests": hashes})
    with (args.output / "records.jsonl").open("x") as stream:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=stream)
    score = summarize(rows)
    score["prior_correct"] = sum(r["correct"] for r in prior)
    score["gained"] = sum(
        b["correct"] and not a["correct"] for a, b in zip(prior, rows, strict=True)
    )
    score["lost"] = sum(
        a["correct"] and not b["correct"] for a, b in zip(prior, rows, strict=True)
    )
    score["generated_tokens"] = sum(
        r["response"]["usage"]["completion_tokens"] for r in rows
    )
    write_json(args.output / "summary.json", score)
    print(json.dumps(score))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--url")
    mode.add_argument("--combine", nargs="+", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--sampling-seed",
        type=int,
        default=DEFAULT_SAMPLING_SEED,
        help="generation seed before adding the zero-based question index",
    )
    args = p.parse_args()
    if not 0 <= args.shard < args.shards <= 198:
        p.error("invalid shard")
    cases = load_cases(args.dataset, PROTOCOL["shuffle_seed"])
    shared = {**PROTOCOL, "dataset_sha256": digest(args.dataset)}
    reference_protocol = stored_protocol(args.reference)
    prior, _ = read_run(
        args.reference, cases, {**shared, **reference_protocol, "max_tokens": 2048}
    )
    if [r["index"] for r in prior] != list(range(len(cases))):
        raise ValueError("reference must contain all 198 rows")
    manifest = {
        **shared,
        **generation_protocol(args.sampling_seed),
        "context_window": CONTEXT,
        "max_tokens": "context_window - prompt_tokens",
        "reference_generation": reference_protocol,
        "reference_sha256": digest(args.reference / "records.jsonl"),
        "script_sha256": digest(Path(__file__)),
        "evaluator_sha256": digest(Path(__file__).with_name("gpqa_eval.py")),
    }
    if args.combine:
        combine(args, cases, prior, manifest)
    else:
        run(args, cases, prior, manifest)


if __name__ == "__main__":
    main()
