"""Run a reproducible GPQA Diamond closed-book evaluation over OpenAI API."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import requests

DIAMOND_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
CHOICES = ("A", "B", "C", "D")
FINAL = re.compile(r"(?im)\bFINAL\s*[:：]\s*([ABCD])\b")

# Qwen/Qwen4-35B-A3B model card, API Usage, Thinking Mode.
THINKING_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}
TEMPLATE = {"reasoning_effort": "high", "preserve_thinking": True}
CAPTURE = {"include_reasoning": True, "return_token_ids": True}
DEFAULT_SAMPLING_SEED = 20261218


def generation_protocol(sampling_seed):
    return {
        **THINKING_SAMPLING,
        **TEMPLATE,
        **CAPTURE,
        "sampling_seed": sampling_seed,
        "seed_rule": "sampling_seed + zero-based CSV index",
    }


def stored_protocol(folder):
    """Read-only support for the original greedy, hidden-reasoning baseline."""
    meta = json.loads((folder / "manifest.json").read_text())
    if meta.get("temperature") == 0 and not meta.get("include_reasoning"):
        return {
            "temperature": 0,
            "reasoning_effort": "high",
            "preserve_thinking": False,
        }
    return generation_protocol(meta["sampling_seed"])


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cases(path, seed):
    if digest(path) != DIAMOND_SHA256:
        raise ValueError("unexpected GPQA Diamond CSV checksum")
    with path.open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if len(rows) != 198:
        raise ValueError(f"GPQA Diamond must contain 198 rows, found {len(rows)}")
    if len({r["Record ID"] for r in rows}) != len(rows):
        raise ValueError("duplicate record ID")
    cases = []
    for index, row in enumerate(rows):
        correct = row["Correct Answer"].strip()
        original = [
            correct,
            row["Incorrect Answer 1"].strip(),
            row["Incorrect Answer 2"].strip(),
            row["Incorrect Answer 3"].strip(),
        ]
        # Two source rows have duplicate distractors. Preserve their positions.
        if not all(original) or correct in original[1:] or not row["Question"].strip():
            raise ValueError(f"invalid choices at row {index}")
        order = list(range(4))
        random.Random(seed + index).shuffle(order)
        choices = [original[i] for i in order]
        answer = CHOICES[order.index(0)]
        cases.append(
            {
                "index": index,
                "record_id": row["Record ID"],
                "domain": row["High-level domain"],
                "subdomain": row["Subdomain"],
                "question": row["Question"].strip(),
                "choices": dict(zip(CHOICES, choices, strict=True)),
                "answer": answer,
            }
        )
    return cases


def prompt(case):
    options = "\n".join(f"{key}. {value}" for key, value in case["choices"].items())
    return (
        "Answer the following graduate-level multiple-choice question. "
        "Reason carefully and use only the information in the question. "
        "On the final line, output exactly `FINAL: A`, `FINAL: B`, `FINAL: C`, "
        "or `FINAL: D`. Do not put anything after that line.\n\n"
        f"Question:\n{case['question']}\n\nChoices:\n{options}"
    )


def parse_answer(text):
    matches = FINAL.findall(text)
    return matches[-1] if matches else None


def endpoint(url, path):
    base = url.rstrip("/").removesuffix("/v1")
    return base + path


def chat_input(model, text):
    return {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": dict(TEMPLATE),
    }


def check_capacity(session, url, model, cases, max_tokens):
    """Check the served template and context window before starting generation."""
    counts = []
    for case in cases:
        body = chat_input(model, prompt(case))
        response = session.post(
            endpoint(url, "/tokenize"),
            json={**body, "add_generation_prompt": True},
            timeout=30,
        )
        response.raise_for_status()
        obj = response.json()
        n, capacity = obj["count"], obj["max_model_len"]
        if not 0 < n <= capacity - max_tokens:
            raise ValueError(
                f"row {case['index']}: {n} input + {max_tokens} output exceeds context {capacity}"
            )
        counts.append(n)
    return counts


def request(session, url, model, text, max_tokens, *, seed=DEFAULT_SAMPLING_SEED):
    response = session.post(
        endpoint(url, "/v1/chat/completions"),
        json={
            **chat_input(model, text),
            **THINKING_SAMPLING,
            **CAPTURE,
            "seed": seed,
            "max_tokens": max_tokens,
            "stream": False,
        },
        timeout=(10, max(600, max_tokens / 5)),
    )
    response.raise_for_status()
    data = response.json()
    (choice,) = data["choices"]
    message = choice["message"]
    content = message.get("content") or ""
    return {
        "content": content,
        "reasoning": message.get("reasoning") or message.get("reasoning_content"),
        "token_ids": choice.get("token_ids"),
        "seed": seed,
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage"),
        "id": data.get("id"),
    }


def identity(case):
    return {
        **{k: case[k] for k in ("index", "record_id", "domain", "subdomain", "answer")},
        "prompt_sha256": hashlib.sha256(prompt(case).encode()).hexdigest(),
    }


def check_response(result, max_tokens, expected_prompt=None, *, expected_seed=None):
    content = result["content"]
    if not isinstance(content, str) or re.search(r"[!！]{5}|\ufffd", content):
        raise ValueError("abnormal generated text")
    usage = result["usage"]
    if expected_prompt is not None and usage["prompt_tokens"] != expected_prompt:
        raise ValueError("prompt length mismatch")
    if (
        not 0 < usage["completion_tokens"] <= max_tokens
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        raise ValueError("inconsistent token counts")
    if result["finish_reason"] not in ("stop", "length"):
        raise ValueError("unexpected stop reason")
    if expected_seed is not None:
        if result.get("seed") != expected_seed:
            raise ValueError("sampling seed mismatch")
        reasoning = result.get("reasoning")
        count = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if count is not None and not 0 <= count <= usage["completion_tokens"]:
            raise ValueError("invalid reasoning token count")
        if not reasoning and count != 0:
            raise ValueError("missing reasoning text, check the native chat parser")
        if reasoning is not None and (
            not isinstance(reasoning, str) or re.search(r"[!！]{5}|\ufffd", reasoning)
        ):
            raise ValueError("abnormal reasoning text")
        ids = result.get("token_ids")
        if ids is not None and (
            not isinstance(ids, list) or len(ids) != usage["completion_tokens"]
        ):
            raise ValueError("incomplete output token IDs")


def validate_record(row, case, max_tokens, *, expected_seed=None):
    if any(row[k] != v for k, v in identity(case).items()):
        raise ValueError(f"case identity mismatch at {case['index']}")
    if row["error"] is not None:
        if row["response"] is not None or row["output"]:
            raise ValueError("error record contains a response")
    else:
        check_response(row["response"], max_tokens, expected_seed=expected_seed)
        if row["output"] != row["response"]["content"]:
            raise ValueError("response text mismatch")
    pred = parse_answer(row["output"])
    if pred != row["predicted"] or (pred == case["answer"]) != row["correct"]:
        raise ValueError("scoring mismatch")


def metrics(rows):
    n = len(rows)
    errors = sum(r["error"] is not None for r in rows)
    correct = sum(r["correct"] for r in rows)
    valid = sum(r["predicted"] in CHOICES for r in rows)
    truncated = [
        r for r in rows if r["response"] and r["response"]["finish_reason"] == "length"
    ]
    no_final = sum(r["predicted"] is None for r in truncated)
    thinking_only = sum(
        not r["output"]
        and (r["response"]["usage"].get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        )
        == r["response"]["usage"]["completion_tokens"]
        for r in truncated
    )
    # Wilson interval describes variability over items, not the official tolerance.
    z = 1.95996398454
    p = correct / n
    middle = p + z * z / (2 * n)
    width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return {
        "rows": n,
        "correct": correct,
        "accuracy": p if not errors else None,
        "wilson95": [(middle + sign * width) / (1 + z * z / n) for sign in (-1, 1)]
        if not errors
        else None,
        "valid_answers": valid,
        "wrong_choice": valid - correct,
        "truncated": len(truncated),
        "truncated_no_final": no_final,
        "truncated_thinking_only": thinking_only,
        "stopped_no_final": n - errors - valid - no_final,
        "errors": errors,
    }


def summarize(rows):
    score = metrics(rows)
    score["by_domain"] = {
        d: metrics([r for r in rows if r["domain"] == d])
        for d in sorted({r["domain"] for r in rows})
    }
    return score


def read_run(folder, cases, protocol, *, partial=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    for key, value in protocol.items():
        if manifest.get(key) != value:
            raise ValueError(f"protocol mismatch in {folder}: {key}")
    indices = manifest.get("indices", list(range(manifest["rows"])))
    if len(indices) != manifest["rows"] or len(set(indices)) != len(indices):
        raise ValueError("duplicate or missing indices")
    rows = [
        json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()
    ]
    if partial:
        if indices != list(range(len(cases))) or len(rows) >= len(cases):
            raise ValueError("expected an incomplete sequential run")
        indices = indices[: len(rows)]
    if [row["index"] for row in rows] != indices:
        raise ValueError("incomplete run or unexpected row order")
    for row in rows:
        if not 0 <= row["index"] < len(cases):
            raise ValueError("unexpected index")
        seed = protocol.get("sampling_seed")
        validate_record(
            row,
            cases[row["index"]],
            protocol["max_tokens"],
            expected_seed=None if seed is None else seed + row["index"],
        )
    return rows, manifest


def merge_runs(folders, cases, protocol):
    """Only replace failed HTTP requests. Never replace a truncated or wrong answer."""
    first, *patches = folders
    rows, _ = read_run(first, cases, protocol)
    if [r["index"] for r in rows] != list(range(len(cases))):
        raise ValueError("base run must cover every requested row")
    source = digest(first / "records.jsonl")
    for directory in patches:
        replacements, meta = read_run(directory, cases, protocol)
        if meta.get("source_sha256") != source:
            raise ValueError("retry belongs to another run")
        for replacement in replacements:
            i = replacement["index"]
            if rows[i]["error"] is None or replacement["error"] is not None:
                raise ValueError(f"invalid replacement at {i}")
            rows[i] = replacement
    if any(r["error"] is not None for r in rows):
        raise ValueError("unresolved requests")
    return rows


def generate(args, cases, session, manifest, resume_from=None):
    counts = check_capacity(session, args.url, args.model, cases, args.max_tokens)
    rows = []
    if resume_from is not None:
        rows, prior = read_run(resume_from, cases, manifest, partial=True)
        if counts != prior["input_lengths"] or any(
            r["error"] is not None for r in rows
        ):
            raise ValueError("incompatible inputs or failed records in resume source")
        manifest["resumed_from"] = {
            "run": resume_from.name,
            "rows": len(rows),
            "records_sha256": digest(resume_from / "records.jsonl"),
        }
    manifest.update(url=args.url, input_lengths=counts)
    write_json(args.output / "manifest.json", manifest)
    start_at = len(rows)
    with (args.output / "records.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=stream)
        stream.flush()
        for case, n in zip(cases[start_at:], counts[start_at:], strict=True):
            start = time.monotonic()
            seed = manifest.get("sampling_seed", DEFAULT_SAMPLING_SEED) + case["index"]
            result = None
            try:
                result = request(
                    session,
                    args.url,
                    args.model,
                    prompt(case),
                    args.max_tokens,
                    seed=seed,
                )
                check_response(result, args.max_tokens, n, expected_seed=seed)
            except (KeyError, TypeError, ValueError, requests.RequestException) as exc:
                write_json(
                    args.output / "interrupted.json",
                    {
                        "index": case["index"],
                        "error": str(exc),
                        "completed": len(rows),
                        "response": result,
                    },
                )
                raise
            predicted = parse_answer(result["content"])
            row = {
                **identity(case),
                "elapsed_s": round(time.monotonic() - start, 3),
                "output": result["content"],
                "predicted": predicted,
                "correct": predicted == case["answer"],
                "response": result,
                "error": None,
            }
            rows.append(row)
            print(
                json.dumps(row, allow_nan=False, ensure_ascii=False),
                file=stream,
                flush=True,
            )
            print(
                f"{len(rows)}/{len(cases)} {result['finish_reason']} valid={predicted is not None}",
                flush=True,
            )
    return rows


def write_json(path, obj):
    with path.open("x") as stream:
        print(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), file=stream
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:19170")
    parser.add_argument("--model", default="Qwen4-35B-A3B")
    parser.add_argument(
        "--seed", type=int, default=20261218, help="answer choice shuffle seed"
    )
    parser.add_argument(
        "--sampling-seed",
        type=int,
        default=DEFAULT_SAMPLING_SEED,
        help="generation seed before adding the zero-based question index",
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=198)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume-from",
        type=Path,
        metavar="RUN",
        help="copy a validated interrupted prefix into a new run, then finish missing items",
    )
    mode.add_argument(
        "--merge",
        type=Path,
        nargs="+",
        metavar="RUN",
        help="offline audit of original run followed by HTTP error replacements",
    )
    args = parser.parse_args()
    if args.max_tokens < 64 or not 1 <= args.limit <= 198:
        parser.error("require at least 64 output tokens and 1..198 items")
    cases = load_cases(args.dataset, args.seed)[: args.limit]
    protocol = {
        "benchmark": "GPQA Diamond",
        "dataset_sha256": digest(args.dataset),
        "shuffle_seed": args.seed,
        "model": args.model,
        **(
            stored_protocol(args.merge[0])
            if args.merge
            else generation_protocol(args.sampling_seed)
        ),
        "max_tokens": args.max_tokens,
        "prompt_protocol": "zero-shot closed-book, final answer marker",
    }
    manifest = {**protocol, "rows": len(cases), "script_sha256": digest(Path(__file__))}
    if args.merge:
        rows = merge_runs(args.merge, cases, protocol)
        manifest["sources"] = [
            {
                "run": p.name,
                "records_sha256": digest(p / "records.jsonl"),
                "manifest_sha256": digest(p / "manifest.json"),
            }
            for p in args.merge
        ]
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "manifest.json", manifest)
        with (args.output / "records.jsonl").open("x") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=stream)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        with requests.Session() as session:
            rows = generate(args, cases, session, manifest, args.resume_from)
    report = summarize(rows)
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
