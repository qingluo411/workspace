#!/usr/bin/env python3
"""Run matched GLM Flash batches in separate A and B environments, then compare.

Choose a vLLM and plugin pair via PYTHONPATH. Each run stores generated IDs and
scores under a fresh prefix. The compare command only needs the saved files.
"""

import argparse
import json
import math
import time
from pathlib import Path


def save(path, rows):
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def generate(args):
    import eval_aime2026_20261203 as dataset
    import torch
    from vllm.plugins import load_general_plugins

    import vllm
    from vllm import LLM, SamplingParams

    short, full = files(args.prefix)
    short.parent.mkdir(exist_ok=True, parents=True)
    if short.exists() or full.exists():
        raise FileExistsError(f"Refusing to overwrite results for {args.prefix}")
    load_general_plugins()
    # Let vLLM select the platform before importing the plugin directly.
    import vllm_cl

    print("Imports", vllm.__file__, vllm_cl.__file__, torch.__file__, flush=True)
    data = dataset.load_problems(args.data or dataset.DEFAULT_DATA)
    if len(data) != 30 or len({r["problem_idx"] for r in data}) != 30:
        raise ValueError("Expected 30 distinct AIME 2026 problems")
    llm = LLM(
        model=args.model,
        language_model_only=True,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=8,
        max_model_len=args.max_tokens + 1024,
        max_num_batched_tokens=4096,
        max_num_seqs=32,
        block_size=256,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=256,
        mamba_cache_mode="align",
        kernel_config={"enable_jit_warmup": False},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        async_scheduling=True,
        disable_log_stats=False,
    )
    result = {}

    def batch(name, prompts, length):
        start = time.monotonic()
        outputs = llm.generate(
            prompts,
            SamplingParams(
                temperature=0, seed=753, ignore_eos=True, max_tokens=length, logprobs=1
            ),
            use_tqdm=False,
        )
        rows = []
        for _, answer in zip(prompts, outputs, strict=True):
            output = answer.outputs[0]
            ids = list(output.token_ids)
            scores = [
                entry[i].logprob for entry, i in zip(output.logprobs, ids, strict=True)
            ]
            if len(ids) != length or not all(map(math.isfinite, scores)):
                raise ValueError(f"Invalid token count or logprobs in {name}")
            rows.append(
                {
                    "prompt_ids": list(answer.prompt_token_ids),
                    "text": output.text,
                    "tokens": ids,
                    "lp": scores,
                }
            )
        result[name] = rows
        save(short, result)
        print("BATCH", name, len(rows), round(time.monotonic() - start, 3), flush=True)

    try:
        batch("one", ["1, 2, 3, 4, 5,"], 32)
        for repeat in range(2):
            for size in (6, 8):
                prompts = [
                    f"请用一句话解释为什么天空是蓝色的。问题编号{i}，回答："
                    for i in range(size)
                ]
                batch(f"c{size}-{repeat}", prompts, 30)
        for i in range(0, len(data), 8):
            batch(f"aime{i}", [r["problem"] + "\nAnswer:" for r in data[i : i + 8]], 64)
        for key in ("cold", "warm"):
            batch(key, [{"prompt_token_ids": [432 + i % 80 for i in range(703)]}], 32)
        if result["cold"][0]["tokens"] != result["warm"][0]["tokens"]:
            raise ValueError("Cold and warm continuations differ")
        print("SHORT COMPLETE", flush=True)
        if args.short_only:
            return
        chats = [
            [{"role": "user", "content": r["problem"] + "\n\n" + dataset.INSTRUCTION}]
            for r in data
        ]
        start = time.monotonic()
        print("AIME RUN", len(chats), "budget", args.max_tokens, flush=True)
        answers = llm.chat(
            chats,
            SamplingParams(temperature=0, seed=753, max_tokens=args.max_tokens),
            use_tqdm=True,
        )
        paired = []
        for question, answer in zip(data, answers, strict=True):
            output = answer.outputs[0]
            if output.finish_reason not in ("stop", "length") or not output.token_ids:
                raise ValueError(
                    f"Unexpected finish for problem {question['problem_idx']}"
                )
            boxed = dataset.extract_boxed(output.text)
            want = dataset.normalize(str(question["answer"]))
            got = dataset.normalize(boxed if boxed is not None else output.text)
            row = {
                "idx": question["problem_idx"],
                "prompt_ids": list(answer.prompt_token_ids),
                "wanted": want,
                "extracted": got,
                "boxed": boxed,
                "correct": want == got,
                "finish": output.finish_reason,
                "num_tokens": len(output.token_ids),
                "text": output.text,
                "ids": list(output.token_ids),
            }
            paired.append(row)
            print(
                "AIME",
                row["idx"],
                got,
                want,
                row["finish"],
                row["num_tokens"],
                flush=True,
            )
        save(full, paired)
        print(
            "FULL RESULTS",
            sum(r["correct"] for r in paired),
            "of 30",
            time.monotonic() - start,
            flush=True,
        )
    finally:
        llm.llm_engine.engine_core.shutdown()


def files(prefix):
    return Path(f"{prefix}.json"), Path(f"{prefix}.aime.json")


def compare(args):
    a, b = [files(name) for name in (args.a, args.b)]
    x, y = [json.loads(f.read_text(encoding="utf-8")) for f in (a[0], b[0])]
    if x.keys() != y.keys() or sum(map(len, x.values())) != 61:
        raise ValueError("Incomplete short batch results")
    same = 0
    for name in x:
        bad, max_delta = [], 0.0
        for i, (left, right) in enumerate(zip(x[name], y[name], strict=True)):
            if left["prompt_ids"] != right["prompt_ids"]:
                raise ValueError(f"Prompt token mismatch in {name}[{i}]")
            if left["tokens"] != right["tokens"]:
                bad.append(i)
                continue
            same += 1
            max_delta = max(
                max_delta,
                max(abs(l - r) for l, r in zip(left["lp"], right["lp"], strict=True)),
            )
        print(name, "different", bad, "max |Δlogp| for equal sequences", max_delta)
    print("Equal sequences", same, "/ 61")
    if args.short_only:
        return
    answer_sets = [json.loads(f.read_text(encoding="utf-8")) for f in (a[1], b[1])]
    if any(len(rows) != 30 for rows in answer_sets):
        raise ValueError("Expected all 30 answers from each run")
    for name, rows in zip(("A", "B"), answer_sets, strict=True):
        print(
            name,
            "correct",
            sum(r["correct"] for r in rows),
            "length",
            sum(r["finish"] == "length" for r in rows),
        )
    correct_to_wrong = []
    wrong_to_correct = []
    identical = 0
    for left, right in zip(*answer_sets, strict=True):
        if (left["idx"], left["wanted"]) != (right["idx"], right["wanted"]):
            raise ValueError("Mismatched question order or answer key")
        if left["prompt_ids"] != right["prompt_ids"]:
            raise ValueError(f"Chat template mismatch on question {left['idx']}")
        if left["correct"] and not right["correct"]:
            correct_to_wrong.append(left["idx"])
        if not left["correct"] and right["correct"]:
            wrong_to_correct.append(left["idx"])
        identical += left["ids"] == right["ids"]
        print(
            left["idx"],
            left["wanted"],
            left["extracted"],
            right["extracted"],
            left["finish"],
            right["finish"],
            "flip" if left["correct"] != right["correct"] else "same score",
            "same IDs" if left["ids"] == right["ids"] else "different IDs",
        )

    print("Equal full sequences", identical, "/ 30")
    print("Correct to wrong", correct_to_wrong)
    print("Wrong to correct", wrong_to_correct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("run")
    run.add_argument("prefix", type=Path)
    run.add_argument("--model", default="/data/models/GLM-5.3-Flash-Mix")
    run.add_argument("--data")
    run.add_argument("--max-tokens", type=int, default=16384)
    run.add_argument("--short-only", action="store_true")
    run.set_defaults(fn=generate)
    diff = commands.add_parser("compare")
    diff.add_argument("a", type=Path)
    diff.add_argument("b", type=Path)
    diff.add_argument("--short-only", action="store_true")
    diff.set_defaults(fn=compare)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
