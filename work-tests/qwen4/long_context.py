"""Long-context code retrieval, raw completion and replay, with exact input lengths."""

import json
import os
import re
import time


def render_chat_case(tok, item, *, continuation=False):
    """Keep the official delimiters, question and retrieval key inside the budget."""
    raw = item["ids"]
    if continuation:
        question = tok.encode(
            "\nWhat is the unique code? Answer only the number.\n",
            add_special_tokens=False,
        )
        assert raw[-len(question) :] == question
        raw = raw[: -len(question)] + tok.encode(
            "\nStart with the unique numeric code on its own line. "
            "Then write a detailed 500-word report in English on how an archivist "
            "can preserve paper records. Include concrete examples.\n",
            add_special_tokens=False,
        )
    for _ in range(5):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": tok.decode(raw)}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            reasoning_effort="off",
            tools=[],
        )
        extra = len(ids) - (item["n"] - 128)
        if not extra:
            if item["key"] not in tok.decode(ids):
                raise ValueError("retrieval key lost while adjusting prompt length")
            return ids
        pos = len(raw) // 2
        raw = (
            raw[: pos - extra] + raw[pos:]
            if extra > 0
            else raw[:pos] + [16] * (-extra) + raw[pos:]
        )
    raise ValueError("could not fit long dialogue into the requested budget")


def continuation(model, args, entries):
    """Use the whole 128-token reserve in a free-running, prefix-free answer."""
    from vllm import SamplingParams

    if args.prefix:
        raise ValueError("the continuation check measures cold requests only")
    tok = model.get_tokenizer()
    for item in entries[::4]:
        n = item["n"]
        if n > args.length:
            continue
        ids = render_chat_case(tok, item, continuation=True)
        (args.run / f"continuation-{n}.json").write_text(json.dumps(ids))
        start = time.monotonic()
        (result,) = model.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(temperature=0, max_tokens=128),
            use_tqdm=False,
        )
        elapsed = time.monotonic() - start
        (out,) = result.outputs
        row = {
            "n": n,
            "key": item["key"],
            "input": len(ids),
            "output": list(out.token_ids),
            "text": out.text,
            "cached": result.num_cached_tokens,
            "stop": out.finish_reason,
            "start": start,
            "end": start + elapsed,
            "dt": elapsed,
        }
        with (args.run / "continuation.jsonl").open("a") as stream:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
        print(
            "continuation",
            n,
            len(ids),
            len(out.token_ids),
            out.finish_reason,
            round(elapsed, 3),
            repr(out.text[:72]),
            flush=True,
        )
        if (
            list(result.prompt_token_ids) != ids
            or result.num_cached_tokens
            or len(ids) + len(out.token_ids) != n
            or out.finish_reason != "length"
            or not re.search(r"(?<!\d)" + re.escape(item["key"]) + r"(?!\d)", out.text)
            or re.search(r"[!！]{5}|\ufffd", out.text)
        ):
            raise RuntimeError(f"unexpected continuation at {n}")


def run(model, args):
    from vllm import SamplingParams

    tok = model.get_tokenizer()
    entries = json.loads((args.run.parent / "M1-preflight/cases2/T3.json").read_text())
    if os.getenv("Q_LONG_CONTINUATION") == "1":
        return continuation(model, args, entries)
    for index, item in enumerate(entries):
        if index % 4 >= int(os.environ.get("Q_LONG_N", "4")):
            continue
        n = item["n"]
        if n > args.length:
            continue
        ids = item["ids"]
        if os.environ.get("Q_LONG_CHAT") == "1":
            ids = render_chat_case(tok, item)
        else:
            ids = ids[: len(ids) // 2 - 96] + ids[len(ids) // 2 :]
        assert len(ids) == n - 128
        assert item["key"] in tok.decode(ids)
        (args.run / f"case-{index:02}.json").write_text(json.dumps(ids))

        def query(label, ids=ids, index=index, n=n, item=item):
            steps = int(os.environ.get("Q_LONG_STEPS", "24"))
            start = time.monotonic()
            p = SamplingParams(temperature=0, max_tokens=steps)
            o = model.generate([{"prompt_token_ids": ids}], p, use_tqdm=False)[0]
            t = o.outputs[0]
            row = {
                "case": index,
                "n": n,
                "label": label,
                "input": len(ids),
                "dt": time.monotonic() - start,
                "start": start,
                "end": time.monotonic(),
                "output": list(t.token_ids),
                "text": t.text,
                "key": item["key"],
                "correct": bool(
                    re.search(r"(?<!\d)" + item["key"] + r"(?!\d)", t.text)
                ),
                "cached": o.num_cached_tokens,
                "stop": t.finish_reason,
            }
            with (args.run / "long.jsonl").open("a") as stream:
                print(json.dumps(row, ensure_ascii=False), file=stream)
            print(
                "long",
                index,
                n,
                label,
                row["correct"],
                row["cached"],
                round(row["dt"], 2),
                repr(t.text)[:70],
                flush=True,
            )
            return row

        if args.prefix:
            model.reset_prefix_cache()
        cold = query("cold")
        if args.prefix:
            hot = query("hot")
            if not hot["cached"] or cold["output"] != hot["output"]:
                print("replay mismatch", index, flush=True)
