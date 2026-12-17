"""Fixed greedy cases shared by target-only, draft, graph and async tests."""

import json
import time


def run(model, args):
    from vllm import SamplingParams

    dataset = json.loads((args.run.parent / "M1-preflight/cases2/T2.json").read_text())
    retrieval = json.loads((args.run.parent / "R1-retrieval/cases.json").read_text())[
        1
    ]["ids"]

    def measure(name, prompts, steps, natural=False):
        sampling = SamplingParams(
            temperature=0, ignore_eos=not natural, max_tokens=steps
        )
        start = time.monotonic()
        result = model.generate(
            [{"prompt_token_ids": p} for p in prompts], sampling, use_tqdm=False
        )
        duration = time.monotonic() - start
        records = []
        for p, r in zip(prompts, result, strict=True):
            t = r.outputs[0]
            assert list(r.prompt_token_ids) == p and t.finish_reason in (
                "stop",
                "length",
            )
            records.append(
                {"ids": list(t.token_ids), "text": t.text, "finish": t.finish_reason}
            )
        metrics = {}
        for entry in model.get_metrics():
            if "spec_decode" in entry.name or "kv_cache_usage" in entry.name:
                metrics[entry.name] = getattr(
                    entry, "value", getattr(entry, "values", None)
                )
        record = {
            "name": name,
            "lengths": list(map(len, prompts)),
            "dt": duration,
            "outputs": records,
            "metrics": metrics,
        }
        with (args.run / "draft.jsonl").open("a") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)
        print(
            "draft",
            name,
            round(duration, 3),
            repr(records[0]["text"][:55]),
            metrics,
            flush=True,
        )

        if any("!!!!!" in item["text"].replace("！", "!") for item in records):
            raise RuntimeError(f"abnormal exclamation sequence in {name}")
        if (
            name in ("retrieval", "reorder")
            and "173016" not in records[int(name == "reorder")]["text"]
        ):
            raise RuntimeError(f"wrong retrieval answer in {name}")

    seq = args.inputs[0]
    measure("warm", [seq], 5)
    for i in range(3):
        measure(f"seq-{i}", [seq], 64)
    for i in (0, 16, 32, 48):
        measure(f"open-{i}", [dataset[i]["ids"]], 32, True)
    measure(
        "mixed",
        [seq, dataset[1]["ids"], dataset[48]["ids"], dataset[33]["ids"]],
        32,
        True,
    )
    for n in (510, 511, 512, 513, 2049, 2051, 2052, 2053):
        measure(f"cross-{n}", [retrieval[:n]], 9)
    measure("retrieval", [retrieval], 24, True)
    measure("reorder", [dataset[48]["ids"], retrieval, seq], 24, True)
