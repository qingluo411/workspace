"""Force V1 scheduler preemption in a private process, with and without align reuse."""

import json
import time


def run(model, args):
    from vllm import SamplingParams

    engine = model.llm_engine
    sampler = SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
    prompts = json.loads((args.run.parent / "M1-preflight/cases2/T2.json").read_text())
    series = [16, 11, 220, 17, 11, 220, 18, 11]
    sets = [
        [series],
        [prompts[3]["ids"]],
        [prompts[1]["ids"], prompts[3]["ids"], series],
    ]

    def metrics():
        return {
            e.name: e.value
            for e in model.get_metrics()
            if e.name in ("vllm:num_preemptions", "vllm:kv_cache_usage_perc")
        }

    def execute(label, batch, stage):
        assert not engine.has_unfinished_requests()
        if args.prefix:
            assert engine.reset_prefix_cache()
        before = metrics()
        ids = [f"{label}_{i}" for i in range(len(batch))]
        for uid, prompt in zip(ids, batch, strict=True):
            engine.add_request(uid, {"prompt_token_ids": prompt}, sampler)
        cut = None
        last = {}
        steps = 0
        start = time.monotonic()
        while engine.has_unfinished_requests():
            steps += 1
            assert steps < 100
            for out in engine.step():
                assert out.request_id in ids
                if not out.outputs:
                    continue
                seq = list(out.outputs[0].token_ids)
                prior = last.get(out.request_id, {}).get("ids", [])
                assert seq[: len(prior)] == prior
                last[out.request_id] = {
                    "ids": seq,
                    "finish": out.outputs[0].finish_reason,
                }
            if stage and steps == stage:
                assert engine.has_unfinished_requests()
                cut = {uid: len(v["ids"]) for uid, v in last.items()}
                assert engine.reset_prefix_cache(reset_running_requests=True)
        assert len(last) == len(batch) and all(
            len(v["ids"]) == 16 and v["finish"] == "length" for v in last.values()
        )
        record = {
            "label": label,
            "steps": steps,
            "cut": cut,
            "inputs": list(map(len, batch)),
            "outputs": [last[i] for i in ids],
            "before": before,
            "after": metrics(),
            "seconds": time.monotonic() - start,
        }
        with (args.run / "preemption.jsonl").open("a") as out:
            print(json.dumps(record), file=out)
        print("preemption", label, steps, cut, record["after"], flush=True)
        return record["outputs"]

    summary = []
    for i, batch in enumerate(sets):
        ref = execute(f"cold{i}", batch, 0)
        for step in [3] if i == 0 else [2, 8]:
            actual = execute(f"reset{i}_{step}", batch, step)
            after = execute(f"reuse{i}_{step}", batch, 0)
            summary.append(
                {
                    "batch": i,
                    "step": step,
                    "replay": [x == y for x, y in zip(ref, actual, strict=True)],
                    "reuse": [x == y for x, y in zip(ref, after, strict=True)],
                }
            )
        (args.run / "preemption-summary.json").write_text(json.dumps(summary, indent=2))
    print("preemption results", summary, flush=True)
    assert len(summary) == 5
    for phase in ("replay", "reuse"):
        flags = [ok for row in summary for ok in row[phase]]
        if len(flags) != 9 or not all(flags):
            raise RuntimeError(
                f"{phase} passed {sum(flags)}/{len(flags)} preemption checks"
            )
