"""Offline Qwen4 visual + text replay with the original native token IDs."""

import json
import os

import torch
from vllm_cl.qwen4.vision import visual_prompt


def run(model, args):
    from vllm import SamplingParams

    base = args.run.parent
    samples = []
    for f in sorted((base / "M10-inputs-00").glob("*.pt")):
        data = torch.load(f, weights_only=True)
        state = torch.load(base / os.environ["Q_MEDIA"] / f.name, weights_only=True)
        prompt, extra = visual_prompt(data, state["features"])
        params = SamplingParams(temperature=0, max_tokens=12, extra_args=extra)
        gold = json.loads((base / "R1-mm-00" / f.with_suffix(".json").name).read_text())
        samples.append((f.stem, prompt, params, gold))
    for batch in [[s] for s in samples] + [
        samples[:3]
        + [
            (
                "text",
                {"prompt_token_ids": args.inputs[0]},
                SamplingParams(temperature=0, max_tokens=4),
                [220, 19, 11, 220],
            )
        ],
        samples[3:],
    ]:
        outputs = model.generate(
            [t[1] for t in batch], [t[2] for t in batch], use_tqdm=False
        )
        for (name, prompt, params, gold), out in zip(batch, outputs, strict=True):
            t = out.outputs[0]
            result = {
                "name": name,
                "batch": len(batch),
                "ids": list(t.token_ids),
                "gold": gold,
                "text": t.text,
                "matched": list(t.token_ids) == gold,
                "original": list(out.prompt_token_ids) == prompt["prompt_token_ids"],
            }
            with (args.run / "media.jsonl").open("a") as f:
                print(json.dumps(result, ensure_ascii=False), file=f)
            print("media", result, flush=True)
