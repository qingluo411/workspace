"""Collect matching prompts with changed neighbors and check all layer outputs."""

import json
from pathlib import Path

import torch
from compare import metrics


def report(root):
    dest = root / "layers"
    reports = {}
    for prefix in ("same", "other"):
        rows = []
        for before in sorted((dest / "alone").glob("*.pt")):
            after = dest / prefix / before.name
            if not after.exists():
                continue
            ref = torch.load(before, map_location="cpu", weights_only=True)
            batch = torch.load(after, map_location="cpu", weights_only=True)
            row = [before.stem]
            for index, x in enumerate(batch.chunk(4)):
                if prefix == "same" or index in (1, 2):
                    row.append(metrics(x, ref)[1])
            rows.append(row)
        reports[prefix] = rows
        print(prefix, [x for x in rows if max(x[1:]) > 0.0001][:10], flush=True)
    (root / "isolation.json").write_text(json.dumps(reports, indent=2))


def run(model, args):
    from vllm import SamplingParams

    x = [16, 11, 220, 17, 11, 220, 18, 11]
    p = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, logprobs=5)
    for label, inputs in [
        ("alone", [x]),
        ("same", [x] * 4),
        ("other", [x[::-1], x, x, x[::-1]]),
    ]:
        (args.run / "capture").write_text(label)
        outputs = model.generate(
            [dict(prompt_token_ids=item) for item in inputs], p, use_tqdm=False
        )
        print(
            "isolation",
            label,
            [list(o.outputs[0].token_ids) for o in outputs],
            flush=True,
        )
    (args.run / "capture").unlink()
    report(args.run)


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]))
