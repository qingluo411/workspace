"""Trace the first real decode rows, preserving logical request offsets."""

import json
from pathlib import Path

import torch


def capture(model, dest):
    dest.mkdir(parents=True)
    current = {}

    def start(module, args, kwargs):
        rows = kwargs.get("segments") or (args[4] if len(args) > 4 else None)
        current.clear()
        if not rows:
            return
        for req, a, b, offset, tokens, _ in rows:
            if a == b or offset >= 55 or b - a > 100:
                continue
            current[req] = (a, b, offset)
            folder = dest / f"{req.split('-')[0]}_{offset}"
            folder.mkdir(exist_ok=True)
            (folder / "ids.json").write_text(
                json.dumps(
                    {
                        "begin": a,
                        "end": b,
                        "tokens": tokens.tolist(),
                        "input": args[0][a:b].tolist(),
                    }
                )
            )

    model.register_forward_pre_hook(start, with_kwargs=True)

    def save(tag):
        def output(module, args, result):
            if not current:
                return
            x = (result[0] if isinstance(result, tuple) else result).detach()
            for req, (a, b, offset) in current.items():
                if offset > 36:
                    continue
                folder = dest / f"{req.split('-')[0]}_{offset}"
                torch.save(x[a:b].cpu().clone(), folder / f"{tag}.pt")

        return output

    model.embed_tokens.register_forward_hook(save("embed"))
    for i, layer in enumerate(model.layers):
        if i < 4:
            for component in ("linear_attn", "ple", "mlp", "self_attn"):
                if (op := getattr(layer, component, None)) is not None:
                    op.register_forward_hook(save(f"{i:02}-{component}"))
        if i < 8 or i in (11, 23, 39):
            layer.register_forward_hook(save(f"{i:02}-out"))


def compare(root):
    groups = json.loads((root / "trace-groups.json").read_text())
    rows = []
    for group in groups:
        for ref, case in group:
            for path in sorted((root / "steps").glob(f"{ref}_*")):
                got = path.with_name(str(case) + "_" + path.name.split("_")[-1])
                if not got.is_dir():
                    continue
                ids = [
                    json.loads((folder / "ids.json").read_text())
                    for folder in (path, got)
                ]
                assert (
                    ids[0]["tokens"] == ids[1]["tokens"]
                    and ids[0]["input"] == ids[1]["input"]
                )
                diff = {}
                for f in sorted(path.glob("*.pt")):
                    a, b = [
                        torch.load(
                            d / f.name, weights_only=True, map_location="cpu"
                        ).float()
                        for d in (path, got)
                    ]
                    diff[f.stem] = round(
                        float((a - b).norm() / a.norm().clamp_min(1e-9)), 6
                    )
                if diff:
                    rows.append([path.name, got.name, diff])
                    print(
                        path.name,
                        got.name,
                        {
                            k: v
                            for k, v in diff.items()
                            if v > 0.00001 and (k[:2] < "04" or k == "39-out")
                        },
                    )
    (root / "step-diff.json").write_text(json.dumps(rows))


def run(model, args):
    from vllm import SamplingParams

    base = args.run.parent / "R1-T2"
    refs = []
    for i in range(4):
        r = json.loads((base / f"0-{i:02}.json").read_text())
        refs.append((r["input_ids"], [t["top5"][0] for t in r["tokens"]]))
    for j, group in enumerate(([0], [1], [2], [0, 1, 2], [0, 1, 2, 3], [2, 0, 1, 3])):
        outs = model.generate(
            [{"prompt_token_ids": refs[i][0]} for i in group],
            [
                SamplingParams(
                    temperature=0,
                    max_tokens=6,
                    ignore_eos=True,
                    extra_args={"frozen_teacher": (f"{j}-{i}", refs[i][1])},
                )
                for i in group
            ],
            use_tqdm=False,
        )
        assert all(
            list(o.outputs[0].token_ids) == refs[i][1][:6]
            for i, o in zip(group, outs, strict=True)
        )
    (args.run / "trace-groups.json").write_text(
        json.dumps(
            [
                [(0, 3), (1, 4), (2, 5)],
                [(0, 6), (1, 7), (2, 8)],
                [(2, 10), (0, 11), (1, 12)],
            ]
        )
    )
    compare(args.run)


if __name__ == "__main__":
    import sys

    compare(Path(sys.argv[1]))
