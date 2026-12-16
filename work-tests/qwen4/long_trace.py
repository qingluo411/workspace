"""Compare identical per-token positions across independent CPU and DLC long forwards."""

import json
import sys
from pathlib import Path

import torch


def x_device(value):
    return value.device.type == "dlc"


def real_batch():
    from vllm.forward_context import get_forward_context

    return get_forward_context().attn_metadata is not None


def capture(model, dest):
    dest.mkdir(exist_ok=False, parents=True)
    handles = []
    keys = [0, 1, 2, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

    def hook(name, width=None):
        step = 0

        def save(module, args, value):
            nonlocal step
            if isinstance(value, tuple):
                value = value[0]
            n = value.numel() // (width or value.size(-1))
            if n == 1 or n > 3968 or (x_device(value) and not real_batch()):
                return
            x = value.detach().cpu().reshape(n, -1)
            # Preserve all positions for disambiguating the first difference.
            torch.save(x.cpu().contiguous().clone(), dest / f"{name}-{step}.pt")
            step += n

        return save

    def add(module, name, pre=False, width=None):
        save = hook("0_" + name, width)
        if pre:

            def before(module, args, kwargs):
                save(module, args, args[0] if args else kwargs["hidden_states"])

            handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        else:
            handles.append(module.register_forward_hook(save))

    layer = model.layers[0]
    add(model.embed_tokens, "embedding")
    add(layer.attn_hyper_connection.hc_norm, "hc_input", True)
    add(layer.attn_hyper_connection.hc_norm, "hc_output")
    add(layer.mlp_hyper_connection.hc_norm, "mlp_input", True)
    gdn = layer.linear_attn
    add(gdn, "mixed", True)
    for key in (
        "in_proj_qkvz",
        "in_proj_ba",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
    ):
        if getattr(gdn, key, None) is not None:
            add(getattr(gdn, key), key)
    for key, pre in [("norm", True), ("norm", False), ("out_proj", True)]:
        add(
            getattr(gdn, key),
            key + ("_in" if pre else "_out"),
            pre,
            1024 if hasattr(gdn, "in_proj_qkvz") else 4096,
        )
    for i in keys:
        l = model.layers[i]
        handles.append(l.register_forward_hook(hook(f"{i}_out")))
        if i <= 3:
            for op in ("mlp", "linear_attn", "self_attn"):
                sub = getattr(l, op, None)
                if sub is not None:
                    handles.append(sub.register_forward_hook(hook(f"{i}_{op}")))
    return handles


def compare(root, ref):
    def read(d, n):
        return torch.cat(
            [
                torch.load(p, weights_only=True, map_location="cpu")
                for p in sorted(
                    (d / "tiles").glob(f"{n}-*.pt"),
                    key=lambda p: int(p.stem.split("-")[-1]),
                )
            ]
        ).float()

    for name in sorted(
        {p.stem.split("-")[0] for p in (root / "tiles").glob("*.pt")},
        key=lambda k: int(k.split("_")[0]),
    ):
        x = read(root, name)
        if name == "0_in_proj_qkvz":
            y = torch.cat(
                [
                    v[:, : v.size(-1) // 4]
                    for v in (
                        *read(ref, "0_in_proj_qkv").split([2048, 2048, 4096], -1),
                        read(ref, "0_in_proj_z"),
                    )
                ],
                -1,
            )
        elif name == "0_in_proj_ba":
            y = torch.cat([read(ref, "0_in_proj_" + v)[:, :8] for v in ("b", "a")], -1)
        elif not list((ref / "tiles").glob(f"{name}-*.pt")):
            continue
        else:
            y = read(ref, name)[:, : x.size(-1)]
        assert x.shape == y.shape, (x.shape, y.shape)
        r = (x - y).norm(dim=1) / y.norm(dim=1).clamp_min(1.0e-8)
        print(
            name,
            *(
                round(a.item(), 4)
                for a in [
                    r.mean(),
                    r.max(),
                    r.argmax(),
                    r[0],
                    r[1023],
                    r[1024],
                    r[2047],
                    r[2048],
                    r[2052],
                    r[3072],
                    r[-1],
                ]
            ),
            flush=True,
        )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) > 2:
        compare(root, Path(sys.argv[2]))
    else:
        from official import evaluate, load

        model = load("/data/models/Qwen4-35B-A3B")
        refs = json.loads((root.parent / "R1-retrieval/cases.json").read_text())
        capture(model.model, root / "tiles")
        evaluate(model, refs[1]["ids"], 1, root / "trace")
