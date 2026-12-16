"""Capture small reference slices. Independent HF and DLC use the same hook names."""

import argparse
from pathlib import Path

import torch


def capture(model, dest):
    dest.mkdir(exist_ok=False, parents=True)
    hooks = []

    def hook(name):
        def save(module, args, result):
            x = result[0] if isinstance(result, tuple) else result
            folder = dest
            gate = dest.parent / "capture"
            if gate.is_file():
                folder = dest / gate.read_text()
                folder.mkdir(exist_ok=True)
            elif x.shape[-2] != 8:
                return
            path = folder / f"{name}.pt"
            if path.exists():
                return
            torch.save(
                x.detach().reshape(-1, x.size(-1)).cpu().contiguous().clone(), path
            )

        return save

    def capture_input(name):
        def save(module, args, kwargs):
            x = (
                args[1]
                if "self_attn" in name
                else args[0]
                if args
                else kwargs["hidden_states"]
            )
            hook(name)(module, (), x)

        return save

    hooks.append(model.embed_tokens.register_forward_hook(hook("embed")))
    for i, layer in enumerate(model.layers):
        if i < 4:
            for name in ("ple", "linear_attn", "mlp", "self_attn"):
                sub = getattr(layer, name, None)
                if sub is not None:
                    hooks.append(sub.register_forward_hook(hook(f"{i}_{name}")))
                    if name != "self_attn" or hasattr(model, "requests"):
                        hooks.append(
                            sub.register_forward_pre_hook(
                                capture_input(f"{i}_{name}_input"), with_kwargs=True
                            )
                        )
            hooks.append(
                layer.mlp.gate.register_forward_hook(hook(f"{i}_router"), prepend=True)
            )
            if hasattr(model, "requests"):
                hooks.append(
                    layer.attn_hyper_connection.hc_norm.register_forward_pre_hook(
                        capture_input(f"{i}_attn_hc_input"), with_kwargs=True
                    )
                )
                hooks.append(
                    layer.mlp_hyper_connection.hc_norm.register_forward_pre_hook(
                        capture_input(f"{i}_mlp_hc_input"), with_kwargs=True
                    )
                )
        hooks.append(layer.register_forward_hook(hook(f"{i}_out")))
    return hooks


if __name__ == "__main__":
    from official import evaluate, load

    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    model = load("/data/models/Qwen4-35B-A3B")
    hooks = capture(model.model, args.run / "layers")
    evaluate(model, [16, 11, 220, 17, 11, 220, 18, 11], 1, args.run / "sequence")
