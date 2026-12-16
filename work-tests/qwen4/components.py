"""Recompute the first four blocks on *identical* DLC inputs with HF CPU."""

import json
import sys
from pathlib import Path

import torch
from compare import metrics
from official import hf, load


@torch.inference_mode()
def run(run):
    root = run / "layers"
    ids = torch.tensor([[16, 11, 220, 17, 11, 220, 18, 11]])
    model = load("/data/models/Qwen4-35B-A3B").model
    rec = {}

    def read(key):
        return torch.load(
            root / f"{key}.pt", map_location="cpu", weights_only=True
        ).unsqueeze(0)

    def check(key, ref, output=None):
        x = read(key) if output is None else output
        m = metrics(x, ref)
        rec[key] = m
        print(key, m, flush=True)

    for i, layer in enumerate(model.layers[:4]):
        attn = "linear_attn" if i < 3 else "self_attn"
        x = read(f"{i}_{attn}_input")
        if i < 3:
            y = layer.linear_attn(x, cache=None)
        else:
            positions = torch.arange(8)[None, None, :].expand(3, 1, -1)
            rope = model.rotary_emb(x, positions)
            mask = hf.create_compression_mask(
                config=model.config, inputs_embeds=x, attention_mask=None, cache=None
            )
            y = layer.self_attn(
                x, position_embeddings=rope, attention_mask=mask, cache=None
            )[0]
        check(f"{i}_{attn}", y)
        if i == 1:
            x = read("1_ple_input")
            check("1_ple", x + layer.ple(x, ids, cache=None))
        for kind, name, block, result in [
            ("attn", attn, layer.attn_hyper_connection, f"{i}_mlp_hc_input"),
            ("mlp", "mlp", layer.mlp_hyper_connection, f"{i}_out"),
        ]:
            x = read(f"{i}_{kind}_hc_input")
            mix, residual, weights = block(x)
            check(f"{i}_{name}_input", mix)
            check(
                result,
                residual
                + (read(f"{i}_{name}").unsqueeze(-2) * weights.unsqueeze(-1)).flatten(
                    -2
                ),
            )
        x = read(f"{i}_mlp_input")
        logits, _scores, experts = layer.mlp.gate(x)
        check(f"{i}_mlp", layer.mlp(x))
        if (root / f"{i}_router.pt").exists():
            device_router = read(f"{i}_router")[0]
            check(f"{i}_router", logits)
            choices = device_router.float().softmax(-1).topk(8).indices
            diff = [
                sorted(set(a) ^ set(b))
                for a, b in zip(experts.tolist(), choices.tolist())
            ]
            rec[f"{i}_route_delta"] = diff
            print("route delta", diff, flush=True)
            probs = logits.float().softmax(-1).gather(-1, choices)
            probs = (probs / probs.sum(-1, keepdim=True)).to(x.dtype)
            flat = x.flatten(0, 1)
            routed = layer.mlp.experts(flat, choices, probs)
            shared = (
                layer.mlp.shared_expert(flat)
                * layer.mlp.shared_expert_gate(flat).sigmoid()
            )
            check(f"{i}_route_fixed", routed + shared, read(f"{i}_mlp"))
            actual = read(f"{i}_mlp")[0].float()
            ratio = torch.linalg.lstsq(
                torch.stack([routed.float(), shared.float()], dim=-1),
                actual.unsqueeze(-1),
            ).solution.squeeze(-1)
            print("fit routed, shared", ratio.tolist(), flush=True)
            torch.save(
                {
                    "x": flat,
                    "actual": actual,
                    "shared": shared,
                    "routed": routed,
                    "router": logits,
                    "choices": choices,
                    "probs": probs,
                },
                run / f"{i}_isolated.pt",
            )
        (run / "component-diff.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
