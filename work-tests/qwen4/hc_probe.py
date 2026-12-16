"""Check intermediate HyperConnection results on original layer 0 inputs."""

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


def weights():
    base = Path(os.environ["Q_MODEL"])
    entries = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = "model.language_model.layers.0.attn_hyper_connection."
    w = {}
    for k, v in entries.items():
        if k.startswith(prefix):
            with safe_open(base / v, framework="pt", device="cpu") as f:
                w[k[len(prefix) :].split(".")[0]] = f.get_tensor(k)
    return w


def operations(x, w):
    yield "repeat", x.repeat(1, 4)
    h = torch.cat((x, x, x, x), dim=-1)
    yield "cat", h
    g = h.float().view(-1, 4, 2048)
    yield "float", g
    variance = g.square().mean(-1, keepdim=True)
    yield "variance", variance
    h = (g * torch.rsqrt(variance + 1e-6)).flatten(-2)
    yield "rsqrt", h
    h = (h * (1.0 + w["hc_norm"].float())).bfloat16()
    yield "norm", h
    y = F.linear(h, w["input_mix_weight_down"])
    yield "down", y
    gate = F.silu(y / 4)
    yield "silu", gate
    gate = F.linear(gate, w["input_mix_weight_up"])
    yield "up", gate
    gate = gate.sigmoid()
    yield "sigmoid", gate
    z = (gate * h).view(-1, 4, 2048)
    yield "mul", z
    yield "mix", z.mean(-2)
    yield "inject", F.linear(h, w["block_inject_weight"])


@torch.inference_mode()
def main():
    torch.dlc.set_device(0)
    w = weights()
    dlc = {k: v.to("dlc") for k, v in w.items()}
    data = torch.load("runs/R1-tiles-01/tiles/0_embedding-0.pt", weights_only=True)
    for n in [8, 32, 64, 127, 128, 129, 192, 255, 256, 257, 384, 512, 896, 1024]:
        ref = operations(data[:n], w)
        got = operations(data[:n].to("dlc"), dlc)
        result = {}
        start = time.monotonic()
        for (key, x), (key2, y) in zip(ref, got):
            assert key == key2
            x = x.float()
            y = y.cpu().float()
            error = (x - y).norm() / x.norm()
            result[key] = round(error.item(), 6)
        print(n, round(time.monotonic() - start, 3), result, flush=True)


if __name__ == "__main__":
    main()
