"""Fused KDA chain vs split chain with a 2-D speculative state-page table.

Each request owns T distinct state pages (the serving align/offload layout):
column 0 feeds the convolution pool and column accepted-1 holds the recurrent
state.  The fused op must match the split conv->recurrent->gate chain for
accepted = 1..T.  The legacy 1-D column-0 call is printed as a negative control.

Run with the MegaKDA kernel + pytorch builds installed:
  PYTHONPATH=/root/workspace/DLC_Custom_Kernel \
    /root/workspace/.venv/bin/python \
    work-tests/glm53-flash/check_kda_fused_chain_2d_pages_20261207.py
"""
import torch
from pytorch_test.binding.kernel_launch import KernelDesc

torch.dlc.set_device(0)
dev = torch.device("dlc:0")
H, D, T, R = 8, 128, 4, 6
SCALE = D ** -0.5


def build(B, seed=23):
    N, W, S = B * T, 3 * H * D, B * T
    g = torch.Generator().manual_seed(seed)

    def rnd(shape, dtype, scale):
        return (torch.randn(shape, generator=g) * scale).to(dtype).to(dev)

    return dict(
        B=B, N=N, W=W, S=S,
        table=torch.arange(S, dtype=torch.int32, device=dev).reshape(B, T) + 1,
        x=rnd((N, W), torch.bfloat16, .4),
        w=rnd((4, W), torch.float32, .2),
        g1=rnd((N, H, D), torch.bfloat16, .5),
        z=rnd((N, H, D), torch.bfloat16, .5),
        beta=rnd((N, H), torch.bfloat16, .5),
        rate=rnd((H,), torch.float32, .2),
        bias=rnd((H, D), torch.float32, .2),
        nw=torch.linspace(.5, 1.5, D).to(torch.bfloat16).to(dev),
        conv0=rnd((S + 1, R, W), torch.bfloat16, .4),
        state0=rnd((S + 1, H, D, D), torch.float32, .02),
        qsl=torch.arange(0, N + 1, T, dtype=torch.int32, device=dev),
    )


def split(d, acc, idx):
    conv, state = d["conv0"].clone(), d["state0"].clone()
    filt = torch.empty_like(d["x"])
    kd = KernelDesc("custom_kda_causal_conv_update")
    kd.input(d["x"]).input(d["w"]).output(conv).input(
        idx[:, 0].contiguous()).input(d["qsl"]).input(acc).output(filt)
    kd.launch(stream=torch.dlc.current_stream().dlc_stream)
    q = filt[:, :H * D].reshape(1, d["N"], H, D).contiguous()
    k = filt[:, H * D:2 * H * D].reshape(1, d["N"], H, D).contiguous()
    v = filt[:, 2 * H * D:].reshape(1, d["N"], H, D).contiguous()
    core = torch.empty_like(d["z"])
    torch.dlc_kda_recurrent_decode(
        q, k, v, d["g1"].reshape(1, d["N"], H, D),
        d["beta"].reshape(1, d["N"], H), d["rate"], d["bias"], state, idx,
        d["qsl"], acc, lower_bound=-5.0, scale=SCALE,
        out=core.reshape(1, d["N"], H, D))
    gated = torch.empty_like(d["z"])
    torch.dlc_kda_rmsnorm_sigmoid_gate(core, d["z"], d["nw"], eps=1e-5, out=gated)
    torch.dlc.synchronize()
    return conv, state, gated


def fused(d, acc, idx):
    conv, state = d["conv0"].clone(), d["state0"].clone()
    torch.dlc.synchronize()
    out = torch.dlc_kda_fused_chain(
        d["x"], d["w"], conv, idx, d["qsl"], acc, d["g1"], d["beta"],
        d["rate"], d["bias"], state, d["z"], d["nw"],
        torch.empty_like(d["x"]), torch.empty_like(d["z"]),
        lower_bound=-5.0, scale=SCALE, eps=1e-5)
    torch.dlc.synchronize()
    return conv, state, out


for B in (2, 8):
    d = build(B)
    owned = d["table"].reshape(-1)
    for a in (1, 2, 3, 4):
        acc = torch.full((B,), a, dtype=torch.int32, device=dev)
        cb, sb, gb = split(d, acc, d["table"])
        cf, sf, gf = fused(d, acc, d["table"])
        print(
            f"2D B={B} a={a} out={(gf - gb).abs().max().item():.4f} "
            f"conv={(cf[owned] - cb[owned]).abs().max().item():.4f} "
            f"state={(sf[owned] - sb[owned]).abs().max().item():.6f}")
    for a in (2, 4):
        acc = torch.full((B,), a, dtype=torch.int32, device=dev)
        _, sb, gb = split(d, acc, d["table"])
        _, sf, gf = fused(d, acc, d["table"][:, 0].contiguous())
        print(
            f"OLD1D B={B} a={a} out={(gf - gb).abs().max().item():.4f} "
            f"state={(sf - sb).abs().max().item():.6f}")
