"""Fused KDA chain vs the split conv+recurrent+gate chain (TYD).

Covers the serving ABI: conv pool with 3+num_spec rows, accepted=1..T, B=1/8,
T=1/4. Prints max-abs differences for output (all rows and accepted rows), the
conv pool and the recurrent state.

Run with the megakda builds installed:
  PYTHONPATH=/root/workspace/DLC_Custom_Kernel python <this file>
"""
import itertools, os, torch
from pytorch_test.binding.kernel_launch import KernelDesc
dev = torch.device("dlc:0"); torch.dlc.set_device(0)
H, D = 8, 128; SCALE = D ** -0.5

def build(B, T, R, seed=11):
    N = B*T; W = 3*H*D
    g = torch.Generator().manual_seed(seed)
    def rnd(s, dt, sc): return (torch.randn(s, generator=g)*sc).to(dt).to(dev)
    d = dict(
        x=rnd((N,W), torch.bfloat16,.4), w=rnd((4,W), torch.float32,.2),
        g1=rnd((N,H,D), torch.bfloat16,.5), z=rnd((N,H,D), torch.bfloat16,.5),
        beta=rnd((N,H), torch.bfloat16,.5), rate=rnd((H,), torch.float32,.2),
        bias=rnd((H,D), torch.float32,.2), nw=torch.linspace(.5,1.5,D).to(torch.bfloat16).to(dev),
        conv0=rnd((B+1,R,W), torch.bfloat16,.4), state0=rnd((B+1,H,D,D), torch.float32,.02),
        slots=torch.arange(1,B+1,dtype=torch.int32,device=dev),
        qsl=torch.arange(0,N+1,T,dtype=torch.int32,device=dev),
    )
    d["conv0"][0].zero_(); d["state0"][0].zero_()
    d["conv_b"]=torch.empty_like(d["conv0"]); d["state_b"]=torch.empty_like(d["state0"])
    d["filt"]=torch.empty_like(d["x"]); d["core"]=torch.empty_like(d["z"]); d["gated"]=torch.empty_like(d["z"])
    return d

def split(d, acc, B, T, R):
    N=B*T
    d["conv_b"].copy_(d["conv0"]); d["state_b"].copy_(d["state0"])
    kd = KernelDesc("custom_kda_causal_conv_update")
    kd.input(d["x"]).input(d["w"]).output(d["conv_b"]).input(d["slots"]).input(d["qsl"]).input(acc).output(d["filt"])
    kd.launch(stream=torch.dlc.current_stream().dlc_stream)
    q=d["filt"][:,:H*D].reshape(1,N,H,D).contiguous(); k=d["filt"][:,H*D:2*H*D].reshape(1,N,H,D).contiguous()
    v=d["filt"][:,2*H*D:].reshape(1,N,H,D).contiguous()
    torch.dlc_kda_recurrent_decode(q,k,v,d["g1"].reshape(1,N,H,D),d["beta"].reshape(1,N,H),
        d["rate"],d["bias"],d["state_b"],d["slots"],d["qsl"],acc,lower_bound=-5.0,scale=SCALE,
        out=d["core"].reshape(1,N,H,D))
    torch.dlc_kda_rmsnorm_sigmoid_gate(d["core"],d["z"],d["nw"],eps=1e-5,out=d["gated"])
    torch.dlc.synchronize()
    return d["conv_b"].clone(), d["state_b"].clone(), d["gated"].clone()

def fused(d, acc, B, T, R):
    N=B*T
    d["conv_b"].copy_(d["conv0"]); d["state_b"].copy_(d["state0"]); torch.dlc.synchronize()
    out = torch.dlc_kda_fused_chain(d["x"], d["w"], d["conv_b"], d["slots"], d["qsl"], acc,
        d["g1"], d["beta"], d["rate"], d["bias"], d["state_b"], d["z"], d["nw"],
        torch.empty_like(d["x"]), torch.empty_like(d["z"]), lower_bound=-5.0, scale=SCALE, eps=1e-5)
    torch.dlc.synchronize()
    return d["conv_b"].clone(), d["state_b"].clone(), out.clone()

print("B  T  R  acc | out(all)  out(acc)  conv      state")
for B, T, R in ((1,4,3),(1,4,6),(8,4,6),(8,1,6),(8,4,3)):
    for a in range(1, T+1):
        d = build(B, T, R)
        acc = torch.full((B,), a, dtype=torch.int32, device=dev)
        cb, sb, gb = split(d, acc, B, T, R)
        cf, sf, gf = fused(d, acc, B, T, R)
        rows = torch.cat([torch.arange(b*T, b*T+a, device=dev) for b in range(B)])
        out_all = (gf - gb).abs().max().item()
        out_acc = (gf.reshape(-1,H,D)[rows] - gb.reshape(-1,H,D)[rows]).abs().max().item()
        print(f"{B}  {T}  {R}  {a}   | {out_all:.4f}   {out_acc:.4f}   {(cf-cb).abs().max():.4f}  {(sf-sb).abs().max():.6f}")
