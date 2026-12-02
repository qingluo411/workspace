"""Wall-clock A/B of custom_kda_fused_chain vs the 3-op KDA chain.

Timings only: no accuracy assertions, so it is usable while the partial-accept
semantics are still under investigation. Each sample resets both state pools.

Run with:  PYTHONPATH=/root/workspace/DLC_Custom_Kernel python <this file>
"""
import statistics, torch
from pytorch_test.binding.kernel_launch import DLCScalar, DLCType, KernelDesc
dev = torch.device("dlc:0"); torch.dlc.set_device(0)
H, D, T = 8, 128, 4
SCALE = D ** -0.5
for B in (8, 1):
    N = B * T; W = 3*H*D
    g = torch.Generator().manual_seed(3)
    def rnd(s, dt, sc): return (torch.randn(s, generator=g)*sc).to(dt).to(dev)
    x = rnd((N,W), torch.bfloat16,.4); w = rnd((4,W), torch.float32,.2)
    g1 = rnd((N,H,D), torch.bfloat16,.5); z = rnd((N,H,D), torch.bfloat16,.5)
    beta = rnd((N,H), torch.bfloat16,.5); rate = rnd((H,), torch.float32,.2)
    bias = rnd((H,D), torch.float32,.2); nw = torch.linspace(.5,1.5,D).to(torch.bfloat16).to(dev)
    conv0 = rnd((B,3,W), torch.bfloat16,.4); state0 = rnd((B,H,D,D), torch.float32,.02)
    slots = torch.arange(1,B+1,dtype=torch.int32,device=dev)
    qsl = torch.arange(0,N+1,T,dtype=torch.int32,device=dev)
    acc = torch.full((B,), T, dtype=torch.int32, device=dev)
    conv_b = torch.empty((B+1,3,W), device=dev, dtype=torch.bfloat16)
    state_b = torch.empty((B+1,H,D,D), device=dev, dtype=torch.float32)
    conv_f = torch.empty_like(conv_b); state_f = torch.empty_like(state_b)
    filt = torch.empty_like(x); core = torch.empty_like(z); gated = torch.empty_like(z)
    dummy_x = torch.empty_like(x); dummy_c = torch.empty_like(z)
    def reset():
        conv_b[1:].copy_(conv0); state_b[1:].copy_(state0); conv_b[0].zero_(); state_b[0].zero_()
        conv_f.copy_(conv_b); state_f.copy_(state_b); torch.dlc.synchronize()
    def split():
        d = KernelDesc("custom_kda_causal_conv_update")
        d.input(x).input(w).output(conv_b).input(slots).input(qsl).input(acc).output(filt)
        d.launch(stream=torch.dlc.current_stream().dlc_stream)
        q=filt[:,:H*D].reshape(1,N,H,D).contiguous(); k=filt[:,H*D:2*H*D].reshape(1,N,H,D).contiguous()
        v=filt[:,2*H*D:].reshape(1,N,H,D).contiguous()
        torch.dlc_kda_recurrent_decode(q,k,v,g1.reshape(1,N,H,D),beta.reshape(1,N,H),rate,bias,
            state_b,slots,qsl,acc,lower_bound=-5.0,scale=SCALE,out=core.reshape(1,N,H,D))
        torch.dlc_kda_rmsnorm_sigmoid_gate(core,z,nw,eps=1e-5,out=gated)
        torch.dlc.synchronize()
    def fused():
        torch.dlc_kda_fused_chain(x,w,conv_f,slots,qsl,acc,g1,beta,rate,bias,state_f,z,nw,
            dummy_x,dummy_c,lower_bound=-5.0,scale=SCALE,eps=1e-5)
        torch.dlc.synchronize()
    import time
    def timeit(fn, warm=5, reps=20):
        for _ in range(warm): reset(); fn()
        smp=[]
        for _ in range(reps):
            reset(); t0=time.perf_counter_ns(); fn(); smp.append((time.perf_counter_ns()-t0)/1e3)
        return statistics.median(smp), sorted(smp)[int(len(smp)*0.9)-1]
    f50,f90 = timeit(fused); s50,s90 = timeit(split)
    print(f"B={B} T={T}: fused p50={f50:.1f}us p90={f90:.1f} | 3-op p50={s50:.1f}us p90={s90:.1f} | speedup={s50/f50:.2f}x")
