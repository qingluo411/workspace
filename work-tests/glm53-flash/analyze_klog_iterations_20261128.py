import collections, pathlib, re
HDR=re.compile(r"^n:\s+(\d+)\s+cycles\(\s*[\d.]+%\):\s+(\d+).*?\s(\S+)\s*$")
EX={"custom_sync_all_machine","Total"}
FAM=[("allreduce",lambda n:"allreduce" in n),
     ("moe_target",lambda n:"fused_moe_w4a16" in n),
     ("moe_drafter",lambda n:"fused_moe_bf16" in n),
     ("mhc_pre",lambda n:"mhc_pre" in n),
     ("mhc_post",lambda n:"mhc_post" in n),
     ("kda_rec",lambda n:"kda_recurrent_decode" in n),
     ("kda_conv",lambda n:"kda_causal_conv" in n),
     ("sparse_attn",lambda n:"sparse_attention" in n),
     ("kpool_topk",lambda n:"kpool_select_topk" in n),
     ("mm_ah",lambda n:"mm_ah_" in n),
     ("index_copy",lambda n:"index_copy" in n),
     ("reshape",lambda n:"reshape_offset" in n)]
def parse(p):
    c=collections.Counter()
    for line in open(p,errors="ignore"):
        m=HDR.match(line.strip())
        if m and m.group(3) not in EX: c[m.group(3)]+=int(m.group(2))
    return c
def rounds(d):
    out=[]
    for rp in sorted(pathlib.Path(d).glob("round_*_kernels.txt")):
        idx=int(re.search(r"round_(\d+)",rp.name).group(1))
        c=parse(rp)
        if c: out.append((idx,c))
    return out
def iters(d,minr):
    rs=rounds(d); groups=[]; cur=None
    for idx,c in rs:
        is_v=c.get("custom_dlc_kda_recurrent_decode",0)>0 and c.get("custom_mhc_pre_prefill",0)==0
        if is_v:
            if cur: groups.append(cur)
            cur=[c] if idx>=minr else None
        elif cur is not None:
            if cur and idx != cur[-1] and False: pass
            cur.append(c)
    if cur: groups.append(cur)
    return [g for g in groups if 2<=len(g)<=4]
# Iteration = 1 target verify forward + 3 drafter forwards; cycles from
# helper/tool.py --split-forward round files, 1400 MHz, sync_all_machine removed.
cases=[("C1","log/klog_20261128/c1/syn_705584_forwards",24),
       ("C2","log/klog_20261128/c2_slice_forwards",1),
       ("C4","log/klog_20261128/c4_slice_forwards",1),
       ("C8","log/klog_20261128/c8/syn_715752_forwards",100)]
res={}
for tag,d,minr in cases:
    its=iters(d,minr); n=len(its)
    tot=collections.Counter()
    for it in its:
        for c in it: tot.update(c)
    grand=sum(tot.values()); res[tag]=(n,grand/(1.4e9)*1000/n if n else 0,tot)
print("iters per case:", {k:v[0] for k,v in res.items()})
print("family".ljust(13)+"".join(f"{t:>19}" for t in res))
for name,f in FAM:
    row=name.ljust(13)
    for t in res:
        n,g,tot=res[t]
        ms=sum(v for k,v in tot.items() if f(k))/n/(1.4e9)*1000 if n else 0
        row+=f"{ms:>10.1f}ms{ms/g*100 if g else 0:>8.1f}%"
    print(row)
row="TOTAL".ljust(13)
for t in res:
    n,g,_=res[t]; row+=f"{g:>10.1f}ms{100.0:>8.1f}%"
print(row)
