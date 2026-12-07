import collections,pathlib,re
HDR=re.compile(r"^n:\s+(\d+)\s+cycles\(\s*[\d.]+%\):\s+(\d+).*?\s(\S+)\s*$")
EX={"custom_sync_all_machine"}
def parse(p):
    k=collections.Counter(); c=collections.Counter(); inblk=False
    for l in p.read_text(errors="ignore").splitlines():
        if l.startswith("─"): inblk=True; continue
        m=HDR.match(l.strip())
        if not m:
            if l.strip(): inblk=False
            continue
        if not inblk: continue
        inblk=False
        n,cy,name=int(m.group(1)),int(m.group(2)),m.group(3)
        if name in EX: continue
        k[name]+=cy; c[name]+=n
    return k,c
def iters(d,minr):
    rs=[]
    for rp in sorted(pathlib.Path(d).glob("round_*_kernels.txt")):
        i=int(re.search(r"round_(\d+)",rp.name).group(1)); k,c=parse(rp)
        if k: rs.append((i,k,c))
    gs=[];cur=None
    for i,k,c in rs:
        v=k.get("custom_dlc_kda_recurrent_decode",0)>0 and k.get("custom_mhc_pre_prefill",0)==0
        if v:
            if cur: gs.append(cur)
            cur=[(k,c)] if i>=minr else None
        elif cur is not None: cur.append((k,c))
    if cur: gs.append(cur)
    return [g for g in gs if 2<=len(g)<=4]
cases=[("c1","log/klog_20261128/c1/syn_705584_forwards",24),
       ("c2","log/klog_20261128/c2_slice_forwards",1),
       ("c4","log/klog_20261128/c4_slice_forwards",1),
       ("c8","log/klog_20261128/c8_slice_forwards",100)]
outd=pathlib.Path("log/klog_20261128/share_txt")
for tag,d,minr in cases:
    gs=iters(d,minr); n=len(gs); tot=collections.Counter(); cnt=collections.Counter()
    for g in gs:
        for k,c in g: tot.update(k); cnt.update(c)
    grand=sum(tot.values())
    with (outd/f"{tag}_decode_iter_share.txt").open("w") as f:
        f.write(f"# {tag}: decode iteration = 1 target verify + 3 drafter forwards\n")
        f.write(f"# iterations={n} body-parsed (no by-name/Total duplication), sync excluded\n")
        f.write(f"# device_ms_per_iter={grand/1.4e9*1000/n:.1f} (profiling-inflated)\n")
        f.write(f"{'share%':>8}{'ms/iter':>10}{'calls/iter':>12}  kernel\n")
        for name,cy in tot.most_common():
            f.write(f"{cy/grand*100:8.2f}{cy/1.4e9*1000/n:10.3f}{cnt[name]/n:12.1f}  {name}\n")
    print(tag,"iters",n,"ms/iter",round(grand/1.4e9*1000/n,1))
