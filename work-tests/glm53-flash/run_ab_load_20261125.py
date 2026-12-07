import json, subprocess, time, urllib.request
from pathlib import Path

BASE="http://127.0.0.1:18005"
ROOT=Path("/root/workspace/log/ab_rerun_20261125")
MODEL="GLM-5.3-Flash-Mix"
TOK="/data/models/GLM-5.3-Flash-Mix"
SEED=20261102

def post(path):
    req=urllib.request.Request(BASE+path, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read().decode()

def reset():
    for _ in range(30):
        try:
            if json.loads(post("/reset_prefix_cache?reset_external=true")).get("success"):
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("reset prefix cache failed")

def bench(prefix,suffix,out,n,label,outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    result=outdir/"result.json"
    log=outdir/"bench.log"
    cmd=["vllm","bench","serve","--backend","openai-chat","--base-url",BASE,
         "--endpoint","/v1/chat/completions","--model",MODEL,"--tokenizer",TOK,
         "--trust-remote-code","--dataset-name","prefix_repetition",
         "--prefix-repetition-num-prefixes","1","--prefix-repetition-prefix-len",str(prefix),
         "--prefix-repetition-suffix-len",str(suffix),"--prefix-repetition-output-len",str(out),
         "--num-prompts",str(n),"--max-concurrency","1","--ignore-eos","--temperature","0",
         "--seed",str(SEED),"--ready-check-timeout-sec","0","--metric-percentiles","50,90,99",
         "--percentile-metrics","ttft,tpot,itl,e2el","--disable-tqdm","--label",label,
         "--save-result","--result-dir",str(outdir),"--result-filename",result.name]
    print("RUN",label," ".join(cmd),flush=True)
    t0=time.perf_counter()
    with log.open("w") as f:
        p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,text=True,timeout=3600)
    dt=time.perf_counter()-t0
    if p.returncode!=0:
        raise RuntimeError(f"{label} failed rc={p.returncode}; tail={log.read_text()[-2000:]}")
    data=json.loads(result.read_text())
    print(json.dumps({k:data.get(k) for k in ["completed","failed","median_ttft_ms","median_tpot_ms","median_e2el_ms","output_throughput","total_token_throughput"]},indent=2),flush=True)
    print("wall",round(dt,2),flush=True)
    return data

ROOT.mkdir(parents=True,exist_ok=True)
reset()
a=bench(0,64000,32,1,"A_cold64k_new",ROOT/"A")
reset()
# warm shared prefix
warm=bench(57600,1,1,1,"B_warm_prefix_new",ROOT/"B_warm")
b=bench(57600,6400,32,1,"B_hit90_64k_new",ROOT/"B")
summary={"A":a,"B_warm":warm,"B":b}
(ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print("wrote",ROOT/"summary.json")
