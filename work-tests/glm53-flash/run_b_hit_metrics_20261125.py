import json,re,subprocess,urllib.request
from pathlib import Path
BASE='http://127.0.0.1:18005'
def metric(name):
    txt=urllib.request.urlopen(BASE+'/metrics',timeout=10).read().decode()
    ms=re.findall(rf'^{re.escape(name)}\{{[^}}]*\}}\s+([0-9.eE+-]+)$',txt,re.M)
    return sum(float(x) for x in ms)
def q(): return metric('vllm:prefix_cache_queries_total')
def h(): return metric('vllm:prefix_cache_hits_total')
before=(q(),h())
out=Path('/root/workspace/log/ab_rerun_20261125/B_metrics'); out.mkdir(parents=True,exist_ok=True)
cmd=['vllm','bench','serve','--backend','openai-chat','--base-url',BASE,'--endpoint','/v1/chat/completions','--model','GLM-5.3-Flash-Mix','--tokenizer','/data/models/GLM-5.3-Flash-Mix','--trust-remote-code','--dataset-name','prefix_repetition','--prefix-repetition-num-prefixes','1','--prefix-repetition-prefix-len','57600','--prefix-repetition-suffix-len','6400','--prefix-repetition-output-len','32','--num-prompts','1','--max-concurrency','1','--ignore-eos','--temperature','0','--seed','20261102','--ready-check-timeout-sec','0','--metric-percentiles','50,90,99','--percentile-metrics','ttft,tpot,itl,e2el','--disable-tqdm','--label','B_hit90_metrics','--save-result','--result-dir',str(out),'--result-filename','result.json']
with (out/'bench.log').open('w') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=600)
after=(q(),h())
d=json.loads((out/'result.json').read_text())
print(json.dumps({'queries':after[0]-before[0],'hits':after[1]-before[1],'hit_pct':100*(after[1]-before[1])/(after[0]-before[0]) if after[0]>before[0] else None,'ttft':d['median_ttft_ms'],'tpot':d['median_tpot_ms'],'e2e':d['median_e2el_ms']},indent=2))
