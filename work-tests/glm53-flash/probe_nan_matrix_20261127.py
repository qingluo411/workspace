"""Probe for non-finite logprobs (NaN/-inf) across batch x context sizes.

A 400 "Out of range float values are not JSON compliant" means at least one
generated position had nan/inf in its logprob, i.e. the model logits were
corrupted for that request in that batch.
"""
import concurrent.futures
import json
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/root/workspace/vllm")
from transformers import AutoTokenizer
from vllm.benchmarks.datasets.datasets import RandomDataset

BASE = "http://127.0.0.1:18005"
MODEL = "GLM-5.3-Flash-Mix"


def run_case(tok, input_len, conc, max_tokens=8, seed=20261112):
    ds = RandomDataset(random_seed=seed)
    rs = ds.sample(tokenizer=tok, num_requests=conc, input_len=input_len,
                   output_len=1, range_ratio=0.0)

    def send(i):
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": rs[i].prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 1,
            "ignore_eos": True,
        }
        req = urllib.request.Request(
            f"{BASE}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=3600) as resp:
                d = json.loads(resp.read())
                return i, "OK", (d["choices"][0]["message"].get("content") or "")[:40]
        except urllib.error.HTTPError as e:
            return i, f"HTTP{e.code}", e.read().decode()[:120]
        except Exception as e:
            return i, type(e).__name__, str(e)[:120]

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(conc) as pool:
        out = list(pool.map(send, range(conc)))
    return {"input_len": input_len, "conc": conc, "max_tokens": max_tokens,
            "elapsed_s": round(time.time() - t0, 1), "results": out}


def main():
    tok = AutoTokenizer.from_pretrained(
        "/data/models/GLM-5.3-Flash-Mix", trust_remote_code=True
    )
    cases = []
    for input_len in (2048, 8192, 32768):
        for conc in (1, 2, 4):
            cases.append((input_len, conc))
    for input_len, conc in cases:
        r = run_case(tok, input_len, conc)
        ok = sum(1 for x in r["results"] if x[1] == "OK")
        print(f"in={input_len:6d} c={conc} ok={ok}/{conc} {r['elapsed_s']}s "
              f"{r['results']}", flush=True)


if __name__ == "__main__":
    main()
