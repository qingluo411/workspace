"""Minimal MTP batch>1 regression probe (mixed prefill+decode).

Sends N concurrent chat requests; with MTP enabled a corrupted request shows
either a non-finite logprob (HTTP 400 "Out of range float values") or
cross-language garbage.  With no-MTP every request is coherent.

Usage:
  python3 probe_mtp_batch_regression_20261128.py --n 2
  python3 probe_mtp_batch_regression_20261128.py --n 4 --base-url http://127.0.0.1:18005
"""
import argparse
import concurrent.futures
import json
import urllib.error
import urllib.request

PROMPTS = [
    "计算 37 * 24 + 19 的值，只回答数字。",
    "珠穆朗玛峰的海拔是多少米？只回答数字和单位。",
    "请从 1 数到 20，用逗号分隔。",
    "你好，请用一句话介绍你自己。",
]


def send(base, model, i, n):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": 24,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 1,
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.loads(r.read())
            return i, "OK", (d["choices"][0]["message"].get("content") or "")[:60]
    except urllib.error.HTTPError as e:
        return i, f"HTTP{e.code}", e.read().decode()[:100]
    except Exception as e:  # noqa: BLE001
        return i, type(e).__name__, str(e)[:100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--model", default="GLM-5.3-Flash-Mix")
    ap.add_argument("--n", type=int, default=2)
    args = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(args.n) as pool:
        out = list(pool.map(lambda i: send(args.base_url, args.model, i, args.n), range(args.n)))
    for row in out:
        print(row, flush=True)
    bad = sum(1 for r in out if r[1] != "OK")
    print(f"completed={len(out)} failed={bad}")


if __name__ == "__main__":
    main()
