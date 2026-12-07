"""Fixed short-prompt probes for GLM-5.3-Flash service health.

Run the same set before and after a long-context request; outputs must be
identical under greedy decoding.  Also reports simple degeneration statistics
(most frequent token share, longest repeated run) so a broken long-context
path shows up even when the text still looks plausible.
"""
import argparse
import collections
import json
import pathlib
import urllib.request

PROMPTS = [
    ("arith", "计算 37 * 24 + 19 的值，只回答数字。"),
    ("fact", "珠穆朗玛峰的海拔是多少米？只回答数字和单位。"),
    ("zh_qa", "用一句话解释什么是 speculative decoding。"),
    ("instr", "请输出三个 JSON 字段：name、age、city，值分别为 Alice、30、Beijing。只输出 JSON。"),
    ("code", "写一个 Python 函数 add(a, b)，返回两数之和。只输出代码。"),
    ("reason", "一个班有 40 人，60% 是女生，女生中有 25% 戴眼镜。戴眼镜的女生有多少人？只回答数字。"),
    ("repeat_guard", "请从 1 数到 20，用逗号分隔。"),
]


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def degeneration(text):
    toks = text.split()
    if not toks:
        return {"chars": 0, "top_token_share": 0.0, "longest_run": 0}
    counts = collections.Counter(toks)
    top_share = counts.most_common(1)[0][1] / len(toks)
    longest = run = 1
    for prev, cur in zip(toks, toks[1:]):
        run = run + 1 if cur == prev else 1
        longest = max(longest, run)
    return {
        "chars": len(text),
        "top_token_share": round(top_share, 4),
        "longest_run": longest,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="GLM-5.3-Flash-Mix")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    results = []
    for name, prompt in PROMPTS:
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "top_p": 1,
            "logprobs": True,
            "top_logprobs": 1,
            "ignore_eos": False,
        }
        r = post(f"{args.base_url}/v1/chat/completions", body)
        choice = r["choices"][0]
        text = choice["message"].get("content") or ""
        if not text:
            text = choice["message"].get("reasoning_content") or ""
        lp = choice.get("logprobs") or {}
        lid = (lp.get("content") or []) if isinstance(lp, dict) else []
        results.append(
            {
                "name": name,
                "prompt": prompt,
                "text": text,
                "token_ids": [x.get("token") for x in lid],
                "finish_reason": choice.get("finish_reason"),
                "usage": r.get("usage"),
                "degeneration": degeneration(text),
            }
        )
        print(f"[{name}] {text[:120]!r} deg={results[-1]['degeneration']}", flush=True)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
