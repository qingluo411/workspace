"""Concurrency scaling matrix for GLM-5.3-Flash (vllm bench serve).

Runs one request wave per concurrency and records TTFT, TPOT, ITL, E2E,
output throughput and available speculative decoding metrics.
"""
import argparse
import json
import pathlib
import subprocess
import time

VLLM = "/root/workspace/.venv/bin/vllm"
MODEL = "/data/models/GLM-5.3-Flash-Mix"


def run_case(base, out_root, input_len, output_len, conc, seed):
    d = out_root / f"in{input_len}_out{output_len}_c{conc}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [
        VLLM, "bench", "serve",
        "--backend", "openai-chat",
        "--base-url", base,
        "--endpoint", "/v1/chat/completions",
        "--model", "GLM-5.3-Flash-Mix",
        "--tokenizer", MODEL,
        "--trust-remote-code",
        "--dataset-name", "random",
        "--random-input-len", str(input_len),
        "--random-output-len", str(output_len),
        "--num-prompts", str(conc),
        "--max-concurrency", str(conc),
        "--ignore-eos",
        "--temperature", "0",
        "--seed", str(seed),
        "--ready-check-timeout-sec", "0",
        "--metric-percentiles", "50,90,99",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--disable-tqdm",
        "--save-result",
        "--result-dir", str(d),
        "--result-filename", "result.json",
    ]
    t0 = time.time()
    with open(d / "bench.log", "w") as log:
        p = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT)
    rp = d / "result.json"
    if p.returncode != 0 or not rp.exists():
        return {"conc": conc, "seed": seed, "error": p.returncode}
    r = json.load(rp.open())
    return {
        "conc": conc,
        "seed": seed,
        "elapsed_s": round(time.time() - t0, 1),
        "ttft_ms": r.get("mean_ttft_ms"),
        "tpot_ms": r.get("mean_tpot_ms"),
        "itl_ms": r.get("mean_itl_ms"),
        "e2e_ms": r.get("mean_e2el_ms"),
        "out_tput": r.get("output_throughput"),
        "acc_len": r.get("spec_decode_acceptance_length"),
        "acc_rate": r.get("spec_decode_acceptance_rate"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--input-len", type=int, default=2048)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument(
        "--seed", type=int, default=20261128,
        help="Base dataset seed. Each concurrency uses base + concurrency.",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    out_root = pathlib.Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for c in [int(x) for x in args.concurrency.split(",")]:
        row = run_case(
            args.base_url, out_root, args.input_len, args.output_len, c, args.seed + c
        )
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=2))

    print(f"\n=== {args.label} ===")
    base_tpot = None
    for r in rows:
        if "error" in r:
            print(f"C{r['conc']}: error {r['error']}")
            continue
        if r["conc"] == 1:
            base_tpot = r["tpot_ms"]
        ratio = (r["tpot_ms"] / base_tpot) if base_tpot else float("nan")
        print(
            f"C{r['conc']}: TTFT={r['ttft_ms']/1000:7.2f}s TPOT={r['tpot_ms']:7.2f}ms "
            f"({ratio:.2f}x) E2E={r['e2e_ms']/1000:7.1f}s tput={r['out_tput']:6.2f}tok/s"
        )


if __name__ == "__main__":
    main()
