"""MTP acceptance A/B cases for the 2026-11-27 long-context reproduction.

Assumes a server is already listening on --base-url.  The 256K cases were run
with an eager server (see the accompanying work-doc); 32K C4 can use the normal
FULL_DECODE_ONLY server.
"""
import argparse
import json
import pathlib
import subprocess
import time

VLLM = "/root/workspace/.venv/bin/vllm"
MODEL = "/data/models/GLM-5.3-Flash-Mix"

CASES = [
    {
        "name": "rand32k_c4_seed20261112",
        "input_len": 32768,
        "output_len": 128,
        "conc": 4,
        "seed": 20261112,
    },
    {
        "name": "rand256k_c2_seed20261112",
        "input_len": 261568,
        "output_len": 512,
        "conc": 2,
        "seed": 20261112,
    },
    {
        "name": "rand256k_c1_seed20261112",
        "input_len": 261568,
        "output_len": 64,
        "conc": 1,
        "seed": 20261112,
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--out", default="/root/workspace/log/mtp_accept_longctx_20261127")
    ap.add_argument("--case", action="append", choices=[c["name"] for c in CASES])
    args = ap.parse_args()
    root = pathlib.Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    results = []
    for case in CASES:
        if args.case and case["name"] not in args.case:
            continue
        d = root / case["name"]
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-s", "-m", "10", "-X", "POST",
             f"{args.base_url}/reset_prefix_cache"],
            check=False, stdout=subprocess.DEVNULL,
        )
        cmd = [
            VLLM, "bench", "serve",
            "--backend", "openai-chat",
            "--base-url", args.base_url,
            "--endpoint", "/v1/chat/completions",
            "--model", "GLM-5.3-Flash-Mix",
            "--tokenizer", MODEL,
            "--trust-remote-code",
            "--dataset-name", "random",
            "--random-input-len", str(case["input_len"]),
            "--random-output-len", str(case["output_len"]),
            "--num-prompts", str(case["conc"]),
            "--max-concurrency", str(case["conc"]),
            "--ignore-eos",
            "--temperature", "0",
            "--seed", str(case["seed"]),
            "--ready-check-timeout-sec", "0",
            "--metric-percentiles", "50,90,99",
            "--percentile-metrics", "ttft,tpot,itl,e2el",
            "--disable-tqdm",
            "--label", case["name"],
            "--save-result",
            "--result-dir", str(d),
            "--result-filename", "result.json",
        ]
        print(f"[RUN] {case['name']}", flush=True)
        t0 = time.time()
        with open(d / "bench.log", "w") as log:
            p = subprocess.run(
                cmd, check=False, stdout=log, stderr=subprocess.STDOUT
            )
        rp = d / "result.json"
        if p.returncode != 0 or not rp.exists():
            results.append({"case": case["name"], "error": p.returncode})
            continue
        r = json.load(rp.open())
        out = {
            "case": case["name"],
            "elapsed_s": time.time() - t0,
            "successful_requests": r.get("completed"),
            "failed_requests": r.get("failed"),
            "mean_ttft_ms": r.get("mean_ttft_ms"),
            "mean_tpot_ms": r.get("mean_tpot_ms"),
            "mean_itl_ms": r.get("mean_itl_ms"),
            "mean_e2el_ms": r.get("mean_e2el_ms"),
            "output_throughput": r.get("output_throughput"),
            "acceptance_length": r.get("spec_decode_acceptance_length"),
            "acceptance_rate": r.get("spec_decode_acceptance_rate"),
        }
        print(json.dumps(out, ensure_ascii=False), flush=True)
        results.append(out)

    (root / "summary.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY ===")
    for r in results:
        if "error" in r:
            print(r)
            continue
        print(
            f"{r['case']:>28} TTFT={r['mean_ttft_ms']/1000:8.2f}s "
            f"TPOT={r['mean_tpot_ms']:8.2f}ms "
            f"acc={r['acceptance_length'] or 0:.2f} "
            f"rate={r['acceptance_rate'] or 0:.1f}%"
        )


if __name__ == "__main__":
    main()
