"""Reproduce the 32K long-context MTP acceptance anomaly.

Compares vLLM's synthetic `random` dataset (near-arithmetic token ids) against
fixed real-text 32K prompts at C1/C4 under the same server config.
"""
import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path("/root/workspace/log/mtp_accept_repro_20261127")
VLLM = "/root/workspace/.venv/bin/vllm"
BASE = "http://127.0.0.1:18005"
MODEL = "/data/models/GLM-5.3-Flash-Mix"

CASES = [
    {
        "name": "rand32k_c1",
        "kind": "random",
        "input_len": 32768,
        "conc": 1,
        "seed": 20261110,
    },
    {
        "name": "rand32k_c4",
        "kind": "random",
        "input_len": 32768,
        "conc": 4,
        "seed": 20261114,
    },
    {"name": "real32k_c1", "kind": "custom", "conc": 1, "seed": 20261127},
    {"name": "real32k_c4", "kind": "custom", "conc": 4, "seed": 20261127},
]


def reset_cache():
    subprocess.run(
        ["curl", "-s", "-m", "10", "-X", "POST", f"{BASE}/reset_prefix_cache"],
        check=False,
        stdout=subprocess.DEVNULL,
    )


def run_case(case):
    d = ROOT / case["name"]
    d.mkdir(parents=True, exist_ok=True)
    reset_cache()
    cmd = [
        VLLM, "bench", "serve",
        "--backend", "openai-chat",
        "--base-url", BASE,
        "--endpoint", "/v1/chat/completions",
        "--model", "GLM-5.3-Flash-Mix",
        "--tokenizer", MODEL,
        "--trust-remote-code",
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
    if case["kind"] == "random":
        cmd += [
            "--dataset-name", "random",
            "--random-input-len", str(case["input_len"]),
            "--random-output-len", "512",
        ]
    else:
        cmd += [
            "--dataset-name", "custom",
            "--dataset-path", str(ROOT / "real32k.jsonl"),
            "--custom-output-len", "512",
            "--disable-shuffle",
        ]
    print(f"[RUN] {case['name']}", flush=True)
    t0 = time.time()
    with open(d / "bench.log", "w") as log:
        p = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - t0
    rp = d / "result.json"
    if p.returncode != 0 or not rp.exists():
        return {"case": case["name"], "error": p.returncode, "elapsed_s": elapsed}
    r = json.load(rp.open())
    out = {
        "case": case["name"],
        "kind": case["kind"],
        "concurrency": case["conc"],
        "elapsed_s": elapsed,
        "mean_ttft_ms": r.get("mean_ttft_ms"),
        "mean_tpot_ms": r.get("mean_tpot_ms"),
        "mean_itl_ms": r.get("mean_itl_ms"),
        "mean_e2el_ms": r.get("mean_e2el_ms"),
        "output_throughput": r.get("output_throughput"),
        "total_input_tokens": r.get("total_input_tokens"),
        "total_output_tokens": r.get("total_output_tokens"),
        "acceptance_length": r.get("spec_decode_acceptance_length"),
        "acceptance_rate": r.get("spec_decode_acceptance_rate"),
    }
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    results = [run_case(c) for c in CASES]
    with open(ROOT / "summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== SUMMARY ===")
    for r in results:
        if "error" in r:
            print(r)
        else:
            print(
                f"{r['case']:>12} TTFT={r['mean_ttft_ms']/1000:7.2f}s "
                f"TPOT={r['mean_tpot_ms']:7.2f}ms acc={r['acceptance_length'] or 0:.2f} "
                f"rate={r['acceptance_rate'] or 0:.1f}% tput={r['output_throughput']:.2f}"
            )


if __name__ == "__main__":
    main()
