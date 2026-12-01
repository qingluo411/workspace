"""Service-level repro: W4A16 MoE HBM reduce device hang (2026-12-01).

Same-seed random prompts warm the prefix cache in C1/C2; the following C4 run
then starts with a mixed batch (3 decode + one 268-token chunked prefill, MoE
num_tokens=271). With the lanta_fix_8535 kernel that forces the HBM
gather/reduce route, the device wedges: peek_stuck.sh shows
``custom_vllm_fused_moe_w4a16_col_major_g128_align shape=[4096, 271]`` with the
cores ``Halted`` and the DMA queues drained, while the host blocks forever in
the async output D2H (``current_task_num`` > 0). The bench then fails after the
300 s engine RPC timeout.

See work-docs/glm53flash/GLM-5.3-Flash_MoE_W4A16_HBM_reduce挂死_2026-12-01.md.

Usage:
  python repro_moe_w4a16_hang_20261201.py [--base-url URL] [--rounds N]

Prerequisite: the service is already running (see the doc's start command).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

VLLM = "/root/workspace/.venv/bin/vllm"
MODEL = "/data/models/GLM-5.3-Flash-Mix"
SEED = 11


def run_case(base, out_root, conc):
    d = out_root / f"c{conc}"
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
        "--random-input-len", "2048",
        "--random-output-len", "128",
        "--num-prompts", str(conc),
        "--max-concurrency", str(conc),
        "--ignore-eos",
        "--temperature", "0",
        "--seed", str(SEED),
        "--ready-check-timeout-sec", "0",
        "--disable-tqdm",
        "--save-result",
        "--result-dir", str(d),
        "--result-filename", "result.json",
    ]
    with open(d / "bench.log", "w") as log:
        subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT)
    rp = d / "result.json"
    if not rp.exists():
        return {"conc": conc, "error": "no result"}
    r = json.load(rp.open())
    return {
        "conc": conc,
        "completed": r.get("completed"),
        "failed": r.get("failed"),
        "ttft_ms": round(r.get("mean_ttft_ms") or 0, 1),
        "tpot_ms": round(r.get("mean_tpot_ms") or 0, 1),
        "duration_s": round(r.get("duration") or 0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18005")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default="/root/workspace/log/moe8535_repro")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out)
    rows = []
    for rd in range(1, args.rounds + 1):
        for conc in (1, 2, 4):
            row = run_case(args.base_url, out_root / f"round{rd}", conc)
            row["round"] = rd
            rows.append(row)
            print(row, flush=True)
    bad = [r for r in rows if r.get("failed")]
    print("hangs:", bad if bad else "none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
