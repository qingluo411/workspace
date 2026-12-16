#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$Q"
run="$Q/runs/${1:?unique run name}"
shift
mkdir "$run"
export OMP_NUM_THREADS=4 DLCCL_ALGO=Ring DLC_SYN_COPY_ASYNC=O3
printf '%q ' "$@" > "$run/args"
cltech_smi > "$run/smi"
if [[ $(grep 'Free/Used' "$run/smi" | head -4 | grep -c '/0.00 MB') != 4 ]]; then echo 'cards unavailable'; exit 2; fi
ss -ltn > "$run/ports"
git -C vllm-cl diff HEAD > "$run/tracked.patch"
cp -r vllm-cl/vllm_cl/qwen4 "$run/"
exec timeout -k 45 1200 "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/smoke.py" "$run" "$@" >"$run/log" 2>&1
