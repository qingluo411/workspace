#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$Q"
run="$Q/runs/${1:?unique run name}"
shift
if [[ ${Q_TRACE:-0} == 1 ]]; then export QWEN4_TRACE_DIR="$run/layers" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; fi
mkdir "$run"
export OMP_NUM_THREADS=4 DLCCL_ALGO=Ring DLC_SYN_COPY_ASYNC=O3
printf '%q ' "$@" > "$run/args"
env | grep -E '^(QWEN4_|Q_SUITE=|VLLM_USE_|DLCCL_|DLC_SYN_|DLC_SKIP_|OMP_NUM_THREADS=|Q_MODEL=|PYTHONPATH=)' | sort > "$run/env"
cltech_smi > "$run/smi"
export DLC_VISIBLE_DEVICES=${DLC_VISIBLE_DEVICES:-0,1,2,3}
IFS=',' read -ra cards <<< "$DLC_VISIBLE_DEVICES"
[[ ${#cards[@]} == 4 || ${#cards[@]} == 8 ]] || exit 2
for card in "${cards[@]}"; do
  grep -F "TPU[$card]" "$run/smi" | grep -q '/0.00 MB' || { echo "card $card unavailable"; exit 2; }
done
printf '%s\n' "$DLC_VISIBLE_DEVICES" > "$run/devices"
ps -eo pid,comm | grep -E 'EngineCore|Worker|vllm' > "$run/processes" || true
ss -ltn > "$run/ports"
(
  export GIT_INDEX_FILE="$run/index"
  git -C vllm-cl read-tree HEAD
  git -C vllm-cl add -u
  git -C vllm-cl add vllm_cl/qwen4 vllm_cl/patch/models/patch_qwen4.py
  git -C vllm-cl diff --cached --binary HEAD > "$run/source.patch"
  git -C vllm-cl write-tree > "$run/tree"
  rm "$run/index"
)
cp -r vllm-cl/vllm_cl/qwen4 "$run/"
exec timeout -k 45 1200 "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/smoke.py" "$run" "$@" >"$run/log" 2>&1
