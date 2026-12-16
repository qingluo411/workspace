#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$Q"
if [[ -n ${Q_WHEEL:-} ]]; then
  export Q_WHEEL=$(realpath "$Q_WHEEL")
  [[ -d "$Q_WHEEL/unpacked/vllm_cl" && -f "$Q_WHEEL/SHA256SUMS" ]]
  (cd "$Q_WHEEL" && sha256sum -c SHA256SUMS)
  [[ $(git -C "$Q/vllm" rev-parse HEAD) == "$(cat "$Q_WHEEL/engine")" ]]
  export PYTHONPATH="$Q/vllm:$Q_WHEEL/unpacked"
fi
run="$Q/runs/${1:?unique run name}"
shift
if [[ ${Q_TRACE:-0} == 1 ]]; then export QWEN4_TRACE_DIR="$run/layers" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; fi
mkdir "$run"
if [[ ${Q_FORCED:-0} == 1 ]]; then
  export Q_FORCED_DIR="$run/scores" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"
  mkdir "$Q_FORCED_DIR"
fi
if [[ ${Q_TILES:-0} == 1 ]]; then export QWEN4_TILES="$run/tiles" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; fi
if [[ ${Q_AUDIT:-0} == 1 ]]; then export QWEN4_AUDIT="$run/audit" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; mkdir "$QWEN4_AUDIT"; fi
if [[ ${Q_LOGITS:-0} == 1 ]]; then export QWEN4_LOGITS_DIR="$run/logits"; mkdir "$QWEN4_LOGITS_DIR"; fi
export OMP_NUM_THREADS=4 DLCCL_ALGO=Ring DLC_SYN_COPY_ASYNC=O3
printf '%q ' "$@" > "$run/args"
env | grep -E '^(QWEN4_|Q_[A-Z0-9_]+=|VLLM_ENABLE_V1_MULTIPROCESSING=|VLLM_USE_|DLCCL_|DLC_SYN_|DLC_SKIP_|OMP_NUM_THREADS=|Q_MODEL=|PYTHONPATH=)' | sort > "$run/env"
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
if [[ -n ${Q_WHEEL:-} ]]; then
  cp "$Q_WHEEL"/{tree,base,engine,source.patch,SHA256SUMS} "$run/"
else
  bash "$WS/work-tests/qwen4/snapshot.sh" "$run"
fi
if [[ ${Q_API:-0} == 1 ]]; then exec "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/server.py" "$run" >"$run/log" 2>&1; fi
exec timeout -k 45 "${Q_TIMEOUT:-1200}" "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/smoke.py" "$run" "$@" >"$run/log" 2>&1
