#!/usr/bin/env bash
# CI-aligned restart: eager, no MTP, no EP, TP8, block 256 (opencompass harness).
# Usage: bisect_restart_ci_20261203.sh <kernel-commit> [logfile]
set -uo pipefail
COMMIT="${1:?usage: $0 <kernel-commit> [logfile]}"
LOG="$(realpath -m "${2:-/root/workspace/log/bisect_20261203/svc_ci_${COMMIT:0:9}.log}")"
PORT="${PORT:-18005}"

echo "== stopping service"
PIDS=$(ps -eo pid,cmd | awk '/spawn_main|vllm serve|openai.api_server/ && !/awk/ {print $1}')
if [[ -n "$PIDS" ]]; then
  kill $PIDS 2>/dev/null
  for _ in $(seq 60); do
    ps -eo cmd | grep -qE 'spawn_main|vllm serve|openai.api_server' || break
    sleep 2
  done
fi
PIDS=$(ps -eo pid,cmd | awk '/spawn_main|vllm serve|openai.api_server/ && !/awk/ {print $1}')
[[ -n "$PIDS" ]] && { kill -9 $PIDS; sleep 5; }
ss -ltn | grep -q ":$PORT " && { echo "!! port busy"; exit 1; }
echo "== stopped"

cd /root/workspace/DLC_Custom_Kernel
git switch --detach "$COMMIT" >/dev/null || exit 1
echo "== kernel HEAD: $(git log --oneline -1)"
bash build.sh -j 64 > /tmp/kernel_build_last.log 2>&1 || { echo "!! build failed"; tail -30 /tmp/kernel_build_last.log; exit 1; }
echo "== built"

cd /root/workspace/work-docs/glm53flash/vllm-cl/docs/glm5_flash
export PORT MAX_MODEL_LEN=32768 GPU_MEMORY_UTILIZATION=0.90
setsid stdbuf -oL -eL bash start_glm5_flash_vllm_cl.sh \
  --eager --no-enable-prefix-caching --max-num-seqs 16 --max-num-batched-tokens 8192 \
  > "$LOG" 2>&1 < /dev/null &
for i in $(seq 1 300); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  [[ "$code" == "200" ]] && break
  sleep 3
done
[[ "$code" != "200" ]] && { echo "!! health failed"; tail -20 "$LOG"; exit 1; }
echo "== health 200 after ~$((i*3))s"
grep -m1 'GPU KV cache size' "$LOG" || true
