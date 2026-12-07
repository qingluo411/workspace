#!/usr/bin/env bash
# Switch DLC_Custom_Kernel to a commit, rebuild, restart the GLM service.
# Usage: bisect_restart_20261203.sh <kernel-commit> [logfile]
set -uo pipefail

COMMIT="${1:?usage: $0 <kernel-commit> [logfile]}"
LOG="${2:-/root/workspace/log/bisect_20261203/svc_${COMMIT:0:9}.log}"
PORT="${PORT:-18005}"

echo "== stopping service"
PIDS=$(ps -eo pid,cmd | awk '/spawn_main|vllm serve/ && !/awk/ {print $1}')
if [[ -n "$PIDS" ]]; then
  kill $PIDS 2>/dev/null
  for _ in $(seq 60); do
    ps -eo cmd | grep -qE 'spawn_main|vllm serve' || break
    sleep 2
  done
fi
PIDS=$(ps -eo pid,cmd | awk '/spawn_main|vllm serve/ && !/awk/ {print $1}')
if [[ -n "$PIDS" ]]; then
  echo "!! still alive, SIGKILL: $PIDS"; kill -9 $PIDS 2>/dev/null; sleep 5
fi
if ss -ltn | grep -q ":$PORT "; then
  echo "!! port $PORT still bound"; exit 1
fi
echo "== service stopped"

cd /root/workspace/DLC_Custom_Kernel
git switch --detach "$COMMIT" >/dev/null || exit 1
echo "== kernel HEAD: $(git log --oneline -1)"
bash build.sh -j 64 > /tmp/kernel_build_last.log 2>&1 || { echo "!! kernel build failed"; tail -30 /tmp/kernel_build_last.log; exit 1; }
echo "== kernel built"

cd /root/workspace/work-docs/glm53flash/vllm-cl/docs/glm5_flash
export PORT MAX_MODEL_LEN=32768 GPU_MEMORY_UTILIZATION=0.85
setsid stdbuf -oL -eL bash start_glm5_flash_vllm_cl.sh \
  --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --enable-expert-parallel --moe-ep-size 4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  > "$LOG" 2>&1 < /dev/null &
echo "== launcher pid $!, log $LOG"

for i in $(seq 1 300); do
  code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  [[ "$code" == "200" ]] && break
  sleep 3
done
if [[ "$code" != "200" ]]; then echo "!! health never came up (last=$code)"; tail -20 "$LOG"; exit 1; fi
echo "== health 200 after ~$((i*3))s"
grep -m1 'GPU KV cache size' "$LOG" || true
grep -m1 'Application startup complete' "$LOG" || true
