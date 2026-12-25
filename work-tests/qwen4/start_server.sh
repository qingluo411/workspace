#!/usr/bin/env bash
set -euo pipefail

ws=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
runtime="$ws/data/qwen4-runtime"
export PYTHONPATH="$ws/vllm-cl:$ws/vllm:$runtime"
export CUSTOM_KERNEL_PATH=/usr/local/chipltech/synapse/lib
export LD_LIBRARY_PATH="$runtime/torch/lib:$CUSTOM_KERNEL_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DLC_VISIBLE_DEVICES=0,1,2,3 DLC_SYN_USE_SIM=0 DLC_TPU_VERSION=2 DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
# Limit CPU thread contention across the four TP workers.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export VLLM_PLUGINS=dlc,dlc_patches

# Exercise the actual scatter ABI in the simulator before opening any TYD card.
# A mismatched PyTorch can halt a device even with a valid single index.
if ! DLC_SYN_USE_SIM=1 DLC_VISIBLE_DEVICES=0 timeout -k 3s 25s \
    "$ws/.venv/bin/python" "$ws/work-tests/qwen4/check_scatter.py"; then
    echo "DLC scatter preflight failed. Check the PyTorch wheel and libcustom_dlc_perf_lib.so." >&2
    exit 1
fi

export VLLM_DLC_MODE=legacy
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# 只有融合算子相关控制变量保留
export QWEN4_FUSION_MODE=reference

exec "$ws/.venv/bin/vllm" serve /data/models/Qwen4-35B-A3B \
  --served-model-name Qwen4-35B-A3B \
  --host 127.0.0.1 \
  --port 19926 \
  --tensor-parallel-size 4 \
  --dtype bfloat16 \
  --max-model-len 67584 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 4 \
  --block-size 256 \
  --mamba-ssm-cache-dtype bfloat16 \
  --mamba-cache-mode align \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --gpu-memory-utilization 0.9 \
  --trust-remote-code \
  --chat-template-content-format string \
  --kernel-config '{"enable_jit_warmup":false}' \
  --async-scheduling \
  --enable-expert-parallel \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"disable_padded_drafter_batch":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,12,16],"custom_ops":["none"]}' \
  "$@"
