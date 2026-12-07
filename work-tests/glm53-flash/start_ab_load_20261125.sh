#!/bin/bash
set -e
cd /root/workspace
export VLLM_PLUGINS=dlc,dlc_patches
export DLC_SKIP_VERSION_CHECK=0
export DLC_SYN_GRAPH_CACHE=1
export DLC_SYN_COPY_ASYNC=O3
export DLC_MTP_DRAFTER_CUDAGRAPH=1
export DLC_MTP_PROPOSER_CUDAGRAPH=1
export VLLM_USE_DLC_COL_MAJOR_MATMUL=1
export DLCCL_ORDERED_BF16_ALLREDUCE=1
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
export VLLM_LOGGING_LEVEL=INFO
export VLLM_SERVER_DEV_MODE=1
exec /root/workspace/.venv/bin/vllm serve /data/models/GLM-5.3-Flash-Mix \
  --served-model-name GLM-5.3-Flash-Mix --language-model-only --dtype bfloat16 \
  --max-model-len 131072 --max-num-batched-tokens 4096 --max-num-seqs 8 \
  --block-size 256 --tensor-parallel-size 8 --gpu-memory-utilization 0.85 \
  --trust-remote-code --port 18005 --enable-prefix-caching \
  --prefix-cache-retention-interval 256 \
  --mamba-prefix-checkpoint-max-per-request 64 --mamba-cache-mode align \
  --async-scheduling \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kernel-config '{"enable_jit_warmup": false}'
