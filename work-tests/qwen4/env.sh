# Source in a child shell. Point Q at a separate deployment for replays.
export WS=${WS:-/root/workspace}
export Q=${Q:-$WS/data/qwen4-integration}
export Q_MODEL=${Q_MODEL:-/data/models/Qwen4-35B-A3B}
export PATH="$WS/.venv/bin:$PATH" PYTHONPATH="$Q/vllm:$Q/vllm-cl"
export VLLM_PLUGINS=dlc,dlc_patches VLLM_DLC_MODE=legacy VLLM_USE_V2_MODEL_RUNNER=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_MODULES_CACHE="$Q/hf-modules"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 DLC_SKIP_VERSION_CHECK=0 DLC_SYN_USE_SIM=0
export PYTORCH_DLC_ALLOC_CONF=expandable_segments:True VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$Q/cache" VLLM_CONFIG_ROOT="$Q/config"
function qwen_python() { "$WS/.venv/bin/python" -B "$@"; }
function qwen_tests() { qwen_python -m pytest -p no:cacheprovider -o addopts= -q "$@"; }
