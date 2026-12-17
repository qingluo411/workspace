#!/bin/bash
# Run one suite against a private Qwen4 wheel. Keep device cases out of the CPU batch.
set -euo pipefail
tools=$(realpath "$(dirname "$0")")
source "$tools/env.sh"
wheel=$(realpath "${1:?wheel directory}")
mode=${2:-cpu}
cd "$Q"
"$WS/.venv/bin/python" -B "$tools/verify_wheel.py" "$wheel"
[[ $(git -C vllm rev-parse HEAD) == "$(cat "$wheel/engine")" ]]
[[ $(git -C vllm-cl rev-parse HEAD) == "$(cat "$wheel/base")" ]]
export PYTHONPATH="$Q/vllm:$wheel/unpacked:$tools"
shared=(vllm-cl/tests/test_{patch_eagle_graph,kv_cache_capacity}.py)
excluded='test_dlc_zeroer_selected_blocks_only_on_device or test_dcp_local_seq_lens_is_dlc_graph_capturable'
case $mode in
  cpu)
    qwen_tests "${shared[@]}" vllm-cl/tests/test_{qwen4,drafter_dummy_cudagraph,eagle_dcp_metadata,hybrid_mtp_suffix,hybrid_mtp_suffix_config,mtp_input_ids}.py \
        "$tools"/test_{acceptance,step_verifier,sparse_replay,performance,media_http,native_chat}.py -k "not ($excluded)"
    ;;
  device)
    card=${3:?TYD device number}
    [[ $card =~ ^[0-7]$ ]] || exit 2
    smi=$(cltech_smi)
    printf '%s\n' "$smi"
    grep -F "TPU[$card]" <<<"$smi" | grep -q '/0.00 MB' || { echo "card $card unavailable"; exit 2; }
    ss -ltn
    ps -eo pid,comm | grep -E 'EngineCore|Worker|vllm' || true
    export DLC_VISIBLE_DEVICES="$card" VLLM_DLC_ZEROER_DEVICE_TEST=1
    timeout -k 15 240 "$WS/.venv/bin/python" -B -m pytest -p no:cacheprovider -o addopts= -q \
        "${shared[@]}" vllm-cl/tests/test_fused_graph_composition.py \
        -k "$excluded or test_capture_and_replay_composed_model_and_strategy or test_mtp_capture_hook_restores_ordinary_capture"
    ;;
  *) echo 'expected cpu or device' >&2; exit 2 ;;
esac
