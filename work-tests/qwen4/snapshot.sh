#!/bin/bash
# Export the exact tracked changes and Qwen4 additions using a private index.
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$Q"
out=$(realpath "${1:?snapshot directory}")
test -d "$out" && test ! -e "$out/tree"
base=$(git -C vllm-cl rev-parse HEAD)
[[ $base == de10c4bd10c8b92ccd35659cbc60ff4b1b98597a ]]
printf '%s\n' "$base" > "$out/base"
git -C vllm rev-parse HEAD > "$out/engine"
export GIT_INDEX_FILE="$out/index"
trap 'rm -f "$GIT_INDEX_FILE"' EXIT
git -C vllm-cl read-tree "$base"
if [[ -n ${2:-} ]]; then
    git -C vllm-cl apply --cached --whitespace=error-all "$(realpath "$2")"
else
    git -C vllm-cl add -u
    git -C vllm-cl add vllm_cl/qwen4 vllm_cl/patch/models/patch_qwen4.py tests/test_qwen4.py
fi
git -C vllm-cl diff --cached --binary "$base" > "$out/source.patch"
git -C vllm-cl write-tree > "$out/tree"
