#!/bin/bash
# Build in a fresh directory. No shared build, editable import or install is changed.
set -euo pipefail
tools=$(realpath "$(dirname "$0")")
source "$tools/../env.sh"
export LLVM_PATH="$WS/LLVM" DLC_TPU_VERSION=2
root=$(realpath -m "${1:?new output directory}")
mkdir "$root"
cd "$root"
mkdir src binding
rev=e810ad0bd5293afe02acdff7f4e450e975e6ce7c
printf '%s\n' "$rev" >kernel-base
git -C "$WS/DLC_Custom_Kernel" archive "$rev" | tar -xf - -C src
cp "$tools/qwen4_hc_norm.cpp" src/dlc_kernels/vllm/
mode=${2:-hc}
targets=(dlc_src/qwen4_hc_norm_dlc.o)
binding=qwen4_hc
options=()
if [[ $mode == mix || $mode == inject ]]; then
  cp "$tools/qwen4_hc_mix.cpp" src/dlc_kernels/vllm/
  targets+=(dlc_src/qwen4_hc_mix_dlc.o)
  binding=qwen4_hc_mix
  options+=(--mix)
  if [[ $mode == inject ]]; then
    cp "$tools/qwen4_hc_inject.cpp" src/dlc_kernels/vllm/
    targets+=(dlc_src/qwen4_hc_inject_dlc.o)
    binding=qwen4_hc_inject
    options+=(--inject)
  fi
fi
if [[ $mode == perf || $mode == mix || $mode == inject ]]; then
  for patch in padding fixed; do
    cp "$tools/../patches/m5-moe-$patch.patch" .
    patch --batch --fuzz=0 -p1 -d src < "m5-moe-$patch.patch"
  done
  targets+=(dlc_src/vllm_fused_moe_bf16_index_shuffle_dlc.o)
elif [[ $mode != hc ]]; then
  echo "Expected hc, perf, mix or inject mode" >&2
  exit 2
fi
cmake -S src -B build -G Ninja -DBUILD_TARGET=LIB -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/prefix" >cmake.log 2>&1
ninja -C build -j2 "${targets[@]}" >kernel.log 2>&1
python -B "$tools/link_kernel.py" build "$WS/DLC_Custom_Kernel/build" "$mode" | tee link.log
python -B "$tools/build_binding.py" binding "$binding" >binding.log 2>&1
sha256sum build/dlc_src/libcustom_dlc_perf_lib.so binding/qwen4_hc.so kernel-base src/dlc_kernels/vllm/qwen4_hc_*.cpp >SHA256SUMS
export CUSTOM_KERNEL_PATH="$root/build/dlc_src"
export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
DLC_SYN_USE_SIM=1 DLC_VISIBLE_DEVICES=0 timeout -k 8 300 python -Bu "$tools/check_hc.py" . --sim "${options[@]}" >sim-hc.log 2>&1
if grep -Eq 'ERROR:|FATAL:' sim-hc.log; then exit 1; fi
sha256sum sim-hc.json sim-hc.log >>SHA256SUMS
if [[ $mode == perf || $mode == mix || $mode == inject ]]; then
  DLC_SYN_USE_SIM=1 DLC_VISIBLE_DEVICES=0 timeout -k 8 300 python -Bu "$tools/check_fixed_moe.py" \
    "$CUSTOM_KERNEL_PATH/libcustom_dlc_perf_lib.so" sim.json --rows 1 --fixed >sim.log 2>&1
  if grep -Eq 'ERROR:|FATAL:' sim.log; then exit 1; fi
  sha256sum sim.json sim.log m5-moe-*.patch src/dlc_kernels/moe/vllm_fused_moe{,_index_shuffle_impl}.hpp >>SHA256SUMS
fi
sha256sum -c SHA256SUMS
