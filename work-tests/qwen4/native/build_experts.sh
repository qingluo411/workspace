#!/bin/bash
# Extra private entries, all original kernel images verified unchanged.
set -euo pipefail
tools=$(realpath "$(dirname "$0")")
source "$tools/../env.sh"
export LLVM_PATH="$WS/LLVM" DLC_TPU_VERSION=2
root=$(realpath -m "${1:?fresh build directory}")
mkdir "$root"
cd "$root"
mkdir src binding
rev=e810ad0bd5293afe02acdff7f4e450e975e6ce7c
printf '%s\n' "$rev" >kernel-base
git -C "$WS/DLC_Custom_Kernel" archive "$rev" | tar -xf - -C src
for change in padding activation parts; do
  cp "$tools/../patches/m5-moe-$change.patch" .
  patch --batch --fuzz=0 -d src -p1 <"m5-moe-$change.patch"
done
cp "$tools/qwen4_parts.cpp" src/dlc_kernels/moe/
cp "$tools"/qwen4_{finish,gdn128,ties}.cpp "$tools/qwen4_select.h" src/dlc_kernels/vllm/
cmake -S src -B build -G Ninja -DBUILD_TARGET=LIB -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/prefix" >cmake.log 2>&1
ninja -C build -j3 dlc_src/qwen4_{parts,finish,gdn128,ties}_dlc.o >kernel.log 2>&1
python -B "$tools/link_kernel.py" build "$WS/DLC_Custom_Kernel/build" experts |tee link.log
python -B "$tools/build_binding.py" binding qwen4_experts >binding.log 2>&1
python -B "$tools/build_binding.py" binding >>binding.log 2>&1
sha256sum build/dlc_src/libcustom_dlc_perf_lib.so binding/qwen4_{experts,gdn}.so kernel-base m5-*.patch \
  src/dlc_kernels/moe/{qwen4_parts.cpp,vllm_fused_moe.hpp,vllm_fused_moe_index_shuffle_impl.hpp} \
  src/dlc_kernels/vllm/qwen4_{finish,gdn128,ties}.cpp src/dlc_kernels/vllm/qwen4_select.h >SHA256SUMS
export CUSTOM_KERNEL_PATH="$root/build/dlc_src"
export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
export DLC_SYN_USE_SIM=1 DLC_VISIBLE_DEVICES=0
timeout -k 8 300 python -Bu "$tools/check_gdn.py" . --sim >sim.log 2>&1
timeout -k 8 600 python -Bu "$tools/check_experts.py" . sim.json --sim >>sim.log 2>&1
test -s sim.json
if grep -E 'ERROR:|FATAL:|assertion failed' sim.log; then exit 1; fi
sha256sum sim.json sim.log >>SHA256SUMS
tail -2 sim.log
