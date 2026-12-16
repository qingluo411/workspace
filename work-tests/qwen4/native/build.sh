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
cp "$tools/qwen4_gdn128.cpp" src/dlc_kernels/vllm/
cmake -S src -B build -G Ninja -DBUILD_TARGET=LIB -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/prefix" >cmake.log 2>&1
ninja -C build -j2 dlc_src/qwen4_gdn128_dlc.o >kernel.log 2>&1
python -B "$tools/link_kernel.py" build "$WS/DLC_Custom_Kernel/build" | tee link.log
python -B "$tools/build_binding.py" binding >binding.log 2>&1
sha256sum build/dlc_src/libcustom_dlc_perf_lib.so binding/qwen4_gdn.so kernel-base src/dlc_kernels/vllm/qwen4_gdn128.cpp >SHA256SUMS
export CUSTOM_KERNEL_PATH="$root/build/dlc_src"
export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
DLC_SYN_USE_SIM=1 DLC_VISIBLE_DEVICES=0 timeout -k 8 220 python -Bu "$tools/check_gdn.py" . --sim >sim.log 2>&1
tail -n 1 sim.log
