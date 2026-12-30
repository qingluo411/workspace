#!/bin/bash
# Private library. The installed target and component worktrees are untouched.
set -euo pipefail
tools=$(realpath "$(dirname "$0")")
source "$tools/../env.sh"
export LLVM_PATH="$WS/LLVM" DLC_TPU_VERSION=2
root=$(realpath -m "${1:?new output folder}")
mkdir "$root"
cd "$root"
mkdir src
rev=e810ad0bd5293afe02acdff7f4e450e975e6ce7c
echo "$rev" >kernel-base
git -C "$WS/DLC_Custom_Kernel" archive "$rev" | tar -xf - -C src
mode=${2:-fixed}
case $mode in
  fixed) changes=(padding fixed) ;;
  activation) changes=(padding activation) ;;
  activation-fixed) changes=(padding fixed activation) ;;
  padding) changes=(padding) ;;
  partition) changes=(fixed) ;;
  *) echo "unknown build: $mode" >&2; exit 2 ;;
esac
for change in "${changes[@]}"; do
  cp "$tools/../patches/m5-moe-$change.patch" .
  patch --batch --fuzz=0 -d src -p1 < "m5-moe-$change.patch"
done
echo "$mode" > mode
cmake -S src -B build -G Ninja -DBUILD_TARGET=LIB -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/prefix" >cmake.log 2>&1
ninja -C build -j2 dlc_src/vllm_fused_moe_bf16_index_shuffle_dlc.o >kernel.log 2>&1
python -B "$tools/link_kernel.py" build "$WS/DLC_Custom_Kernel/build" fixed-moe | tee link.log
sha256sum build/dlc_src/libcustom_dlc_perf_lib.so kernel-base mode m5-moe-*.patch src/dlc_kernels/moe/vllm_fused_moe{,_index_shuffle_impl}.hpp >SHA256SUMS
export CUSTOM_KERNEL_PATH="$root/build/dlc_src"
export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
DLC_SYN_USE_SIM=1 DLC_VISIBLE_DEVICES=0 timeout -k 8 300 python -Bu "$tools/check_fixed_moe.py" \
  "$CUSTOM_KERNEL_PATH/libcustom_dlc_perf_lib.so" sim.json --rows 1 >sim.log 2>&1
test -s sim.json && test -s sim.log || exit 1
if grep -E 'ERROR:|FATAL:' sim.log; then
  echo 'CLsim diagnostics failed. Do not load this build on hardware.' >&2
  exit 1
fi
sha256sum sim.json sim.log >>SHA256SUMS
tail -1 sim.log
