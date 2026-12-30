#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -n ${Q_SOURCE_PATCH:-} ]]; then
  [[ -z ${Q_WHEEL:-} && ${Q_SNAPSHOT:-0} == 1 ]] || { echo 'Source replay needs Q_SNAPSHOT=1 without a wheel'; exit 2; }
  export Q_SOURCE_PATCH=$(realpath "$Q_SOURCE_PATCH")
fi
cd "$Q"
if [[ -n ${Q_WHEEL:-} ]]; then
  export Q_WHEEL=$(realpath "$Q_WHEEL")
  [[ -d "$Q_WHEEL/unpacked/vllm_cl" && -f "$Q_WHEEL/SHA256SUMS" ]]
  "$WS/.venv/bin/python" -B "$WS/work-tests/qwen4/verify_wheel.py" "$Q_WHEEL"
  [[ $(git -C "$Q/vllm" rev-parse HEAD) == "$(cat "$Q_WHEEL/engine")" ]]
  export PYTHONPATH="$Q/vllm:$Q_WHEEL/unpacked"
fi
run="$Q/runs/${1:?unique run name}"
shift
if [[ -n ${Q_M5_STUDY:-} ]]; then
  [[ -z ${Q_WHEEL:-} && ${Q_FORCED:-0} == 1 && ${Q_WIDTH:-4} == 4 && -z ${Q_GRAPH:-} && -z ${Q_MTP:-} && -z ${Q_ASYNC:-} && ${Q_ROUTE_REPLAY:-0} == 0 && -z ${Q_CONTROL:-} && -z ${Q_API:-} && -z ${Q_MEDIA:-} ]] || { echo 'M5 study requires a clean TP4 synchronous forced source run'; exit 2; }
  for arg in "$@"; do
    case "$arg" in
      --indices*|--cases*|--prefix*|--suite*) echo 'M5 study requires all 64 prompts in reference order'; exit 2 ;;
    esac
  done
  case "$Q_M5_STUDY" in
    candidate|trace) unset Q_M5_REF ;;
    route|gate|scores|qsa|both|tie|cross) test -s "${Q_M5_REF:?missing reference}/plan.json" ;;
    *) echo "Unknown study $Q_M5_STUDY"; exit 2 ;;
  esac
fi
if [[ ${Q_REPLAY_SCHEDULER:-0} == 1 ]]; then export PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; fi
if [[ -n ${Q_M5_ALIGNMENT:-} ]]; then
  export PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"
fi
if [[ ${Q_TRACE:-0} == 1 ]]; then export QWEN4_TRACE_DIR="$run/layers" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; fi
mkdir "$run"
if [[ ${Q_M5_OBSERVE:-0} == 1 ]]; then
  [[ ${Q_M5_STUDY:-} == candidate && ,${Q_M5_FLAGS:-}, == *,parts,* ]] || { echo 'Observe independent partial-output candidates only'; exit 2; }
  mkdir "$run/observed"
fi
if [[ -n ${Q_M5_ALIGNMENT:-} ]]; then
  cp "$WS/work-tests/qwen4/"{m5_chunks,replay_scheduler,smoke}.py "$run/"
  (cd "$run" && sha256sum m5_chunks.py replay_scheduler.py smoke.py > alignment.sha256)
fi
if [[ ${Q_FORCED:-0} == 1 ]]; then
  export Q_FORCED_DIR="$run/scores" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"
  mkdir "$Q_FORCED_DIR"
fi
if [[ ${Q_MOE_TRACE:-0} == 1 ]]; then
  export Q_MOE_DIR="$run/moe" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"
  mkdir "$Q_MOE_DIR"
fi
if [[ ${Q_ROLLBACK_TRACE:-0} == 1 ]]; then
  export Q_ROLLBACK_DIR="$run/rollback" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"
  mkdir "$Q_ROLLBACK_DIR"
fi
if [[ ${Q_MARGIN_TRACE:-0} == 1 ]]; then
  export Q_TRACE_BINDING="${Q_TRACE_BINDING:-$Q/diagnostics/qwen4_diagnostic.so}"
  sha256sum "$Q_TRACE_BINDING" > "$run/trace-binding.sha256"
fi
if [[ ${Q_TILES:-0} == 1 ]]; then export QWEN4_TILES="$run/tiles" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; fi
if [[ ${Q_AUDIT:-0} == 1 ]]; then export QWEN4_AUDIT="$run/audit" PYTHONPATH="$PYTHONPATH:$WS/work-tests/qwen4"; mkdir "$QWEN4_AUDIT"; fi
if [[ ${Q_LOGITS:-0} == 1 ]]; then export QWEN4_LOGITS_DIR="$run/logits"; mkdir "$QWEN4_LOGITS_DIR"; fi
if [[ ${Q_SPARSE_REPLAY:-0} == 1 ]]; then
  [[ ${Q_GRAPH:-0} == 1 ]] || { echo 'Sparse graph requires decode graph'; exit 2; }
  export QWEN4_SPARSE_GRAPH=1
fi
if [[ -n ${Q_NATIVE_MOE:-}${Q_NATIVE_HC:-}${Q_NATIVE_PERF:-} ]]; then
  libs=0
  for path in "${Q_NATIVE_HC:-}" "${Q_NATIVE_MOE:-}" "${Q_NATIVE_PERF:-}"; do
    if [[ -n $path ]]; then native=$(realpath "$path"); libs=$((libs+1)); fi
  done
  [[ $libs == 1 && -z ${Q_NATIVE_GDN:-} && -z ${Q_M5_STUDY:-} ]] || { echo 'Choose one kernel library per process'; exit 2; }
  (cd "$native" && sha256sum -c SHA256SUMS)
  mode=hc
  if [[ -n ${Q_NATIVE_MOE:-}${Q_NATIVE_PERF:-} ]]; then
    [[ ${QWEN4_BATCH_SHARED:-0} != 1 ]] || { echo 'Fixed MoE already batches the entire expert layer'; exit 2; }
    (cd "$native" && test -s sim.json && test -s sim.log && ! grep -qE 'ERROR:|FATAL:' sim.log)
    export QWEN4_FIXED_MOE=1
    mode=moe
  fi
  if [[ -n ${Q_NATIVE_HC:-}${Q_NATIVE_PERF:-} ]]; then
    hc_log=sim-hc.log
    if [[ -n ${Q_NATIVE_HC:-} && ! -f $native/$hc_log ]]; then hc_log=sim.log; fi
    (cd "$native" && test -s binding/qwen4_hc.so && test -s sim-hc.json && test -s "$hc_log" && ! grep -qE 'ERROR:|FATAL:' "$hc_log")
    export QWEN4_HC_BINDING="$native/binding/qwen4_hc.so"
  fi
  if [[ -n ${Q_NATIVE_PERF:-} ]]; then mode=perf; fi
  if [[ ${QWEN4_HC_MIX_LIMIT:-0} != 0 ]]; then
    [[ $mode == perf ]] && grep -q 'qwen4_hc_mix.cpp$' "$native/SHA256SUMS" && grep -q '"mix_relative"' "$native/sim-hc.json" || { echo 'HC mix needs a verified mix library'; exit 2; }
  fi
  if [[ ${QWEN4_HC_INJECT_LIMIT:-0} != 0 ]]; then
    [[ $mode == perf ]] && grep -q 'qwen4_hc_inject.cpp$' "$native/SHA256SUMS" && grep -q '"inject_relative"' "$native/sim-hc.json" || { echo 'HC injection needs a verified injection library'; exit 2; }
  fi
  export CUSTOM_KERNEL_PATH="$native/build/dlc_src"
  export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
  cp "$native/SHA256SUMS" "$run/$mode.sha256"
fi
export OMP_NUM_THREADS=4 DLCCL_ALGO=Ring DLC_SYN_COPY_ASYNC=O3
printf '%q ' "$@" > "$run/args"
env | grep -E '^(CUSTOM_KERNEL_PATH=|LD_LIBRARY_PATH=|QWEN4_|Q_[A-Z0-9_]+=|VLLM_ENABLE_V1_MULTIPROCESSING=|VLLM_USE_|DLCCL_|DLC_SYN_|DLC_SKIP_|OMP_NUM_THREADS=|Q_MODEL=|PYTHONPATH=)' | sort > "$run/env"
cltech_smi > "$run/smi"
export DLC_VISIBLE_DEVICES=${DLC_VISIBLE_DEVICES:-0,1,2,3}
IFS=',' read -ra cards <<< "$DLC_VISIBLE_DEVICES"
[[ ${#cards[@]} == 4 || ${#cards[@]} == 8 ]] || exit 2
for card in "${cards[@]}"; do
  grep -F "TPU[$card]" "$run/smi" | grep -q '/0.00 MB' || { echo "card $card unavailable"; exit 2; }
done
printf '%s\n' "$DLC_VISIBLE_DEVICES" > "$run/devices"
ps -eo pid,comm | grep -E 'EngineCore|Worker|vllm' > "$run/processes" || true
ss -ltn > "$run/ports"
if [[ -n ${Q_WHEEL:-} ]]; then
  cp "$Q_WHEEL"/{tree,base,engine,source.patch,SHA256SUMS} "$run/"
else
  bash "$WS/work-tests/qwen4/snapshot.sh" "$run" "${Q_SOURCE_PATCH:-}"
  if [[ ${Q_SNAPSHOT:-0} == 1 ]]; then
    source_root="$run/source"
    mkdir "$run/source"
    git -C "$Q/vllm-cl" archive "$(cat "$run/tree")" vllm_cl | tar -xf - -C "$run/source"
    cp "$Q/vllm-cl/vllm_cl/"{_version.py,vllm_cl_C*.so} "$run/source/vllm_cl/"
    sha256sum "$run/source/vllm_cl/"{_version.py,vllm_cl_C*.so} > "$run/native.sha256"
    export PYTHONPATH="$run/source:$PYTHONPATH"
    printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "$run/env"
  fi
fi
if [[ ${Q_TRACE:-0}${Q_TILES:-0}${Q_AUDIT:-0}${Q_LOGITS:-0}${Q_STEP_TRACE:-0}${Q_MARGIN_TRACE:-0}${Q_ROUTE_REPLAY:-0}${Q_ROLLBACK_TRACE:-0}${Q_MOE_TRACE:-0} != 000000000 ]]; then
  # Private copy only. Never change the source or a verified wheel in place.
  [[ -z ${Q_WHEEL:-} ]] || { echo 'Use source mode for diagnostic overlays'; exit 2; }
  mkdir "$run/instrumented"
  cp -r "${source_root:-$Q/vllm-cl}/vllm_cl" "$run/instrumented/"
  cp "$WS/work-tests/qwen4/patches/diagnostics.patch" "$run/"
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/diagnostics.patch"
  export PYTHONPATH="$run/instrumented:$PYTHONPATH"
  printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "$run/env"
fi
if [[ ${Q_MTP_STEP:-0} == 1 ]]; then
  [[ -z ${Q_WHEEL:-} && -n ${Q_MTP:-} && -z ${Q_NATIVE_GDN:-} ]] || { echo 'Use a source MTP run for the sequential verifier'; exit 2; }
  if [[ ! -d $run/instrumented ]]; then
    mkdir "$run/instrumented"
    cp -r "${source_root:-$Q/vllm-cl}/vllm_cl" "$run/instrumented/"
    export PYTHONPATH="$run/instrumented:$PYTHONPATH"
    printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "$run/env"
  fi
  cp "$WS/work-tests/qwen4/patches/mtp-step.patch" "$run/"
  cp "$WS/work-tests/qwen4/step_verifier.py" "$run/instrumented/vllm_cl/qwen4/"
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/mtp-step.patch"
  sha256sum "$run/instrumented/vllm_cl/qwen4/"{model,ple,step_verifier}.py "$run/mtp-step.patch" > "$run/verifier.sha256"
fi
if [[ ${Q_AUDIT_STEP:-0} == 1 ]]; then
  [[ ${Q_MTP_STEP:-0} == 1 ]] || { echo 'Verifier audit requires Q_MTP_STEP=1'; exit 2; }
  export Q_STEP_AUDIT="$run/audit-step"
  mkdir "$Q_STEP_AUDIT"
  cp "$WS/work-tests/qwen4/patches/step-audit.patch" "$run/"
  cp "$WS/work-tests/qwen4/step_audit.py" "$run/instrumented/vllm_cl/qwen4/"
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/step-audit.patch"
  sha256sum "$run/instrumented/vllm_cl/qwen4/"{step_verifier,step_audit}.py "$run/step-audit.patch" > "$run/step-audit.sha256"
fi
if [[ -n ${Q_NATIVE_GDN:-} ]]; then
  [[ -z ${Q_WHEEL:-} && ! -d $run/instrumented ]] || { echo 'Use a fresh source run for native GDN'; exit 2; }
  export Q_NATIVE_GDN=$(realpath "$Q_NATIVE_GDN")
  (cd "$Q_NATIVE_GDN" && sha256sum -c SHA256SUMS && grep -q '^PASS 3 ' sim.log)
  export CUSTOM_KERNEL_PATH="$Q_NATIVE_GDN/build/dlc_src"
  export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
  mkdir "$run/instrumented"
  cp -r "${source_root:-$Q/vllm-cl}/vllm_cl" "$run/instrumented/"
  cp "$Q_NATIVE_GDN/SHA256SUMS" "$run/native.sha256"
  cp "$WS/work-tests/qwen4/patches/fp32-gdn.patch" "$run/"
  cp "$WS/work-tests/qwen4/native/precision.py" "$run/instrumented/vllm_cl/qwen4/"
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/fp32-gdn.patch"
  export PYTHONPATH="$run/instrumented:$PYTHONPATH"
  printf 'PYTHONPATH=%s\nCUSTOM_KERNEL_PATH=%s\nLD_LIBRARY_PATH=%s\n' "$PYTHONPATH" "$CUSTOM_KERNEL_PATH" "$LD_LIBRARY_PATH" >> "$run/env"
  sha256sum "$run/instrumented/vllm_cl/qwen4/"{text,precision}.py "$run/fp32-gdn.patch" > "$run/overlay.sha256"
fi
if [[ ${Q_FULL_PROJECTION:-0} == 1 ]]; then
  [[ -z ${Q_WHEEL:-} && ${Q_MTP_STEP:-0} == 0 ]] || { echo 'Use source without MTP to test replicated projections'; exit 2; }
  if [[ ! -d $run/instrumented ]]; then
    mkdir "$run/instrumented"
    cp -r "${source_root:-$Q/vllm-cl}/vllm_cl" "$run/instrumented/"
    export PYTHONPATH="$run/instrumented:$PYTHONPATH"
    printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "$run/env"
  fi
  cp "$WS/work-tests/qwen4/patches/full-projection.patch" "$run/"
  cp "$WS/work-tests/qwen4/full_projection.py" "$run/instrumented/vllm_cl/qwen4/"
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/full-projection.patch"
  sha256sum "$run/instrumented/vllm_cl/qwen4/"{text,full_projection}.py "$run/full-projection.patch" > "$run/projection.sha256"
fi
if [[ ${Q_STRICT_ROWS:-0} == 1 ]]; then
  [[ -z ${Q_WHEEL:-} && ! -d $run/instrumented && ${Q_REPLAY_SCHEDULER:-0} == 1 && -z ${Q_GRAPH:-} && -z ${Q_MTP:-} && -z ${Q_MEDIA:-} && -z ${Q_ASYNC:-} ]] || { echo 'Use the isolated replay schedule in eager source mode'; exit 2; }
  mkdir "$run/instrumented"
  cp -r "${source_root:-$Q/vllm-cl}/vllm_cl" "$run/instrumented/"
  export PYTHONPATH="$run/instrumented:$PYTHONPATH"
  printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "$run/env"
  cp "$WS/work-tests/qwen4/patches/strict-rows.patch" "$run/"
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/strict-rows.patch"
  cp "$WS/work-tests/qwen4/replay_scheduler.py" "$run/instrumented/"
  sha256sum "$run/instrumented/vllm_cl/qwen4/"{model,batch}.py "$run/strict-rows.patch" "$run/instrumented/replay_scheduler.py" > "$run/strict-rows.sha256"
fi
if [[ -n ${Q_M5_KERNEL:-} ]]; then
  [[ -z ${Q_NATIVE_GDN:-} && -n ${Q_M5_STUDY:-} ]] || { echo 'Use one private kernel build at a time'; exit 2; }
  export Q_M5_KERNEL=$(realpath "$Q_M5_KERNEL")
  (cd "$Q_M5_KERNEL" && sha256sum --quiet -c SHA256SUMS && test -s sim.json && test -s sim.log && ! grep -qE 'ERROR:|FATAL:' sim.log)
  export CUSTOM_KERNEL_PATH="$Q_M5_KERNEL/build/dlc_src"
  export LD_LIBRARY_PATH="$CUSTOM_KERNEL_PATH:$LD_LIBRARY_PATH"
  cp "$Q_M5_KERNEL/SHA256SUMS" "$run/m5-kernel.sha256"
  printf 'CUSTOM_KERNEL_PATH=%s\nLD_LIBRARY_PATH=%s\n' "$CUSTOM_KERNEL_PATH" "$LD_LIBRARY_PATH" >> "$run/env"
fi
if [[ -n ${Q_M5_STUDY:-} ]]; then
  [[ -z ${Q_WHEEL:-} && ${Q_FORCED:-0} == 1 && ${#cards[@]} == 4 && -z ${Q_GRAPH:-} && -z ${Q_MTP:-} && -z ${Q_ASYNC:-} ]] || { echo 'M5 study requires isolated forced TP4 synchronous eager'; exit 2; }
  if [[ ! -d $run/instrumented ]]; then
    mkdir "$run/instrumented"
    cp -r "${source_root:-$Q/vllm-cl}/vllm_cl" "$run/instrumented/"
    export PYTHONPATH="$run/instrumented:$PYTHONPATH"
    printf 'PYTHONPATH=%s\n' "$PYTHONPATH" >> "$run/env"
  fi
  cp "$WS/work-tests/qwen4/patches/m5-study.patch" "$run/"
  cp "$WS/work-tests/qwen4/m5_device.py" "$run/instrumented/vllm_cl/qwen4/"
  if [[ ,${Q_M5_FLAGS:-}, == *,parts,* ]]; then
    expert_build=${Q_M5_KERNEL:-${Q_NATIVE_GDN:-}}
    [[ -n $expert_build && -s "$expert_build/binding/qwen4_experts.so" ]] || { echo 'Missing TP4 expert binding'; exit 2; }
    cp "$WS/work-tests/qwen4/m5_tp.py" "$run/instrumented/vllm_cl/qwen4/"
    if [[ ${Q_M5_OBSERVE:-0} == 1 ]]; then
      cp "$WS/work-tests/qwen4/m5_observe.py" "$run/instrumented/vllm_cl/qwen4/"
      cp "$WS/work-tests/qwen4/forced_decode.py" "$run/instrumented/"
    fi
    sha256sum "$run/instrumented/vllm_cl/qwen4/m5_tp.py" "$expert_build/binding/qwen4_experts.so" > "$run/parts.sha256"
  fi
  patch --batch --fuzz=0 -p1 -d "$run/instrumented" < "$run/m5-study.patch"
  sha256sum "$run"/instrumented/vllm_cl/qwen4/*.py "$run/m5-study.patch" > "$run/m5.sha256"
  if [[ $Q_M5_STUDY == trace || ,${Q_M5_FLAGS:-}, == *,audit,* ]]; then
    export Q_TRACE_BINDING="${Q_TRACE_BINDING:-$Q/diagnostics/qwen4_diagnostic.so}"
    sha256sum "$Q_TRACE_BINDING" > "$run/trace-binding.sha256"
  fi
fi
if [[ ${Q_HBM:-0} == 1 ]]; then
  # This shell execs the service or timeout process, preserving PID and start time.
  "$WS/.venv/bin/python" -B "$WS/work-tests/qwen4/memory_samples.py" "$run" "$$" \
    --interval 0.5 >"$run/hbm.log" 2>&1 &
fi
if [[ -n ${Q_CONTROL:-} ]]; then
  exec timeout -k 45 "${Q_TIMEOUT:-900}" "$WS/.venv/bin/python" -Bu \
    "$WS/work-tests/qwen4/control.py" "$run/out.json" >"$run/log" 2>&1
fi
if [[ ${Q_MEDIA:-} == local ]]; then
  DLC_VISIBLE_DEVICES="${cards[0]}" timeout -k 10 180 "$WS/.venv/bin/python" -Bu \
    "$WS/work-tests/qwen4/media.py" "$run" "$@" >"$run/vision.log" 2>&1
  set -- --length 4096 --budget 512
fi
if [[ ${Q_API:-0} == 1 ]]; then exec "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/server.py" "$run" >"$run/log" 2>&1; fi
if [[ ${Q_MEDIA_HTTP:-} == serve && ${Q_TIMEOUT:-0} == 0 ]]; then
  exec "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/smoke.py" "$run" "$@" >"$run/log" 2>&1
fi
exec timeout -k 45 "${Q_TIMEOUT:-1200}" "$WS/.venv/bin/python" -Bu "$WS/work-tests/qwen4/smoke.py" "$run" "$@" >"$run/log" 2>&1
