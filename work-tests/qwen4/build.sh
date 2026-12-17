#!/bin/bash
# Build a private legacy test wheel. Does not install into the editable environment.
set -euo pipefail
tools=$(realpath "$(dirname "$0")")
source "$tools/env.sh"
cd "$Q"
mkdir -p "$Q/wheels" "$Q/wheel-src"
stage=$(mktemp -d "$Q/wheel-src/snapshot.XXXXXX")
bash "$tools/snapshot.sh" "$stage" "${1:-}"
tree=$(cat "$stage/tree")
out="$Q/wheels/$tree"
mkdir "$out"
cp "$stage"/{tree,base,source.patch,engine} "$out/"
mkdir "$stage/verify" "$stage/src"
bash "$tools/snapshot.sh" "$stage/verify" "$stage/source.patch"
cmp "$stage/tree" "$stage/verify/tree"
git -C vllm-cl archive "$tree" | tar -xf - -C "$stage/src"
printf 'source %s\noutput %s\n' "$stage/src" "$out"
unset PYTHONPATH
export SETUPTOOLS_SCM_PRETEND_VERSION="0.30.1rc0+dlc.qwen4.${tree:0:12}" VLLM_DLC_MODE=legacy CMAKE_BUILD_TYPE=Release COMPILE_CUSTOM_KERNELS=1 MAX_JOBS=8
export SOURCE_DATE_EPOCH=$(git -C vllm-cl show -s --format=%ct HEAD)
# Keep __FILE__ and compiler diagnostics independent of the staging directory.
# An earlier wheel can be reproduced with its original, recorded source prefix.
export Q_BUILD_SOURCE_PREFIX=${Q_BUILD_SOURCE_PREFIX:-/usr/src/vllm-cl/$tree}
[[ $Q_BUILD_SOURCE_PREFIX =~ ^/[a-zA-Z0-9_./+-]+$ ]] || { echo 'invalid C++ source prefix' >&2; exit 2; }
export CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-ffile-prefix-map=$stage/src=$Q_BUILD_SOURCE_PREFIX"
cd "$stage/src"
python - <<'PY' > "$out/build-env.txt"
import sys, os, torch, importlib.metadata as md
print(sys.version, torch.__version__, torch.version.git_version, torch._C._GLIBCXX_USE_CXX11_ABI)
for k in ('SETUPTOOLS_SCM_PRETEND_VERSION','VLLM_DLC_MODE','CMAKE_BUILD_TYPE','COMPILE_CUSTOM_KERNELS','MAX_JOBS','SOURCE_DATE_EPOCH','Q_BUILD_SOURCE_PREFIX'):print(k,os.environ[k])
for k in ('setuptools','setuptools-scm','wheel','transformers','safetensors'):print(k,md.version(k))
PY
if ! nice -n 15 python setup.py bdist_wheel --dist-dir "$out" > "$out/build.log" 2>&1; then tail -25 "$out/build.log"; exit 1; fi
cd "$out"
sha256sum ./*.whl source.patch base engine tree build-env.txt > SHA256SUMS
sha256sum -c SHA256SUMS
python - "$stage/src" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile
wheel,=Path('.').glob('*.whl')
with ZipFile(wheel) as z:
    assert z.testzip() is None
    files=set(z.namelist())
    expected={'vllm_cl/patch_import_manifest.yaml','vllm_cl/patch/models/patch_qwen4.py','vllm_cl/worker/dlc_model_runner.py'}
    source=Path(sys.argv[1])
    expected.update(str(f.relative_to(source)) for f in (source / "vllm_cl/qwen4").glob("*.py"))
    assert not expected-files,expected-files
    so,=[f for f in files if f.endswith('.so')];print('extension',so)
    z.extractall('unpacked')
PY
export PYTHONPATH="$Q/vllm:$out/unpacked"
cd "$out/unpacked"
python -B - <<'PY' | tee "$out/verify.log"
import torch, pathlib, importlib.util
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.model_executor.models.registry import ModelRegistry
for name in ('Qwen4MoeForConditionalGeneration','Qwen4MoeForCausalLM','Qwen4MoeMTP'):assert name in ModelRegistry.get_supported_archs(),name
for name in ('vllm_cl','vllm_cl.qwen4.model','vllm_cl.vllm_cl_C'):
    f=pathlib.Path(importlib.util.find_spec(name).origin);print(name,f);assert f.is_relative_to(pathlib.Path.cwd())
assert hasattr(torch,'dlc_sparse_attention_kv_cache') and hasattr(torch,'dlc_vllm_kpool_select_topk')
ops=[s for s in torch._C._dispatch_get_all_op_names() if s.startswith('_C_dlc::') and torch._C._dispatch_has_kernel_for_dispatch_key(s,'DLC')]
assert ops;print('DLC extensions',len(ops),sorted(ops)[:4])
PY
