#!/bin/bash
# Compare a standalone wheel with a clean-process, offline-only source fallback.
set -euo pipefail
tools=$(realpath "$(dirname "$0")")
source "$tools/env.sh"
cd "$Q"
wheel=$(realpath "${Q_WHEEL:?set the wheel directory}")
label=${1:?unique test prefix}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
unset Q_GRAPH Q_ASYNC Q_MTP Q_MEDIA Q_FORCED Q_DRAFT Q_CONTROL Q_API Q_LONG Q_QUALIFY Q_PREEMPT Q_ISOLATION Q_STEP_TRACE Q_LOGITS Q_TRACE Q_AUDIT Q_TILES Q_ROUTE_REPLAY Q_MARGIN_TRACE Q_ROLLBACK_TRACE
export QWEN4_PACKED_QSA=1
stage=$(mktemp -d "$Q/verify-source.XXXXXX")
bash "$tools/snapshot.sh" "$stage"
cmp "$wheel/tree" "$stage/tree"
args=(--length 4096 --budget 512 --steps 32)
Q_WHEEL="$wheel" bash "$tools/run.sh" "$label-wheel" "${args[@]}"
unset Q_WHEEL
# run.sh checks that each selected device was released before reinitializing.
bash "$tools/run.sh" "$label-source" "${args[@]}"
python -B - "$Q/runs/$label-wheel" "$Q/runs/$label-source" <<'PY'
import json,sys
from pathlib import Path
left,right=map(Path,sys.argv[1:])
for name in ['base','tree','engine','devices','args','source.patch']:
    assert (left/name).read_bytes()==(right/name).read_bytes(),name
for root in [left,right]:
    assert 'Qwen4 ready' in (root/'log').read_text()
assert '/unpacked' in (left/'env').read_text() and '/unpacked' not in (right/'env').read_text()
a,b=[json.loads((root/'result.json').read_text()) for root in (left,right)]
assert a==b and len(a[0]['ids'])==32 and a[0]['stop']=='length'
assert len(a[0]['logp'])==32
ref=json.loads((left.parent/'R1-00/sequence.json').read_text()) if (left.parent/'R1-00/sequence.json').exists() else None
if ref:
    assert a[0]['ids']==[t['top5'][0] for t in ref['tokens'][:32]]
print('isolated fallback',left.name,right.name,'identical IDs, stop and logprobs',len(a[0]['ids']))
PY
