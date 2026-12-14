#!/bin/bash
set -e
ROOT="${1:-$PWD}"
python replay_kda_captures.py --capture-root "$ROOT/A" --op both
python replay_kda_captures.py --capture-root "$ROOT/B" --op both
python replay_kpool_select_topk.py --capture-root "$ROOT/A/kpool" \
  --bundle "$ROOT/A/kpool/capture_0017_A_t4096_seq61440" \
  --bundle "$ROOT/A/kpool/capture_0018_A_t2560_seq64000" \
  --bundle "$ROOT/A/kpool/capture_0079_A_t3_seq64062" \
  --bundle "$ROOT/A/kpool/capture_0080_A_t3_seq64063" \
  --bundle "$ROOT/A/kpool/capture_0081_A_t3_seq64064" \
  --bundle "$ROOT/A/kpool/capture_0082_A_t3_seq64065"
python replay_kpool_select_topk.py --capture-root "$ROOT/B/kpool" \
  --bundle "$ROOT/B/kpool/capture_0001_B_t2560_seq64000" \
  --bundle "$ROOT/B/kpool/capture_0061_B_t3_seq64062" \
  --bundle "$ROOT/B/kpool/capture_0062_B_t3_seq64063" \
  --bundle "$ROOT/B/kpool/capture_0063_B_t3_seq64064" \
  --bundle "$ROOT/B/kpool/capture_0064_B_t3_seq64065"
