#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-help}
if [[ $mode == help ]]; then
  echo 'bash v2.sh check | smoke | train | resume | val | human | replay | affordance | trace'
  exit
fi
: "${V2_ROOT:?Export V2_ROOT as a fresh absolute experiment directory}"
[[ $V2_ROOT == /* ]] || exit 2
mkdir -p "$V2_ROOT"
py=.sft-int4/bin/python
export SFT_RUN_ROOT="$V2_ROOT"
export MOTION_WEIGHT=${MOTION_WEIGHT:-0.1} SEMANTIC_WEIGHT=${SEMANTIC_WEIGHT:-0}
case "$mode" in
  check)
    set -a
    source ./config.local
    set +a
    : "${TEMPORAL_ROOT:?Missing archive}"
    "$py" -m unittest -v test_v2
    if [[ ${SFT_V3:-0} == 1 ]]; then "$py" -m unittest -v test_v3; fi
    bash train.sh inspect-int4
    "$py" weights.py check-int4
    ;;
  affordance)
    bash train.sh affordance-int4 2>&1 | tee -a "$V2_ROOT/affordance.log"
    ;;
  trace)
    set -a
    source ./config.local
    set +a
    exec "$py" trace_probe.py
    ;;
  smoke|train|resume)
    if [[ $mode == resume ]]; then
      : "${SFT_RESUME:?Set SFT_RESUME to a complete step directory}"
      [[ -s "$SFT_RESUME/training.pt" && -s "$SFT_RESUME/READY" ]] || exit 2
      unset SFT_INIT
    else
      unset SFT_RESUME
    fi
    if [[ $mode == smoke ]]; then
      export MAX_STEPS=8 SAVE_EVERY=4 SFT_RUN_ROOT="$V2_ROOT/smoke"
    fi
    bash train.sh temporal-int4 2>&1 | tee -a "$V2_ROOT/$mode.log"
    ;;
  val)
    export SFT_RUN_ROOT="$V2_ROOT/val" EVAL_PARTS=val EVAL_LIMIT=0
    bash train.sh eval-int4 2>&1 | tee -a "$V2_ROOT/val.log"
    "$py" tune.py "$SFT_RUN_ROOT/eval"
    ;;
  human)
    export SFT_RUN_ROOT="$V2_ROOT/human" EVAL_PARTS=T100,fixed,A01 EVAL_LIMIT=0
    : "${SFT_CHECKPOINT:?Missing checkpoint}"
    "$py" - "$V2_ROOT/val/eval/metrics.json" "$SFT_CHECKPOINT" <<'PY'
import json, sys
from pathlib import Path
if Path(json.loads(Path(sys.argv[1]).read_text())["checkpoint"]).resolve()!=Path(sys.argv[2]).resolve():
    raise ValueError("Validation and human evaluation must use the same checkpoint")
PY
    source "$V2_ROOT/val/eval/decoder.env"
    bash train.sh eval-int4 2>&1 | tee -a "$V2_ROOT/human.log"
    ;;
  replay)
    bash train.sh replay-int4 2>&1 | tee -a "$V2_ROOT/replay.log"
    ;;
  *) echo "Unknown mode $mode"; exit 2 ;;
esac
