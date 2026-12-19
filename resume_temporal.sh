#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -a
source ./config.local
set +a
: "${MODEL_ROOT:?}" "${TEMPORAL_ROOT:?}" "${RUN_ROOT:?}"
exec 8>"$MODEL_ROOT/.temporal.lock"
flock -n 8 || { echo "Already running"; exit 1; }
[[ ! -e "$RUN_ROOT/temporal" ]] || { echo "Output exists, inspect before retry"; exit 1; }
export PATH="$PWD/.sft-int4/bin:$PATH"
python -u resume_int4.py
bash train.sh inspect-int4
exec bash train.sh temporal-int4
