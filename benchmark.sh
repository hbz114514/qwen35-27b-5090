#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=${BENCH_DIR:-"${TABLE_HOME:-$(realpath ../isaac)}/benchmark_$(date +%s)"}
mkdir -p "$(dirname "$root")"
mkdir "$root"
echo "BENCH_DIR=$root"
for seed in ${SEEDS:-42 43 44}; do
  export SEED="$seed" TRIAL_DIR="$root/seed_$seed"
  bash table.sh trial all
done
python3 benchmarks.py "$root"
