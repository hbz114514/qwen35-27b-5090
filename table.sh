#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
home=${TABLE_HOME:-$(realpath ../isaac)}
export TABLE_ASSETS=${TABLE_ASSETS:-"$home/assets"}
venv=${LAB_VENV:-/tmp/gtaq-lab}
py=${ISAAC_PYTHON:-"$venv/bin/python"}
mkdir -p "$TABLE_ASSETS" "$home/runs"
mode=${1:-check}
task=${2:-brush}
case "$mode" in
  setup)
    [[ -x "$venv/bin/python" ]] || uv venv --python 3.11 "$venv"
    printf 'setuptools<81\n' > "$home/build-constraints.txt"
    uv pip install --python "$venv/bin/python" -b "$home/build-constraints.txt" \
      --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
      'isaaclab[isaacsim,sb3]==2.3.2' torch==2.7.0 torchvision==0.22.0
    exit ;;
  assets)
    if [[ -n ${USD_PYTHON:-} ]]; then
      exec "$USD_PYTHON" make_scene.py "$TABLE_ASSETS"
    fi
    exec uv run --no-project --python 3.11 --with usd-core make_scene.py "$TABLE_ASSETS" ;;
  check|trial|train|eval) ;;
  *) echo 'Use setup | assets | check | trial | train | eval'; exit 2 ;;
esac
[[ -x "$py" && -f "$TABLE_ASSETS/geometry.json" ]] || { echo 'Missing Isaac Python or assets'; exit 2; }
if [[ "$mode" == trial ]]; then
  export TRIAL_DIR=${TRIAL_DIR:-"$home/trial_$(date +%s)"}
  mkdir -p "$TRIAL_DIR"
  echo "TRIAL_DIR=$TRIAL_DIR"
fi
if [[ ("$mode" == check || "$mode" == trial) && "$task" == all ]]; then
  status=0
  for t in brush door tidy; do
    echo "Checking $t"
    timeout 600 bash table.sh "$mode" "$t" || status=1
  done
  exit "$status"
fi
case "$task" in brush|door|tidy) ;; *) exit 2 ;; esac
if [[ -n ${SIM_GPU:-} ]]; then export CUDA_VISIBLE_DEVICES="$SIM_GPU"; fi
export TASK="GTAQ-$task-v0" TASK_IMPORT=tabletop NUM_ENVS=${NUM_ENVS:-4}
export TABLE_OUT="$home/runs/$task"
unset DISPLAY WAYLAND_DISPLAY
if [[ $mode == check ]]; then
  exec "$py" sim.py
fi
if [[ $mode == trial ]]; then
  exec "$py" sim.py trial
fi
exec "$py" table_ppo.py "$mode"
