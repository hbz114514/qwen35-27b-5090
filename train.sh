#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
epoch_override=${SFT_EPOCHS:-}
run_override=${SFT_RUN_ROOT:-}
set -a
source ./config.local
set +a
if [[ -n $epoch_override ]]; then export SFT_EPOCHS="$epoch_override"; fi
if [[ -n $run_override ]]; then export RUN_ROOT="$run_override"; fi
: "${MODEL_ROOT:?Set MODEL_ROOT}"
[[ "$MODEL_ROOT" == /* ]] || exit 2
mode=${1:-}
kind=bf16
case "$mode" in
  setup-int4|smoke-int4|sft-int4|ppo-int4|temporal-int4|eval-int4|affordance-int4|replay-int4|inspect-int4)
    bin=.sft-int4/bin
    kind=int4
    mode=${mode%-int4}
    [[ $mode != setup ]] || mode=setup-int4
    ;;
  setup-h100|sft|bf16) bin=.h100/bin ;;
  setup-4090|ppo|sim-test|fixture) bin=.ppo4090/bin ;;
  *) echo "Usage: bash train.sh setup-int4|smoke-int4|sft-int4|ppo-int4|inspect-int4|temporal-int4|eval-int4|affordance-int4|replay-int4|setup-h100|bf16|sft|setup-4090|sim-test|fixture|ppo"; exit 2 ;;
esac
export TRAIN_BASE="$kind"
export PATH="$PWD/$bin:$PATH"
export HF_HOME="${HF_HOME:-$MODEL_ROOT/.hf}"
export HF_HUB_DOWNLOAD_TIMEOUT=120
if [[ $mode == setup-* ]]; then
  python3.11 -m venv "${bin%/bin}"
  "$bin/python" -m pip install -U pip
  if [[ ${CUDA_BUILD:-cu130} == cu129 ]]; then
    "$bin/python" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu129 torch==2.11.0+cu129
  fi
  extras=()
  if [[ $kind == bf16 ]]; then extras+=(bitsandbytes==0.49.2); fi
  "$bin/python" -m pip install --no-cache-dir torch==2.11.0 transformers==5.7.0 peft==0.19.1 accelerate==1.13.0 ninja "${extras[@]}"
  "$bin/python" -m pip check
  "$bin/python" -m pip freeze > "$bin/../installed.txt"
  exit 0
fi
if [[ $mode == bf16 ]]; then exec "$bin/python" weights.py bf16; fi
if [[ $mode == eval || $mode == affordance || $mode == replay ]]; then
  : "${SFT_CHECKPOINT:?Set SFT_CHECKPOINT}"
  [[ -s "$SFT_CHECKPOINT/READY" ]] || { echo "Incomplete checkpoint"; exit 2; }
fi
if [[ $mode == replay ]]; then
  : "${TRIAL_DIR:?Set TRIAL_DIR}"
  export TEMPORAL_ROOT="${TEMPORAL_ROOT:-$TRIAL_DIR}"
fi
if [[ $mode == inspect || $mode == temporal || $mode == eval || $mode == affordance ]]; then
  : "${TEMPORAL_ROOT:?Set TEMPORAL_ROOT to the video archive}"
  command -v ffmpeg >/dev/null || { echo "ffmpeg is required"; exit 2; }
  if [[ $mode == inspect ]]; then exec "$bin/python" -u temporal.py --inspect; fi
fi
if [[ $mode == sim-test || $mode == ppo || $mode == fixture ]]; then
  : "${ISAAC_PYTHON:?Set ISAAC_PYTHON to the executable in the Isaac Lab environment}"
  [[ -x "$ISAAC_PYTHON" ]] || exit 2
  if [[ $mode == fixture ]]; then
    : "${RUN_ROOT:?Set RUN_ROOT}"
    [[ "$RUN_ROOT" == /* && "$TASK" == Isaac-Cartpole-v0 ]] || exit 2
    mkdir -p "$RUN_ROOT"
    exec "$ISAAC_PYTHON" sim.py fixture
  fi
  if [[ $mode == sim-test ]]; then exec "$ISAAC_PYTHON" sim.py; fi
fi
if [[ $mode != smoke ]]; then
  : "${RUN_ROOT:?Set RUN_ROOT}"
  [[ "$RUN_ROOT" == /* ]] || exit 2
fi
if [[ $mode == sft ]]; then
  : "${SFT_DATA:?Set SFT_DATA to your JSONL file}"
  [[ -s "$SFT_DATA" ]] || { echo "Missing or empty SFT_DATA"; exit 2; }
fi
export HF_HUB_OFFLINE=1
"$bin/python" weights.py "check-$kind"
if [[ $mode == eval || $mode == affordance || $mode == replay ]]; then exec "$bin/python" -u temporal.py "--$mode"; fi
if [[ $mode == temporal ]]; then exec "$bin/python" -u temporal.py; fi
exec "$bin/python" policy.py "$mode"
