#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MODEL_ROOT="${MODEL_ROOT:-$HOME/qwen35-models}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PORT="${PORT:-8000}"
export HF_HOME="${HF_HOME:-$MODEL_ROOT/.hf}"
export HF_HUB_DOWNLOAD_TIMEOUT=120
[[ "$MODEL_ROOT" == /* ]] || { echo "MODEL_ROOT must be absolute"; exit 1; }
py=.venv/bin/python
case "${1:-}" in
  setup)
    nvidia-smi
    mkdir -p "$MODEL_ROOT"
    df -h "$MODEL_ROOT" .
    python3.11 -m venv .venv
    "$py" -m pip install -U pip
    "$py" -m pip install --no-cache-dir 'vllm==0.21.0' 'transformers==5.7.0' 'huggingface_hub>=1,<2'
    "$py" -m pip check
    "$py" -c 'import torch; print(torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1,device="cuda"))'
    "$py" -m pip freeze > .venv/installed.txt
    ;;
  download)
    "$py" weights.py download
    ;;
  serve)
    export HF_HUB_OFFLINE=1
    "$py" weights.py check-int4
    exec .venv/bin/vllm serve "$MODEL_ROOT/int4" \
      --served-model-name qwen35-27b-int4 --host 127.0.0.1 --port "$PORT" \
      --language-model-only --tensor-parallel-size 1 --max-num-seqs 1 \
      --max-model-len "${MAX_LEN:-8192}" --max-num-batched-tokens 2048 \
      --gpu-memory-utilization "${GPU_UTIL:-0.90}" --cpu-offload-gb "${CPU_GB:-6}" --enforce-eager
    ;;
  test)
    "$py" check.py
    ;;
  *) echo "Usage: bash deploy.sh {setup|download|serve|test}" >&2; exit 2 ;;
esac
