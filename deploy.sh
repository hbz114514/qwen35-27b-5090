#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
set -a
[[ ! -f config.local ]] || source ./config.local
set +a
: "${MODEL_ROOT:?Set MODEL_ROOT in config.local}"
[[ "$MODEL_ROOT" == /* ]] || { echo "Use absolute MODEL_ROOT"; exit 2; }
export MODEL_ROOT PORT="${PORT:-8000}" HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HOME="${HF_HOME:-$MODEL_ROOT/.hf}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export TP="${TP:-2}"
[[ "$TP" == 2 || "$TP" == 4 ]] || { echo 'TP must be 2 or 4'; exit 2; }
if [[ -n ${SERVE_GPUS:-} ]]; then
  export CUDA_VISIBLE_DEVICES="$SERVE_GPUS"
fi
bin=.serve4090/bin
export PATH="$PWD/$bin:$PATH"
probe() {
  nvidia-smi
  nvidia-smi topo -m || true
  df -h /dev/shm "$MODEL_ROOT"
  "$bin/python" probe.py
  "$bin/torchrun" --standalone --nproc-per-node="$TP" probe.py --nccl
}
serve() {
  export HF_HUB_OFFLINE=1
  "$bin/python" weights.py check-int4
  exec "$bin/vllm" serve "$MODEL_ROOT/int4" \
    --host 127.0.0.1 --port "$PORT" --served-model-name qwen35-27b-int4 \
    --language-model-only --tensor-parallel-size "$TP" --distributed-executor-backend mp \
    --disable-custom-all-reduce --enforce-eager --max-num-seqs 1 \
    --max-model-len "${MAX_LEN:-4096}" --max-num-batched-tokens 2048 \
    --gpu-memory-utilization "${GPU_UTIL:-0.90}"
}
case "${1:-}" in
  setup)
    mkdir -p "$MODEL_ROOT"
    python3.11 -m venv .serve4090
    "$bin/python" -m pip install -U pip
    engine=(vllm==0.21.0)
    if [[ ${CUDA_BUILD:-cu130} == cu129 ]]; then
      engine=("https://github.com/vllm-project/vllm/releases/download/v0.21.0/vllm-0.21.0%2Bcu129-cp38-abi3-manylinux_2_34_x86_64.whl"
              --extra-index-url https://download.pytorch.org/whl/cu129
              torch==2.11.0+cu129 torchvision==0.26.0+cu129 torchaudio==2.11.0+cu129)
    fi
    "$bin/python" -m pip install --no-cache-dir "${engine[@]}" transformers==5.7.0 'huggingface_hub>=1,<2' ninja
    "$bin/python" -m pip check
    "$bin/python" -m pip freeze > .serve4090/installed.txt
    ;;
  download|int4|bf16) "$bin/python" weights.py "$1" ;;
  probe) probe ;;
  serve) probe; serve ;;
  test) "$bin/python" check.py ;;
  smoke)
    command -v curl >/dev/null
    probe
    "$bin/python" -c 'import socket,os; socket.socket().bind(("127.0.0.1",int(os.environ["PORT"])))'
    log=$(mktemp "$MODEL_ROOT/serve-XXXXXX.log")
    echo "Server log: $log"
    (serve) >"$log" 2>&1 &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
    trap 'exit 130' INT TERM
    for ((i=0; i<180; i++)); do
      if ! kill -0 "$pid" 2>/dev/null; then tail -100 "$log"; exit 1; fi
      if curl -fs --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null; then
        "$bin/python" check.py
        echo "PASS: INT4 chat completion on TP=$TP"
        exit 0
      fi
      sleep 5
    done
    tail -100 "$log"; exit 1 ;;
  *) echo 'Usage: bash deploy.sh setup|probe|int4|bf16|download|smoke|serve|test'; exit 2 ;;
esac
