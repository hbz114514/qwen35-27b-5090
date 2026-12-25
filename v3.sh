#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export SFT_V3=1
export V2_ROOT="${V3_ROOT:?Set V3_ROOT to a fresh absolute experiment path}"
export INTERACTION_WEIGHT=${INTERACTION_WEIGHT:-0.2}
if [[ ${1:-} == smoke ]]; then
  bash v2.sh smoke
  .sft-int4/bin/python - "$V2_ROOT/smoke/temporal" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
rows = list(map(json.loads,(root/"train.jsonl").read_text().splitlines()))
required = {"loss_uv","loss_pose","loss_functions","loss_hand","loss_qa"}
keys = set().union(*(row.keys() for row in rows))
if not required <= keys or not any("__" in k for k in keys):
    raise RuntimeError(f"Missing V3 smoke coverage: {required-keys}")
if not all(any(r["ds"]==ds and r.get("interaction_grad",0)>0 for r in rows) for ds in "ATRQ"):
    raise RuntimeError("Check per-domain gradients")
if not (root/"step-000008"/"interaction.pt").is_file():
    raise RuntimeError("Missing heads")
print("PASS V3: four data sources, gradients and interaction checkpoint")
PY
else
  exec bash v2.sh "$@"
fi
