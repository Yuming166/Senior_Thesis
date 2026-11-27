#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=../../detectors-v1/.venv/bin/python
while [[ ! -s ../model/strong_fold0.pt || ! -s ../model/strong_fold1.pt ]]; do sleep 3; done
GPU_FREE=$(nvidia-smi --id=3 --query-gpu=memory.free --format=csv,noheader,nounits)
if [[ "$GPU_FREE" -gt 2500 ]]; then RUNDEV=cuda:3; else RUNDEV=cpu; fi
export REPLICATE_DEVICE="$RUNDEV" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3
echo "Using $RUNDEV"
if ! nice -n 8 "$PY" run.py; then
 if [[ "$RUNDEV" == cpu ]]; then exit 1; fi
 REPLICATE_DEVICE=cpu nice -n 8 "$PY" run.py
fi
"$PY" analysis.py
"$PY" summarize_transfer.py
"$PY" context_check.py
"$PY" compare.py
