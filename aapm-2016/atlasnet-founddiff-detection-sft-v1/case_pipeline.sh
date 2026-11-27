#!/usr/bin/env bash
set -euo pipefail
case_id="$1"
card="$2"
worker=/mnt/data/ymgao/aapm-2016/detectors-v1/.venv/bin/python
while ! test -f admin/training_complete.json; do sleep 4; done
CUDA_VISIBLE_DEVICES="$card" "$worker" -u apply.py "$case_id" > "apply-$case_id.log" 2>&1
export_pids=()
for arm in fidelity detection_sft; do
    CUDA_VISIBLE_DEVICES="$card" "$worker" -u atlas.py "$arm" "$case_id" infer "$case_id" --device cuda > "atlas-$arm-$case_id.log" 2>&1
    CUDA_VISIBLE_DEVICES="" "$worker" -u atlas.py "$arm" "$case_id" export "$case_id" >> "atlas-$arm-$case_id.log" 2>&1 &
    export_pids+=("$!")
done
for job in "${export_pids[@]}"; do wait "$job"; done
