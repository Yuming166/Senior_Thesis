#!/usr/bin/env bash
set -euo pipefail
case_id="$1"
worker=/mnt/data/ymgao/aapm-2016/detectors-v1/.venv/bin/python
while ! test -f admin/training_complete.json || ! test -f "runs/$case_id/atlas/founddiff/.stages/$case_id.logits/metadata.json"; do sleep 4; done
CUDA_VISIBLE_DEVICES="" "$worker" -u domain_export.py "$case_id" > "domain-$case_id.log" 2>&1
CUDA_VISIBLE_DEVICES="" "$worker" -u atlas.py founddiff "$case_id" export "$case_id" >> "atlas-founddiff-$case_id.log" 2>&1 &
base_job=$!
CUDA_VISIBLE_DEVICES="" "$worker" -u atlas.py domain_adapter "$case_id" export "$case_id" >> "domain-$case_id.log" 2>&1
wait "$base_job"
