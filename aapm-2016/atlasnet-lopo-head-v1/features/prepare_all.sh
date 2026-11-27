#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nnUNet_compile=false
mkdir -p .patches
awk -F, 'NR>1{print $1}' ../../atlasnet-ld-blind-v1/candidates/primary.csv | sort -u | xargs -P 5 -I{} /mnt/data/ymgao/aapm-2016/detectors-v1/.venv/bin/python -u prepare_crops.py {}
