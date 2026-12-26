#!/usr/bin/env bash
# Laptop CPU: RetinaMNIST grid at 64x64 (idempotent; run repeatedly to fill gaps).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6
P=".venv/bin/python -W ignore -m vitkd.grid --dataset retinamnist --img 64 --accum 2"
$P --stage tas >> logs/retina_fill.log 2>&1
$P --stage students --seeds 0 1 2 >> logs/retina_fill.log 2>&1
echo LOCAL_RETINA_DONE >> logs/retina_fill.log
