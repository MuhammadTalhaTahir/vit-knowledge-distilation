#!/usr/bin/env bash
# T4 runtime: the whole GPU workload in priority order. Resumable: every finished
# run is skipped, unfinished student runs resume from their last checkpoint.
# usage: bash scripts/t4_queue.sh /content/drive/MyDrive/vitkd
set -u
D=$1
export VITKD_WORK="$D/work" VITKD_RESULTS="$D/results" VITKD_DATA=/content/data PYTHONUNBUFFERED=1
mkdir -p /content/data "$D/results/bench"
fetch() { [ -f "/content/data/$1/meta.json" ] || rsync -a "$D/data/$1" /content/data/; }
grid() { fetch "$1"; python -m vitkd.grid --dataset "$1" --stage "$2" "${@:3}" || echo "GRID_FAIL $*"; }

[ -f "$D/results/bench/attention_gpu_t4.json" ] || python -m vitkd.bench_attention --out "$D/results/bench/attention_gpu_t4.json"
# A: small medical sets end-to-end (validates the full pipeline on GPU)
for ds in retinamnist dermamnist; do grid $ds all; done
# B: large sets, seed 0 core grid
for ds in cifar100 chestmnist tinyimagenet; do grid $ds teacher; grid $ds tas; grid $ds students --seeds 0; done
# C: remaining seeds
for ds in cifar100 chestmnist tinyimagenet; do grid $ds students --seeds 1 2; done
# D: ablations
for ds in cifar100 chestmnist tinyimagenet; do grid $ds ablations; done
# E: make sure every teacher has its evaluation/profiling record
for ds in retinamnist dermamnist cifar100 chestmnist tinyimagenet; do fetch $ds; python -m vitkd.teacher --dataset $ds; done
echo QUEUE_DONE
