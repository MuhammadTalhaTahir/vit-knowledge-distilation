#!/usr/bin/env bash
# T4 (free tier) runtime: the GPU workload in priority order. Resumable: finished runs
# are skipped, unfinished ones resume from their last checkpoint. Re-launch after a
# disconnect / next day's quota.   usage: bash scripts/t4_queue.sh /content/drive/MyDrive/vitkd
set -u
D=$1
export VITKD_WORK="$D/work" VITKD_RESULTS="$D/results" VITKD_DATA=/content/data PYTHONUNBUFFERED=1
mkdir -p /content/data "$D/results/bench"
fetch() { [ -f "/content/data/$1/meta.json" ] || rsync -a "$D/data/$1" /content/data/; }
grid() { fetch "$1"; python -m vitkd.grid --dataset "$1" --stage "$2" "${@:3}" || echo "GRID_FAIL $*"; }

[ -f "$D/results/bench/attention_gpu_t4.json" ] || python -m vitkd.bench_attention --out "$D/results/bench/attention_gpu_t4.json"
# 1. seed 0 of the core grid everywhere (one complete picture first)
for ds in cifar100 dermamnist chestmnist tinyimagenet; do
  grid $ds teacher; grid $ds tas; grid $ds students --seeds 0
done
# 2. second seed everywhere, third seed on CIFAR-100 / DermaMNIST
for ds in cifar100 dermamnist chestmnist tinyimagenet; do grid $ds students --seeds 1; done
for ds in cifar100 dermamnist; do grid $ds students --seeds 2; done
# 3. ablations (CIFAR-100)
grid cifar100 ablations
# 4. make sure every teacher has its evaluation/profiling record
for ds in retinamnist dermamnist cifar100 chestmnist tinyimagenet; do fetch $ds; python -m vitkd.teacher --dataset $ds; done
echo QUEUE_DONE
