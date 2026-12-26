#!/usr/bin/env bash
# Colab Pro (A100 / L4 / G4): the remaining GPU workload as parallel per-dataset lanes.
# The 2.7M-parameter students leave a large GPU mostly idle, so running one lane per
# dataset concurrently multiplies throughput. Every stage is resumable (finished runs are
# skipped, interrupted runs resume from their checkpoint): just re-launch after a disconnect.
#   usage: bash scripts/gpu_queue.sh /content/drive/MyDrive/vitkd
# Note: latency/throughput recorded by runs from this queue are measured under contention;
# the paper's efficiency numbers come from the isolated T4 profiling of seed 0.
set -u
D=$1
export VITKD_WORK="$D/work" VITKD_RESULTS="$D/results" VITKD_DATA=/content/data PYTHONUNBUFFERED=1
L="$D/logs/lanes"; mkdir -p /content/data "$L"
fetch() { [ -f "/content/data/$1/meta.json" ] || rsync -a "$D/data/$1" /content/data/; }
grid() { python -m vitkd.grid --dataset "$1" --stage "$2" "${@:3}" || echo "GRID_FAIL $*"; }

lane_cifar() { fetch cifar100; grid cifar100 students --seeds 1 2; grid cifar100 ablations; echo LANE_DONE; }
# extra lane (work-sharing via run locks): ablations first, then seed 2
lane_cifar_b() { fetch cifar100; grid cifar100 ablations; grid cifar100 students --seeds 2; echo LANE_DONE; }
lane_derma() { fetch dermamnist; grid dermamnist tas; grid dermamnist students --seeds 0 1 2; echo LANE_DONE; }
lane_chest() { fetch chestmnist; grid chestmnist teacher; grid chestmnist tas; grid chestmnist students --seeds 0 1; echo LANE_DONE; }
lane_retina() { fetch retinamnist; grid retinamnist tas --img 64; grid retinamnist students --seeds 0 1 2 --img 64; echo LANE_DONE; }
lane_tiny()  { fetch tinyimagenet; grid tinyimagenet teacher; grid tinyimagenet tas; grid tinyimagenet students --seeds 0 1; echo LANE_DONE; }

GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
echo "[queue] GPU=$GPU  $(date -u)"
[ -f "$D/results/bench/attention_gpu_${GPU}.json" ] || \
  python -m vitkd.bench_attention --out "$D/results/bench/attention_gpu_${GPU}.json" > "$L/bench.log" 2>&1

for ln in cifar cifar_b derma chest tiny retina; do
  ( lane_$ln ) > "$L/$ln.log" 2>&1 &
  echo "[queue] lane $ln pid $!"
done
wait
for ds in retinamnist dermamnist cifar100 chestmnist tinyimagenet; do fetch $ds; python -m vitkd.teacher --dataset $ds; done
echo QUEUE_DONE
