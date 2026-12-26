#!/usr/bin/env bash
# T4 Colab runtime: copy a dataset from Drive to local disk and run (part of) the grid.
# usage: bash scripts/colab_run.sh /content/drive/MyDrive/vitkd <dataset> <stage> [extra grid args]
set -u
D=$1; DS=$2; STAGE=$3; shift 3
mkdir -p /content/data
rsync -a "$D/data/$DS" /content/data/
export VITKD_DATA=/content/data VITKD_WORK="$D/work" VITKD_RESULTS="$D/results" PYTHONUNBUFFERED=1
python -m vitkd.grid --dataset "$DS" --stage "$STAGE" "$@"
echo "GRID_DONE $DS $STAGE"
