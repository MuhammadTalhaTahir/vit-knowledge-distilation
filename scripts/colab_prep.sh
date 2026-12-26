#!/usr/bin/env bash
# Free (CPU) Colab runtime: build every dataset + view bank on local disk, then copy to Drive.
# usage: bash scripts/colab_prep.sh /content/drive/MyDrive/vitkd [datasets...]
set -u
D=$1; shift
DS=${@:-retinamnist dermamnist chestmnist cifar100 tinyimagenet}
mkdir -p "$D/data"
for ds in $DS; do
  if [ -f "$D/data/$ds/meta.json" ]; then echo "SKIP $ds (on Drive)"; continue; fi
  VITKD_DATA=/content/data VITKD_RAW=/content/raw python -m vitkd.data --datasets "$ds" || { echo "FAIL $ds"; continue; }
  rsync -a "/content/data/$ds" "$D/data/" && echo "SYNCED $ds"
  rm -rf "/content/data/$ds"   # free local disk
done
echo ALLDONE
