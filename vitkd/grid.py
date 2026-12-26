"""Experiment grid: every run of the thesis, in priority order, resumable.

    python -m vitkd.grid --dataset cifar100 --stage all [--seeds 0 1 2] [--dry]

Stages: teacher | tas | students | ablations | all
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from . import common as C

TA_KD, TA_KDF = "ta-std-kd-from_teacher-seed0", "ta-std-kd_feat-from_teacher-seed0"


def student_runs(seed, extended=True):
    """Full factorial: attention {std, lin, perf} x strategy {direct, progressive}
    x knowledge {output, output+feature}, plus a CE baseline per attention."""
    runs = []
    for attn in ("std", "lin", "perf"):
        runs.append(dict(size="s", attn=attn, mode="ce", seed=seed))
        for mode, ta in (("kd", TA_KD), ("kd_feat", TA_KDF)):
            if mode == "kd" and attn != "std" and not extended:
                continue
            runs.append(dict(size="s", attn=attn, mode=mode, source="teacher", seed=seed))
            runs.append(dict(size="s", attn=attn, mode=mode, source=ta, seed=seed))
    return runs


def ta_runs():
    return [dict(size="ta", attn="std", mode="ce", seed=0),
            dict(size="ta", attn="std", mode="kd", source="teacher", seed=0),
            dict(size="ta", attn="std", mode="kd_feat", source="teacher", seed=0)]


def ablation_runs(dataset):
    r = []
    # A1 capacity gap: an extreme 0.8M "nano" student
    for seed in (0, 1, 2):
        r += [dict(size="nano", attn="std", mode="ce", seed=seed),
              dict(size="nano", attn="std", mode="kd", source="teacher", seed=seed),
              dict(size="nano", attn="std", mode="kd", source=TA_KD, seed=seed),
              dict(size="nano", attn="std", mode="kd_feat", source="teacher", seed=seed),
              dict(size="nano", attn="std", mode="kd_feat", source=TA_KDF, seed=seed)]
    # A2 attention-map transfer on top of feature hints
    for seed in (0, 1, 2):
        r += [dict(size="s", attn="std", mode="kd_feat_at", source="teacher", seed=seed),
              dict(size="s", attn="std", mode="kd_feat_at", source=TA_KDF, seed=seed)]
    if dataset == "cifar100":
        # A3 KD temperature (seed 0, selected on val)
        for T in (1, 2, 8):
            r.append(dict(size="s", attn="std", mode="kd", source="teacher", seed=0, T=T, tag=f"T{T}"))
        # A4 efficient-attention rank / feature count
        for k in (8, 32, 64):  # default k=n/4=16 for CIFAR
            r.append(dict(size="s", attn="lin", mode="kd_feat", source="teacher", seed=0, lin_k=k, tag=f"k{k}"))
        for m in (16, 32, 128):
            r.append(dict(size="s", attn="perf", mode="kd_feat", source="teacher", seed=0, perf_m=m, tag=f"m{m}"))
    return r


def to_argv(dataset, r):
    argv = ["--dataset", dataset]
    for k, v in r.items():
        argv += [f"--{k}", str(v)]
    return argv


def sh(mod, argv, dry):
    cmd = [sys.executable, "-m", f"vitkd.{mod}", *argv]
    print("$", " ".join(cmd), flush=True)
    if not dry:
        rc = subprocess.run(cmd).returncode
        if rc != 0:  # keep going: one failed run must not stall the queue
            print(f"!! FAILED (rc={rc}): {' '.join(cmd)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    st = a.stage
    if st in ("teacher", "all"):
        sh("teacher", ["--dataset", a.dataset], a.dry)
        sh("cache", ["--dataset", a.dataset, "--source", "teacher"], a.dry)
    if st in ("tas", "all"):
        for r in ta_runs():
            sh("train", to_argv(a.dataset, r), a.dry)
        for src in (TA_KD, TA_KDF):
            sh("cache", ["--dataset", a.dataset, "--source", src], a.dry)
    if st in ("students", "all"):
        for seed in a.seeds:
            for r in student_runs(seed):
                sh("train", to_argv(a.dataset, r), a.dry)
    if st in ("ablations", "all"):
        for r in ablation_runs(a.dataset):
            sh("train", to_argv(a.dataset, r), a.dry)


if __name__ == "__main__":
    main()
