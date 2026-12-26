"""Experiment grid: every run of the thesis, in priority order, resumable.

    python -m vitkd.grid --dataset cifar100 --stage all [--seeds 0 1 2] [--img 64] [--dry]

Stages: teacher | tas | students | ablations | all
Core design (free-tier budget, see docs/PLAN.md):
  TAs        : T->TA (output KD), T->TA (output+feature KD)
  students   : per attention {std, lin, perf}: CE baseline; feature KD direct/progressive;
               plus output-only KD direct/progressive for std attention (11 runs / seed)
               (--extended adds output-only KD for lin/perf: 15 runs / seed)
  ablations  : capacity gap (nano student), attention transfer, KD temperature,
               Linformer k / Performer m  (CIFAR-100)
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def ta_names(img):
    sfx = f"-img{img}" if img else ""
    return f"ta-std-kd-from_teacher{sfx}-seed0", f"ta-std-kd_feat-from_teacher{sfx}-seed0"


def student_runs(seed, ta_kd, ta_kdf, extended=False):
    runs = []
    for attn in ("std", "lin", "perf"):
        runs.append(dict(size="s", attn=attn, mode="ce", seed=seed))
        for mode, ta in (("kd", ta_kd), ("kd_feat", ta_kdf)):
            if mode == "kd" and attn != "std" and not extended:
                continue
            runs.append(dict(size="s", attn=attn, mode=mode, source="teacher", seed=seed))
            runs.append(dict(size="s", attn=attn, mode=mode, source=ta, seed=seed))
    return runs


def ta_runs(with_ce=False):
    r = [dict(size="ta", attn="std", mode="kd", source="teacher", seed=0),
         dict(size="ta", attn="std", mode="kd_feat", source="teacher", seed=0)]
    if with_ce:
        r.append(dict(size="ta", attn="std", mode="ce", seed=0))
    return r


def ablation_runs(dataset, ta_kd, ta_kdf, seeds=(0, 1)):
    r = []
    for seed in seeds:  # A1 capacity gap: 0.8M nano student
        r += [dict(size="nano", attn="std", mode="ce", seed=seed),
              dict(size="nano", attn="std", mode="kd", source="teacher", seed=seed),
              dict(size="nano", attn="std", mode="kd", source=ta_kd, seed=seed),
              dict(size="nano", attn="std", mode="kd_feat", source="teacher", seed=seed),
              dict(size="nano", attn="std", mode="kd_feat", source=ta_kdf, seed=seed)]
    for seed in seeds:  # A2 CLS attention-map transfer on top of hints
        r += [dict(size="s", attn="std", mode="kd_feat_at", source="teacher", seed=seed),
              dict(size="s", attn="std", mode="kd_feat_at", source=ta_kdf, seed=seed)]
    if dataset == "cifar100":
        for T in (1, 2, 8):  # A3 temperature (T=4 is the main setting)
            r.append(dict(size="s", attn="std", mode="kd", source="teacher", seed=0, T=T, tag=f"T{T}"))
        for k in (8, 32, 64):  # A4 Linformer rank (k=16=n/4 is the main setting)
            r.append(dict(size="s", attn="lin", mode="kd_feat", source="teacher", seed=0, lin_k=k, tag=f"k{k}"))
        for m in (16, 32, 128):  # Performer features (m=64 is the main setting)
            r.append(dict(size="s", attn="perf", mode="kd_feat", source="teacher", seed=0, perf_m=m, tag=f"m{m}"))
        r.append(dict(size="ta", attn="std", mode="ce", seed=0))  # TA trained alone, for reference
    return r


ACCUM = 1


def to_argv(dataset, r, img):
    argv = ["--dataset", dataset, "--accum", str(ACCUM)]
    for k, v in r.items():
        argv += [f"--{k}", str(v)]
    if img:
        argv += ["--img", str(img)]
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
    ap.add_argument("--img", type=int, default=None)
    ap.add_argument("--extended", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--accum", type=int, default=1)
    a = ap.parse_args()
    global ACCUM
    ACCUM = a.accum
    ta_kd, ta_kdf = ta_names(a.img)
    st = a.stage
    if st in ("teacher", "all"):
        sh("teacher", ["--dataset", a.dataset], a.dry)
        sh("cache", ["--dataset", a.dataset, "--source", "teacher"], a.dry)
    if st in ("tas", "all"):
        for r in ta_runs():
            sh("train", to_argv(a.dataset, r, a.img), a.dry)
        for src in (ta_kd, ta_kdf):
            sh("cache", ["--dataset", a.dataset, "--source", src], a.dry)
    if st in ("students", "all"):
        for seed in a.seeds:
            for r in student_runs(seed, ta_kd, ta_kdf, a.extended):
                sh("train", to_argv(a.dataset, r, a.img), a.dry)
    if st in ("ablations", "all"):
        for r in ablation_runs(a.dataset, ta_kd, ta_kdf):
            sh("train", to_argv(a.dataset, r, a.img), a.dry)


if __name__ == "__main__":
    main()
