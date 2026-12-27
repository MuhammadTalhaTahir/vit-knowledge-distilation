"""Generate the paper's result tables (LaTeX) from analysis/out/{summary,stats,runs}.csv.

    python analysis/paper_tables.py   ->  paper/generated/*.tex   (\\input by paper/main.tex)

Every number in the results tables of the paper comes from this script, so the tables can
always be regenerated from results/ (python analysis/aggregate.py first).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
GEN = ROOT / "paper" / "generated"
DSS = ["cifar100", "tinyimagenet", "chestmnist", "dermamnist", "retinamnist"]
DSN = {"cifar100": "CIFAR-100", "tinyimagenet": "Tiny-IN", "chestmnist": "Chest$^\\dagger$",
       "dermamnist": "Derma", "retinamnist": "Retina"}
PM = {d: ("auroc" if d == "chestmnist" else "top1") for d in DSS}
ATT = {"std": "Standard", "lin": "Linformer", "perf": "Performer"}
KN = {"none": "CE (no KD)", "output": "output", "output+feature": "output+feat.",
      "output+feature+AT": "output+feat.+AT"}

CONFIGS = [("std", "none", "none"), ("std", "direct", "output"), ("std", "progressive", "output"),
           ("std", "direct", "output+feature"), ("std", "progressive", "output+feature"),
           ("lin", "none", "none"), ("lin", "direct", "output+feature"), ("lin", "progressive", "output+feature"),
           ("perf", "none", "none"), ("perf", "direct", "output+feature"),
           ("perf", "progressive", "output+feature")]


def load():
    s = pd.read_csv(OUT / "summary.csv", dtype={"tag": str}).fillna({"tag": ""})
    st = pd.read_csv(OUT / "stats.csv")
    teachers = {d: json.load(open(ROOT / "results" / d / "teacher" / "result.json")) for d in DSS}
    return s, st, teachers


def row(s, ds, attn, strat, kn, size="s", tag=""):
    r = s[(s.dataset == ds) & (s["size"] == size) & (s.attn == attn) & (s.strategy == strat)
          & (s.knowledge == kn) & (s.tag == tag)]
    return r.iloc[0] if len(r) else None


def fmt_ms(r, col, nd=1):
    if r is None or pd.isna(r.get(f"{col}_mean", np.nan)):
        return "--"
    m, sd = r[f"{col}_mean"], r.get(f"{col}_std", np.nan)
    return f"{m:.{nd}f}" if pd.isna(sd) else f"{m:.{nd}f}{{\\scriptsize$\\pm${sd:.{nd}f}}}"


def tab_teachers(s, teachers):
    L = []
    for d in DSS:
        t = teachers[d]["test"]
        p = PM[d]
        tao = row(s, d, "std", "direct", "output", size="ta")
        taf = row(s, d, "std", "direct", "output+feature", size="ta")
        sdf = row(s, d, "std", "direct", "output+feature")
        g = lambda r: "--" if r is None else f"{r[f'test_{p}_mean']:.2f}"
        ece = "--" if "ece" not in t else f"{t['ece']:.1f}"
        L.append(f"{DSN[d]} & {t[p]:.2f} & {ece} & {g(tao)} & {g(taf)} & {g(sdf)} \\\\")
    return "\n".join(L)


def best_mark(vals):
    """index of max among non-NaN"""
    v = np.array([x if x is not None and not np.isnan(x) else -1e9 for x in vals])
    return int(v.argmax())


def tab_main(s, teachers):
    L = []
    # best per dataset within each attention block
    for i, (a, st_, kn) in enumerate(CONFIGS):
        if i in (5, 8):
            L.append("\\midrule")
        lab = (ATT[a] if st_ == "none" else "") + f" & {st_ if st_ != 'none' else '--'} & {KN[kn]}"
        cells = []
        for d in DSS:
            r = row(s, d, a, st_, kn)
            block = [c for c in CONFIGS if c[0] == a]
            vals = [row(s, d, *c) for c in block]
            vals = [np.nan if v is None else v[f"test_{PM[d]}_mean"] for v in vals]
            is_best = block[best_mark(vals)] == (a, st_, kn)
            c = fmt_ms(r, f"test_{PM[d]}")
            if is_best and c != "--":
                head = c.split("{")[0]
                c = "\\textbf{" + head + "}" + c[len(head):]
            cells.append(c)
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    L.append("Teacher & -- & -- & " + " & ".join(f"{teachers[d]['test'][PM[d]]:.1f}" for d in DSS) + " \\\\")
    return "\n".join(L)


def sig_cell(r, d):
    if r is None:
        return "--"
    p = r["p_mcnemar_holm"] if not pd.isna(r.get("p_mcnemar_holm", np.nan)) else r["p_holm"]
    star = "" if pd.isna(p) else ("$^{***}$" if p < 1e-3 else "$^{**}$" if p < 1e-2 else "$^{*}$" if p < 0.05 else "")
    return f"{r['diff']:+.1f}{star}"


def tab_stats(st):
    comps = [("progressive vs direct [std,kd]", "Prog.\\ $-$ direct, std, output"),
             ("progressive vs direct [std,kd_feat]", "Prog.\\ $-$ direct, std, output+feat."),
             ("progressive vs direct [lin,kd_feat]", "Prog.\\ $-$ direct, Linformer, output+feat."),
             ("progressive vs direct [perf,kd_feat]", "Prog.\\ $-$ direct, Performer, output+feat."),
             ("output+feature vs output [std,direct]", "Output+feat.\\ $-$ output, std, direct"),
             ("output+feature vs output [std,progressive]", "Output+feat.\\ $-$ output, std, prog."),
             ("best-KD(direct,feat) vs CE [std]", "KD $-$ CE, standard"),
             ("best-KD(direct,feat) vs CE [lin]", "KD $-$ CE, Linformer"),
             ("best-KD(direct,feat) vs CE [perf]", "KD $-$ CE, Performer"),
             ("lin vs std [kd_feat,direct]", "Linformer $-$ std, direct"),
             ("lin vs std [kd_feat,progressive]", "Linformer $-$ std, prog."),
             ("perf vs std [kd_feat,direct]", "Performer $-$ std, direct"),
             ("perf vs std [kd_feat,progressive]", "Performer $-$ std, prog.")]
    L = []
    for i, (c, lab) in enumerate(comps):
        if i in (4, 6, 9):
            L.append("\\midrule")
        cells = []
        for d in DSS:
            r = st[(st.dataset == d) & (st.comparison == c)]
            cells.append(sig_cell(r.iloc[0] if len(r) else None, d))
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(L)


def tab_secondary(s):
    """Per dataset: ECE and last-block CKA for CE / direct out / direct feat / prog feat (standard),
    secondary clinical metric, and gap closed G of the best student."""
    L = []
    cfg = [("none", "none"), ("direct", "output"), ("direct", "output+feature"), ("progressive", "output+feature")]
    for d in DSS:
        cells = []
        for st_, kn in cfg:
            r = row(s, d, "std", st_, kn)
            e = "--" if r is None or pd.isna(r.get("test_ece_mean", np.nan)) else f"{r['test_ece_mean']:.1f}"
            k = "--" if r is None or pd.isna(r.get("cka_teacher_mean_last_mean", np.nan)) else f"{r['cka_teacher_mean_last_mean']:.2f}"
            cells.append(f"{e} / {k}")
        L.append(f"{DSN[d]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(L)


def tab_clinical(s):
    """secondary clinical metrics: macro-F1 (Derma, Retina), QWK (Retina), mAP (Chest)."""
    L = []
    cfg = [("none", "none"), ("direct", "output"), ("progressive", "output"),
           ("direct", "output+feature"), ("progressive", "output+feature")]
    specs = [("dermamnist", "test_macro_f1", "DermaMNIST macro-F1", 1),
             ("dermamnist", "test_balanced_acc", "DermaMNIST bal.\\ acc.", 1),
             ("retinamnist", "test_qwk", "RetinaMNIST QWK", 3),
             ("retinamnist", "test_macro_f1", "RetinaMNIST macro-F1", 1),
             ("chestmnist", "test_map", "ChestMNIST mAP", 1)]
    for d, col, lab, nd in specs:
        cells = [fmt_ms(row(s, d, "std", st_, kn), col, nd) for st_, kn in cfg]
        L.append(lab + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(L)


def tab_ablation(s):
    L = []
    g = lambda r, c="test_top1": fmt_ms(r, c)
    # A1 nano
    for st_, kn in [("none", "none"), ("direct", "output"), ("progressive", "output"),
                    ("direct", "output+feature"), ("progressive", "output+feature")]:
        L.append(f"A1 nano (0.85M) & {st_ if st_ != 'none' else '--'}, {KN[kn]} & "
                 f"{g(row(s, 'cifar100', 'std', st_, kn, size='nano'))} & "
                 f"{g(row(s, 'cifar100', 'std', st_, kn))} \\\\")
    L.append("\\midrule")
    for st_ in ["direct", "progressive"]:
        L.append(f"A2 + attention transfer & {st_}, output+feat.+AT & "
                 f"{g(row(s, 'cifar100', 'std', st_, 'output+feature+AT'))} & "
                 f"{g(row(s, 'cifar100', 'std', st_, 'output+feature'))} \\\\")
    return "\n".join(L)


def tab_sweeps(s, runs):
    """single-seed sweeps (seed 0) of T, k, m; defaults taken from the seed-0 main-grid run."""
    def seed0(attn, mode, tag=""):
        r = runs[(runs.dataset == "cifar100") & (runs["size"] == "s") & (runs.attn == attn) & (runs["mode"] == mode)
                 & (runs.strategy == "direct") & (runs.tag == tag) & (runs.seed == 0)]
        return f"{r.test_top1.iloc[0]:.2f}" if len(r) else "--"
    T = " & ".join(seed0("std", "kd", t) for t in ["T1", "T2", ""]) + " & " + seed0("std", "kd", "T8")
    K = " & ".join(seed0("lin", "kd_feat", t) for t in ["k8", "", "k32", "k64"])
    M = " & ".join(seed0("perf", "kd_feat", t) for t in ["m16", "m32", "", "m128"])
    return (f"A3 temperature $T$ (output KD) & 1 / 2 / 4 / 8 & {T} \\\\\n"
            f"A4 Linformer rank $k$ & 8 / 16 / 32 / 64 & {K} \\\\\n"
            f"A4 Performer features $m$ & 16 / 32 / 64 / 128 & {M} \\\\")


def main():
    s, st, teachers = load()
    runs = pd.read_csv(OUT / "runs.csv", dtype={"tag": str}).fillna({"tag": ""})
    GEN.mkdir(parents=True, exist_ok=True)
    for name, txt in [("teachers", tab_teachers(s, teachers)), ("main", tab_main(s, teachers)),
                      ("stats", tab_stats(st)), ("secondary", tab_secondary(s)),
                      ("clinical", tab_clinical(s)), ("ablation", tab_ablation(s)),
                      ("sweeps", tab_sweeps(s, runs))]:
        (GEN / f"tab_{name}.tex").write_text(f"% generated by analysis/paper_tables.py -- do not edit\n{txt}\n")
        print(f"--- {name}\n{txt}")


if __name__ == "__main__":
    main()
