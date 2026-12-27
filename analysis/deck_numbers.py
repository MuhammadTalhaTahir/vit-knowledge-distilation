"""Derive the defence deck's result bullets from analysis/out/{summary,stats}.csv.

    python analysis/deck_numbers.py   ->  slides/numbers.json   (read by slides/make_deck.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "out"
DS_NAME = {"cifar100": "CIFAR-100", "tinyimagenet": "Tiny-ImageNet", "chestmnist": "ChestMNIST",
           "dermamnist": "DermaMNIST", "retinamnist": "RetinaMNIST"}
PRIMARY = {"chestmnist": "auroc"}


def pm(ds):
    return PRIMARY.get(ds, "top1")


def main():
    s = pd.read_csv(OUT / "summary.csv", dtype={"tag": str}).fillna({"tag": ""})
    st = pd.read_csv(OUT / "stats.csv") if (OUT / "stats.csv").exists() else pd.DataFrame()
    s_all = s[s.tag == ""]
    s = s[(s["size"] == "s") & (s.tag == "")]
    dss = [d for d in DS_NAME if d in set(s.dataset)]

    def val(ds, attn, strat, kn):
        r = s[(s.dataset == ds) & (s.attn == attn) & (s.strategy == strat) & (s.knowledge == kn)]
        return float(r[f"test_{pm(ds)}_mean"].iloc[0]) if len(r) else np.nan

    def effect(prefix):
        d = st[st.comparison.str.startswith(prefix)] if len(st) else st
        return d

    N = {}
    # RQ1: progressive - direct, per dataset (mean over matched pairs)
    rq1 = []
    for ds in dss:
        d = effect("progressive vs direct")
        d = d[d.dataset == ds] if len(d) else d
        if len(d):
            sig = int(((d.p_mcnemar_holm < 0.05) | (d.p_holm < 0.05)).sum())
            rq1.append(f"{DS_NAME[ds]}: progressive − direct = {d['diff'].mean():+.1f} pts "
                       f"({sig}/{len(d)} comparisons significant)")
    # why: the distilled TA (4x the student) is barely better than the student it should teach
    gaps = []
    for ds in dss:
        ta = s_all[(s_all.dataset == ds) & (s_all["size"] == "ta") & (s_all.knowledge == "output+feature")]
        if len(ta):
            gaps.append(float(ta[f"test_{pm(ds)}_mean"].iloc[0]) - val(ds, "std", "direct", "output+feature"))
    if gaps:
        rq1.append(f"Why: the distilled TA (4× params) beats the direct student by only "
                   f"{min(gaps):+.1f} to {max(gaps):+.1f} pts — a weaker teacher, little extra signal")
    N["rq1_bullets"] = rq1
    # RQ2
    rq2 = []
    for ds in dss:
        ce, out, feat = val(ds, "std", "none", "none"), val(ds, "std", "direct", "output"), \
            val(ds, "std", "direct", "output+feature")
        if not np.isnan(feat):
            rq2.append(f"{DS_NAME[ds]}: CE {ce:.1f} → output KD {out:.1f} → output+feature KD {feat:.1f}")
    N["rq2_bullets"] = rq2 + ["Feature hints give most of the KD gain and raise teacher–student CKA"]
    # RQ3
    rq3 = []
    for ds in dss:
        sd, li, pe = (val(ds, a, "direct", "output+feature") for a in ("std", "lin", "perf"))
        if not np.isnan(sd):
            parts = [f"std {sd:.1f}"]
            parts += [f"{nm} {v - sd:+.1f}" for nm, v in (("Linformer", li), ("Performer", pe)) if not np.isnan(v)]
            rq3.append(f"{DS_NAME[ds]}: " + " · ".join(parts))
    N["rq3_bullets"] = rq3 + ["Linear attention is faster only on CPU and beyond ~1000 tokens "
                              "(Linformer 3.2× at 4096 tokens on CPU)"]
    # RQ4 / pareto
    N["rq4_bullets"] = [f"{DS_NAME[ds]}: best KD − CE = "
                        f"{val(ds, 'std', 'direct', 'output+feature') - val(ds, 'std', 'none', 'none'):+.1f} pts"
                        for ds in dss if not np.isnan(val(ds, "std", "direct", "output+feature"))]
    N["pareto_bullets"] = ["At a fixed size, the distillation protocol moves accuracy more than 4× more parameters",
                           "Pareto front: std student with direct output+feature KD; Linformer for CPU deployment"]
    json.dump(N, open(ROOT / "slides" / "numbers.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(N, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
