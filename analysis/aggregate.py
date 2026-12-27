"""Aggregate every result.json into tidy tables + statistical tests.

    python analysis/aggregate.py [--results results] [--out analysis/out]

Writes: runs.csv (one row per run), summary.csv (mean/std over seeds),
tables/*.md|tex, stats.csv (paired t-tests, McNemar, bootstrap CIs, Holm).
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DS_ORDER = ["cifar100", "tinyimagenet", "chestmnist", "dermamnist", "retinamnist"]
DS_NAME = {"cifar100": "CIFAR-100", "tinyimagenet": "TinyImageNet", "chestmnist": "ChestMNIST",
           "dermamnist": "DermaMNIST", "retinamnist": "RetinaMNIST"}
PRIMARY = {"cifar100": "top1", "tinyimagenet": "top1", "chestmnist": "auroc",
           "dermamnist": "top1", "retinamnist": "top1"}
ATTN_NAME = {"std": "Standard", "lin": "Linformer", "perf": "Performer"}


def parse_run(r):
    a = r["args"]
    src = a.get("source", "teacher") if a["mode"] != "ce" else None
    strategy = "none" if src is None else ("direct" if src == "teacher" else "progressive")
    knowledge = {"ce": "none", "kd": "output", "kd_feat": "output+feature",
                 "kd_feat_at": "output+feature+AT"}[a["mode"]]
    row = dict(dataset=r["dataset"], run=r["run"], size=a["size"], attn=a["attn"], mode=a["mode"],
               strategy=strategy, knowledge=knowledge, seed=a["seed"], tag=a.get("tag", ""),
               params_m=r["params_m"], train_time_s=r["train_time_s"])
    for k, v in r["test"].items():
        if not isinstance(v, list):
            row[f"test_{k}"] = v
    for k, v in r["val"].items():
        if not isinstance(v, list):
            row[f"val_{k}"] = v
    for k, v in r.get("efficiency", {}).items():
        row[f"eff_{k}"] = v
    for ref in ("cka_teacher", "cka_ta"):
        for k, v in r.get(ref, {}).items():
            row[f"{ref}_{k}"] = v
    return row


def load(results):
    rows, teachers = [], {}
    for p in Path(results).glob("*/runs/*/result.json"):
        rows.append(parse_run(json.load(open(p))))
    for p in Path(results).glob("*/teacher/result.json"):
        t = json.load(open(p))
        teachers[t["dataset"]] = t
    return pd.DataFrame(rows), teachers


RESULTS_ROOT = ["results"]


def load_labels(data_root, ds):
    for p in (Path(RESULTS_ROOT[0]) / ds / "test_y.npy", Path(data_root) / ds / "test_y.npy"):
        if p.exists():
            return np.load(p)
    return None


def correct_vec(logits, y, task_multilabel):
    if task_multilabel:
        return None
    return (logits.argmax(1) == y).astype(int)


def mcnemar(a, b):
    """exact-binomial McNemar on paired correctness vectors."""
    n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    p = stats.binomtest(n01, n, 0.5).pvalue if n > 0 else 1.0
    return n01, n10, p


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt(m, s, d=2):
    return f"{m:.{d}f} ± {s:.{d}f}" if not np.isnan(s) else f"{m:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="analysis/out")
    a = ap.parse_args()
    out = Path(a.out); (out / "tables").mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT[0] = a.results
    df, teachers = load(a.results)
    if df.empty:
        print("no results yet"); return
    # ---------------- per-run 95% bootstrap CIs (top-1, multiclass) ------ #
    rng = np.random.default_rng(0)
    lo, hi = [], []
    labels = {}
    for _, r in df.iterrows():
        ds = r.dataset
        if ds not in labels:
            labels[ds] = load_labels(a.data, ds)
        y = labels[ds]
        p = Path(a.results) / ds / "runs" / r.run / "test_logits.npy"
        if y is None or ds == "chestmnist" or not p.exists():
            lo.append(np.nan); hi.append(np.nan); continue
        c = (np.load(p).astype(np.float32).argmax(1) == y).astype(float)
        bs = c[rng.integers(0, len(c), (1000, len(c)))].mean(1) * 100
        lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
    df["test_top1_ci_low"], df["test_top1_ci_high"] = lo, hi
    df.to_csv(out / "runs.csv", index=False)

    # ---------------- summary over seeds -------------------------------- #
    keys = ["dataset", "size", "attn", "strategy", "knowledge", "tag"]
    num = [c for c in df.columns if (c.startswith(("test_", "val_", "eff_", "cka_")) and pd.api.types.is_numeric_dtype(df[c]))] + ["params_m", "train_time_s"]
    g = df.groupby(keys)
    summ = g[num].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    summ.to_csv(out / "summary.csv", index=False)

    # ---------------- main table per dataset ---------------------------- #
    md = ["# Main results (test set, mean ± std over seeds)\n"]
    for ds in [d for d in DS_ORDER if d in set(df.dataset)]:
        pm = PRIMARY[ds]
        s = summ[(summ.dataset == ds) & (summ.tag == "")]
        cols = [c for c in ["top1", "top5", "macro_f1", "balanced_acc", "auroc", "map", "qwk", "ece"]
                if f"test_{c}_mean" in s.columns and s[f"test_{c}_mean"].notna().any()]
        md.append(f"\n## {DS_NAME[ds]} (primary: {pm})\n")
        if ds in teachers:
            t = teachers[ds]["test"]
            md.append("Teacher ViT-B/16: " + ", ".join(f"{c}={t[c]:.2f}" for c in cols if t.get(c) is not None) + "\n")
        md.append("| Model | Attn | Strategy | Knowledge | Params (M) | " + " | ".join(cols) + " | n |")
        md.append("|" + "---|" * (6 + len(cols)))
        for _, r in s.sort_values(["size", "attn", "strategy", "knowledge"]).iterrows():
            vals = [fmt(r[f"test_{c}_mean"], r[f"test_{c}_std"], 3 if c == "qwk" else 2) for c in cols]
            md.append(f"| {r['size']} | {ATTN_NAME[r.attn]} | {r.strategy} | {r.knowledge} | "
                      f"{r.params_m_mean:.2f} | " + " | ".join(vals) + f" | {int(r.n_seeds)} |")
    (out / "tables" / "main_results.md").write_text("\n".join(md))

    # ---------------- statistical tests --------------------------------- #
    tests = []
    for ds in set(df.dataset):
        pm = f"test_{PRIMARY[ds]}"
        y = load_labels(a.data, ds)
        sub = df[(df.dataset == ds) & (df.tag == "")]

        def pair(name, A, B):
            ma = sub.query(A).set_index("seed")[pm]
            mb = sub.query(B).set_index("seed")[pm]
            seeds = sorted(set(ma.index) & set(mb.index))
            if not seeds:
                return
            da, db = ma.loc[seeds].values, mb.loc[seeds].values
            t, p = stats.ttest_rel(da, db) if len(seeds) >= 2 else (np.nan, np.nan)
            rec = dict(dataset=ds, comparison=name, A=A, B=B, n=len(seeds), mean_A=da.mean(), mean_B=db.mean(),
                       diff=(da - db).mean(), t=t, p_ttest=p)
            # McNemar pooled over seeds using saved test logits
            if y is not None and ds != "chestmnist":
                n01 = n10 = 0
                for sd in seeds:
                    ra = sub.query(A + f" and seed=={sd}").run.iloc[0]
                    rb = sub.query(B + f" and seed=={sd}").run.iloc[0]
                    la = np.load(Path(a.results) / ds / "runs" / ra / "test_logits.npy").astype(np.float32)
                    lb = np.load(Path(a.results) / ds / "runs" / rb / "test_logits.npy").astype(np.float32)
                    x01, x10, _ = mcnemar(correct_vec(la, y, False), correct_vec(lb, y, False))
                    n01 += x01; n10 += x10
                rec.update(mcnemar_A_only=n01, mcnemar_B_only=n10,
                           p_mcnemar=stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)
            tests.append(rec)

        for attn, kn in product(["std", "lin", "perf"], ["kd", "kd_feat"]):
            base = f"size=='s' and attn=='{attn}' and mode=='{kn}'"
            pair(f"progressive vs direct [{attn},{kn}]", base + " and strategy=='progressive'",
                 base + " and strategy=='direct'")
        for attn, st in product(["std", "lin", "perf"], ["direct", "progressive"]):
            b = f"size=='s' and attn=='{attn}' and strategy=='{st}'"
            pair(f"output+feature vs output [{attn},{st}]", b + " and mode=='kd_feat'", b + " and mode=='kd'")
        for attn in ["std", "lin", "perf"]:
            pair(f"best-KD(direct,feat) vs CE [{attn}]",
                 f"size=='s' and attn=='{attn}' and mode=='kd_feat' and strategy=='direct'",
                 f"size=='s' and attn=='{attn}' and mode=='ce'")
        for attn in ["lin", "perf"]:
            for st in ["direct", "progressive"]:
                pair(f"{attn} vs std [kd_feat,{st}]",
                     f"size=='s' and attn=='{attn}' and mode=='kd_feat' and strategy=='{st}'",
                     f"size=='s' and attn=='std' and mode=='kd_feat' and strategy=='{st}'")
        for kn in ["kd", "kd_feat"]:
            pair(f"nano progressive vs direct [{kn}]", f"size=='nano' and mode=='{kn}' and strategy=='progressive'",
                 f"size=='nano' and mode=='{kn}' and strategy=='direct'")
    if tests:
        st = pd.DataFrame(tests)
        st["p_holm"] = np.nan
        st["p_mcnemar_holm"] = np.nan
        if "p_mcnemar" not in st:
            st["p_mcnemar"] = np.nan
        for ds in st.dataset.unique():
            for col, out_col in (("p_ttest", "p_holm"), ("p_mcnemar", "p_mcnemar_holm")):
                m = (st.dataset == ds) & st[col].notna()   # NaN (e.g. multi-label McNemar) stays NaN
                if m.any():
                    st.loc[m, out_col] = holm(st.loc[m, col].values)
        st.to_csv(out / "stats.csv", index=False)
    print(f"[aggregate] {len(df)} runs, {len(teachers)} teachers -> {out}")


if __name__ == "__main__":
    main()
