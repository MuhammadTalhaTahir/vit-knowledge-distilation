"""Publication figures from results/ (and analysis/out/*.csv).

    python analysis/figures.py [--results results] [--out analysis/figures]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aggregate import ATTN_NAME, DS_NAME, DS_ORDER, PRIMARY, load

plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.dpi": 300})
# colour-blind-safe palette (Okabe-Ito)
COL = {"std": "#0072B2", "lin": "#E69F00", "perf": "#009E73", "naive": "#CC79A7"}
MARK = {"none": "o", "direct": "s", "progressive": "^"}


def _plain_log(ax, axis="y"):
    """Log axis with plain-number tick labels (no 4x10^1 style minor labels)."""
    from matplotlib.ticker import NullFormatter, FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_formatter(fmt); a.set_minor_formatter(NullFormatter())


def _legend_handles():
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", color=COL[a], label=ATTN_NAME[a]) for a in ["std", "lin", "perf"]]
    h += [Line2D([], [], ls="", marker=MARK[k], color="grey", label=lab)
          for k, lab in [("none", "CE"), ("direct", "direct KD"), ("progressive", "progressive KD")]]
    h += [Line2D([], [], ls="", marker="*", ms=9, color="crimson", label="teacher")]
    return h


def fig_attention_scaling(results, out):
    # one panel per device: laptop CPU, T4, A100 (the 80GB card; the 40GB run duplicates it)
    want = [("attention_cpu_*.json", "Laptop CPU (i5-8350U, 4 threads, fp32)"),
            ("attention_gpu_t4.json", "NVIDIA T4 (fp16)"),
            ("attention_gpu_*A100*80GB*.json", "NVIDIA A100 (fp16)")]
    files, titles = [], []
    for pat, title in want:
        hit = sorted(Path(results, "bench").glob(pat))
        if hit:
            files.append(hit[0]); titles.append(title)
    if not files:
        return
    fig, axes = plt.subplots(1, len(files), figsize=(3.3 * len(files), 2.6), squeeze=False)
    for ax, f, title in zip(axes[0], files, titles):
        d = json.load(open(f))
        df = pd.DataFrame(d["rows"])
        for attn, lab in [("naive", "Softmax (naive)"), ("std", "Softmax (fused SDPA)"),
                          ("lin", "Linformer k=64"), ("perf", "Performer m=64")]:
            s = df[(df.attn == attn) & df.lat_ms.notna()]
            ax.plot(s.tokens, s.lat_ms, marker="o", ms=3, color=COL[attn], label=lab)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); _plain_log(ax, "y")
        ax.set_xticks([64, 256, 1024, 4096]); ax.set_xticklabels(["64", "256", "1024", "4096"])
        ax.set_xlabel("tokens n"); ax.set_ylabel("latency (ms, batch 1)")
        ax.set_title(title, fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.savefig(out / "attention_scaling.pdf"); fig.savefig(out / "attention_scaling.png")
    plt.close(fig)


def fig_factorial(summ, out):
    """Grouped bars: per dataset, attention x {direct, progressive} x {output, output+feature}."""
    dss = [d for d in DS_ORDER if d in set(summ.dataset)]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(3.2 * len(dss), 2.7), squeeze=False)
    combos = [("direct", "output"), ("progressive", "output"), ("direct", "output+feature"),
              ("progressive", "output+feature")]
    hatches = ["", "//", "", "//"]
    alphas = [0.55, 0.55, 1.0, 1.0]
    for ax, ds in zip(axes[0], dss):
        pm = PRIMARY[ds]
        s = summ[(summ.dataset == ds) & (summ["size"] == "s") & (summ.tag == "")]
        for i, attn in enumerate(["std", "lin", "perf"]):
            ce = s[(s.attn == attn) & (s.strategy == "none")]
            if len(ce):
                ax.hlines(ce[f"test_{pm}_mean"].iloc[0], i - 0.4, i + 0.4, colors="k", linestyles=":", lw=1)
            for j, (st, kn) in enumerate(combos):
                r = s[(s.attn == attn) & (s.strategy == st) & (s.knowledge == kn)]
                if not len(r):
                    continue
                ax.bar(i + (j - 1.5) * 0.2, r[f"test_{pm}_mean"].iloc[0], 0.2,
                       yerr=r[f"test_{pm}_std"].fillna(0).iloc[0], color=COL[attn], alpha=alphas[j],
                       hatch=hatches[j], edgecolor="k", lw=0.4, capsize=1.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Std", "Lin", "Perf"], fontsize=8)
        vals = s[f"test_{pm}_mean"].dropna()
        if len(vals):
            ax.set_ylim(vals.min() - 3, vals.max() + 2)
        ax.set_title(DS_NAME[ds]); ax.set_ylabel({"top1": "top-1 (%)", "auroc": "AUROC (%)"}.get(pm, pm))
    from matplotlib.patches import Patch
    leg = [Patch(facecolor="grey", alpha=a, hatch=h, edgecolor="k", label=f"{st} / {kn}")
           for (st, kn), h, a in zip(combos, hatches, alphas)]
    fig.legend(handles=leg, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=7)
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(out / "factorial.pdf"); fig.savefig(out / "factorial.png"); plt.close(fig)


def fig_pareto(summ, teachers, out, xkey="params_m_mean", xlabel="parameters (M, log)", fname="pareto_params"):
    dss = [d for d in DS_ORDER if d in set(summ.dataset)]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(2.9 * len(dss), 2.6), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        pm = PRIMARY[ds]
        s = summ[(summ.dataset == ds) & (summ.tag == "")]
        for _, r in s.iterrows():
            if xkey not in r or pd.isna(r[xkey]):
                continue
            ax.scatter(r[xkey], r[f"test_{pm}_mean"], color=COL[r.attn], marker=MARK[r.strategy],
                       s=14 if r["size"] != "ta" else 30, edgecolor="k", lw=0.3,
                       alpha=0.5 if r.knowledge in ("none", "output") else 1)
        if ds in teachers and xkey == "params_m_mean":
            t = teachers[ds]
            ax.scatter(t["efficiency"]["params_m"], t["test"][pm], marker="*", s=60, color="crimson", label="teacher")
        ax.set_xscale("log"); _plain_log(ax, "x")
        ax.set_title(DS_NAME[ds]); ax.set_xlabel(xlabel); ax.set_ylabel({"top1": "top-1 (%)", "auroc": "AUROC (%)"}.get(pm, pm))
    fig.legend(handles=_legend_handles(), loc="upper center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 1.1), fontsize=7, handletextpad=0.2, columnspacing=0.8)
    fig.savefig(out / f"{fname}.pdf"); fig.savefig(out / f"{fname}.png"); plt.close(fig)


def fig_curves(results, out, ds="cifar100"):
    runs = {"CE": f"s-std-ce-seed0", "Direct KD": "s-std-kd-from_teacher-seed0",
            "Progressive KD": "s-std-kd-from_TA_kd-seed0",
            "Direct KD+feat": "s-std-kd_feat-from_teacher-seed0",
            "Progressive KD+feat": "s-std-kd_feat-from_TA_kd_feat-seed0"}
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    any_ = False
    for lab, rn in runs.items():
        p = Path(results, ds, "runs", rn, "result.json")
        if not p.exists():
            continue
        log = [l for l in json.load(open(p))["log"] if "val_primary" in l]
        ax.plot([l["epoch"] + 1 for l in log], [l["val_primary"] for l in log], label=lab, lw=1)
        any_ = True
    if any_:
        ax.set_xlabel("epoch"); ax.set_ylabel("val top-1 (%)"); ax.legend(fontsize=7, frameon=False)
        ax.set_title(DS_NAME[ds])
        fig.savefig(out / f"curves_{ds}.pdf"); fig.savefig(out / f"curves_{ds}.png")
    plt.close(fig)


def fig_cka(df, out):
    cols = [c for c in df.columns if c.startswith("cka_teacher_")]
    if not cols:
        return
    s = df[(df["size"] == "s") & (df.tag == "")].groupby(["dataset", "attn", "strategy", "knowledge"])[cols].mean().reset_index()
    s["label"] = s.attn.map(ATTN_NAME) + " · " + s.strategy + " · " + s.knowledge
    for ds in s.dataset.unique():
        d = s[s.dataset == ds]
        fig, ax = plt.subplots(figsize=(3.6, 0.22 * len(d) + 0.8))
        im = ax.imshow(d[cols].values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(d))); ax.set_yticklabels(d.label, fontsize=6)
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace("cka_teacher_", "") for c in cols], fontsize=7, rotation=30)
        for i in range(len(d)):
            for j in range(len(cols)):
                ax.text(j, i, f"{d[cols].values[i, j]:.2f}", ha="center", va="center", fontsize=5, color="w")
        fig.colorbar(im, ax=ax, fraction=0.05); ax.set_title(f"Linear CKA to teacher — {DS_NAME[ds]}", fontsize=8)
        fig.savefig(out / f"cka_{ds}.pdf"); fig.savefig(out / f"cka_{ds}.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="analysis/figures")
    ap.add_argument("--summary", default="analysis/out/summary.csv")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_attention_scaling(a.results, out)
    df, teachers = load(a.results)
    if df.empty:
        return
    for k in ("cka_teacher",):
        pass
    sp = Path(a.summary)
    summ = pd.read_csv(sp, dtype={"tag": str}) if sp.exists() else None
    if summ is not None:
        summ["tag"] = summ["tag"].fillna("")
        fig_factorial(summ, out)
        fig_pareto(summ, teachers, out)
        if "eff_gpu_lat_b1_ms_mean" in summ:
            fig_pareto(summ, teachers, out, "eff_gpu_lat_b1_ms_mean", "T4 latency (ms, log)", "pareto_latency")
    for ds in set(df.dataset):
        fig_curves(a.results, out, ds)
    fig_cka(df, out)
    print("[figures] written to", out)


if __name__ == "__main__":
    main()
