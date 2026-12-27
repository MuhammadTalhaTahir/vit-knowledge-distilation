"""Render the deck's table figures from analysis/out/{summary,stats}.csv.

    python analysis/table_figures.py   ->  analysis/figures/{main_table,stats_table}.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "analysis" / "out", ROOT / "analysis" / "figures"
DSS = ["cifar100", "tinyimagenet", "chestmnist", "dermamnist", "retinamnist"]
DSN = ["CIFAR-100", "Tiny-IN", "Chest (AUROC)", "Derma", "Retina"]
PM = {d: ("auroc" if d == "chestmnist" else "top1") for d in DSS}
CFG = [("std", "none", "none", "Std · CE"), ("std", "direct", "output", "Std · direct · out"),
       ("std", "progressive", "output", "Std · prog · out"), ("std", "direct", "output+feature", "Std · direct · feat"),
       ("std", "progressive", "output+feature", "Std · prog · feat"), ("lin", "none", "none", "Lin · CE"),
       ("lin", "direct", "output+feature", "Lin · direct · feat"), ("lin", "progressive", "output+feature", "Lin · prog · feat"),
       ("perf", "none", "none", "Perf · CE"), ("perf", "direct", "output+feature", "Perf · direct · feat"),
       ("perf", "progressive", "output+feature", "Perf · prog · feat")]


def draw(cells, rows, cols, colours, path, colw=1.25, roww=2.1):
    fig, ax = plt.subplots(figsize=(roww + colw * len(cols), 0.36 * (len(rows) + 1) + 0.2))
    ax.axis("off")
    t = ax.table(cellText=cells, rowLabels=rows, colLabels=cols, cellColours=colours, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.35)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if r == 0 or c == -1:
            cell.set_text_props(weight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    s = pd.read_csv(OUT / "summary.csv", dtype={"tag": str}).fillna({"tag": ""})
    s = s[(s["size"] == "s") & (s.tag == "")]
    cells, colours = [], []
    for a, st, kn, _ in CFG:
        row, col = [], []
        for d in DSS:
            r = s[(s.dataset == d) & (s.attn == a) & (s.strategy == st) & (s.knowledge == kn)]
            v = r[f"test_{PM[d]}_mean"].iloc[0] if len(r) else np.nan
            row.append("–" if np.isnan(v) else f"{v:.1f}")
        cells.append(row)
    # shade best per dataset within each attention block
    arr = np.array([[float(x) if x != "–" else np.nan for x in r] for r in cells])
    colours = [["white"] * len(DSS) for _ in CFG]
    for blk in ([0, 1, 2, 3, 4], [5, 6, 7], [8, 9, 10]):
        for j in range(len(DSS)):
            i = blk[int(np.nanargmax(arr[blk, j]))]
            colours[i][j] = "#cfe3f5"
    draw(cells, [c[3] for c in CFG], DSN, colours, FIG / "main_table.png")

    st = pd.read_csv(OUT / "stats.csv")
    comps = [("progressive vs direct [std,kd]", "Prog − direct · std · out"),
             ("progressive vs direct [std,kd_feat]", "Prog − direct · std · feat"),
             ("progressive vs direct [lin,kd_feat]", "Prog − direct · Lin · feat"),
             ("progressive vs direct [perf,kd_feat]", "Prog − direct · Perf · feat"),
             ("output+feature vs output [std,direct]", "Feat − out · std · direct"),
             ("best-KD(direct,feat) vs CE [std]", "KD − CE · std"),
             ("lin vs std [kd_feat,direct]", "Lin − std · direct"),
             ("perf vs std [kd_feat,direct]", "Perf − std · direct")]
    cells, colours = [], []
    for c, _ in comps:
        row, col = [], []
        for d in DSS:
            r = st[(st.dataset == d) & (st.comparison == c)]
            if not len(r):
                row.append("–"); col.append("white"); continue
            r = r.iloc[0]
            p = r["p_mcnemar_holm"] if not pd.isna(r["p_mcnemar_holm"]) else r["p_holm"]
            star = "" if pd.isna(p) else ("***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "")
            row.append(f"{r['diff']:+.1f}{star}")
            col.append("white" if not star else ("#d4edda" if r["diff"] > 0 else "#f8d7da"))
        cells.append(row); colours.append(col)
    draw(cells, [c[1] for c in comps], DSN, colours, FIG / "stats_table.png", roww=2.6)
    print("[table_figures] main_table.png, stats_table.png")


if __name__ == "__main__":
    main()
