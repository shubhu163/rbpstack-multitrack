#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scatter of common TranscriptID–RBP pairs between Peak and Full regions.
Example:
  python scatter_peak_full.py \
      --peak peak.csv --full full.csv \
      --metric Pearson --out peak_vs_full_scatter.png
"""

import argparse, pandas as pd, matplotlib.pyplot as plt, numpy as np, seaborn as sns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--metric", default="Pearson",
                    help="Metric to compare (Pearson, Spearman, AUROC, AUPRC)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Font + clean style (no grid)
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.grid": False
    })
    sns.set_style("white")

    # Load data
    peak = pd.read_csv(args.peak)
    full = pd.read_csv(args.full)

    # Merge only common TranscriptID–RBP pairs
    merged = pd.merge(full, peak, on=["TranscriptID", "RBP"], suffixes=("_full", "_peak"))
    print(f"[ok] {len(merged)} common transcript–RBP pairs found")

    x = merged[f"{args.metric}_full"]
    y = merged[f"{args.metric}_peak"]

    # Compute correlations
    r = np.corrcoef(x, y)[0, 1]
    rho = x.corr(y, method="spearman")

    # Plot
    plt.figure(figsize=(6, 4))
    sns.scatterplot(x=x, y=y, s=15, color="#009E73", alpha=0.6) #green
    # sns.scatterplot(x=x, y=y, s=15, color="#D55E00", alpha=0.6) # orange

    plt.xlabel("Full")
    plt.ylabel("Peak")

    # Identity line (light grey)
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    plt.plot(lims, lims, color="grey", linewidth=1, linestyle="-")
    plt.xlim(lims); plt.ylim(lims)

    # plt.gca().set_aspect("equal", adjustable="box")

    # Correlation text
    plt.text(lims[0] + 0.05*(lims[1]-lims[0]),
             lims[1] - 0.1*(lims[1]-lims[0]),
             f"r = {r:.3f}\nρ = {rho:.3f}",
             fontsize=12, ha="left", va="top")

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[ok] saved scatter → {args.out}")

if __name__ == "__main__":
    main()
