#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Top affected RBPs by mutation for a chosen metric (horizontal plot).

Input CSV schema:
RBP,Condition,Pearson_mean,Spearman_mean,AUROC_mean,AUPRC_mean,N
...

Example:
  python top_affected_rbps.py \
      --csv metrics_by_rbp.csv \
      --metric Pearson_mean \
      --topk 25 \
      --out_prefix rbp_mut_effects
"""

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--metric", required=True,
                    choices=["Pearson_mean", "Spearman_mean", "AUROC_mean", "AUPRC_mean"])
    ap.add_argument("--topk", type=int, default=20, help="How many RBPs to plot")
    ap.add_argument("--mode", choices=["affected", "improved"], default="affected",
                    help="affected: most negative Δ (Mutated-Original). improved: most positive Δ.")
    ap.add_argument("--out_prefix", default="rbp_mut_effects")
    args = ap.parse_args()

    # Style (clean, no grid, 12pt)
    plt.rcParams.update({
        "font.size": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.grid": False,
        "axes.facecolor": "white",
        "axes.edgecolor": "black"
    })

    df = pd.read_csv(args.csv)

    # Pivot to wide: one row per RBP with Original/Mutated columns
    wide = (df.pivot(index="RBP", columns="Condition")[args.metric]
              .rename(columns={"Original": "Original", "Mutated": "Mutated"}))

    # Drop RBPs missing either condition
    wide = wide.dropna(subset=["Original", "Mutated"])

    # Compute deltas
    wide["Delta"] = wide["Mutated"] - wide["Original"]  # negative = performance drop
    wide["PctChange"] = np.where(
        wide["Original"] != 0,
        100.0 * wide["Delta"] / np.abs(wide["Original"]),
        np.nan
    )

    # Rank
    if args.mode == "affected":
        ranked = wide.sort_values("Delta").head(args.topk)   # most negative
    else:
        ranked = wide.sort_values("Delta", ascending=False).head(args.topk)

    # Save table
    out_csv = f"{args.out_prefix}_{args.metric}_top_{args.mode}.csv"
    ranked.reset_index()[["RBP", "Original", "Mutated", "Delta", "PctChange"]].to_csv(out_csv, index=False)
    print(f"[ok] wrote: {out_csv}")

    # --- Horizontal dumbbell plot ---
    rbps = ranked.index.tolist()
    y = np.arange(len(rbps))

    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.35 * len(rbps))))

    # connecting lines
    ax.hlines(y, ranked["Original"], ranked["Mutated"], color="#8c8c8c", lw=1, zorder=1)

    # Original (teal) and Mutated (dark orange) points
    ax.scatter(ranked["Original"], y, color="#66C2A5", s=40, zorder=2, label="Original")
    ax.scatter(ranked["Mutated"],  y, color="#D55E00", s=40, zorder=3, label="Mutated")

    ax.set_yticks(y)
    ax.set_yticklabels(rbps)
    ax.set_xlabel(args.metric.replace("_mean", ""))
    ax.invert_yaxis()  # top = most affected
    ax.legend(frameon=False, loc="lower right")

    # Optional zero reference for metrics that cross 0 (e.g., Pearson/Spearman)
    xmin, xmax = ax.get_xlim()
    if xmin < 0 < xmax:
        ax.axvline(0, color="lightgray", lw=1)

    plt.tight_layout()
    out_png = f"{args.out_prefix}_{args.metric}_top_{args.mode}_horizontal.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[ok] saved horizontal plot: {out_png}")

if __name__ == "__main__":
    main()
