#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined violin plot of multiple metrics for two cell lines (side-by-side).

Each CSV must have:
  TranscriptID,RBP,Pearson,Spearman,AUROC,AUPRC,ValidLen

Usage:
  python combined_violins_simple.py \
    --csv_a hep.csv --label_a HepG2 \
    --csv_b k562.csv --label_b K562 \
    --out combined_violin.png
"""

import argparse, pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_a", required=True)
    ap.add_argument("--csv_b", required=True)
    ap.add_argument("--label_a", required=True)
    ap.add_argument("--label_b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", nargs="+",
                    default=["Pearson","Spearman","AUROC","AUPRC"])
    ap.add_argument("--min_valid_len", type=float, default=None)
    args = ap.parse_args()

    # Set global font size
    matplotlib.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12
    })

    # Load + tag
    a = pd.read_csv(args.csv_a)
    b = pd.read_csv(args.csv_b)
    a["Cell"] = args.label_a
    b["Cell"] = args.label_b
    df = pd.concat([a, b], ignore_index=True)

    # Optional filter
    if args.min_valid_len is not None:
        df = df[df["ValidLen"].astype(float) >= args.min_valid_len]

    # Tidy melt for seaborn
    tidy = df.melt(id_vars="Cell",
                   value_vars=args.metrics,
                   var_name="Metric", value_name="Score")
    tidy = tidy.replace([np.inf, -np.inf], np.nan).dropna(subset=["Score"])

    # Plot
    plt.figure(figsize=(6,4.5), dpi=150)
    try:
        ax = sns.violinplot(
            data=tidy, x="Metric", y="Score",
            hue="Cell", inner="box", cut=0,
            density_norm="width", palette="Set2"
        )
    except TypeError:
        ax = sns.violinplot(
            data=tidy, x="Metric", y="Score",
            hue="Cell", inner="box", cut=0,
            scale="width", palette="Set2"
        )

    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="Cell Line", loc="center left",
              bbox_to_anchor=(1.02,0.5), frameon=False)
    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Saved combined violin → {args.out}")

if __name__ == "__main__":
    main()
