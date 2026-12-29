#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Horizontal heatmap of TOP-20 RBPs common to HepG2 and K562 (mean Pearson per RBP)
without numbers inside cells.
"""

import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hep", required=True)
    ap.add_argument("--k562", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vmin", type=float, default=0.60)
    ap.add_argument("--vmax", type=float, default=1.00)
    args = ap.parse_args()

    # ---------------- Style ----------------
    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 12
    })

    # ---------------- Load ----------------
    hep = pd.read_csv(args.hep)
    k62 = pd.read_csv(args.k562)

    # Mean Pearson per RBP
    hep_m = hep.groupby("RBP")["Pearson"].mean().rename("HepG2")
    k62_m = k62.groupby("RBP")["Pearson"].mean().rename("K562")

    # Common RBPs
    M = pd.concat([hep_m, k62_m], axis=1, join="inner").dropna()
    M["MeanBoth"] = M[["HepG2", "K562"]].mean(axis=1)
    M["Delta"] = M["K562"] - M["HepG2"]

    # Pick top 20 RBPs by overall mean
    top = (M.sort_values(["MeanBoth","Delta"], ascending=[False, False])
             .head(50)
             .sort_values(["MeanBoth","Delta"], ascending=[True, True]))

    # Transpose for horizontal layout
    data = top[["HepG2","K562"]].T  # rows = cell lines, cols = RBPs

    # ---------------- Plot ----------------
    plt.figure(figsize=(25,7))
    ax = sns.heatmap(
        data,
        cmap="Blues",         
        vmin=args.vmin, vmax=args.vmax,
        cbar_kws={"label": "Mean Pearson"},
        linewidths=0.4, linecolor="white",
        annot=True  # <— no numbers
    )

    # ax.set_xlabel("RBP")
    # ax.set_ylabel("Cell Line")
    # ax.set_title("Top 20 RBPs — Mean Pearson (HepG2 vs K562)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[ok] saved horizontal heatmap → {args.out}")

if __name__ == "__main__":
    main()
