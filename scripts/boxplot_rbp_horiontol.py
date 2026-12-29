#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Per-RBP mean Pearson r (CSV mode).

Reads a per-sample CSV (one row per TranscriptID–RBP pair) that contains at least:
    - RBP          (string)
    - Pearson      (float)
Optional columns (ignored if missing): RBP_idx, ValidLen, TranscriptID

Outputs:
    - <outdir>/test_per_rbp_pearson_stats.csv
    - <outdir>/test_per_rbp_mean_pearson[_topN].png
    - (optional) <outdir>/test_per_sample_pearson_hist.pdf

Usage:
  python per_rbp_from_csv.py \
      --csv eval_out/K562_rinalmo-giga_test_per_sample_pearson.csv \
      --outdir eval_out \
      --topN 0 \
      --bins 50 \
      --min_n 1
"""

import os
import argparse
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Per-sample CSV with columns RBP, Pearson (and optionally RBP_idx, ValidLen, TranscriptID).")
    ap.add_argument("--outdir", default="./eval_out", help="Directory to write outputs.")
    ap.add_argument("--topN", type=int, default=0, help="If >0, plot only the top-N RBPs by mean Pearson; else all.")
    ap.add_argument("--bins", type=int, default=50, help="Bins for the optional overall histogram.")
    ap.add_argument("--min_n", type=int, default=1, help="Minimum number of samples per RBP to include in stats/plot.")
    ap.add_argument("--title_prefix", default="", help="Optional prefix for plot titles and filenames (e.g., cell line).")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load CSV
    df = pd.read_csv(args.csv)
    need = {"RBP", "Pearson"}
    missing = need - set(df.columns)
    if missing:
        raise RuntimeError(f"CSV is missing required columns: {missing}")

    # Keep only finite Pearson values
    df = df.copy()
    df["Pearson"] = pd.to_numeric(df["Pearson"], errors="coerce")
    df = df[np.isfinite(df["Pearson"])]

    # Aggregate per RBP
    grp = df.groupby("RBP")["Pearson"]
    stats = grp.agg(n="count",
                    mean="mean",
                    median="median",
                    std="std").reset_index()
    # sem: std / sqrt(n); if n==1 -> 0.0
    stats["sem"] = stats.apply(lambda r: (r["std"] / np.sqrt(r["n"])) if r["n"] > 1 and np.isfinite(r["std"]) else (0.0 if r["n"] == 1 else np.nan), axis=1)

    # Filter by min_n
    before = len(stats)
    stats = stats[stats["n"] >= max(1, args.min_n)]
    if len(stats) < before:
        print(f"[info] filtered RBPs with n < {args.min_n}: kept {len(stats)} / {before}")

    # Sort by mean desc
    stats = stats.sort_values("mean", ascending=False, na_position="last")

    # Save stats CSV
    # Use a tidy, stable name regardless of original config
    stats_csv = os.path.join(args.outdir, "test_per_rbp_pearson_stats.csv")
    stats.to_csv(stats_csv, index=False)
    print(f"[ok] wrote per-RBP stats CSV: {stats_csv}")

    # Prepare plotting subset (topN if requested)
    plot_df = stats.copy()
    if args.topN and args.topN > 0:
        plot_df = plot_df.head(args.topN)

    # Horizontal bar plot with SEM
    if not plot_df.empty:
        fig_h = max(4, 0.25 * len(plot_df))
        plt.figure(figsize=(10, fig_h))
        y_pos = np.arange(len(plot_df))

        means = plot_df["mean"].values
        sems  = plot_df["sem"].values
        labels = [f"{rbp} (n={int(n)})" for rbp, n in zip(plot_df["RBP"].values, plot_df["n"].values)]

        plt.barh(y_pos, means, xerr=sems, alpha=0.85, edgecolor="black")
        plt.yticks(y_pos, labels)
        plt.xlabel("Mean Pearson r (test)")
        title_prefix = (args.title_prefix + " — ") if args.title_prefix else ""
        plt.title(f"{title_prefix}Mean Pearson per RBP (topN={args.topN if args.topN else 'all'}, min_n={args.min_n})")
        plt.gca().invert_yaxis()
        plt.grid(axis="x", alpha=0.3)
        plt.tight_layout()

        suffix = f"_top{args.topN}" if (args.topN and args.topN > 0) else ""
        bar_png = os.path.join(args.outdir, f"test_per_rbp_mean_pearson{suffix}.pdf")
        plt.savefig(bar_png, dpi=150)
        plt.close()
        print(f"[ok] wrote per-RBP mean Pearson bar plot: {bar_png}")
    else:
        print("[warn] No RBPs to plot after filtering.")



    # Console summary
    print("\nTop 10 RBPs by mean Pearson:")
    cols_show = ["RBP", "n", "mean", "median", "std", "sem"]
    print(plot_df[cols_show].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
