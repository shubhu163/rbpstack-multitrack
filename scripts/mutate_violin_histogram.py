#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Make grouped violins and overlaid histograms from a per-sample CSV produced by eval_mutate_peaks.py.

CSV schema needed:
  TranscriptID,RBP,Condition,Pearson,Spearman,AUROC,AUPRC,ValidLen

Examples:
  python plot_mut_violins_hist.py \
    --csv eval_out_mut/HepG2_rinalmo_peaks_mutstudy_per_sample.csv \
    --metric Pearson \
    --out_prefix hep_peaks_mutstudy

  # With filters and custom bins
  python plot_mut_violins_hist.py \
    --csv eval_out_mut/HepG2_rinalmo_peaks_mutstudy_per_sample.csv \
    --metric AUROC --rbps rbps_common70.txt --min_valid_len 50 \
    --bins 50 --out_prefix hep_peaks_mutstudy_auroc
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Global style: all fonts size 12 (thesis-friendly)
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12
})

VALID_METRICS = {"Pearson", "Spearman", "AUROC", "AUPRC"}

def load_rbps_filter(path: str | None):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"[WARN] RBP filter file not found: {p}")
        return None
    with p.open() as fh:
        names = [ln.strip() for ln in fh if ln.strip()]
    return set(names) if names else None

def make_grouped_violin(df: pd.DataFrame, metrics: list[str], out_path: str, title: str = ""):
    tidy = df[metrics + ["Condition"]].melt(
        id_vars="Condition", value_vars=metrics,
        var_name="Metric", value_name="Score"
    )
    tidy = tidy.replace([np.inf, -np.inf], np.nan).dropna(subset=["Score"])

    plt.figure(figsize=(10, 5))
    try:
        ax = sns.violinplot(
            data=tidy, x="Metric", y="Score",
            hue="Condition", inner="box", cut=0,
            density_norm="width", palette="Set2"
        )
    except TypeError:
        # seaborn < 0.13 fallback
        ax = sns.violinplot(
            data=tidy, x="Metric", y="Score",
            hue="Condition", inner="box", cut=0,
            scale="width", palette="Set2"
        )
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    if title:
        ax.set_title(title)
    ax.legend(title="Condition", loc="center left",
              bbox_to_anchor=(1.02, 0.5), frameon=False)
    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Grouped violins → {out_path}")

def make_overlaid_hist(df: pd.DataFrame, metric: str, out_path: str, bins: int):
    # Split by condition
    if "Condition" not in df.columns:
        raise SystemExit("CSV must contain a 'Condition' column.")
    if metric not in df.columns:
        raise SystemExit(f"Metric '{metric}' not found in CSV columns.")

    dat_o = df.loc[df["Condition"] == "Original", metric].replace([np.inf, -np.inf], np.nan).dropna()
    dat_m = df.loc[df["Condition"] == "Mutated",  metric].replace([np.inf, -np.inf], np.nan).dropna()

    # Overlaid histograms
    plt.figure(figsize=(7, 5))
    plt.hist(dat_o, bins=bins, alpha=0.6, label="Original", density=False)
    plt.hist(dat_m, bins=bins, alpha=0.6, label="Mutated",  density=False)
    plt.xlabel(metric)
    plt.ylabel("Count")
    # plt.title(f"{metric}: Original vs Mutated")
    plt.legend(frameon=False)
    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Overlaid histogram → {out_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Per-sample CSV (has Condition, metrics columns)")
    ap.add_argument("--out_prefix", required=True, help="Prefix for output files (no extension)")
    ap.add_argument("--metric", default="Pearson",
                    help="Which single metric to use for the histogram (Pearson, Spearman, AUROC, AUPRC)")
    ap.add_argument("--metrics", nargs="+",
                    default=["Pearson", "Spearman", "AUROC", "AUPRC"],
                    help="Metrics to include in the grouped violin")
    ap.add_argument("--rbps", help="Optional TXT with RBPs to include (one per line)")
    ap.add_argument("--min_valid_len", type=int, default=None,
                    help="Keep rows with ValidLen >= this value")
    ap.add_argument("--bins", type=int, default=40, help="Histogram bins")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Basic checks
    if "Condition" not in df.columns:
        raise SystemExit("CSV must contain a 'Condition' column (Original/Mutated).")
    # Validate chosen metric
    if args.metric not in VALID_METRICS:
        raise SystemExit(f"--metric must be one of {sorted(VALID_METRICS)}")

    # Optional filters
    rbp_filter = load_rbps_filter(args.rbps)
    if rbp_filter:
        df = df[df["RBP"].isin(rbp_filter)]
    if args.min_valid_len is not None and "ValidLen" in df.columns:
        df = df[df["ValidLen"].astype(float) >= float(args.min_valid_len)]

    # Violin (multi-metric)
    use_metrics = [m for m in args.metrics if m in df.columns]
    if not use_metrics:
        raise SystemExit(f"No valid metrics from {args.metrics} found in CSV.")
    violin_out = f"{args.out_prefix}_violins.pdf"
    make_grouped_violin(df, use_metrics, violin_out, title="Original vs Mutated (Peaks)")

    # Overlaid histogram (single metric)
    hist_out = f"{args.out_prefix}_hist_{args.metric}.pdf"
    make_overlaid_hist(df, args.metric, hist_out, bins=args.bins)

if __name__ == "__main__":
    main()
