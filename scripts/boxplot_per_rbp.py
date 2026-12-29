#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-RBP boxplots from a per-sample metrics CSV (no extra CSV outputs).

Reads the per-sample CSV produced by the unified evaluation/violin script and
plots a per-RBP boxplot for a chosen metric (Pearson/Spearman/AUROC/AUPRC),
optionally restricted to the top-N RBPs by mean of that metric.

Output filename is auto-derived like the unified script:
  <outdir>/<cell>_<backend>_<mode>_boxplot_perRBP_<metric>[ _topN].pdf

Examples
--------
# Top 30 RBPs by mean Pearson
python boxplot_per_rbp_from_csv.py \
  --csv eval_out/HEPG2_rinalmo_peaks_per_sample_metrics.csv \
  --metric Pearson --topN 30 --outdir eval_out

# All RBPs by AUROC
python boxplot_per_rbp_from_csv.py \
  --csv eval_out/HEPG2_rinalmo_full_per_sample_metrics.csv \
  --metric AUROC --outdir eval_out
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def infer_tags_from_csv_path(csv_path: str):
    """
    Try to infer (cell, backend, mode) from CSV filename produced by unified script:
      <cell>_<backend>_<mode>_per_sample_metrics.csv
    Returns (cell, backend, mode) or (None, None, None) if no match.
    """
    base = os.path.basename(csv_path)
    m = re.match(r"(?P<cell>[^_]+)_(?P<backend>[^_]+)_(?P<mode>peaks|full)_per_sample_metrics\.csv$", base)
    if m:
        return m.group("cell"), m.group("backend"), m.group("mode")
    return None, None, None


def derive_output_path(outdir: str, csv_path: str, df: pd.DataFrame, metric: str, topN: int | None):
    """
    Build output filename like unified script. Priority:
      1) Parse from CSV filename
      2) Use df columns 'CellLine'/'Cell' and 'Backend' and 'Mode'
      3) Fall back to ('Manual_CSV','unknown','peaks')
    """
    cell, backend, mode = infer_tags_from_csv_path(csv_path)

    if cell is None or backend is None or mode is None:
        # Try from DataFrame metadata columns if present
        cell = cell or (df["CellLine"].iloc[0] if "CellLine" in df.columns and len(df) else None)
        cell = cell or (df["Cell"].iloc[0] if "Cell" in df.columns and len(df) else None)
        backend = backend or (df["Backend"].iloc[0] if "Backend" in df.columns and len(df) else None)
        mode = mode or (df["Mode"].iloc[0] if "Mode" in df.columns and len(df) else None)

    # Final fallbacks
    cell = str(cell) if cell else "Manual_CSV"
    backend = str(backend) if backend else "unknown"
    mode = str(mode) if mode in ("peaks", "full") else "peaks"

    tn = f"_top{int(topN)}" if (topN is not None and topN > 0) else ""
    fname = f"{cell}_{backend}_{mode}_boxplot_perRBP_{metric}{tn}.pdf"
    return os.path.join(outdir, fname), cell, backend, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="Per-sample metrics CSV from unified_eval.py (must contain RBP and the chosen metric).")
    ap.add_argument("--outdir", required=True, help="Directory to save the PDF.")
    ap.add_argument("--metric", choices=["Pearson", "Spearman", "AUROC", "AUPRC"], default="Pearson",
                    help="Which metric to plot per-RBP.")
    ap.add_argument("--topN", type=int, default=0, help="If >0, show only the top-N RBPs by mean of the chosen metric.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)

    # Basic checks
    if "RBP" not in df.columns:
        raise ValueError("CSV must contain column 'RBP'.")
    if args.metric not in df.columns:
        raise ValueError(f"CSV must contain column '{args.metric}'.")

    # Clean numeric metric
    df[args.metric] = pd.to_numeric(df[args.metric], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    # Compute per-RBP stats for sorting (in-memory; no CSV output)
    grp = df.groupby("RBP", dropna=False)[args.metric]
    means = grp.mean()
    # Sort RBPs by mean metric (descending)
    rbps_sorted = means.sort_values(ascending=False).index.tolist()

    # Apply topN if requested
    if args.topN and args.topN > 0:
        rbps_sorted = rbps_sorted[: args.topN]

    # Collect box data
    box_data = [df.loc[df["RBP"] == rbp, args.metric].dropna().astype(float).values for rbp in rbps_sorted]

    # Derive output path & title
    out_pdf, cell, backend, mode = derive_output_path(args.outdir, args.csv, df, args.metric, args.topN)
    title_suffix = f"(topN={args.topN})" if (args.topN and args.topN > 0) else "(all RBPs)"
    title = f"{cell} {backend} {mode} — Per-RBP {args.metric} {title_suffix}"

    # Plot
    plt.figure(figsize=(max(8, 0.35 * max(1, len(rbps_sorted))), 6))
    bp = plt.boxplot(
        box_data,
        labels=rbps_sorted,
        showmeans=True,
        meanline=True,
        vert=True,
        patch_artist=True  # nicer fill
    )
    # Light styling
    for patch in bp['boxes']:
        patch.set(facecolor="#DDEAF6", edgecolor="#4A6FA5", linewidth=1.2)
    for whisker in bp['whiskers']:
        whisker.set(color="#4A6FA5", linewidth=1.0)
    for cap in bp['caps']:
        cap.set(color="#4A6FA5", linewidth=1.0)
    for median in bp['medians']:
        median.set(color="#D35454", linewidth=1.5)
    for mean in bp['means']:
        mean.set(color="#2E8B57", linewidth=1.5)

    plt.xticks(rotation=45, ha='right')  # tilt 45° and right-align
    plt.ylabel(args.metric)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(out_pdf, dpi=220)
    plt.close()
    print(f"[ok] wrote boxplot: {out_pdf}")


if __name__ == "__main__":
    main()
