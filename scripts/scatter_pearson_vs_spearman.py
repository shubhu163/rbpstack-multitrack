#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scatter of per-sample correlations using the CSV produced previously
(e.g., *_test_corr_metrics.csv from test_violin_corr_only.py).

Plotted: one point per (TranscriptID, RBP), x=Pearson, y=Spearman.

Usage:
  python scatter_corr_from_csv.py \
    --csv eval_out/HepG2_rinalmo_test_corr_metrics.csv \
    --outpdf eval_out/HepG2_rinalmo_scatter_Pearson_vs_Spearman.pdf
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
    ap.add_argument("--csv", required=True, help="Per-sample correlation CSV (with columns: Pearson, Spearman).")
    ap.add_argument("--outpdf", required=True, help="Output pdf path for the scatter.")
    ap.add_argument("--alpha", type=float, default=0.4, help="Point alpha.")
    ap.add_argument("--s",     type=float, default=10.0, help="Point size.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    x = pd.to_numeric(df["Pearson"], errors="coerce").values
    y = pd.to_numeric(df["Spearman"], errors="coerce").values
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]

    if x.size == 0:
        print("[warn] no finite Pearson/Spearman values found.")
        return

    # Axes range
    lo = min(x.min(), y.min(), -0.1)
    hi = max(x.max(), y.max(), 1.0)

    # Correlation between the two correlation metrics (just for annotation)
    def _robust_r(a, b):
        if a.size < 2: return np.nan
        va, vb = a.var(), b.var()
        if va <= 1e-12 or vb <= 1e-12: return np.nan
        az, bz = a - a.mean(), b - b.mean()
        return float(np.clip((az * bz).mean() / (np.sqrt(va) * np.sqrt(vb)), -1, 1))
    r_xy = _robust_r(x, y)

    plt.figure(figsize=(6.2, 6.0))
    plt.scatter(x, y, s=args.s, alpha=args.alpha, linewidths=0)
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.0)  # y=x
    plt.xlim(lo, hi); plt.ylim(lo, hi)
    plt.xlabel("Pearson r (true vs predicted)")
    plt.ylabel("Spearman ρ (true vs predicted)")
    plt.title(f"Per-sample correlations (n={x.size}, r_xy={np.nan_to_num(r_xy):.3f})")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.outpdf), exist_ok=True)
    plt.savefig(args.outpdf, dpi=220)
    plt.close()
    print(f"[ok] wrote scatter: {args.outpdf}")

if __name__ == "__main__":
    main()
