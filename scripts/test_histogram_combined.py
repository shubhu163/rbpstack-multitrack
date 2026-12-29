#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

Examples
--------
# Peaks CSV (Pearson), filter to PeakBuffer=20
python hist_from_csv_dynamic.py \
  --csv eval_out/HEPG2_rinalmo_peaks_per_sample_metrics.csv \
  --mode peaks --metric Pearson --bins 50 --peak_buffer 20 --outdir eval_out

# Full CSV (Spearman)
python hist_from_csv_dynamic.py \
  --csv eval_out/HEPG2_rinalmo_full_per_sample_metrics.csv \
  --mode full --metric Spearman --bins 60 --outdir eval_out
"""

import os
import re
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


def parse_thresholds(s: str):
    if not s:
        return []
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            out.append(float(tok))
    return out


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


def derive_output_path(outdir: str, csv_path: str, df: pd.DataFrame,
                       mode_cli: str, metric: str, peak_buffer: int | None):
    """
    Build output filename like unified script.
    Priority:
      1) Parse from CSV filename
      2) Use df columns 'CellLine'/'Cell' and 'Backend' and 'Mode'
      3) Fall back to ('ManualCSV','unknown', mode_cli)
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
    mode = str(mode) if mode in ("peaks", "full") else mode_cli

    buf_tag = f"_buf{int(peak_buffer)}" if isinstance(peak_buffer, int) else ""
    fname = f"{cell}_{backend}_{mode}_hist_{metric}{buf_tag}.pdf"
    return os.path.join(outdir, fname), cell, backend, mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Per-sample metrics CSV from unified_eval.py")
    ap.add_argument("--mode", choices=["peaks", "full"], default="peaks",
                    help="Expected scope for labeling if not inferable from filename/CSV.")
    ap.add_argument("--peak_buffer", type=int, default=None,
                    help="If provided and CSV has PeakBuffer column, filter to PeakBuffer == this value.")
    ap.add_argument("--metric", choices=["Pearson", "Spearman"], default="Pearson",
                    help="Which per-sample metric to histogram.")
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--thresholds", default="0.8,0.6",
                    help="Comma-separated thresholds to annotate, e.g. '0.9,0.8,0.6'.")
    ap.add_argument("--title", default=None, help="Custom plot title (otherwise auto).")
    ap.add_argument("--outdir", default="./eval_out", help="Directory to save the figure with dynamic name.")
    args = ap.parse_args()

    # ---- Load CSV ----
    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"--csv not found: {args.csv}")

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)

    if args.metric not in df.columns:
        raise KeyError(f"Column {args.metric!r} not found in CSV. Available: {list(df.columns)}")

    # ---- Optional PeakBuffer filter ----
    n0 = len(df)
    if args.peak_buffer is not None:
        if "PeakBuffer" in df.columns:
            before = len(df)
            df = df[df["PeakBuffer"].fillna(-999).astype(int) == int(args.peak_buffer)]
            print(f"[info] Filtered by PeakBuffer == {args.peak_buffer}: {before} -> {len(df)}")
        else:
            print("[warn] --peak_buffer provided but 'PeakBuffer' column not present; ignoring.")

    # ---- Values ----
    vals = (
        pd.to_numeric(df[args.metric], errors="coerce")
          .replace([np.inf, -np.inf], np.nan)
          .dropna()
          .to_numpy(dtype=float)
    )
    if vals.size == 0:
        print(f"[warn] No finite {args.metric} values after filtering. Original rows: {n0}, remaining: {len(df)}")
        return

    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    std_val = float(np.std(vals))
    min_val = float(np.min(vals))
    max_val = float(np.max(vals))

    thresholds = parse_thresholds(args.thresholds)
    thr_fracs = [(float((vals > t).mean() * 100.0), float(t)) for t in thresholds]

    # ---- Derive output path & title ----
    out_path, cell, backend, mode = derive_output_path(
        args.outdir, args.csv, df, args.mode, args.metric, args.peak_buffer
    )

    if args.title:
        title = args.title
    else:
        buf_txt = f" [buffer={args.peak_buffer}]" if (mode == "peaks" and args.peak_buffer is not None) else ""
        title = f"{args.metric} histogram — {cell}_{backend}_{mode} (n={vals.size}){buf_txt}"

    # ---- Console summary ----
    print(f"Source CSV: {args.csv}")
    print(f"Derived tags: cell={cell} backend={backend} mode={mode}")
    print(f"Rows: original n={n0}, after filters n={len(df)}, finite {args.metric} n={vals.size}")
    print(f"{args.metric}: mean={mean_val:.3f} median={median_val:.3f} std={std_val:.3f} "
          f"min={min_val:.3f} max={max_val:.3f}")
    for frac, t in thr_fracs:
        print(f">{t:g} fraction: {frac:.1f}%")

    # ---- Plot ----
    plt.figure(figsize=(8, 5))
    plt.hist(vals, bins=args.bins, edgecolor="black", alpha=0.8)
    plt.axvline(mean_val, linestyle="--", linewidth=2, label=f"Mean = {mean_val:.2f}")
    plt.axvline(median_val, linestyle="--", linewidth=2, label=f"Median = {median_val:.2f}")
    for frac, t in thr_fracs:
        plt.axvline(t, linestyle=":", linewidth=2, label=f">{t:g} = {frac:.1f}%")
    plt.title(title)
    plt.xlabel(args.metric)
    plt.ylabel("Count")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[ok] wrote {out_path}")


if __name__ == "__main__":
    main()
