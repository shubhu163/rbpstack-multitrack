
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Boxplot of test metric (default: Pearson r) stratified by test→train similarity (MMseqs2),
with bin shift:
  >90 → 80–90
  80–90 → 70–80
but the >90 bin is still drawn (likely empty) for clarity.

Also reports the UNIQUE number of transcripts per bin.

Inputs
------
--metrics_csv : unified per-sample CSV from the violin/eval script, with columns like:
                TranscriptID,RBP,Pearson,Spearman,AUROC,AUPRC,ValidLen
--hits_tsv    : MMseqs2 convertalis TSV without header:
                query  target  pident  qcov  tcov  alnlen  evalue  bits

Usage
-----
python pearson_by_similarity_boxplot_v2.py \
  --metrics_csv eval_out/HepG2_rinalmo_full_per_sample_metrics.csv \
  --hits_tsv hits.convertalis.tsv \
  --outdir sim_eval_out \
  --metric Pearson
"""

import argparse, os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_hits(path, min_qcov, min_tcov):
    cols = ["query","target","pident","qcov","tcov","alnlen","evalue","bits"]
    df = pd.read_csv(path, sep="\t", names=cols, dtype={"query":str,"target":str})
    df = df[(df.qcov >= min_qcov) & (df.tcov >= min_tcov)].copy()
    if df.empty:
        return pd.DataFrame(columns=["TranscriptID","BestIdent"])
    # best match per test (query) by highest % identity
    best = df.loc[df.groupby("query")["pident"].idxmax(), ["query","pident"]].copy()
    best.rename(columns={"query":"TranscriptID","pident":"BestIdent"}, inplace=True)
    # unify transcript ID format
    best["TranscriptID"] = best["TranscriptID"].astype(str).str.split("|").str[0]
    return best


def base_bin(x):
    if pd.isna(x): return "NoHit"
    if x <= 50:    return "≤50"
    if x <= 70:    return "50–70"
    if x <= 80:    return "70–80"
    if x <= 90:    return "80–90"
    return ">90"


def remap_bin(b):
    # shift 80–90 down, but keep >90 label (no samples remain there)
    if b == ">90":   return "80–90"
    if b == "80–90": return "70–80"
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", required=True,
                    help="Unified per-sample CSV from violin/eval script (must include TranscriptID and the chosen metric column).")
    ap.add_argument("--hits_tsv", required=True, help="MMseqs2 convertalis TSV (no header).")
    ap.add_argument("--outdir", default="sim_eval_out")
    ap.add_argument("--metric", default="Pearson",
                    help="Metric column to plot (e.g., Pearson, Spearman, AUROC, AUPRC). Default: Pearson")
    ap.add_argument("--min_qcov", type=float, default=0.8)
    ap.add_argument("--min_tcov", type=float, default=0.8)
    ap.add_argument("--rbp", default=None, help="If set, filter to a single RBP by name.")
    ap.add_argument("--min_valid_len", type=int, default=None,
                    help="If set, require ValidLen >= this value.")
    ap.add_argument("--ylim", type=float, nargs=2, default=None,
                    help="Optional y-limits, e.g., --ylim 0 1.05")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # --- Load unified per-sample metrics CSV ---
    perf = pd.read_csv(args.metrics_csv)
    if "TranscriptID" not in perf.columns:
        raise ValueError("metrics_csv must contain 'TranscriptID' column.")
    if args.metric not in perf.columns:
        raise ValueError(f"metrics_csv missing requested metric column '{args.metric}'. "
                         f"Available: {list(perf.columns)}")

    # Optional filters
    perf["TranscriptID"] = perf["TranscriptID"].astype(str).str.split("|").str[0]
    if args.rbp:
        if "RBP" not in perf.columns:
            raise ValueError("metrics_csv missing 'RBP' column, required when --rbp is used.")
        before = len(perf)
        perf = perf.loc[perf["RBP"] == args.rbp].copy()
        print(f"[info] Filtered RBP={args.rbp}: {before} → {len(perf)} rows")
    if args.min_valid_len is not None:
        if "ValidLen" not in perf.columns:
            raise ValueError("metrics_csv missing 'ValidLen' column, required when --min_valid_len is used.")
        before = len(perf)
        perf = perf.loc[perf["ValidLen"] >= args.min_valid_len].copy()
        print(f"[info] Filtered ValidLen≥{args.min_valid_len}: {before} → {len(perf)} rows")

    # --- Read MMseqs2 best hit similarity ---
    best = read_hits(args.hits_tsv, args.min_qcov, args.min_tcov)

    # --- Merge & bin ---
    merged = perf.merge(best, on="TranscriptID", how="left")
    merged["IdentBin_base"] = merged["BestIdent"].apply(base_bin)
    merged["IdentBin"] = merged["IdentBin_base"].apply(remap_bin)

    merged_path = os.path.join(args.outdir, "ideal_test_similarity_v2.csv")
    merged.to_csv(merged_path, index=False)
    print(f"[ok] wrote {merged_path} (n={len(merged)})")

    # --- Prepare data for boxplot ---
    order = ["NoHit","50–70","70–80","80–90",">90"]
    metric_series = pd.to_numeric(merged[args.metric], errors="coerce")

    # Total rows per bin (samples, may include multiple RBPs per transcript)
    row_counts = merged.groupby("IdentBin")[args.metric].count().reindex(order).fillna(0).astype(int)
    # UNIQUE transcripts per bin
    uniq_transcripts = merged.groupby("IdentBin")["TranscriptID"].nunique().reindex(order).fillna(0).astype(int)

    # Data arrays for the boxplot (metric values per bin)
    data = [metric_series[merged["IdentBin"]==b].dropna().values for b in order]

    # Tick labels include both counts
    tick_labels = [f"{b}\n(n={row_counts.get(b,0)}, uniqT={uniq_transcripts.get(b,0)})" for b in order]

    # --- Plot ---
    plt.figure(figsize=(10,5))
    bp = plt.boxplot(data, labels=tick_labels, showfliers=False)

    # Titles & labels
    pretty_metric = args.metric
    plt.title(f"Test {pretty_metric} by sequence similarity")
    plt.xlabel(f"Max % identity to any train transcript (qcov≥{args.min_qcov}, tcov≥{args.min_tcov})\n"
               f"n = total samples, uniqT = unique transcripts")
    plt.ylabel(pretty_metric)

    # Y-limits: auto unless specified
    if args.ylim is not None:
        plt.ylim(args.ylim[0], args.ylim[1])
    else:
        if args.metric.upper() in ("AUROC","AUPRC"):
            plt.ylim(0.0, 1.05)
        else:
            plt.ylim(-1.0, 1.05)

    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    out_pdf = os.path.join(args.outdir, f"{args.metric}_by_similarity_boxplot_v2.pdf")
    plt.savefig(out_pdf)
    plt.close()
    print(f"[ok] wrote {out_pdf}")

    # --- Summary (print) ---
    summary = merged.groupby("IdentBin")[args.metric].agg(["count","mean","median"]).reindex(order)
    summary["uniq_transcripts"] = uniq_transcripts
    print("\n[summary] " + args.metric + " by remapped bin:")
    print(summary)


if __name__ == "__main__":
    main()
