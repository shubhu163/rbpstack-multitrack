#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Boxplot of test metric (default: Pearson r) stratified by test→train sequence similarity (MMseqs2).

Inputs
------
--metrics_csv : unified per-sample CSV from the violin/eval script, with columns like:
                TranscriptID,RBP,Pearson,Spearman,AUROC,AUPRC,ValidLen
--hits_tsv    : MMseqs convertalis TSV (no header), fields:
                query  target  pident  qcov  tcov  alnlen  evalue  bits
                Use: --format-output "query,target,pident,qcov,tcov,alnlen,evalue,bits"

Output
------
<outdir>/<metric>_by_similarity_boxplot.pdf
<outdir>/test_perf_with_similarity.csv  (merged reference)

Examples
--------
python pearson_by_similarity_boxplot.py \
  --metrics_csv eval_out/HepG2_backend_full_per_sample_metrics.csv \
  --hits_tsv hits.convertalis.tsv \
  --outdir sim_eval_out \
  --metric Pearson
"""

import argparse, os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt


def read_hits(path: str, min_qcov: float, min_tcov: float) -> pd.DataFrame:
    cols = ["query","target","pident","qcov","tcov","alnlen","evalue","bits"]
    df = pd.read_csv(path, sep="\t", names=cols, dtype={"query": str, "target": str})
    # coverage filter
    df = df[(df["qcov"] >= min_qcov) & (df["tcov"] >= min_tcov)].copy()
    if df.empty:
        return pd.DataFrame(columns=["TranscriptID","BestIdent","qcov","tcov","alnlen","evalue","bits"])
    # pick best hit per query by highest identity
    best_idx = df.groupby("query")["pident"].idxmax()
    best = df.loc[best_idx, ["query","pident","qcov","tcov","alnlen","evalue","bits"]].copy()
    best.rename(columns={"query":"TranscriptID","pident":"BestIdent"}, inplace=True)
    # unify transcript IDs (strip anything after first '|')
    best["TranscriptID"] = best["TranscriptID"].astype(str).str.split("|").str[0]
    return best


def bin_identity(x: float) -> str:
    if pd.isna(x): return "NoHit"
    if x <= 50:    return "≤50"
    if x <= 70:    return "50–70"
    if x <= 80:    return "70–80"
    if x <= 90:    return "80–90"
    return ">90"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics_csv", required=True,
                    help="Unified per-sample CSV from violin/eval script (must include TranscriptID and metric columns).")
    ap.add_argument("--hits_tsv",    required=True, help="MMseqs2 convertalis TSV (no header).")
    ap.add_argument("--outdir",      default="sim_eval_out")
    ap.add_argument("--min_qcov",    type=float, default=0.8)
    ap.add_argument("--min_tcov",    type=float, default=0.8)
    ap.add_argument("--metric",      default="Pearson",
                    help="Metric column to plot (Pearson, Spearman, AUROC, AUPRC). Default: Pearson")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load unified per-sample metrics and normalize IDs
    perf = pd.read_csv(args.metrics_csv)
    if "TranscriptID" not in perf.columns:
        raise ValueError("metrics_csv must contain 'TranscriptID'.")
    if args.metric not in perf.columns:
        raise ValueError(f"Requested metric '{args.metric}' not in CSV. "
                         f"Available: {list(perf.columns)}")
    perf["TranscriptID"] = perf["TranscriptID"].astype(str).str.split("|").str[0]

    # Best hit per test transcript
    best = read_hits(args.hits_tsv, args.min_qcov, args.min_tcov)

    # Merge + bin
    merged = perf.merge(best, on="TranscriptID", how="left")
    merged["IdentBin"] = merged["BestIdent"].apply(bin_identity)

    # Save merged (handy for audits / later plots)
    merged_path = os.path.join(args.outdir, "test_perf_with_similarity.csv")
    merged.to_csv(merged_path, index=False)
    print(f"[ok] wrote {merged_path} (n={len(merged)})")

    # Prepare for boxplot
    order  = ["NoHit","≤50","50–70","70–80","80–90",">90"]
    metric_series = pd.to_numeric(merged[args.metric], errors="coerce")

    counts = merged.groupby("IdentBin")[args.metric].count().reindex(order).fillna(0).astype(int)
    tick_labels = [f"{b}\n(n={counts.get(b,0)})" for b in order]
    data = [metric_series[merged["IdentBin"]==b].dropna().values for b in order]

    if any(len(arr) > 0 for arr in data):
        plt.figure(figsize=(9,5))
        # Matplotlib 3.9+: use 'tick_labels' to avoid deprecation warnings
        plt.boxplot(data, tick_labels=tick_labels, showfliers=False)
        plt.title(f"Test {args.metric} stratified by max train similarity")
        plt.xlabel(f"Max % identity to any train transcript (qcov≥{args.min_qcov}, tcov≥{args.min_tcov})")
        plt.ylabel(args.metric)

        # Y-limits: correlations vs PR metrics
        if args.metric.upper() in ("AUROC","AUPRC"):
            plt.ylim(0.0, 1.05)
        else:
            plt.ylim(-1.0, 1.05)

        plt.grid(alpha=0.3, axis="y")
        plt.tight_layout()
        out_pdf = os.path.join(args.outdir, f"{args.metric}_by_similarity_boxplot.pdf")
        plt.savefig(out_pdf)
        plt.close()
        print(f"[ok] wrote {out_pdf}")
    else:
        print("[warn] No non-empty bins; nothing to plot.")

    # Summary to stdout
    summary = merged.groupby("IdentBin")[args.metric].agg(["count","mean","median"]).reindex(order)
    print(f"\n[summary] {args.metric} by bin:")
    print(summary)


if __name__ == "__main__":
    main()
