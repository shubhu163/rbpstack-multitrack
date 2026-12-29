#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Test→Train overlap proof from MMseqs2 convertalis, with proper NoHit handling.

Inputs:
  --hits_tsv     : MMseqs2 convertalis TSV (no header):
                   query  target  pident  qcov  tcov  alnlen  evalue  bits
  --metrics_csv  : CSV containing TranscriptID column (e.g., your per-sample metrics)
                   Used to enumerate ALL test TranscriptIDs so 'NoHit' is represented.

Outputs (in --outdir):
  - best_identity_ecdf.pdf
  - best_identity_bins_stackedbar.pdf
  - best_identity_bins.csv
  - console summary of exact/near duplicates
"""

import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
})

def read_hits_full(path: str, min_qcov: float, min_tcov: float) -> pd.DataFrame:
    cols = ["query","target","pident","qcov","tcov","alnlen","evalue","bits"]
    df = pd.read_csv(path, sep="\t", names=cols, dtype={"query":str,"target":str})
    if df.empty:
        return df
    df = df[(df["qcov"] >= min_qcov) & (df["tcov"] >= min_tcov)].copy()
    df["query"] = df["query"].astype(str).str.split("|").str[0]
    return df

def best_per_query(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["TranscriptID","BestIdent","qcov","tcov"])
    idx = df.groupby("query")["pident"].idxmax()
    best = df.loc[idx, ["query","pident","qcov","tcov"]].copy()
    best.rename(columns={"query":"TranscriptID","pident":"BestIdent"}, inplace=True)
    return best

def bin_identity(x: float) -> str:
    if pd.isna(x): return "NoHit"
    if x <= 50:    return "≤50"
    if x <= 70:    return "50–70"
    if x <= 80:    return "70–80"
    if x <= 90:    return "80–90"
    return ">90"

def plot_ecdf(best_with_hits: pd.DataFrame, out_path: str, nohit_frac: float):
    if best_with_hits.empty:
        print("[warn] No hits for ECDF; skipping.")
        return
    x = np.sort(best_with_hits["BestIdent"].astype(float).values)
    y = np.arange(1, len(x)+1) / len(x)
    plt.figure(figsize=(6,4))
    plt.plot(x, y)
    plt.xlabel("Best identity to any train transcript (%)")
    plt.ylabel("ECDF")
    plt.grid(alpha=0.3, axis="y")
    # annotate NoHit %
    plt.text(0.02, 0.02, f"NoHit = {nohit_frac*100:.1f}%", transform=plt.gca().transAxes)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[ok] wrote {out_path}")

def plot_bins_pct(merged_all: pd.DataFrame, out_pdf: str, out_csv: str):
    order = ["NoHit","≤50","50–70","70–80","80–90",">90"]
    merged_all["IdentBin"] = merged_all["BestIdent"].apply(bin_identity)
    counts = merged_all["IdentBin"].value_counts().reindex(order).fillna(0).astype(int)
    pct = (counts / counts.sum() * 100.0).round(2)
    summary = pd.DataFrame({"bin": order, "count": counts.values, "percent": pct.values})
    summary.to_csv(out_csv, index=False)
    print(f"[ok] wrote {out_csv}")

    plt.figure(figsize=(6,4))
    plt.bar(order, pct.values)
    for i, v in enumerate(pct.values):
        plt.text(i, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    plt.ylabel("Percent of test transcripts (%)")
    plt.xlabel("Max % identity bin to any train transcript")
    plt.ylim(0, max(100, float(pct.max()) + 5))
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close()
    print(f"[ok] wrote {out_pdf}")

def print_overlap_summary(best_merged: pd.DataFrame, exact_cov: float, near_ident: float, near_cov: float):
    n_total = best_merged["TranscriptID"].nunique()
    nohit = best_merged["BestIdent"].isna().sum()
    hits_only = best_merged.dropna(subset=["BestIdent"]).copy()

    exact = hits_only[(hits_only["BestIdent"] >= 100.0) & (hits_only["qcov"] >= exact_cov) & (hits_only["tcov"] >= exact_cov)]
    near  = hits_only[(hits_only["BestIdent"] >= near_ident) & (hits_only["qcov"] >= near_cov) & (hits_only["tcov"] >= near_cov)]

    print("\n[overlap-proof]")
    print(f"Unique test transcripts: {n_total}")
    print(f"NoHit transcripts:       {nohit} ({nohit/n_total*100:.1f}%)")
    print(f"Exact duplicates (100% id, q/t ≥{exact_cov:.2f}): {exact['TranscriptID'].nunique()}")
    print(f"Near duplicates (≥{near_ident:.1f}% id, q/t ≥{near_cov:.2f}): {near['TranscriptID'].nunique()}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits_tsv", required=True, help="MMseqs2 convertalis TSV (no header).")
    ap.add_argument("--metrics_csv", required=True, help="CSV with TranscriptID column (enumerates ALL test transcripts).")
    ap.add_argument("--outdir", default="sim_eval_out")
    ap.add_argument("--min_qcov", type=float, default=0.80)
    ap.add_argument("--min_tcov", type=float, default=0.80)
    ap.add_argument("--near_ident", type=float, default=99.0)
    ap.add_argument("--near_cov", type=float, default=0.99)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # All test queries from metrics_csv
    queries = pd.read_csv(args.metrics_csv, usecols=["TranscriptID"]).drop_duplicates()
    queries["TranscriptID"] = queries["TranscriptID"].astype(str).str.split("|").str[0]

    # Hits → best hit per query
    hits = read_hits_full(args.hits_tsv, args.min_qcov, args.min_tcov)
    best = best_per_query(hits)

    # Left-join: keep ALL queries; missing → NoHit
    merged = queries.merge(best, on="TranscriptID", how="left")

    # Plots
    nohit_frac = merged["BestIdent"].isna().mean()
    hits_only = merged.dropna(subset=["BestIdent"]).copy()
    plot_ecdf(hits_only, os.path.join(args.outdir, "best_identity_ecdf.pdf"), nohit_frac)
    plot_bins_pct(merged, os.path.join(args.outdir, "best_identity_bins_stackedbar.pdf"),
                  os.path.join(args.outdir, "best_identity_bins.csv"))

    # Console summary
    print_overlap_summary(merged, exact_cov=args.near_cov, near_ident=args.near_ident, near_cov=args.near_cov)

if __name__ == "__main__":
    main()
