# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# Scatter of common TranscriptID–RBP pairs between HepG2 and K562.
# Example:
#   python scatter_common_transcripts.py \
#       --hep hep.csv --k562 k562.csv \
#       --metric Pearson --out hep_vs_k562_scatter.png
# """

# import argparse, pandas as pd, matplotlib.pyplot as plt, numpy as np, seaborn as sns

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--hep", required=True)
#     ap.add_argument("--k562", required=True)
#     ap.add_argument("--metric", default="Pearson",
#                     help="Metric to compare (Pearson, Spearman, AUROC, AUPRC)")
#     ap.add_argument("--out", required=True)
#     args = ap.parse_args()

#     # Font size + style
#     plt.rcParams.update({
#         "font.size": 12,
#         "axes.titlesize": 12,
#         "axes.labelsize": 12,
#         "xtick.labelsize": 12,
#         "ytick.labelsize": 12
#     })

#     # Load
#     hep = pd.read_csv(args.hep)
#     k62 = pd.read_csv(args.k562)

#     # Merge on TranscriptID and RBP
#     merged = pd.merge(
#         hep, k62,
#         on=["TranscriptID", "RBP"],
#         suffixes=("_hep", "_k562")
#     )

#     print(f"[ok] {len(merged)} common transcript–RBP pairs found")

#     x = merged[f"{args.metric}_hep"]
#     y = merged[f"{args.metric}_k562"]

#     # Correlations
#     r = np.corrcoef(x, y)[0, 1]
#     rho = x.corr(y, method="spearman")

#     # Plot
#     plt.figure(figsize=(6, 4.5))
#     sns.scatterplot(x=x, y=y, s=15, color="black", alpha=0.6)
#     plt.xlabel(f"HepG2 Pearson Correlation (r) ")
#     plt.ylabel(f"K562 Pearson Correlation (r) ")

#     # Add identity line (light grey)
#     lims = [min(x.min(), y.min()), max(x.max(), y.max())]
#     plt.plot(lims, lims, color="grey", linewidth=1, linestyle="-")  # grey line
#     plt.xlim(lims); plt.ylim(lims)

#     # # Correlation text
#     # plt.text(lims[0] + 0.05*(lims[1]-lims[0]),
#     #          lims[1] - 0.1*(lims[1]-lims[0]),
#     #         #  f"r = {r:.3f}\nρ = {rho:.3f}",
#     #          fontsize=12, ha="left", va="top")

#     plt.tight_layout()
#     plt.savefig(args.out, dpi=300, bbox_inches="tight")
#     plt.close()
#     print(f"[ok] saved scatter → {args.out}")

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scatter of PER-RBP performance between HepG2 and K562.
Aggregates over common TranscriptID–RBP pairs, then plots one point per RBP.

Example:
  python scatter_per_rbp.py \
      --hep hep.csv --k562 k562.csv \
      --metric Pearson --agg mean --min_pairs 5 \
      --label_top 0 --out hep_vs_k562_perRBP.png

Input CSVs must have columns: TranscriptID, RBP, and the chosen --metric.
"""

import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns

def aggregate_per_rbp(hep_df, k62_df, metric, agg, min_pairs):
    # inner-join on TranscriptID & RBP so we aggregate over *shared* pairs
    merged = pd.merge(
        hep_df[["TranscriptID", "RBP", metric]].rename(columns={metric: f"{metric}_hep"}),
        k62_df[["TranscriptID", "RBP", metric]].rename(columns={metric: f"{metric}_k562"}),
        on=["TranscriptID", "RBP"]
    )
    # count pairs per RBP
    counts = merged.groupby("RBP").size().rename("n_pairs")

    # choose aggregator
    agg_fn = {"mean": "mean", "median": "median"}[agg]

    per_rbp = (
        merged.groupby("RBP")[[f"{metric}_hep", f"{metric}_k562"]]
        .agg(agg_fn)
        .merge(counts, left_index=True, right_index=True)
        .reset_index()
    )
    # filter RBPs with low overlap
    if min_pairs > 0:
        per_rbp = per_rbp[per_rbp["n_pairs"] >= min_pairs].copy()

    return per_rbp, merged

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hep", required=True)
    ap.add_argument("--k562", required=True)
    ap.add_argument("--metric", default="Pearson",
                    help="Metric to compare (e.g., Pearson, Spearman, AUROC, AUPRC)")
    ap.add_argument("--agg", default="mean", choices=["mean", "median"],
                    help="Aggregate across shared transcripts per RBP")
    ap.add_argument("--min_pairs", type=int, default=0,
                    help="Keep RBPs with at least this many shared transcript pairs")
    ap.add_argument("--label_top", type=int, default=0,
                    help="Label top-N RBPs farthest from identity line (0 = none)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12
    })

    hep = pd.read_csv(args.hep)
    k62 = pd.read_csv(args.k562)

    metric = args.metric
    if metric not in hep.columns or metric not in k62.columns:
        raise ValueError(f"'{metric}' must be a column in both CSVs.")

    per_rbp, merged_pairs = aggregate_per_rbp(hep, k62, metric, args.agg, args.min_pairs)

    print(f"[ok] {len(merged_pairs)} shared transcript–RBP pairs before aggregation")
    print(f"[ok] {len(per_rbp)} RBPs after aggregation (min_pairs={args.min_pairs})")

    x = per_rbp[f"{metric}_hep"]
    y = per_rbp[f"{metric}_k562"]

    # correlations across RBPs
    r = np.corrcoef(x, y)[0, 1]
    rho = x.corr(y, method="spearman")
    print(f"[info] Pearson r = {r:.3f}, Spearman ρ = {rho:.3f}")

    # plot
    plt.figure(figsize=(6, 4.5))
    sns.scatterplot(x=x, y=y, s=18, color="black", alpha=0.7)
    plt.xlabel(f"HepG2 {metric} Correlation (r)")
    plt.ylabel(f"K562 {metric} Correlation (r)")

    # identity line
    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    pad = 0.02 * (lims[1] - lims[0] if lims[1] > lims[0] else 1.0)
    lims = [lims[0] - pad, lims[1] + pad]
    plt.plot(lims, lims, color="grey", linewidth=1)
    plt.xlim(lims); plt.ylim(lims)

    # correlation text
    plt.text(lims[0] + 0.05*(lims[1]-lims[0]),
             lims[1] - 0.10*(lims[1]-lims[0]),
             f"r = {r:.3f}\nρ = {rho:.3f}",
             fontsize=12, ha="left", va="top")

    # optional labels for largest deviations from identity line
    if args.label_top > 0 and len(per_rbp) > 0:
        dev = np.abs(x.values - y.values)
        top_idx = np.argsort(dev)[-args.label_top:]
        for i in top_idx:
            rbp_name = per_rbp.iloc[i]["RBP"]
            plt.annotate(rbp_name, (x.iloc[i], y.iloc[i]),
                         xytext=(3, 3), textcoords="offset points", fontsize=9)

    plt.tight_layout()
    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[ok] saved scatter → {args.out}")

if __name__ == "__main__":
    main()

