#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv1", required=True, help="CSV for Original condition")
    ap.add_argument("--csv2", required=True, help="CSV for Mutated condition")
    ap.add_argument("--metric", default="Pearson", help="Metric column to plot")
    ap.add_argument("--out", default="overlay_hist_lighter.png", help="Output filename")
    args = ap.parse_args()

    df1 = pd.read_csv(args.csv1)
    df2 = pd.read_csv(args.csv2)

    plt.figure(figsize=(7, 5))
    # lighter tones with a bit more transparency
    plt.hist(df1[args.metric], bins=50, color="#1f77b4", alpha=0.6, label="With Pre-training")  # light blue
    plt.hist(df2[args.metric], bins=50, color="#ff7f0e", alpha=0.6, label="Without Pre-training")  # light orange

    plt.xlabel(args.metric, fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print(f"Saved lighter overlay histogram to {args.out}")

if __name__ == "__main__":
    main()
