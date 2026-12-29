#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Histogram of leak-free Pearson r from test_perf_with_similarity_v2.csv.
Now takes only the CSV path as a command-line argument.
"""

import sys
import pandas as pd
import matplotlib.pyplot as plt

if len(sys.argv) < 2:
    print("Usage:  <path_to_test_perf_with_similarity_v2.csv>")
    sys.exit(1)


csv_path = sys.argv[1]
out_path = csv_path.replace(".csv", "_pearson_hist_leakfree.pdf")


df = pd.read_csv(csv_path)
# clean = df[(df["IdentBin"] == "NoHit") | (df["BestIdent"] < 90)]
clean = df[(df["IdentBin"] == "NoHit")]

vals = clean["Pearson"].dropna().values
mean_val = vals.mean()
median_val = pd.Series(vals).median()

above_08 = (vals > 0.8).mean() * 100
above_06 = (vals > 0.6).mean() * 100

print(f"Original n={len(df)}, leak-free n={len(vals)}")
print(f"Mean Pearson = {mean_val:.3f}, Median = {median_val:.3f}")
print(f">0.8 fraction: {above_08:.1f}%  |  >0.6 fraction: {above_06:.1f}%")


plt.figure(figsize=(8, 5))
plt.hist(vals, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
plt.axvline(mean_val, color="red", linestyle="--", linewidth=2, label=f"Mean = {mean_val:.2f}")
plt.axvline(median_val, color="green", linestyle="--", linewidth=2, label=f"Median = {median_val:.2f}")
plt.axvline(0.8, color="purple", linestyle=":", linewidth=2, label=f">0.8 = {above_08:.1f}%")
plt.axvline(0.6, color="orange", linestyle=":", linewidth=2, label=f">0.6 = {above_06:.1f}%")
plt.title("Pearson r on leak-free test set")
plt.xlabel("Pearson r")
plt.ylabel("Count")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(out_path, dpi=150)
plt.close()
print(f"[ok] wrote {out_path}")
