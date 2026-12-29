#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Box plot of Pearson r using IdentBin with custom bins:
  <50%       := NoHit + ≤50
  50–70%     := 50–70
  70–90%     := 70–80 + 80–90
  90–100%    := >90

Usage:
  python pearson_box_by_identbin_custom.py <test_perf_with_similarity_v2.csv>

Notes:
- Expects columns: IdentBin, Pearson
"""

import sys
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12})

if len(sys.argv) < 2:
    print("Usage:  python pearson_box_by_identbin_custom.py <path_to_test_perf_with_similarity_v2.csv>")
    sys.exit(1)

csv_path = sys.argv[1]
out_path = csv_path.replace(".csv", "_pearson_box_identbins_custom.pdf")

# Load
df = pd.read_csv(csv_path)

# Basic checks
for col in ("IdentBin", "Pearson"):
    if col not in df.columns:
        raise ValueError(f"CSV must contain '{col}' column.")

# Normalize IdentBin values (common variants)
# We will map any reasonable base labels into our 4 target bins.
def to_custom_bin(b):
    if pd.isna(b):
        return None
    b = str(b).strip()

    # unify typical variants
    # handle no-hit / very low similarity as "<50%"
    if b in ["NoHit", "≤50", "<50", "<50%"]:
        return "<50%"

    if b in ["50–70", "50-70", "50 to 70", "50–70%"]:
        return "50–70%"

    if b in ["70–80", "70-80", "70 to 80", "70–80%",
             "80–90", "80-90", "80 to 90", "80–90%"]:
        return "70–90%"

    if b in [">90", "90–100", "90-100", "90 to 100", "90–100%"]:
        return "90–100%"

    # If the file used slightly different labels, try a last-resort parse
    # to decide where it should go:
    # (Not strictly required, but helpful for robustness.)
    try:
        # Extract numbers if possible
        if "No" in b or "no" in b:
            return "<50%"
        if "≤" in b:
            num = float(b.replace("≤","").replace("%",""))
            return "<50%" if num <= 50 else None
        if ">" in b:
            num = float(b.replace(">","").replace("%",""))
            return "90–100%" if num >= 90 else None
        if "–" in b or "-" in b:
            sep = "–" if "–" in b else "-"
            lo, hi = b.replace("%","").split(sep)
            lo = float(lo.strip()); hi = float(hi.strip())
            if hi <= 50:
                return "<50%"
            if lo >= 50 and hi <= 70:
                return "50–70%"
            if lo >= 70 and hi <= 90:
                return "70–90%"
            if lo >= 90:
                return "90–100%"
    except Exception:
        pass

    return None  # unknown label -> drop

df["IdentBinCustom"] = df["IdentBin"].apply(to_custom_bin)

# Keep only rows that mapped to our 4 bins
df = df[df["IdentBinCustom"].isin(["<50%","50–70%","70–90%","90–100%"])].copy()

# Drop missing Pearson
df = df.dropna(subset=["Pearson"])

# Order of bins
order = ["<50%","50–70%","70–90%","90–100%"]

# Build data arrays and print summaries
data = []
tick_labels = []
for b in order:
    sub = df.loc[df["IdentBinCustom"] == b, "Pearson"].astype(float).dropna()
    n = len(sub)
    if n == 0:
        data.append([])
        tick_labels.append(f"{b}\n(n=0)")
        print(f"[{b}] n=0")
        continue

    mean_val = sub.mean()
    median_val = sub.median()
    above_08 = (sub > 0.8).mean() * 100
    above_06 = (sub > 0.6).mean() * 100

    print(f"[{b}] n={n}, mean={mean_val:.3f}, median={median_val:.3f}, "
          f">0.8={above_08:.1f}%, >0.6={above_06:.1f}%")

    data.append(sub.values)
    tick_labels.append(f"{b}\n(n={n})")

# Plot boxplot
plt.figure(figsize=(8, 5))
bp = plt.boxplot(data, labels=tick_labels, showfliers=False,
                 boxprops=dict(color="black"),
                 medianprops=dict(color="red", linewidth=2),
                 whiskerprops=dict(color="black"),
                 capprops=dict(color="black"))

plt.title("Pearson Correlation r by sequence similarity",)
plt.ylabel("Pearson r")
plt.ylim(-1.0, 1.05)  # safe default for correlation metrics
plt.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(out_path, dpi=150)
plt.close()
print(f"[ok] wrote {out_path}")
