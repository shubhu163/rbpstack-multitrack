#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---- inputs ----
csv_files = [
    "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/reproduction/rbp_binding/rbpstack_og/task_3/test_sample_pearsons.csv",
    "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/reproduction/rbp_binding/rbpllm/task_3/aido_test_sample_pearsons.csv",
    "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/reproduction/rbp_binding/rbpllm/task_3/rinalmo_test_sample_pearsons.csv",
]
labels = ["rbpstack",  "AIDO.RNA + rbpstack", "RiNALMo + rbpstack",]  # names for the violins

# ---- load & combine ----
dfs = []
for fname, label in zip(csv_files, labels):
    df = pd.read_csv(fname)
    df["model"] = label
    dfs.append(df)

all_data = pd.concat(dfs, ignore_index=True)


# ---- plotting ----
# sns.set_theme(style="whitegrid")  # clean style
plt.figure(figsize=(9, 6))

palette = sns.color_palette("Set2", len(labels))  # nice pastel colors

sns.violinplot(
    data=all_data,
    x="model",
    y="Pearson",
    hue="model",
    inner="box",   # show quartile lines instead of full box
    palette=palette,
    legend=False,
    cut = 0
)

# plt.title("Distribution of per sample Pearson", fontsize=14, ha="center")
plt.ylabel("Pearson Correlation")
plt.xlabel("")
plt.tight_layout()
plt.savefig("llm_compare_violin.pdf")
