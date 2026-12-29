import pandas as pd
import numpy as np

# Input paths
pearson_csv = "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/results/legacy_task3/K562_finetuning_results/K562_rinalmo_test_per_sample_pearson.csv"
peaks_csv = "/nfs/hpc/share/joshishu/rbp_binding/rbp_project/rbpstack_multitrack_paper/data/memory_maps/rbp_mmaps_lncrna_finetune_seed=42/K562/K562_test_old_index.csv"
out_csv = "peaks_filtered.csv"
eps         = 0.05       # threshold for "near zero"
remove_frac = 0.6        # fraction to remove
seed        = 42


np.random.seed(seed)

# Load CSVs
pearson_df = pd.read_csv(pearson_csv)
peaks_df   = pd.read_csv(peaks_csv)

# --- Basic column checks ---
need_pearson = {"TranscriptID", "RBP", "Pearson"}
need_peaks   = {"TranscriptID", "RBP Name"}
if not need_pearson.issubset(pearson_df.columns):
    missing = need_pearson - set(pearson_df.columns)
    raise ValueError(f"pearson_csv missing columns: {missing}")
if not need_peaks.issubset(peaks_df.columns):
    missing = need_peaks - set(peaks_df.columns)
    raise ValueError(f"peaks_csv missing columns: {missing}")

# (Optional) normalize names to avoid whitespace issues
pearson_df["RBP"] = pearson_df["RBP"].astype(str).str.strip()
peaks_df["RBP Name"] = peaks_df["RBP Name"].astype(str).str.strip()

# 1) Identify near-zero (TranscriptID, RBP) pairs
near_zero_pairs = (
    pearson_df.loc[pearson_df["Pearson"].abs() <= eps, ["TranscriptID", "RBP"]]
    .drop_duplicates()
    .rename(columns={"RBP": "RBP Name"})  # to match peaks.csv
)

print(f"[INFO] Near-zero pairs (|Pearson| <= {eps}): {len(near_zero_pairs)}")

if len(near_zero_pairs) == 0:
    print("[INFO] No pairs matched threshold. Copying peaks unchanged.")
    peaks_df.to_csv(out_csv, index=False)
    raise SystemExit(0)

# 2) Mark target rows in peaks belonging to these pairs
peaks_marked = peaks_df.merge(
    near_zero_pairs.assign(__flag=1),
    on=["TranscriptID", "RBP Name"],
    how="left"
)
target_mask = peaks_marked["__flag"].fillna(0).astype(bool)
total_target = int(target_mask.sum())
print(f"[INFO] Total target rows in peaks: {total_target}")

if total_target == 0:
    print("[INFO] No peak rows matched the pairs. Copying peaks unchanged.")
    peaks_df.to_csv(out_csv, index=False)
    raise SystemExit(0)

# 3) Per-row coin flip removal for target rows (works even for singletons)
keep_mask = np.ones(len(peaks_marked), dtype=bool)
keep_mask[target_mask.values] = np.random.rand(total_target) >= remove_frac

removed = int((~keep_mask).sum())
kept = int(keep_mask.sum())
print(f"[INFO] Removed rows: {removed} (~{remove_frac*100:.1f}% of target)")
print(f"[INFO] Kept rows: {kept} (out of {len(peaks_marked)})")

# 4) Save filtered peaks (only original columns)
out_df = peaks_marked.loc[keep_mask, peaks_df.columns]
out_df.to_csv(out_csv, index=False)
print(f"[OK] Saved filtered peaks to: {out_csv}")
