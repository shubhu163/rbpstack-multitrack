#!/usr/bin/env python3
"""
Per-RBP mean Pearson r on the test split (multi-head model).

Assumptions:
- Model outputs (B, L, C) and collate returns:
  tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx
- Uses cfg.data.rbp_vocab_path (one RBP per line) to map indices
- Uses HF-adapted RBPDataModule & RBPTrainingModule

Usage:
  python test_rbp_mean_pearson.py \
      --config configs/config.yaml \
      --ckpt path/to/checkpoint.ckpt \
      --outdir ./eval_out \
      --topN 0 \
      --bins 50
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from omegaconf import OmegaConf
from bin.data import RBPDataModule
from bin.module_working_old import RBPTrainingModule


def load_vocab_from_config(cfg) -> tuple[list[str], dict[str, int]]:
    """Load RBP vocab from cfg.data.rbp_vocab_path (one name per line)."""
    vocab_path = getattr(cfg.data, "rbp_vocab_path", None)
    if not vocab_path or not os.path.exists(vocab_path):
        raise FileNotFoundError(f"rbp_vocab_path not found in cfg.data or does not exist: {vocab_path}")
    names = []
    with open(vocab_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                names.append(ln)
    idx2name = names
    name2idx = {n: i for i, n in enumerate(names)}
    return idx2name, name2idx


def robust_pearson_1d(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    """Pearson over valid positions; returns np.nan if undefined."""
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan
    p = pred[v].astype(np.float64)
    t = true[v].astype(np.float64)
    vp = np.var(p)
    vt = np.var(t)
    if not np.isfinite(vp) or not np.isfinite(vt) or vp <= 1e-12 or vt <= 1e-12:
        return np.nan
    pz = p - p.mean()
    tz = t - t.mean()
    r = (pz * tz).mean() / (np.sqrt(vp) * np.sqrt(vt))
    return float(np.clip(r, -1.0, 1.0))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to config YAML.")
    ap.add_argument("--ckpt", required=True, help="Path to Lightning .ckpt.")
    ap.add_argument("--outdir", default="./eval_out", help="Output directory.")
    ap.add_argument("--topN", type=int, default=0, help="If >0, plot only the top-N RBPs by mean Pearson; else all.")
    ap.add_argument("--bins", type=int, default=50, help="Bins for optional overall histogram.")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Load config and vocab (keeps stable channel order)
    cfg = OmegaConf.load(args.config)
    idx2name, name2idx = load_vocab_from_config(cfg)
    C = len(idx2name)

    # Data & model
    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RBPTrainingModule.load_from_checkpoint(args.ckpt, cfg=cfg.model)
    model = model.to(device).eval()

    # Collect per-sample Pearson + bookkeeping
    per_sample_rows = []
    per_rbp_values = [[] for _ in range(C)]  # list of lists of Pearson per RBP

    for batch in test_loader:
        # Expecting 7-tuple
        if len(batch) != 7:
            raise RuntimeError(
                f"Expected batch with 7 items (tokens, mask, tracks, tpm, rbp_names, tids, rbp_idx), got {len(batch)}."
            )
        tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch

        tokens = tokens.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        tracks_BR_L = tracks_BR_L.to(device, non_blocking=True)  # (B, R, L), usually R=1
        rbp_idx = rbp_idx.to(device, non_blocking=True)
        if tpm is not None:
            tpm = tpm.to(device, non_blocking=True)

        # Forward → (B, L, C), (B, L)
        preds_LC, out_mask_L = model(tokens, attention_mask, tpm)
        C_model = preds_LC.size(-1)
        if C_model != C:
            raise RuntimeError(f"Model has {C_model} heads but vocab has {C} entries.")

        # Select channel defined by rbp_idx → (B, L)
        onehot = F.one_hot(rbp_idx, num_classes=C_model).to(preds_LC.dtype)  # (B, C)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)                # (B, L)
        true_L = tracks_BR_L[:, 0, :]                                        # (B, L)
        mask_np = out_mask_L.detach().cpu().numpy().astype(bool)

        preds_np = preds_L.detach().cpu().numpy()
        trues_np = true_L.detach().cpu().numpy()
        rbp_idx_np = rbp_idx.detach().cpu().numpy()

        B = tokens.size(0)
        for i in range(B):
            r = robust_pearson_1d(preds_np[i], trues_np[i], mask_np[i])
            rbp_i = int(rbp_idx_np[i])
            per_rbp_values[rbp_i].append(r)
            per_sample_rows.append({
                "TranscriptID": tids[i],
                "RBP": rbp_names[i],
                "RBP_idx": rbp_i,
                "Pearson": r,
                "ValidLen": int(mask_np[i].sum()),
            })

    # Save per-sample CSV (optional but handy)
    per_sample_df = pd.DataFrame(per_sample_rows)
    cell_line = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(getattr(cfg, "tokenizer", getattr(cfg, "data", {})), "backend", "backend")
    per_sample_csv = os.path.join(args.outdir, f"{cell_line}_{backend}_test_per_sample_pearson.csv")
    per_sample_df.to_csv(per_sample_csv, index=False)
    print(f"[ok] wrote per-sample Pearson CSV: {per_sample_csv} (n={len(per_sample_df)})")

    # Aggregate per RBP
    stats_rows = []
    for c in range(C):
        vals = np.array([x for x in per_rbp_values[c] if np.isfinite(x)], dtype=np.float64)
        n = int(vals.size)
        mean = float(vals.mean()) if n > 0 else np.nan
        median = float(np.median(vals)) if n > 0 else np.nan
        std = float(vals.std(ddof=0)) if n > 1 else (0.0 if n == 1 else np.nan)
        sem = float(std / np.sqrt(n)) if n > 1 else (0.0 if n == 1 else np.nan)
        stats_rows.append({
            "RBP": idx2name[c],
            "RBP_idx": c,
            "n": n,
            "mean": mean,
            "median": median,
            "std": std,
            "sem": sem,
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_df.sort_values(["mean"], ascending=False, inplace=True, na_position="last")
    stats_csv = os.path.join(args.outdir, f"{cell_line}_{backend}_test_per_rbp_pearson_stats.csv")
    stats_df.to_csv(stats_csv, index=False)
    print(f"[ok] wrote per-RBP stats CSV: {stats_csv}")

    # Plot: mean Pearson per RBP (sorted), optional topN
    plot_df = stats_df.copy()
    if args.topN and args.topN > 0:
        plot_df = plot_df.head(args.topN)

    # Horizontal bar chart, error bars = SEM, label with n
    fig_h = max(4, 0.25 * len(plot_df))  # scale height with number of bars
    plt.figure(figsize=(10, fig_h))
    y_pos = np.arange(len(plot_df))
    means = plot_df["mean"].values
    sems  = plot_df["sem"].values
    labels = [f"{rbp} (n={n})" for rbp, n in zip(plot_df["RBP"].values, plot_df["n"].values)]

    plt.barh(y_pos, means, xerr=sems, alpha=0.85, edgecolor="black")
    plt.yticks(y_pos, labels)
    plt.xlabel("Mean Pearson r (test)")
    plt.title(f"{cell_line} — Mean Pearson per RBP (topN={args.topN if args.topN else 'all'})")
    plt.gca().invert_yaxis()  # highest mean at top
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    bar_png = os.path.join(args.outdir, f"{cell_line}_{backend}_test_per_rbp_mean_pearson{'_top'+str(args.topN) if args.topN else ''}.png")
    plt.savefig(bar_png, dpi=150)
    plt.close()
    print(f"[ok] wrote per-RBP mean Pearson bar plot: {bar_png}")

    # (Optional) overall histogram of all per-sample r (across RBPs)
    all_vals = per_sample_df["Pearson"].astype(float).values
    all_vals = all_vals[np.isfinite(all_vals)]
    if all_vals.size > 0:
        plt.figure(figsize=(8, 5))
        plt.hist(all_vals, bins=args.bins, edgecolor="black", alpha=0.85)
        plt.title(f"{cell_line} — Test per-sample Pearson r (all RBPs)")
        plt.xlabel("Pearson r")
        plt.ylabel("Count")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        hist_png = os.path.join(args.outdir, f"{cell_line}_{backend}_test_per_sample_pearson_hist.pdf")
        plt.savefig(hist_png, dpi=150)
        plt.close()
        print(f"[ok] wrote overall histogram: {hist_png}")

    # Quick console summary
    print("\nTop 10 RBPs by mean Pearson:")
    print(plot_df[["RBP", "n", "mean", "median", "std", "sem"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
