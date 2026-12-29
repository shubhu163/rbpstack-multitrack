#!/usr/bin/env python3
"""
Compute per-sample Pearson r on the test split and plot a histogram.

Assumptions:
- You're using the multi-head setup (model outputs (B, L, C))
- Your collate returns: tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx
- Your config/layout matches the earlier HF-adapted code (RBPDataModule, RBPTrainingModule)

Usage:
  python test_pearson_hist.py --config configs/config.yaml --ckpt path/to/checkpoint.ckpt --outdir ./eval_out --bins 50
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import pandas as pd

from omegaconf import OmegaConf
from bin.data import RBPDataModule
from bin.module_working_old import RBPTrainingModule


def robust_pearson_1d(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    """Pearson for a single sample over valid positions; returns np.nan if undefined."""
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan
    p = pred[v].astype(np.float64)
    t = true[v].astype(np.float64)
    vp = np.var(p)
    vt = np.var(t)
    if not np.isfinite(vp) or not np.isfinite(vt) or vp <= 1e-12 or vt <= 1e-12:
        return np.nan
    # manual Pearson to be consistent
    pz = p - p.mean()
    tz = t - t.mean()
    r = (pz * tz).mean() / (np.sqrt(vp) * np.sqrt(vt))
    # clip tiny numeric overshoot
    return float(np.clip(r, -1.0, 1.0))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to Hydra YAML config (same you use for train/test).")
    ap.add_argument("--ckpt",   required=True, help="Path to .ckpt checkpoint.")
    ap.add_argument("--outdir", default="./eval_out", help="Where to save CSV and histogram PNG.")
    ap.add_argument("--bins",   type=int, default=50, help="Number of histogram bins.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load config
    cfg = OmegaConf.load(args.config)

    # Build data module and test loader
    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    # Load model (LightningModule) from checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RBPTrainingModule.load_from_checkpoint(args.ckpt, cfg=cfg.model)  # cfg.model is passed to __init__
    model = model.to(device)
    model.eval()

    rows = []
    all_rs = []

    for batch in test_loader:
        # Expecting 7-tuple: tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx
        if len(batch) != 7:
            raise RuntimeError(
                f"Expected batch with 7 items (tokens, mask, tracks, tpm, rbp_names, tids, rbp_idx), got {len(batch)}."
            )

        tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch

        tokens = tokens.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        tracks_BR_L = tracks_BR_L.to(device, non_blocking=True)  # (B, R, L) usually R=1
        rbp_idx = rbp_idx.to(device, non_blocking=True)
        if tpm is not None:
            tpm = tpm.to(device, non_blocking=True)

        # Forward
        preds_LC, out_mask_L = model(tokens, attention_mask, tpm)  # (B, L, C), (B, L)
        # Select the per-sample channel using rbp_idx -> (B, L)
        C = preds_LC.size(-1)
        onehot = F.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)  # (B, C)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)          # (B, L)

        # Ground truth (collapse R=1 if needed)
        if tracks_BR_L.dim() != 3 or tracks_BR_L.size(1) < 1:
            raise RuntimeError(f"Expected tracks_BR_L to be (B, R, L) with R>=1, got {tuple(tracks_BR_L.shape)}")
        true_L = tracks_BR_L[:, 0, :]                                  # (B, L)

        B = tokens.size(0)
        preds_np = preds_L.detach().cpu().numpy()
        trues_np = true_L.detach().cpu().numpy()
        mask_np  = out_mask_L.detach().cpu().numpy().astype(bool)

        # One Pearson per sample
        for i in range(B):
            r = robust_pearson_1d(preds_np[i], trues_np[i], mask_np[i])
            all_rs.append(r)
            rows.append({
                "TranscriptID": tids[i],
                "RBP": rbp_names[i],
                "Pearson": r,
                "ValidLen": int(mask_np[i].sum()),
            })

    # Save CSV
    df = pd.DataFrame(rows)
    cell_line = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.data, "backend", "Nobackend")
    csv_path = os.path.join(args.outdir, f"{cell_line}_{backend}_test_per_sample_pearson.csv")
    png_path = os.path.join(args.outdir, f"{cell_line}_{backend}_test_per_sample_pearson_hist.pdf")
    df.to_csv(csv_path, index=False)
    print(f"[ok] wrote per-sample Pearson CSV: {csv_path} (n={len(df)})")

    # Histogram (drop NaNs)
    vals = np.array([x for x in all_rs if np.isfinite(x)], dtype=np.float64)
    if vals.size == 0:
        print("[warn] no finite Pearson values to plot.")
        return

    plt.figure(figsize=(8, 5))
    plt.hist(vals, bins=args.bins, edgecolor="black", alpha=0.8)
    plt.title(f"Test per-sample Pearson r (n={vals.size})")
    plt.xlabel("Pearson r")
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.close()
    print(f"[ok] wrote histogram: {png_path}")

    # Quick summary
    print(f"mean={vals.mean():.4f}  median={np.median(vals):.4f}  std={vals.std():.4f}  min={vals.min():.4f}  max={vals.max():.4f}")

if __name__ == "__main__":
    main()
