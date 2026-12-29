#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
True vs Accidental RBP Correlation (peaks-free, index-driven, FAST)

Definition:
  For a transcript T in the TEST split:
    • TRUE RBPs  = { r | there exists any (split in --use_splits) index row with TranscriptID=T and RBP Name=r }
    • ACCIDENTAL = all other RBPs
  Plot X = mean r over TRUE,  Y = max r over ACCIDENTAL.
  Good models lie BELOW the diagonal (TRUE > ACCIDENTAL).

Outputs:
  <outdir>/true_vs_accidental_axes.csv
  <outdir>/true_vs_accidental_axes.png
  Console: AUROC/AUPRC for (TRUE−ACCIDENTAL) separation.

Usage:
  python true_vs_accidental_axes_index.py \
    --config configs/config.yaml \
    --ckpt path/to/checkpoint.ckpt \
    --outdir eval_out_index \
    --use_splits train,val,test
"""

import os, argparse, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score
from omegaconf import OmegaConf

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule  # use the current module

# ---------------------- helpers ---------------------- #
def load_index_map(mmap_dir: str, cell_line: str, use_splits=("train","val","test")):
    """
    Return:
      tid2rbps: dict[TranscriptID] -> set of RBP names that have a track for this transcript
    """
    tid2rbps = {}
    for split in use_splits:
        fp = os.path.join(mmap_dir, f"{cell_line}_{split}_index.csv")
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp)
        for tid, sub in df.groupby("TranscriptID"):
            s = tid2rbps.get(tid, set())
            s.update(map(str, sub["RBP Name"].tolist()))
            tid2rbps[tid] = s
    return tid2rbps

# ---------------------- main ---------------------- #
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--outdir", default="true_accidental_axes_index_out")
    ap.add_argument("--use_splits", default="train,val,test",
                    help="Comma-separated list of splits to define TRUE RBPs (e.g., 'train,val' or 'test')")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    # --------- Data & model --------- #
    cfg = OmegaConf.load(args.config)
    dm  = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    idx2rbp = dm.idx2rbp
    all_rbps = [idx2rbp[i] for i in range(len(idx2rbp))]
    rbp2idx = {name: i for i, name in enumerate(all_rbps)}

    module = RBPTrainingModule(cfg.model)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    module.load_state_dict(ckpt["state_dict"], strict=False)
    module = module.to(args.device).eval()

    # --------- Build transcript -> TRUE RBP set from indices --------- #
    use_splits = tuple(s.strip() for s in args.use_splits.split(",") if s.strip())
    tid2rbps = load_index_map(cfg.data.mmap_file, cfg.data.cell_line, use_splits)
    tids_with_examples = set(tid2rbps.keys())
    print(f"[INFO] TRUE-RBP map built from splits {use_splits}: {len(tids_with_examples)} transcripts.")

    # --------- Eval loop --------- #
    x_true, y_acc, tids_used = [], [], []

    for bidx, batch in enumerate(test_loader):
        if batch is None:
            continue

        tokens, mask_L, true_BR_L, tpm, rbp_names, tids, _ = batch

        # Skip whole batch if none of its transcripts have any TRUE RBPs per index map
        if not any(tid in tids_with_examples for tid in tids):
            continue

        tokens, mask_L = tokens.to(args.device), mask_L.to(args.device)
        true_BR_L = true_BR_L.to(args.device)
        tpm = None if tpm is None else tpm.to(args.device)

        # Forward (AMP bf16 for speed)
        t0 = time.time()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            preds_LC, out_mask_L = module(tokens, mask_L, tpm)
        preds_LC = preds_LC.float()
        valid = out_mask_L.bool()
        truth = true_BR_L[:, 0, :] if true_BR_L.ndim == 3 else true_BR_L
        t_fwd = time.time()

        B, L, C = preds_LC.shape
        for i in range(B):
            tid = tids[i]
            if tid not in tids_with_examples:
                continue

            v = valid[i]
            if v.sum() < 2:
                continue

            # TRUE = RBPs seen with this transcript in any chosen split.
            pos_names = tid2rbps.get(tid, set())
            if not pos_names:
                continue

            pos_mask = torch.zeros(C, dtype=torch.bool, device=preds_LC.device)
            for name in pos_names:
                if name in rbp2idx:
                    pos_mask[rbp2idx[name]] = True
            neg_mask = ~pos_mask

            # Vectorized Pearson r across all heads (GPU)
            y = truth[i, v].float()
            y_mean = y.mean()
            y_std = y.std() + 1e-6
            y_z = (y - y_mean) / y_std

            X = preds_LC[i, v, :].float()        # (Lv, C)
            X_mean = X.mean(dim=0)
            X_std  = X.std(dim=0) + 1e-6
            r_all = ((X - X_mean) * y_z.unsqueeze(1)).mean(dim=0) / X_std  # (C,)

            true_rs = r_all[pos_mask]
            non_rs  = r_all[neg_mask]
            if true_rs.numel() == 0 or non_rs.numel() == 0:
                continue


            def finite_mean(x: torch.Tensor) -> float:
                f = torch.isfinite(x)
                if f.any():
                    return x[f].mean().item()
                return float("nan")

            def finite_max(x: torch.Tensor) -> float:
                f = torch.isfinite(x)
                if f.any():
                    return x[f].max().item()
                return float("nan")

            true_mean = finite_mean(true_rs)
            acc_max   = finite_max(non_rs)

            x_true.append(true_mean)
            y_acc.append(acc_max)
            tids_used.append(tid)


        t_end = time.time()
        if (bidx + 1) % 50 == 0:
            print(f"[Batch {bidx+1}] fwd={t_fwd-t0:.2f}s corr={t_end-t_fwd:.2f}s collected={len(x_true)}")

    # --------- Save results --------- #
    df = pd.DataFrame({
        "TranscriptID": tids_used,
        "TrueMeanR": x_true,
        "AccidentalBestR": y_acc
    })
    csv_path = os.path.join(args.outdir, "true_vs_accidental_axes.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DONE] Saved {len(df)} rows → {csv_path}")

    # --------- Metrics & plot --------- #
    if len(df) > 0:
        scores = df["TrueMeanR"].to_numpy() - df["AccidentalBestR"].to_numpy()
        labels = np.ones_like(scores)  # “positive” means True > Accidental
        try:
            auroc = roc_auc_score(labels, scores)
            auprc = average_precision_score(labels, scores)
            print(f"[RESULT] AUROC={auroc:.3f}  AUPRC={auprc:.3f}")
        except Exception as e:
            print(f"[WARN] Could not compute AUROC/AUPRC: {e}")

        plt.figure(figsize=(5,5))
        plt.scatter(df["TrueMeanR"], df["AccidentalBestR"], s=8, alpha=0.6)
        plt.plot([-1,1], [-1,1], "k--", alpha=0.4)
        plt.xlabel("Mean Pearson r of TRUE RBPs (from indices)")
        plt.ylabel("Best Pearson r among ACCIDENTAL RBPs")
        plt.title("True vs Accidental (index-driven)")
        plt.tight_layout()
        png_path = os.path.join(args.outdir, "true_vs_accidental_axes.png")
        plt.savefig(png_path)
        plt.close()
        print(f"[PLOT] Saved scatter → {png_path}")
    else:
        print("[INFO] No qualifying transcripts collected. Check --use_splits and indices.")

if __name__ == "__main__":
    main()
