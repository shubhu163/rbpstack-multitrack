#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified evaluation script for RBP binding prediction:
Supports FULL or PEAKS mode with Pearson, Spearman, AUROC, AUPRC metrics.
"""

import os, numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import OmegaConf

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule

# ---------------------- Peak utilities ---------------------- #
def read_peaks(tsv_path: str):
    peaks = {}
    with open(tsv_path) as fh:
        for ln in fh:
            fields = ln.rstrip().split('\t')
            tid = fields[0]
            peaks[tid] = [pk for pk in fields[5:] if pk != "None"]
    return peaks

def parse_peak_regions(peak_strings, selected_rbps):
    out = []
    for s in peak_strings:
        if ':' not in s:
            continue
        rbp, pos, score = s.split(':')
        if rbp not in selected_rbps:
            continue
        start, end = map(int, pos.split('-'))
        out.append((rbp, start, end, float(score)))
    return out

# ---------------------- Metric helpers ---------------------- #
def robust_pearson_1d(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() < 2: return np.nan
    p, t = pred[v].astype(np.float64), true[v].astype(np.float64)
    vp, vt = np.var(p), np.var(t)
    if vp <= 1e-12 or vt <= 1e-12: return np.nan
    return float(np.clip(((p - p.mean()) * (t - t.mean())).mean() / (p.std() * t.std()), -1, 1))

def robust_spearman_1d(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() < 2: return np.nan
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(1, len(x)+1)
        x_ord = x[order]
        _, idx, cnt = np.unique(x_ord, return_index=True, return_counts=True)
        for i, c in zip(idx, cnt):
            if c > 1: r[order[i:i+c]] = (i + 1 + i + c) / 2
        return r
    rp, rt = rank(pred[v]), rank(true[v])
    if rp.var() <= 1e-12 or rt.var() <= 1e-12: return np.nan
    return float(np.clip(((rp - rp.mean()) * (rt - rt.mean())).mean() / (rp.std() * rt.std()), -1, 1))

def compute_auroc_auprc(y_true, y_score):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true, y_score = np.array(y_true), np.array(y_score)
    if len(np.unique(y_true)) < 2: return np.nan, np.nan
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))

# ---------------------- Plot helpers ---------------------- #
def violin_plot(df, metrics, out_pdf, title, ylim=(-1, 1.05)):
    vals, names = [], []
    for m in metrics:
        arr = df[m].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        vals.append(arr)
        names += [m] * len(arr)
    plt.figure(figsize=(9, 6))
    # sns.violinplot(x=names, y=np.concatenate(vals), inner="box", cut=0, scale="width", palette="Set2")
    sns.violinplot(x=names,y=np.concatenate(vals), hue=names, inner="box", cut=0, density_norm="width", palette="Set2")
    plt.ylabel("Score")
    # plt.ylim(*ylim)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close()
    print(f"[OK] Violin plot saved → {out_pdf}")

def combined_violin_plots(df, out_pdf, title, order=("Pearson","Spearman","AUROC","AUPRC"),):
    # collect values in a tidy form
    vals, names = [], []
    for m in order:
        v = df[m].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        vals.append(v)
        names += [m] * len(v)

    y = np.concatenate(vals) if len(vals) else np.array([])
    x = names

    plt.figure(figsize=(9, 6))
    # Use hue=x to keep distinct colors without the seaborn deprecation warning
    sns.violinplot(x=x, y=y, hue=x, inner="box", cut=0, density_norm="width",
                   palette="Set2", legend=False)
    plt.ylabel("Score")
    plt.xlabel("")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close()
    print(f"[OK] Combined 4-violin figure → {out_pdf}")


# ---------------------- Core evaluation ---------------------- #
@torch.no_grad()
def evaluate(cfg, ckpt_path, mode, peaks_map=None, peak_buffer=0, device="cuda", outdir="./eval_out"):
    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    cell, backend = getattr(cfg.data, "cell_line", "UnknownCell"), getattr(cfg.model, "backend", "unknown")
    tag = f"{cell}_{backend}_{mode}"

    rows, all_labels, all_scores = [], [], []

    for batch in test_loader:
        if batch is None: continue
        tokens, attn, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        tokens, attn = tokens.to(device), attn.to(device)
        tracks_BR_L, rbp_idx = tracks_BR_L.to(device), rbp_idx.to(device)
        if tpm is not None: tpm = tpm.to(device)

        preds_LC, mask_L = module(tokens, attn, tpm)
        C = preds_LC.shape[-1]
        onehot = F.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)
        true_L = tracks_BR_L[:, 0, :]
        valid_L = mask_L.bool()
        B, L = preds_L.shape

        p_np, t_np, m_np = preds_L.cpu().numpy(), true_L.cpu().numpy(), valid_L.cpu().numpy()
        rbp_np = rbp_idx.cpu().numpy()

        for i in range(B):
            tid, rbp = tids[i], rbp_names[i]
            mask = m_np[i]

            if mode == "peaks":
                peaks = peaks_map.get(tid, [])
                peaks_rbp = parse_peak_regions(peaks, {rbp})
                pmask = np.zeros(L, dtype=bool)
                for _, s, e, _ in peaks_rbp:
                    s, e = max(0, s - peak_buffer), min(L - 1, e + peak_buffer)
                    pmask[s:e+1] = True
                mask = mask & pmask
                if mask.sum() < 2: continue

            pr = robust_pearson_1d(p_np[i], t_np[i], mask)
            sr = robust_spearman_1d(p_np[i], t_np[i], mask)
            y_true = (t_np[i][mask] > 0).astype(np.uint8)
            y_score = p_np[i][mask]
            auroc, ap = compute_auroc_auprc(y_true, y_score)

            rows.append({
                "TranscriptID": tid,
                "RBP": rbp,
                "Pearson": pr,
                "Spearman": sr,
                "AUROC": auroc,
                "AUPRC": ap,
                "ValidLen": int(mask.sum())
            })
            all_labels.append(y_true)
            all_scores.append(y_score)

    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    per_sample_csv = os.path.join(outdir, f"{tag}_per_sample_metrics.csv")
    df.to_csv(per_sample_csv, index=False)
    print(f"[OK] Saved per-sample metrics → {per_sample_csv}")

    auroc_all, ap_all = compute_auroc_auprc(np.concatenate(all_labels), np.concatenate(all_scores))
    summary = {
        "CellLine": cell,
        "Backend": backend,
        "Mode": mode,
        "Pearson_mean": df["Pearson"].mean(),
        "Pearson_median": df["Pearson"].median(),
        "Spearman_mean": df["Spearman"].mean(),
        "Spearman_median": df["Spearman"].median(),
        "AUROC_mean": df["AUROC"].mean(),
        "AUPRC_mean": df["AUPRC"].mean(),
        "AUROC_global": auroc_all,
        "AUPRC_global": ap_all
    }
    pd.DataFrame([summary]).to_csv(os.path.join(outdir, f"{tag}_summary_metrics.csv"), index=False)
    print(f"[OK] Summary written.")

    # violin_plot(df, ["Pearson", "Spearman"], os.path.join(outdir, f"{tag}_violin_Pearson_Spearman.pdf"),
    #             title=f"{cell} — {mode.upper()} Correlation")
    # violin_plot(df, ["AUROC", "AUPRC"], os.path.join(outdir, f"{tag}_violin_AUROC_AUPRC.pdf"),
    #             title=f"{cell} — {mode.upper()} AUROC / AUPRC", ylim=(-1, 1.05))
    combined_violin_plots(df,os.path.join(outdir, f"{tag}_violin_combined.pdf"),title=f"{cell}" )


# ---------------------- Main ---------------------- #
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="Hydra config YAML")
    ap.add_argument("--ckpt", help="Checkpoint path")
    ap.add_argument("--mode", choices=["full", "peaks"], default="full")
    ap.add_argument("--peaks_tsv", help="Peaks file (required if mode=peaks)")
    ap.add_argument("--peak_buffer", type=int, default=100)
    ap.add_argument("--csv", help="If provided, read metrics CSV instead of model inference")
    ap.add_argument("--outdir", default="./eval_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.csv:
        df = pd.read_csv(args.csv)
        cfg = OmegaConf.load(args.config)
        cell, backend =  getattr(cfg.data, "cell_line", "UnknownCell"), getattr(cfg.model, "backend", "unknown")
        tag = args.mode
        # violin_plot(df, ["Pearson", "Spearman"], os.path.join(args.outdir, f"{cell}_{backend}_{tag}_violin_Pearson_Spearman.pdf"),
        #             title="Pearson & Spearman Correlation")
        # violin_plot(df, ["AUROC", "AUPRC"], os.path.join(args.outdir, f"{cell}_{backend}_{tag}_violin_AUROC_AUPRC.pdf"),
        #             title="AUROC & AUPRC", ylim=(-1, 1.05))

        combined_violin_plots(df,os.path.join(args.outdir, f"{cell}_{backend}_{tag}_violin_combined.pdf"),title=f"{cell}")


    else:
        cfg = OmegaConf.load(args.config)
        peaks_map = read_peaks(args.peaks_tsv) if args.mode == "peaks" else None
        evaluate(cfg, args.ckpt, args.mode, peaks_map, args.peak_buffer, args.device, args.outdir)
