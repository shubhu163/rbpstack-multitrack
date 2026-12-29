#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified evaluation script for RBP binding prediction:
Supports FULL or PEAKS mode with Pearson, Spearman, AUROC, AUPRC metrics.
Adds MAE + Coverage Error (CovErr) for BOTH positives and negatives.

What you asked:
- Positives: violin plot with Pearson, Spearman, AUROC, AUPRC + MAE + CovErr
- Negatives: violin plot ONLY with MAE + CovErr

How to control pos/neg plotting:
- Use --dataset_kind {pos,neg}
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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
        # expects "RBP:start-end:score"
        rbp, pos, score = s.split(':')
        if rbp not in selected_rbps:
            continue
        start, end = map(int, pos.split('-'))
        out.append((rbp, start, end, float(score)))
    return out


# ---------------------- Metric helpers ---------------------- #
def robust_pearson_1d(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan
    p, t = pred[v].astype(np.float64), true[v].astype(np.float64)
    vp, vt = np.var(p), np.var(t)
    if vp <= 1e-12 or vt <= 1e-12:
        return np.nan
    denom = (p.std() * t.std())
    if denom <= 1e-12:
        return np.nan
    r = ((p - p.mean()) * (t - t.mean())).mean() / denom
    return float(np.clip(r, -1, 1))

def robust_spearman_1d(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan

    def rank(x):
        # average-ties ranking, stable
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(1, len(x) + 1, dtype=np.float64)

        x_ord = x[order]
        # find tie groups
        _, idx, cnt = np.unique(x_ord, return_index=True, return_counts=True)
        for i, c in zip(idx, cnt):
            if c > 1:
                # average of ranks (1-indexed)
                r[order[i:i + c]] = (i + 1 + i + c) / 2.0
        return r

    pv = pred[v].astype(np.float64, copy=False)
    tv = true[v].astype(np.float64, copy=False)
    if np.std(pv) <= 1e-12 or np.std(tv) <= 1e-12:
        return np.nan

    rp, rt = rank(pv), rank(tv)
    if rp.var() <= 1e-12 or rt.var() <= 1e-12:
        return np.nan

    denom = (rp.std() * rt.std())
    if denom <= 1e-12:
        return np.nan

    rho = ((rp - rp.mean()) * (rt - rt.mean())).mean() / denom
    return float(np.clip(rho, -1, 1))

def compute_auroc_auprc(y_true, y_score):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))

def masked_mae(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(pred[v] - true[v])))



def masked_cov_error(pred, true, mask, eps=1e-8):
    v = mask.astype(bool)
    if v.sum() == 0:
        return np.nan
    p = np.clip(pred[v], 0, None)
    t = np.clip(true[v], 0, None)
    return float(np.abs(p.sum() - t.sum()))



def combined_violin_dual_axis(
    df,
    out_pdf,
    title,
    left_metrics,
    right_metric="CovErr",
    right_color="gold",
    figsize=(11, 6),
    coverr_clip_pct=95.0,   # clip extreme CovErr outliers for plotting
    coverr_min=0.0,         # enforce non-negative on plot
):
    """
    Dual-axis violin plot:
      - left_metrics on left y-axis
      - right_metric (e.g., CovErr) on right y-axis

    No log scaling.
    Fixes:
      - disables scientific notation (removes "1e11")
      - clips extreme right_metric outliers for visualization
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.ticker import ScalarFormatter

    # ---- Left data tidy ----
    vals_l, names_l = [], []
    kept_left = []
    for m in left_metrics:
        if m not in df.columns:
            continue
        v = df[m].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            continue
        vals_l.append(v)
        names_l += [m] * len(v)
        kept_left.append(m)

    if len(vals_l) == 0:
        raise ValueError(f"No finite values for left_metrics={left_metrics}")

    y_l = np.concatenate(vals_l)
    x_l = names_l

    # ---- Right data ----
    if right_metric not in df.columns:
        raise ValueError(f"right_metric '{right_metric}' not found in df")

    v_r = df[right_metric].to_numpy(dtype=float)
    v_r = v_r[np.isfinite(v_r)]
    if v_r.size == 0:
        raise ValueError(f"No finite values for right_metric='{right_metric}'")

    # Force non-negative for plotting (optional)
    v_r = np.maximum(v_r, coverr_min)

    # Clip extreme outliers so the axis is readable
    if coverr_clip_pct is not None:
        hi = np.percentile(v_r, coverr_clip_pct)
        v_r_plot = np.clip(v_r, None, hi)
    else:
        v_r_plot = v_r

    # ---- Plot ----
    fig, ax1 = plt.subplots(figsize=figsize)

    sns.violinplot(
        x=x_l,
        y=y_l,
        hue=x_l,
        inner="box",
        cut=0,
        density_norm="width",
        palette="Set2",
        legend=False,
        ax=ax1,
    )
    ax1.set_ylabel("Score")
    ax1.set_xlabel("")
    ax1.grid(alpha=0.3)

    # Disable scientific notation on LEFT axis
    ax1.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax1.ticklabel_format(axis="y", style="plain", useOffset=False)

    # Right axis violin at the last position
    ax2 = ax1.twinx()
    right_pos = len(kept_left)  # last slot

    parts = ax2.violinplot(
        dataset=[v_r_plot],
        positions=[right_pos],
        widths=0.8,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    for pc in parts["bodies"]:
        pc.set_facecolor(right_color)
        pc.set_edgecolor("black")
        pc.set_alpha(0.6)

    ax2.set_ylabel(right_metric, color=right_color)
    ax2.tick_params(axis="y", colors=right_color)
    ax2.spines["right"].set_color("black")

    # Disable scientific notation on RIGHT axis (removes "1e11")
    ax2.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    ax2.ticklabel_format(axis="y", style="plain", useOffset=False)

    # X ticks: left metrics + right metric label
    x_labels = kept_left + [right_metric]
    ax1.set_xticks(range(len(x_labels)))
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(-0.6, len(x_labels) - 0.4)

    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close()
    print(f"[OK] Dual-axis violin plot → {out_pdf}")

    # Helpful debug
    if coverr_clip_pct is not None:
        print(f"[INFO] {right_metric} plotted with clipping at p{coverr_clip_pct} = {hi:.4g}")
        print(f"[INFO] {right_metric} raw range: min={np.min(v_r):.4g} max={np.max(v_r):.4g}")



# ---------------------- Plot helpers ---------------------- #
def violin_plot(df, metrics, out_pdf, title, ylim=None):
    vals, names = [], []
    for m in metrics:
        arr = df[m].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        vals.append(arr)
        names += [m] * len(arr)
    y = np.concatenate(vals) if len(vals) else np.array([])
    x = names

    plt.figure(figsize=(9, 6))
    sns.violinplot(x=x, y=y, hue=x, inner="box", cut=0, density_norm="width",
                   palette="Set2", legend=False)
    plt.ylabel("Score")
    plt.xlabel("")
    if ylim is not None:
        plt.ylim(*ylim)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300)
    plt.close()
    print(f"[OK] Violin plot saved → {out_pdf}")




# ---------------------- Core evaluation ---------------------- #
@torch.no_grad()
def evaluate(cfg, ckpt_path, mode, peaks_map=None, peak_buffer=0, device="cuda", outdir="./eval_out",
             dataset_kind="pos"):
    """
    dataset_kind:
      - "pos": plot Pearson/Spearman/AUROC/AUPRC + MAE + CovErr
      - "neg": plot ONLY MAE + CovErr
    """
    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    cell = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.model, "backend", "unknown")
    tag = f"{cell}_{backend}_{mode}_{dataset_kind}"

    rows = []
    all_labels, all_scores = [], []

    for batch in test_loader:
        if batch is None:
            continue

        tokens, attn, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        tokens, attn = tokens.to(device), attn.to(device)
        tracks_BR_L, rbp_idx = tracks_BR_L.to(device), rbp_idx.to(device)
        if tpm is not None:
            tpm = tpm.to(device)

        preds_LC, mask_L = module(tokens, attn, tpm)  # (B,L,C), (B,L)
        C = preds_LC.shape[-1]
        onehot = F.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)  # (B,C)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)          # (B,L)

        true_L = tracks_BR_L[:, 0, :]  # (B,L)
        valid_L = mask_L.bool()

        p_np = preds_L.detach().cpu().numpy()
        t_np = true_L.detach().cpu().numpy()
        m_np = valid_L.detach().cpu().numpy()

        B, L = p_np.shape

        for i in range(B):
            tid = tids[i]
            rbp = rbp_names[i]
            mask = m_np[i].astype(bool)

            if mode == "peaks":
                if peaks_map is None:
                    continue
                peaks = peaks_map.get(tid, [])
                peaks_rbp = parse_peak_regions(peaks, {rbp})
                pmask = np.zeros(L, dtype=bool)
                for _, s, e, _ in peaks_rbp:
                    s = max(0, s - peak_buffer)
                    e = min(L - 1, e + peak_buffer)
                    pmask[s:e + 1] = True
                mask = mask & pmask
                if mask.sum() < 2:
                    continue

            # correlations
            pr = robust_pearson_1d(p_np[i], t_np[i], mask)
            sr = robust_spearman_1d(p_np[i], t_np[i], mask)

            # NEW: MAE + CovErr
            mae = masked_mae(p_np[i], t_np[i], mask)
            cov_err = masked_cov_error(p_np[i], t_np[i], mask)

            # classification-style metrics (optional; can be NaN in many neg cases)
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
                "MAE": mae,
                "CovErr": cov_err,
                "ValidLen": int(mask.sum())
            })

            # for global AUROC/AUPRC
            all_labels.append(y_true)
            all_scores.append(y_score)

    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)

    per_sample_csv = os.path.join(outdir, f"{tag}_per_sample_metrics.csv")
    df.to_csv(per_sample_csv, index=False)
    print(f"[OK] Saved per-sample metrics → {per_sample_csv}")

    # Global AUROC/AUPRC (may be NaN esp. for neg-only)
    if len(all_labels) and len(all_scores):
        auroc_all, ap_all = compute_auroc_auprc(np.concatenate(all_labels), np.concatenate(all_scores))
    else:
        auroc_all, ap_all = np.nan, np.nan

    summary = {
        "CellLine": cell,
        "Backend": backend,
        "Mode": mode,
        "DatasetKind": dataset_kind,

        "Pearson_mean": df["Pearson"].mean() if "Pearson" in df else np.nan,
        "Pearson_median": df["Pearson"].median() if "Pearson" in df else np.nan,
        "Spearman_mean": df["Spearman"].mean() if "Spearman" in df else np.nan,
        "Spearman_median": df["Spearman"].median() if "Spearman" in df else np.nan,

        "AUROC_mean": df["AUROC"].mean() if "AUROC" in df else np.nan,
        "AUPRC_mean": df["AUPRC"].mean() if "AUPRC" in df else np.nan,
        "AUROC_global": auroc_all,
        "AUPRC_global": ap_all,

        "MAE_mean": df["MAE"].mean() if "MAE" in df else np.nan,
        "MAE_median": df["MAE"].median() if "MAE" in df else np.nan,
        "CovErr_mean": df["CovErr"].mean() if "CovErr" in df else np.nan,
        "CovErr_median": df["CovErr"].median() if "CovErr" in df else np.nan,
    }
    summary_csv = os.path.join(outdir, f"{tag}_summary_metrics.csv")
    pd.DataFrame([summary]).to_csv(summary_csv, index=False)
    print(f"[OK] Summary written → {summary_csv}")

    # ---------------- Plotting ---------------- #
    if dataset_kind == "neg":
        # Negatives: ONLY MAE + CovErr
        out_pdf = os.path.join(outdir, f"{tag}_violin_MAE_CovErr.pdf")
        combined_violin_dual_axis(
            df,
            out_pdf=out_pdf,
            title=f"{cell} — {mode.upper()} (NEG) — MAE | CovErr",
            left_metrics=("MAE",),
            right_metric="CovErr",
        )

    else:
        # Positives: Pearson/Spearman/AUROC/AUPRC + MAE + CovErr
        out_pdf = os.path.join(outdir, f"{tag}_violin_combined_6metrics.pdf")
        combined_violin_dual_axis(
            df,
            out_pdf=out_pdf,
            title=f"{cell} — {mode.upper()} (POS) — Corr/Cls + MAE | CovErr",
            left_metrics=("Pearson", "Spearman", "AUROC", "AUPRC"),
            right_metric="MAE",
        )



# ---------------------- Main ---------------------- #
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Hydra config YAML")
    ap.add_argument("--ckpt", required=True, help="Checkpoint path")
    ap.add_argument("--mode", choices=["full", "peaks"], default="full")
    ap.add_argument("--peaks_tsv", help="Peaks file (required if mode=peaks)")
    ap.add_argument("--peak_buffer", type=int, default=100)
    ap.add_argument("--csv", help="If provided, read metrics CSV instead of model inference")
    ap.add_argument("--outdir", default="./eval_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dataset_kind", choices=["pos", "neg"], default="pos",
                    help="pos: plot Pearson/Spearman/AUROC/AUPRC + MAE + CovErr; neg: plot only MAE + CovErr")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    cfg = OmegaConf.load(args.config)
    cell = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.model, "backend", "unknown")

    # If user provides a CSV, only plot from it (no inference)
    if args.csv:
        df = pd.read_csv(args.csv)
        tag = f"{cell}_{backend}_{args.mode}_{args.dataset_kind}"

        if args.dataset_kind == "neg":
            out_pdf = os.path.join(args.outdir, f"{tag}_violin_MAE_CovErr.pdf")
            combined_violin_dual_axis(
                df,
                out_pdf=out_pdf,
                title="HepG2",
                left_metrics=("AUROC",),
                right_metric="MAE",
            )

        else:
            out_pdf = os.path.join(args.outdir, f"{tag}_violin_combined_6metrics.pdf")
            combined_violin_dual_axis(
                df,
                out_pdf=out_pdf,
                title="HepG2",
                left_metrics=("Pearson","Spearman","AUROC","AUPRC"),
                right_metric="MAE",
            )


    else:
        peaks_map = None
        if args.mode == "peaks":
            if not args.peaks_tsv:
                raise ValueError("--peaks_tsv is required when --mode peaks")
            peaks_map = read_peaks(args.peaks_tsv)

        evaluate(
            cfg=cfg,
            ckpt_path=args.ckpt,
            mode=args.mode,
            peaks_map=peaks_map,
            peak_buffer=args.peak_buffer,
            device=args.device,
            outdir=args.outdir,
            dataset_kind=args.dataset_kind,
        )
