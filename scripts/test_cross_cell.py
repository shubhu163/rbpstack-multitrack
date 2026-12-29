#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified evaluation + cross-cell grouped violins for RBP binding prediction.

Key fix:
- Select model output head by **RBP name** (mapped to checkpoint's head vocabulary),
  not by rbp_idx from the test dataloader. This avoids CUDA "index out of bounds"
  asserts when head orders/sizes differ across cell lines.

Features
--------
- Evaluate a checkpoint on a test set (FULL or PEAKS mode).
- Compute Pearson, Spearman, AUROC, AUPRC per (Transcript, RBP) sample.
- Tag rows with TrainCell and TestCell and write:
    <tag>_per_sample_metrics.csv
    <tag>_per_rbp_summary.csv
    <tag>_summary_metrics.csv
- Restrict evaluation/plotting to a subset of RBPs via:
    --rbps FILE.txt   # one RBP per line (e.g., 70 common RBPs)
    --rbps_list ...   # inline names
- Make paired/grouped violins for cross-cell comparison:
    --compare_csv CSV_A CSV_B --compare_out OUT.pdf

Assumptions
-----------
- Dataloader batch: tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx
- LightningModule forward returns (preds_LC, mask_L):
    preds_LC : (B, L, C)
    mask_L   : (B, L)
- Truth signal: tracks_BR_L[:, 0, :] with shape (B, L)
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
import seaborn as sns
from omegaconf import OmegaConf

# Your project modules
from bin.data import RBPDataModule
from bin.module import RBPTrainingModule

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12
})

# ---------------------- Peak utilities ---------------------- #
def read_peaks(tsv_path: str):
    """TSV where col0=TranscriptID, columns 5+ are peak strings or 'None'."""
    peaks = {}
    with open(tsv_path) as fh:
        for ln in fh:
            fields = ln.rstrip().split('\t')
            if not fields:
                continue
            tid = fields[0]
            peaks[tid] = [pk for pk in fields[5:] if pk != "None"]
    return peaks

def parse_peak_regions(peak_strings, selected_rbps):
    """
    peak_strings items formatted like 'RBP:start-end:score'.
    Returns list of (rbp, start, end, score) filtered to selected_rbps (if given).
    """
    out = []
    for s in peak_strings:
        if ':' not in s:
            continue
        try:
            rbp, pos, score = s.split(':')
            if selected_rbps and (rbp not in selected_rbps):
                continue
            start, end = map(int, pos.split('-'))
            out.append((rbp, start, end, float(score)))
        except Exception:
            # Skip malformed entries
            continue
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
    den = p.std() * t.std()
    if den <= 0:
        return np.nan
    return float(np.clip(((p - p.mean()) * (t - t.mean())).mean() / den, -1.0, 1.0))

def robust_spearman_1d(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan

    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(1, len(x) + 1)
        x_ord = x[order]
        _, idx, cnt = np.unique(x_ord, return_index=True, return_counts=True)
        for i, c in zip(idx, cnt):
            if c > 1:
                r[order[i:i+c]] = (i + 1 + i + c) / 2.0
        return r

    p = pred[v].astype(np.float64)
    t = true[v].astype(np.float64)
    rp, rt = rank(p), rank(t)
    vp, vt = np.var(rp), np.var(rt)
    if vp <= 1e-12 or vt <= 1e-12:
        return np.nan
    den = rp.std() * rt.std()
    if den <= 0:
        return np.nan
    return float(np.clip(((rp - rp.mean()) * (rt - rt.mean())).mean() / den, -1.0, 1.0))

def compute_auroc_auprc(y_true, y_score):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return np.nan, np.nan
    try:
        return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))
    except Exception:
        return np.nan, np.nan

# ---------------------- Plot helpers ---------------------- #
def combined_violin_plots(df, out_pdf, title,
                          order=("Pearson", "Spearman", "AUROC", "AUPRC")):
    """
    One figure with 4 violins (metrics).
    Uses Seaborn 'Set2' palette with fixed colors and legend on the right.
    """
    import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt

    tidy = df[list(order) + ["TrainCell"]].melt(
        id_vars="TrainCell", value_vars=list(order),
        var_name="Metric", value_name="Score"
    )
    tidy = tidy[np.isfinite(tidy["Score"])]

    hue_order = ["HepG2", "K562"]

    plt.figure(figsize=(9, 4.5))
    ax = sns.violinplot(
        data=tidy, x="Metric", y="Score", hue="TrainCell",
        hue_order=hue_order,
        inner="box", cut=0, density_norm="width", palette="Set2"
    )

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Score")

    # ✅ Move legend to the right
    plt.legend(title="TrainCell", frameon=False, bbox_to_anchor=(1.02, 0.5),
               loc="center left", borderaxespad=0)

    sns.despine(trim=True)
    plt.tight_layout(rect=[0, 0, 0.85, 1])  # leave space for legend
    plt.savefig(out_pdf, dpi=300)
    plt.close()
    print(f"[OK] Combined violin plot → {out_pdf}")


def crosscell_grouped_violins(csv_a, csv_b, out_pdf, title,
                              order=("Pearson", "Spearman", "AUROC", "AUPRC"),
                              rbp_filter=None, min_valid_len=None):
    """
    Two CSVs (same TestCell, different TrainCell) grouped by metric, hue=TrainCell.
    Uses Seaborn 'Set2' palette with consistent hue order and legend on the right.
    """
    import pandas as pd, numpy as np, seaborn as sns, matplotlib.pyplot as plt

    dfa, dfb = pd.read_csv(csv_a), pd.read_csv(csv_b)
    df = pd.concat([dfa, dfb], ignore_index=True)

    if rbp_filter:
        df = df[df["RBP"].isin(rbp_filter)]
    if min_valid_len is not None:
        df = df[df["ValidLen"] >= int(min_valid_len)]

    tidy = df[list(order) + ["TrainCell"]].melt(
        id_vars="TrainCell", value_vars=list(order),
        var_name="Metric", value_name="Score"
    )
    tidy = tidy[np.isfinite(tidy["Score"])]

    hue_order = ["HepG2", "K562"]

    plt.figure(figsize=(9, 4.5))
    ax = sns.violinplot(
        data=tidy,
        x="Metric", y="Score",
        hue="TrainCell",
        hue_order=hue_order,
        inner="box", cut=0,
        density_norm="width",
        palette="Set2"
    )

    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Score")

    ax.legend(title="TrainCell", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")  # ensures full legend visible
    plt.close()
    print(f"[OK] Cross-cell grouped violins → {out_pdf}")


# ---------------------- RBP filter helpers ---------------------- #
def load_rbps_filter(path_or_list):
    """
    Accept a TXT path (one RBP per line) or a python list of names.
    Returns a set of RBP names, or None.
    """
    if path_or_list is None:
        return None
    if isinstance(path_or_list, (list, tuple)):
        return set(map(str.strip, path_or_list))
    path = str(path_or_list)
    if not os.path.exists(path):
        print(f"[WARN] RBP filter file not found: {path}")
        return None
    names = []
    with open(path) as fh:
        for ln in fh:
            nm = ln.strip()
            if nm:
                names.append(nm)
    out = set(names)
    print(f"[INFO] Loaded {len(out)} RBPs from {path}")
    return out if out else None

# ---------------------- Head vocab helpers ---------------------- #
def load_head_vocab(cfg, module, heads_C: int):
    """
    Load the checkpoint's head vocabulary (list of RBP names ordered to match C channels).
    Priority:
      1) cfg.model.rbp_vocab_path (one name per line)
      2) module.rbp_vocab attribute (iterable of names)
    """
    head_vocab = None
    if hasattr(cfg.model, "rbp_vocab_path") and cfg.model.rbp_vocab_path and os.path.exists(cfg.model.rbp_vocab_path):
        with open(cfg.model.rbp_vocab_path) as fh:
            head_vocab = [ln.strip() for ln in fh if ln.strip()]
    elif hasattr(module, "rbp_vocab"):
        try:
            head_vocab = list(module.rbp_vocab)
        except Exception:
            head_vocab = None

    assert head_vocab is not None, "Head vocabulary not found: set cfg.model.rbp_vocab_path or module.rbp_vocab."
    assert len(head_vocab) == int(heads_C), f"Head vocab size ({len(head_vocab)}) != model heads ({heads_C})"
    return head_vocab

# ---------------------- Core evaluation ---------------------- #
@torch.no_grad()
def evaluate(cfg,
             ckpt_path,
             mode,
             peaks_map=None,
             peak_buffer=0,
             device="cuda",
             outdir="./eval_out",
             train_cell_label=None,
             pos_thresh=0.0,
             rbp_filter=None,
             min_valid_len=50):
    """
    Evaluate checkpoint on test set in FULL or PEAKS mode,
    selecting model head by **RBP name** to avoid cross-cell index mismatches.
    """
    os.makedirs(outdir, exist_ok=True)

    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    test_cell = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.model, "backend", "unknown")
    tag = f"{test_cell}_{backend}_{mode}"

    rows, all_labels, all_scores = [], [], []
    missing_rbps = set()

    # We'll build head vocab and name->index mapping once per first real forward.
    name_to_head = None
    head_vocab = None

    for batch in test_loader:
        if batch is None:
            continue
        tokens, attn, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        tokens, attn = tokens.to(device), attn.to(device)
        tracks_BR_L = tracks_BR_L.to(device)
        if tpm is not None:
            tpm = tpm.to(device)

        preds_LC, mask_L = module(tokens, attn, tpm)  # (B,L,C), (B,L)
        true_L  = tracks_BR_L[:, 0, :]                # (B,L)
        valid_L = mask_L.bool()                       # (B,L)
        B, L, C = preds_LC.shape

        # Build head vocab mapping once (now that we know C)
        if name_to_head is None:
            head_vocab = load_head_vocab(cfg, module, C)
            name_to_head = {nm: i for i, nm in enumerate(head_vocab)}
            # Optional debug:
            # print(f"[DBG] Model heads={C}, first 10 head names: {head_vocab[:10]}")

        p_np = preds_LC.detach().float().cpu().numpy()  # (B,L,C)
        t_np = true_L.detach().float().cpu().numpy()    # (B,L)
        m_np = valid_L.detach().cpu().numpy()           # (B,L)

        for i in range(B):
            tid  = tids[i]
            rbp  = rbp_names[i]  # trust the name, not rbp_idx from dataloader

            # Special vocab restriction
            if rbp_filter and (rbp not in rbp_filter):
                continue

            head_idx = name_to_head.get(rbp, None)
            if head_idx is None:
                missing_rbps.add(rbp)
                continue  # not present in this checkpoint's head set

            mask = m_np[i].copy()

            if mode == "peaks":
                pks = peaks_map.get(tid, []) if peaks_map else []
                pks_rbp = parse_peak_regions(pks, {rbp})
                pmask = np.zeros(L, dtype=bool)
                for _, s, e, _ in pks_rbp:
                    s = max(0, s - peak_buffer)
                    e = min(L - 1, e + peak_buffer)
                    if s <= e:
                        pmask[s:e + 1] = True
                mask &= pmask

            if mask.sum() < max(2, int(min_valid_len)):
                continue

            p_vec = p_np[i, :, head_idx]   # (L,)
            t_vec = t_np[i, :]             # (L,)

            pr = robust_pearson_1d(p_vec, t_vec, mask)
            sr = robust_spearman_1d(p_vec, t_vec, mask)
            y_true  = (t_vec[mask] > float(pos_thresh)).astype(np.uint8)
            y_score = p_vec[mask]
            auroc, ap = compute_auroc_auprc(y_true, y_score)

            rows.append({
                "TranscriptID": tid,
                "RBP": rbp,
                "Pearson": pr,
                "Spearman": sr,
                "AUROC": auroc,
                "AUPRC": ap,
                "ValidLen": int(mask.sum()),
                "TrainCell": train_cell_label if train_cell_label else "UnknownTrain",
                "TestCell": test_cell
            })
            all_labels.append(y_true)
            all_scores.append(y_score)

    df = pd.DataFrame(rows)
    per_sample_csv = os.path.join(outdir, f"{tag}_per_sample_metrics.csv")
    df.to_csv(per_sample_csv, index=False)
    print(f"[OK] Saved per-sample metrics → {per_sample_csv}  (n={len(df)})")

    # Report missing RBPs (usually 0 if you pass the 70-common filter)
    if missing_rbps:
        miss_list = sorted(list(missing_rbps))
        print(f"[INFO] RBPs absent in checkpoint head set (skipped {len(miss_list)}): {miss_list[:20]}{' ...' if len(miss_list) > 20 else ''}")

    # Per-RBP summary
    if len(df):
        per_rbp = (df.groupby("RBP")
                   .agg(Pearson_mean=("Pearson", "mean"),
                        Pearson_median=("Pearson", "median"),
                        Spearman_mean=("Spearman", "mean"),
                        Spearman_median=("Spearman", "median"),
                        AUROC_mean=("AUROC", "mean"),
                        AUPRC_mean=("AUPRC", "mean"),
                        N=("TranscriptID", "count"))
                   .reset_index()
                   .sort_values("Pearson_mean", ascending=False))
    else:
        per_rbp = pd.DataFrame(columns=[
            "RBP","Pearson_mean","Pearson_median","Spearman_mean","Spearman_median",
            "AUROC_mean","AUPRC_mean","N"
        ])
    per_rbp_csv = os.path.join(outdir, f"{tag}_per_rbp_summary.csv")
    per_rbp.to_csv(per_rbp_csv, index=False)
    print(f"[OK] Per-RBP summary → {per_rbp_csv}")

    # Global summary (macro means + global AUROC/AUPRC)
    if len(all_labels):
        try:
            auroc_all, ap_all = compute_auroc_auprc(np.concatenate(all_labels),
                                                    np.concatenate(all_scores))
        except Exception:
            auroc_all, ap_all = np.nan, np.nan
    else:
        auroc_all, ap_all = np.nan, np.nan

    summary = {
        "TrainCell": train_cell_label if train_cell_label else "UnknownTrain",
        "TestCell": test_cell,
        "Backend": backend,
        "Mode": mode,
        "PosThresh": float(pos_thresh),
        "RBP_Filter_Size": len(rbp_filter) if rbp_filter else 0,
        "MinValidLen": int(min_valid_len),
        "Pearson_mean": float(df["Pearson"].mean()) if len(df) else np.nan,
        "Pearson_median": float(df["Pearson"].median()) if len(df) else np.nan,
        "Spearman_mean": float(df["Spearman"].mean()) if len(df) else np.nan,
        "Spearman_median": float(df["Spearman"].median()) if len(df) else np.nan,
        "AUROC_mean": float(df["AUROC"].mean()) if len(df) else np.nan,
        "AUPRC_mean": float(df["AUPRC"].mean()) if len(df) else np.nan,
        "AUROC_global": float(auroc_all) if np.isfinite(auroc_all) else np.nan,
        "AUPRC_global": float(ap_all) if np.isfinite(ap_all) else np.nan
    }
    pd.DataFrame([summary]).to_csv(os.path.join(outdir, f"{tag}_summary_metrics.csv"), index=False)
    print(f"[OK] Summary written.")

    return per_sample_csv  # path for convenience

# ---------------------- Main ---------------------- #
def main():
    ap = argparse.ArgumentParser()
    # Eval / data
    ap.add_argument("--config", required=False, help="Hydra config YAML")
    ap.add_argument("--ckpt", help="Checkpoint path")
    ap.add_argument("--mode", choices=["full", "peaks"], default="full")
    ap.add_argument("--peaks_tsv", help="Peaks file (required if mode=peaks)")
    ap.add_argument("--peak_buffer", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--outdir", default="./eval_out")
    ap.add_argument("--train_cell", help="Label for the training cell line (e.g., HepG2 or K562)")
    ap.add_argument("--pos_thresh", type=float, default=0.0, help="Threshold on TRUE track to define positives (AUROC/AUPRC)")
    ap.add_argument("--min_valid_len", type=int, default=50, help="Skip samples with < this many valid bases")
    # RBP restriction
    ap.add_argument("--rbps", help="TXT file with one RBP per line to INCLUDE (special vocab)")
    ap.add_argument("--rbps_list", nargs="*", help="Alternatively, pass RBP names directly")
    # Plot-only mode
    ap.add_argument("--csv", help="If provided, read metrics CSV instead of model inference")
    # Cross-cell comparison mode
    ap.add_argument("--compare_csv", nargs=2, metavar=("CSV_A", "CSV_B"),
                    help="Two per-sample CSVs (same TestCell) to compare with grouped violins")
    ap.add_argument("--compare_out", help="Output PDF for the cross-cell comparison figure")
    ap.add_argument("--compare_title", default="", help="Figure title for the comparison")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Build RBP filter (special vocab)
    rbp_filter = load_rbps_filter(args.rbps) if args.rbps else None
    if args.rbps_list:
        inline = load_rbps_filter(args.rbps_list)
        rbp_filter = (rbp_filter | inline) if rbp_filter else inline
        if rbp_filter:
            print(f"[INFO] Using RBP filter of size {len(rbp_filter)}")

    # Cross-cell grouped violin mode
    if args.compare_csv:
        assert args.compare_out, "--compare_out is required when using --compare_csv"
        crosscell_grouped_violins(args.compare_csv[0], args.compare_csv[1],
                                  args.compare_out, args.compare_title or "Cross-cell comparison",
                                  rbp_filter=rbp_filter,
                                  min_valid_len=args.min_valid_len)
        return

    # Plotting from a ready CSV (single-distribution violin)
    if args.csv:
        df = pd.read_csv(args.csv)
        if rbp_filter:
            df = df[df["RBP"].isin(rbp_filter)]
        if args.min_valid_len is not None:
            df = df[df["ValidLen"] >= int(args.min_valid_len)]
        # For title naming, try to read config (optional)
        test_cell, backend = "UnknownCell", "unknown"
        if args.config and os.path.exists(args.config):
            cfg = OmegaConf.load(args.config)
            test_cell = getattr(cfg.data, "cell_line", "UnknownCell")
            backend   = getattr(cfg.model, "backend", "unknown")
        tag = f"{test_cell}_{backend}"
        combined_violin_plots(df, os.path.join(args.outdir, f"{tag}_violin_combined.pdf"),
                              title=f"{test_cell} (filtered)" if rbp_filter else f"{test_cell}")
        return

    # Regular evaluation path
    cfg = OmegaConf.load(args.config) if args.config else OmegaConf.create({})
    if args.mode == "peaks":
        assert args.peaks_tsv, "--peaks_tsv is required in peaks mode"
        peaks_map = read_peaks(args.peaks_tsv)
    else:
        peaks_map = None

    _ = evaluate(cfg=cfg,
                 ckpt_path=args.ckpt,
                 mode=args.mode,
                 peaks_map=peaks_map,
                 peak_buffer=args.peak_buffer,
                 device=args.device,
                 outdir=args.outdir,
                 train_cell_label=args.train_cell,
                 pos_thresh=args.pos_thresh,
                 rbp_filter=rbp_filter,
                 min_valid_len=args.min_valid_len)

if __name__ == "__main__":
    main()
