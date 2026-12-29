#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate peak-only metrics on original vs mutated peak regions and plot grouped violins.

Mutation modes:
  - substitute: replace tokens in peak positions with random nucleotides from --nuc_ids at rate --mut_rate
  - mask:       set tokens in peak positions to --mask_token_id

Example:
  python eval_mutate_peaks.py \
    --config configs/config.yaml \
    --ckpt checkpoints/model.ckpt \
    --mode peaks \
    --peaks_tsv peaks.tsv \
    --peak_buffer 100 \
    --mutation substitute \
    --nuc_ids 1,2,3,4 \
    --mut_rate 0.30 \
    --outdir eval_out_mut
"""

import os, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from omegaconf import OmegaConf

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule

# ------------------------------------------------------------------ #
# Global style: all fonts size 12 (thesis-friendly)
plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12
})
# ------------------------------------------------------------------ #

# ---------------------- Peaks I/O ---------------------- #
def read_peaks(tsv_path: str):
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
    out = []
    for s in peak_strings:
        if ':' not in s:
            continue
        try:
            rbp, pos, score = s.split(':')
            if rbp not in selected_rbps:
                continue
            start, end = map(int, pos.split('-'))
            out.append((rbp, start, end, float(score)))
        except Exception:
            continue
    return out

# ---------------------- Metrics ---------------------- #
def robust_pearson_1d(pred, true, mask):
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan
    p, t = pred[v].astype(np.float64), true[v].astype(np.float64)
    if p.var() <= 1e-12 or t.var() <= 1e-12:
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
        r[order] = np.arange(1, len(x)+1)
        x_ord = x[order]
        _, idx, cnt = np.unique(x_ord, return_index=True, return_counts=True)
        for i, c in zip(idx, cnt):
            if c > 1:
                r[order[i:i+c]] = (i + 1 + i + c) / 2.0
        return r
    rp, rt = rank(pred[v]), rank(true[v])
    if rp.var() <= 1e-12 or rt.var() <= 1e-12:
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

# ---------------------- Token mutation ---------------------- #
def mutate_tokens_in_mask(tokens: torch.Tensor,
                          peak_mask: np.ndarray,
                          mode: str,
                          nuc_ids: list[int] | None,
                          mask_token_id: int | None,
                          mut_rate: float,
                          rng: np.random.Generator) -> torch.Tensor:
    """
    Mutate a clone of `tokens` only at positions where peak_mask is True.

    tokens: (L,) int64
    peak_mask: (L,) bool np array
    mode: "substitute" or "mask"
    nuc_ids: list of valid nucleotide token ids for substitution
    mask_token_id: token id to use for masking mode
    mut_rate: probability of mutating each peak position
    """
    out = tokens.clone()
    idxs = np.nonzero(peak_mask)[0]
    if idxs.size == 0:
        return out

    if mode == "substitute":
        assert nuc_ids and len(nuc_ids) >= 2, \
            "substitute mode requires --nuc_ids with >=2 distinct token ids"
        # choose positions to mutate
        flip = rng.random(idxs.shape[0]) < mut_rate
        mutate_positions = idxs[flip]
        if mutate_positions.size:
            # For each position, sample a replacement different from the current token
            current = out[mutate_positions].cpu().numpy()
            # vectorized: for each current, pick a random from nuc_ids != current
            rep = np.empty_like(current)
            for i, cur in enumerate(current):
                choices = [nid for nid in nuc_ids if nid != int(cur)]
                rep[i] = rng.choice(choices)
            out[mutate_positions] = torch.as_tensor(rep, dtype=out.dtype, device=out.device)

    elif mode == "mask":
        assert mask_token_id is not None, "mask mode requires --mask_token_id"
        flip = rng.random(idxs.shape[0]) < mut_rate
        mutate_positions = idxs[flip]
        if mutate_positions.size:
            out[mutate_positions] = int(mask_token_id)
    else:
        raise ValueError("Unknown mutation mode. Use 'substitute' or 'mask'.")

    return out

# ---------------------- Plot ---------------------- #
def grouped_violins(df, out_pdf, title, order=("Pearson","Spearman","AUROC","AUPRC")):
    tidy = df[list(order) + ["Condition"]].melt(
        id_vars="Condition", value_vars=list(order),
        var_name="Metric", value_name="Score"
    )
    tidy = tidy[np.isfinite(tidy["Score"])]

    plt.figure(figsize=(10, 5))
    ax = sns.violinplot(
        data=tidy, x="Metric", y="Score",
        hue="Condition", inner="box", cut=0,
        density_norm="width", palette="Set2"
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="Condition", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    sns.despine(trim=True)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Grouped violins → {out_pdf}")

# ---------------------- Main evaluation ---------------------- #
@torch.no_grad()
def run_eval_with_mutation(cfg, ckpt_path, peaks_tsv, peak_buffer, device,
                           mutation_mode, nuc_ids, mask_token_id, mut_rate, seed, outdir):
    assert peaks_tsv, "--peaks_tsv is required (peaks mode)"
    peaks_map = read_peaks(peaks_tsv)

    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    cell = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.model, "backend", "unknown")
    tag = f"{cell}_{backend}_peaks"

    rng = np.random.default_rng(seed)

    rows = []
    for batch in test_loader:
        if batch is None:
            continue
        tokens_B_L, attn_B_L, tracks_BR_L, tpm_B, rbp_names, tids, rbp_idx = batch
        tokens_B_L = tokens_B_L.to(device, non_blocking=True)
        attn_B_L   = attn_B_L.to(device, non_blocking=True)
        tracks_BR_L= tracks_BR_L.to(device, non_blocking=True)
        if tpm_B is not None:
            tpm_B = tpm_B.to(device, non_blocking=True)

        # Forward on ORIGINAL tokens
        preds_LC_orig, mask_L = module(tokens_B_L, attn_B_L, tpm_B)   # (B,L,C), (B,L)
        true_L  = tracks_BR_L[:, 0, :]                                # (B,L)
        valid_L = mask_L.bool()                                       # (B,L)
        B, L, C = preds_LC_orig.shape

        # One-hot head selection using rbp_idx (you already trained consistent heads here)
        onehot = F.one_hot(rbp_idx.to(device), num_classes=C).to(preds_LC_orig.dtype)
        preds_L_orig = (preds_LC_orig * onehot.unsqueeze(1)).sum(dim=2)  # (B,L)

        # Now build MUTATED tokens by corrupting only the peak mask positions (per sample)
        mutated_tokens_list = []
        peak_masks = []
        for i in range(B):
            tid = tids[i]; rbp = rbp_names[i]
            # Peak mask for this (tid, rbp)
            pks = peaks_map.get(tid, [])
            pks_rbp = parse_peak_regions(pks, {rbp})
            pmask = np.zeros(L, dtype=bool)
            for _, s, e, _ in pks_rbp:
                s = max(0, s - int(peak_buffer))
                e = min(L - 1, e + int(peak_buffer))
                if s <= e:
                    pmask[s:e+1] = True
            # Also intersect with model's valid mask
            pmask &= valid_L[i].detach().cpu().numpy().astype(bool)
            peak_masks.append(pmask)

            mutated = mutate_tokens_in_mask(
                tokens_B_L[i], pmask, mutation_mode, nuc_ids, mask_token_id, mut_rate, rng
            )
            mutated_tokens_list.append(mutated)

        mutated_tokens_B_L = torch.stack(mutated_tokens_list, dim=0)  # (B,L)

        # Forward on MUTATED tokens
        preds_LC_mut, _ = module(mutated_tokens_B_L, attn_B_L, tpm_B)  # (B,L,C)
        preds_L_mut = (preds_LC_mut * onehot.unsqueeze(1)).sum(dim=2)  # (B,L)

        # Compute metrics on PEAK windows ONLY, for both conditions
        p_np_orig = preds_L_orig.detach().cpu().numpy()
        p_np_mut  = preds_L_mut.detach().cpu().numpy()
        t_np      = true_L.detach().cpu().numpy()

        for i in range(B):
            tid = tids[i]; rbp = rbp_names[i]
            pmask = peak_masks[i]
            if pmask.sum() < 2:
                continue

            for cond, pvec in (("Original", p_np_orig[i]), ("Mutated", p_np_mut[i])):
                pr = robust_pearson_1d(pvec, t_np[i], pmask)
                sr = robust_spearman_1d(pvec, t_np[i], pmask)
                y_true  = (t_np[i][pmask] > 0).astype(np.uint8)
                y_score = pvec[pmask]
                auroc, ap = compute_auroc_auprc(y_true, y_score)

                rows.append({
                    "TranscriptID": tid,
                    "RBP": rbp,
                    "Condition": cond,
                    "Pearson": pr,
                    "Spearman": sr,
                    "AUROC": auroc,
                    "AUPRC": ap,
                    "ValidLen": int(pmask.sum())
                })

    df = pd.DataFrame(rows)
    os.makedirs(outdir, exist_ok=True)
    per_sample_csv = os.path.join(outdir, f"{tag}_mutstudy_per_sample.csv")
    df.to_csv(per_sample_csv, index=False)
    print(f"[OK] Wrote per-sample (Original vs Mutated) → {per_sample_csv}  (n={len(df)})")

    # Grouped violins (Original vs Mutated)
    fig_pdf = os.path.join(outdir, f"{tag}_mutstudy_grouped_violins.pdf")
    grouped_violins(df, fig_pdf, title=f"{cell} — Peaks (Original vs Mutated)")

    # Also write per-RBP means for quick summary
    per_rbp = (df.groupby(["RBP","Condition"])
                 .agg(Pearson_mean=("Pearson","mean"),
                      Spearman_mean=("Spearman","mean"),
                      AUROC_mean=("AUROC","mean"),
                      AUPRC_mean=("AUPRC","mean"),
                      N=("TranscriptID","count"))
                 .reset_index())
    per_rbp_csv = os.path.join(outdir, f"{tag}_mutstudy_per_rbp.csv")
    per_rbp.to_csv(per_rbp_csv, index=False)
    print(f"[OK] Per-RBP summary → {per_rbp_csv}")

# ---------------------- CLI ---------------------- #
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Hydra config YAML")
    ap.add_argument("--ckpt", required=True, help="Checkpoint path")
    ap.add_argument("--mode", choices=["peaks"], default="peaks", help="This script focuses on peaks mode")
    ap.add_argument("--peaks_tsv", required=True, help="Peaks file")
    ap.add_argument("--peak_buffer", type=int, default=100, help="± buffer around peaks")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--outdir", default="./eval_out_mut")

    # Mutation settings
    ap.add_argument("--mutation", choices=["substitute","mask"], default="substitute")
    ap.add_argument("--nuc_ids", type=str, default=None,
                    help="Comma-separated nucleotide token ids for substitute mode (e.g., '1,2,3,4')")
    ap.add_argument("--mask_token_id", type=int, default=None,
                    help="Mask token id for mask mode")
    ap.add_argument("--mut_rate", type=float, default=0.30, help="Probability to mutate each peak position")
    ap.add_argument("--seed", type=int, default=13)
    return ap.parse_args()

def main():
    args = parse_args()

    if args.mutation == "substitute":
        if not args.nuc_ids:
            raise SystemExit("substitute mode requires --nuc_ids (e.g., --nuc_ids 1,2,3,4)")
        nuc_ids = [int(x) for x in args.nuc_ids.split(",") if x.strip() != ""]
        if len(nuc_ids) < 2:
            raise SystemExit("--nuc_ids must contain at least 2 distinct ids")
        mask_token_id = None
    else:
        nuc_ids = None
        if args.mask_token_id is None:
            raise SystemExit("mask mode requires --mask_token_id (e.g., --mask_token_id 103)")

    cfg = OmegaConf.load(args.config)
    run_eval_with_mutation(cfg=cfg,
                           ckpt_path=args.ckpt,
                           peaks_tsv=args.peaks_tsv,
                           peak_buffer=args.peak_buffer,
                           device=args.device,
                           mutation_mode=args.mutation,
                           nuc_ids=nuc_ids,
                           mask_token_id=args.mask_token_id,
                           mut_rate=args.mut_rate,
                           seed=args.seed,
                           outdir=args.outdir)

if __name__ == "__main__":
    main()
