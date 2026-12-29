#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feature-level attribution windows (pre-head, 512-D) with MEME PWMs.

Methods:
  - feat-ig   : Integrated Gradients on pre-head feature map (baseline=0)
  - feat-gxi  : Grad × Input on pre-head feature map
  - feat-grad : ||grad|| on pre-head feature map

Selection:
  - Rank all valid positions by saliency
  - Non-maximum suppression (NMS) with minimum spacing (--nms-dist, default 100nt)
  - Extract 9-mers at the surviving centers (for PWM/MEME)
  - (Optional) Also export longer context windows (e.g., 41nt) for external motif tools

Outputs in --outdir:
  - <cell>_<backend>_top{pct}pct_win9.fa                  (pooled FASTA)
  - <cell>_<backend>_<RBP>_top{pct}pct_win9.fa            (per-RBP FASTA if --split-per-rbp)
  - <cell>_<backend>_feature_saliency_summary.tsv         (summary)
  - <cell>_<backend>_motifs.meme                          (all per-RBP PWMs in MEME v4 format)
  - (optional) long windows:
      pooled: <cell>_<backend>_top{pct}pct_win{LONG}.fa
      per RBP: <cell>_<backend>_<RBP>_top{pct}pct_win{LONG}.fa

Usage:
  python extract_windows_feature_attrib.py \
    --config configs/config.yaml \
    --ckpt checkpoints/your.ckpt \
    --outdir motifs_feat_out \
    --top-pct 1.0 \
    --win 9 \
    --nms-dist 100 \
    --method feat-ig \
    --steps 50 \
    --split-per-rbp \
    --export-long \
    --long-win 41 \
    --rbps "ELAVL1,QKI,HNRNPC"
"""

import os
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule


# ----------------------------- utils -----------------------------

def extract_windows(seq: str, centers: np.ndarray, win: int) -> list[tuple[int, str]]:
    """Return list of (center_pos, window_seq) for each center (0-based), exact len==win."""
    half = win // 2
    out = []
    L = len(seq)
    for c in centers:
        s = int(max(0, c - half))
        e = int(min(L, c + half + 1))
        w = seq[s:e]
        if len(w) == win:
            out.append((int(c), w))
    return out


def unique_windows(wins: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Deduplicate exact-sequence windows (keeps first occurrence)."""
    seen, out = set(), []
    for pos, w in wins:
        if w not in seen:
            seen.add(w)
            out.append((pos, w))
    return out


def entropy_acgu(w: str) -> float:
    """Shannon entropy of a window over A/C/G/U(T)."""
    s = w.upper().replace("T", "U")
    L = len(s)
    if L == 0:
        return 0.0
    p = []
    for b in "ACGU":
        cnt = s.count(b)
        if cnt > 0:
            pi = cnt / L
            p.append(pi)
    return float(-sum(pi * np.log2(pi) for pi in p))


def nms_1d_ranked(scores: np.ndarray, mask: np.ndarray, top_pct: float, mindist: int) -> np.ndarray:
    """
    Rank valid positions by score (descending) and greedily pick peaks
    with a minimum spacing (mindist) via 1D NMS.

    Returns sorted array of chosen indices.
    """
    s = scores.copy()
    s[~mask] = -np.inf
    valid = np.isfinite(s)
    if not valid.any():
        return np.array([], dtype=int)

    L = s.size
    # how many to keep (top-pct of valid positions)
    k = max(1, int(np.ceil(mask.sum() * (top_pct / 100.0))))
    k = min(k, int(valid.sum()))

    order = np.argsort(-s)  # descending by score
    chosen = []
    taken = np.zeros(L, dtype=bool)

    for idx in order:
        if len(chosen) >= k:
            break
        if not np.isfinite(s[idx]) or not mask[idx]:
            continue
        if taken[idx]:
            continue
        # keep this peak
        chosen.append(idx)
        # suppress neighbors within mindist
        lo = max(0, idx - mindist)
        hi = min(L, idx + mindist + 1)
        taken[lo:hi] = True

    chosen = np.array(sorted(chosen), dtype=int)
    return chosen


# ----------------------------- model taps -----------------------------

def get_prehead_layer(module: RBPTrainingModule):
    """
    Return the nn.Module whose forward output is the pre-head feature map x (B,L,D=embed_dim).
    For your architecture this is: module.model.backbone.out_norm
    """
    try:
        return module.model.backbone.out_norm
    except Exception as e:
        raise RuntimeError(
            "Could not locate pre-head layer (expected module.model.backbone.out_norm). "
            "If you renamed layers, adjust get_prehead_layer()."
        ) from e


# ---------------------- attribution methods ----------------------

def saliency_from_prehead(
    rbp_module: RBPTrainingModule,
    tokens: torch.Tensor,
    attention_mask: torch.Tensor,
    tpm: torch.Tensor | None,
    rbp_idx: torch.Tensor,
    method: str = "feat-gxi",
):
    """
    Pre-head saliency with strong hooks:
      - Replace the pre-head output with a grad-enabled clone and
        use torch.autograd.grad to fetch ∂scalar/∂x directly.
    Returns saliency (B,L) and out_mask (B,L).
    """
    layer = get_prehead_layer(rbp_module)
    cache = {"x": None}

    def fwd_hook(_m, _inp, out):
        # Ensure downstream uses a grad-tracked tensor
        x = out.detach().requires_grad_(True)
        cache["x"] = x
        return x  # replace module output with grad-enabled version

    h = layer.register_forward_hook(fwd_hook)

    preds_LC, out_mask = rbp_module(tokens, attention_mask, tpm)  # (B,L,C), (B,L)
    C = preds_LC.size(-1)
    onehot = torch.nn.functional.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)
    preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)         # (B,L)
    scalar = (preds_L * out_mask.float()).sum()

    if cache["x"] is None:
        h.remove()
        raise RuntimeError("Pre-head hook didn't capture x; check get_prehead_layer().")

    (gx,) = torch.autograd.grad(scalar, cache["x"], retain_graph=False, create_graph=False)  # (B,L,D)
    x = cache["x"]
    if method == "feat-grad":
        sal = gx.norm(p=2, dim=-1)
    else:
        sal = (x * gx).sum(dim=-1)  # Grad×Input over features

    h.remove()
    return sal.detach(), out_mask.detach()


class HeadScaler:
    """Scales the input to the Linear head by alpha (0..1)."""
    def __init__(self):
        self.alpha = 1.0
    def __call__(self, module, inputs):
        (x,) = inputs  # x: (B,L,D)
        return (x * float(self.alpha),)


def integrated_gradients_feature(
    rbp_module: RBPTrainingModule,
    tokens: torch.Tensor,
    attention_mask: torch.Tensor,
    tpm: torch.Tensor | None,
    rbp_idx: torch.Tensor,
    steps: int = 50,
):
    """
    True IG on pre-head features x (B,L,D), baseline=0:
      - Hook pre-head to replace its output with a grad-enabled tensor.
      - Scale into the head by alpha via a forward_pre_hook on the Linear head.
      - Use autograd.grad each step to get ∂S/∂x_alpha; Riemann-sum and multiply by (x_full - 0).
    Returns IG attributions on x: (B,L,D) and out_mask (B,L).
    """
    pre_layer = get_prehead_layer(rbp_module)     # -> x (B,L,D)
    head = rbp_module.model.head                  # nn.Linear(D, C)

    cache = {"x": None}

    def fwd_hook(_m, _inp, out):
        x = out.detach().requires_grad_(True)
        cache["x"] = x
        return x

    h_x = pre_layer.register_forward_hook(fwd_hook)

    scaler = HeadScaler()
    h_pre = head.register_forward_pre_hook(scaler)

    total_grad = None
    out_mask_final = None

    # IG Riemann sum
    for k in range(1, steps + 1):
        scaler.alpha = k / steps
        rbp_module.zero_grad(set_to_none=True)

        preds_LC, out_mask = rbp_module(tokens, attention_mask, tpm)  # (B,L,C), (B,L)
        out_mask_final = out_mask

        if cache["x"] is None:
            h_x.remove(); h_pre.remove()
            raise RuntimeError("IG: pre-head hook did not capture x; adjust get_prehead_layer().")

        C = preds_LC.size(-1)
        onehot = torch.nn.functional.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)      # (B,L)
        scalar = (preds_L * out_mask.float()).sum()

        (gx,) = torch.autograd.grad(scalar, cache["x"], retain_graph=False, create_graph=False)  # (B,L,D)
        total_grad = gx if total_grad is None else (total_grad + gx)

        # IMPORTANT: clear cache for the next step; we need a fresh x from next forward
        cache["x"] = None

    avg_grad = total_grad / float(steps)

    # One more pass at alpha=1 to get x_full (baseline is 0)
    with torch.no_grad():
        scaler.alpha = 1.0
        rbp_module(tokens, attention_mask, tpm)
        x_full = cache["x"]
        if x_full is None:
            h_x.remove(); h_pre.remove()
            raise RuntimeError("IG: failed to capture x_full at alpha=1.")

    h_x.remove()
    h_pre.remove()

    ig_x = x_full * avg_grad  # (x_full - 0) * avg_grad
    return ig_x.detach(), out_mask_final.detach()


# ---------------------------- PWM & MEME ----------------------------

_AIDX = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}

def pwm_from_windows(windows: list[str], pseudocount: float = 0.5, rna: bool = True) -> np.ndarray | None:
    """
    Build PWM (4 x L) with A,C,G,T(U). Frequencies (not log), row order A,C,G,T(U).
    """
    if not windows:
        return None
    L = len(windows[0])
    counts = np.full((4, L), pseudocount, dtype=np.float64)
    for w in windows:
        s = w.upper()
        if rna:
            s = s.replace("T", "U")
        for i, ch in enumerate(s):
            j = _AIDX.get(ch, None)
            if j is not None:
                counts[j, i] += 1.0
    pwm = counts / counts.sum(axis=0, keepdims=True)
    return pwm


def write_meme(motifs: dict[str, np.ndarray | None], out_path: str, rna: bool = True):
    """
    Write multiple PWMs to a single MEME v4 file.
    Motif names are keys; matrices are 4xL (A,C,G,T/U).
    """
    with open(out_path, "w") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= {}\n\n".format("ACGU" if rna else "ACGT"))
        f.write("strands: +\n\n")
        f.write("Background letter frequencies (from uniform background):\n")
        bg = 1.0 / 4.0
        if rna:
            f.write("A {:.6f} C {:.6f} G {:.6f} U {:.6f}\n\n".format(bg, bg, bg, bg))
        else:
            f.write("A {:.6f} C {:.6f} G {:.6f} T {:.6f}\n\n".format(bg, bg, bg, bg))

        for name, pwm in motifs.items():
            if pwm is None:
                continue
            L = pwm.shape[1]
            f.write(f"MOTIF {name}\n")
            f.write(f"letter-probability matrix: alength= 4 w= {L}\n")
            for i in range(L):
                col = pwm[:, i]
                f.write(" ".join(f"{v:.6f}" for v in col) + "\n")
            f.write("\n")


# ------------------------------- main -------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--outdir", default="./motifs_feat_out")
    ap.add_argument("--top-pct", type=float, default=1.0, help="Top X percent of valid positions to consider.")
    ap.add_argument("--win", type=int, default=9, help="Window length (odd; 9 for PWM).")
    ap.add_argument("--nms-dist", type=int, default=800, help="Minimum spacing (nt) between selected centers.")
    ap.add_argument("--min-entropy", type=float, default=0.0, help="Drop windows with entropy < this (ACGU Shannon).")
    ap.add_argument("--dedup", action="store_true", help="De-duplicate identical windows.")
    ap.add_argument("--method", choices=["feat-ig", "feat-gxi", "feat-grad"], default="feat-ig")
    ap.add_argument("--steps", type=int, default=50, help="IG Riemann steps (used only for feat-ig).")
    ap.add_argument("--split-per-rbp", action="store_true")
    ap.add_argument("--rbps", type=str, default=None,
                    help="Comma-separated RBPs to include (case-insensitive): e.g., 'ELAVL1,QKI,HNRNPC'")
    ap.add_argument("--export-long", action="store_true", help="Also export longer windows for external motif calls.")
    ap.add_argument("--long-win", type=int, default=41, help="Length of long windows if --export-long.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    assert args.win % 2 == 1, "--win must be odd (e.g., 9/11/13)."
    if args.export_long:
        assert args.long_win % 2 == 1, "--long-win must be odd."

    os.makedirs(args.outdir, exist_ok=True)

    rbp_filter = None
    if args.rbps:
        rbp_filter = {x.strip().lower() for x in args.rbps.split(",") if x.strip()} or None

    cfg = OmegaConf.load(args.config)
    cell = getattr(cfg.data, "cell_line", "Cell")
    back = getattr(cfg.model, "backend", getattr(cfg.data, "backend", "backend"))

    dm = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()
    dataset = test_loader.dataset

    ckpt = torch.load(args.ckpt, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(args.device).eval()
    module.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)

    pooled_fa_path = os.path.join(args.outdir, f"{cell}_{back}_top{args.top_pct:.1f}pct_win{args.win}.fa")
    pooled_fa = open(pooled_fa_path, "w")
    per_rbp_fastas = {}

    long_pooled_fa = None
    long_per_rbp_fastas = {}
    if args.export_long:
        long_pooled_fa_path = os.path.join(args.outdir, f"{cell}_{back}_top{args.top_pct:.1f}pct_win{args.long_win}.fa")
        long_pooled_fa = open(long_pooled_fa_path, "w")

    summary_rows = []
    per_rbp_windows = defaultdict(list)  # for PWM/MEME (9-mers)

    for batch in test_loader:
        if batch is None:
            continue

        tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch

        if rbp_filter is not None:
            keep = [i for i, name in enumerate(rbp_names) if name.lower() in rbp_filter]
            if not keep:
                continue
            tokens = tokens[keep]
            attention_mask = attention_mask[keep]
            rbp_idx = rbp_idx[keep]
            tpm = None if tpm is None else tpm[keep]
            rbp_names = [rbp_names[i] for i in keep]
            tids = [tids[i] for i in keep]

        tokens = tokens.to(args.device, non_blocking=True)
        attention_mask = attention_mask.to(args.device, non_blocking=True)
        rbp_idx = rbp_idx.to(args.device, non_blocking=True)
        if tpm is not None:
            tpm = tpm.to(args.device, non_blocking=True)

        # ---- feature-space saliency ----
        with torch.enable_grad():
            if args.method == "feat-ig":
                ig_x, out_mask = integrated_gradients_feature(
                    rbp_module=module,
                    tokens=tokens,
                    attention_mask=attention_mask,
                    tpm=tpm,
                    rbp_idx=rbp_idx,
                    steps=args.steps,
                )
                sal_BL = ig_x.norm(p=2, dim=-1)
            else:
                sal_BL, out_mask = saliency_from_prehead(
                    rbp_module=module,
                    tokens=tokens,
                    attention_mask=attention_mask,
                    tpm=tpm,
                    rbp_idx=rbp_idx,
                    method=args.method,
                )

        sal = sal_BL.detach().cpu().numpy()
        vm = out_mask.detach().cpu().numpy().astype(bool)
        rbp_arr = np.array(rbp_names, dtype=object)
        tid_arr = np.array(tids, dtype=object)

        B, L = sal.shape
        for i in range(B):
            tid = str(tid_arr[i])
            rbp = str(rbp_arr[i])
            seq = dataset.sequences.get(tid, "")
            if not seq:
                continue

            s = sal[i].astype(np.float32)
            mask = vm[i].astype(bool)
            if mask.sum() <= 0:
                continue

            # --- ranked NMS with spacing constraint ---
            centers = nms_1d_ranked(scores=s, mask=mask, top_pct=args.top_pct, mindist=max(args.nms_dist, args.win))

            # --- extract fixed 9-mers and (optional) long windows ---
            wins9 = extract_windows(seq, centers, args.win)
            if args.dedup:
                wins9 = unique_windows(wins9)
            if args.min_entropy > 0:
                wins9 = [(p, w) for (p, w) in wins9 if entropy_acgu(w) >= args.min_entropy]
            if not wins9:
                continue

            for pos, wseq in wins9:
                pooled_fa.write(f">{tid}|{rbp}|pos={pos}\n{wseq}\n")
                per_rbp_windows[rbp].append(wseq)

            if args.split_per_rbp:
                fp = per_rbp_fastas.get(rbp)
                if fp is None:
                    fp_path = os.path.join(args.outdir, f"{cell}_{back}_{rbp}_top{args.top_pct:.1f}pct_win{args.win}.fa")
                    fp = open(fp_path, "w")
                    per_rbp_fastas[rbp] = fp
                for pos, wseq in wins9:
                    fp.write(f">{tid}|{rbp}|pos={pos}\n{wseq}\n")

            # optional long windows (for external motif discovery)
            if args.export_long:
                winsL = extract_windows(seq, centers, args.long_win)
                if args.dedup:
                    winsL = unique_windows(winsL)
                if args.min_entropy > 0:
                    winsL = [(p, w) for (p, w) in winsL if entropy_acgu(w) >= args.min_entropy]
                for pos, wseq in winsL:
                    long_pooled_fa.write(f">{tid}|{rbp}|pos={pos}\n{wseq}\n")
                if args.split_per_rbp:
                    lfp = long_per_rbp_fastas.get(rbp)
                    if lfp is None:
                        lfp_path = os.path.join(args.outdir, f"{cell}_{back}_{rbp}_top{args.top_pct:.1f}pct_win{args.long_win}.fa")
                        lfp = open(lfp_path, "w")
                        long_per_rbp_fastas[rbp] = lfp
                    for pos, wseq in winsL:
                        lfp.write(f">{tid}|{rbp}|pos={pos}\n{wseq}\n")

            summary_rows.append({
                "TranscriptID": tid,
                "RBP": rbp,
                "valid_len": int(mask.sum()),
                "n_selected": len(wins9),
            })

    # ---- close files ----
    pooled_fa.close()
    for fp in per_rbp_fastas.values():
        fp.close()
    if args.export_long:
        long_pooled_fa.close()
        for lfp in long_per_rbp_fastas.values():
            lfp.close()

    # ---- summary TSV ----
    summ_df = pd.DataFrame(summary_rows)
    summ_tsv = os.path.join(args.outdir, f"{cell}_{back}_feature_saliency_summary.tsv")
    summ_df.to_csv(summ_tsv, sep="\t", index=False)

    # ---- PWMs & MEME (from 9-mers only) ----
    meme_path = os.path.join(args.outdir, f"{cell}_{back}_motifs.meme")
    pwms = {}
    for rbp, wins in per_rbp_windows.items():
        pwm = pwm_from_windows(wins, pseudocount=0.5, rna=True)
        pwms[rbp] = pwm
    write_meme(pwms, meme_path, rna=True)

    print(f"[ok] FASTA 9-mer (pooled): {pooled_fa_path}")
    if args.split_per_rbp:
        print(f"[ok] Per-RBP 9-mer FASTAs in: {args.outdir}")
    if args.export_long:
        print(f"[ok] Long-window FASTAs (pooled/per-RBP) in: {args.outdir}")
    print(f"[ok] Summary TSV:           {summ_tsv}")
    print(f"[ok] MEME motifs:           {meme_path}")


if __name__ == "__main__":
    main()
