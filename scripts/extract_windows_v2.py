#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Extract 9-mer windows from predicted tracks, build PWMs, and (optionally) compare to real motifs.

Key features
------------
- Window size hard-locked to 9
- Robust RBP channel selection: prefers per-sample rbp_idx from the batch; falls back to ds.rbp_vocab[rbp]
- Robust masks: falls back to attention mask if out_mask is None or empty
- top-pct semantics:
    * <= 1.0 -> fraction (e.g., 0.3 means 30%)
    *  > 1.0 -> percentage (e.g., 30 means 30%)
- Debug mode with drop counters for each stage

Outputs
-------
  <outdir>/<cell>_<back>_sig_top{pct}pct_win9.fa
  <outdir>/<cell>_<back>_<RBP>_sig_top{pct}pct_win9.fa       (if --split-per-rbp)
  <outdir>/pwms/<RBP>_learned_pwm.csv                        (A,C,G,T x 9)
  <outdir>/pwms/learned_pwms_all.meme
  <outdir>/comparison_<cell>_<back>_win9.tsv                 (if --real-meme)

"""

import os, io, math, argparse
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule

# Only used to READ MEME files (safe in modern Biopython)
from Bio.motifs import meme as meme_io

WIN = 9
BASES = "ACGT"
B2I = {b: i for i, b in enumerate(BASES)}

# -------------------------- Signal utils --------------------------
def gaussian_kernel_1d(sigma: float, t: float = 3.0) -> np.ndarray:
    if sigma <= 0: return np.array([1.0], np.float32)
    r = int(t * sigma + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2); k /= k.sum()
    return k

def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel_1d(sigma)
    if k.size == 1: return x
    m = np.isfinite(x).astype(np.float32)
    xx = np.where(np.isfinite(x), x, 0.).astype(np.float32)
    y = np.convolve(xx, k, mode="same")
    z = np.convolve(m, k, mode="same"); z = np.where(z > 1e-6, z, 1.)
    y /= z; y[~np.isfinite(x)] = -np.inf
    return y

def local_max_mask(s: np.ndarray, half: int) -> np.ndarray:
    L = s.size; x = np.where(np.isfinite(s), s, -np.inf); out = np.zeros(L, bool)
    for i in range(L):
        lo = max(0, i - half); hi = min(L, i + half + 1)
        out[i] = (x[i] == x[lo:hi].max())
    return out

def nms_1d(idx: np.ndarray, score: np.ndarray, min_dist: int) -> np.ndarray:
    if idx.size == 0: return idx
    order = idx[np.argsort(-score)]; keep: List[int] = []
    taken = np.zeros(order.size, bool)
    for i, ii in enumerate(order):
        if taken[i]: continue
        keep.append(ii)
        taken[np.where(np.abs(order - ii) <= min_dist)[0]] = True
    keep = np.array(keep, int); keep.sort(); return keep

# -------------------------- Window / PWM utils --------------------------
def entropy(seq: str) -> float:
    s = seq.upper().replace("U", "T"); L = len(s)
    if L == 0: return 0.0
    counts = [s.count(b) for b in BASES]; total = float(sum(counts))
    if total == 0: return 0.0
    p = [c / total for c in counts if c > 0]
    return float(-sum(pi * math.log2(pi) for pi in p))

def extract_windows(seq: str, centers: np.ndarray, win: int = WIN) -> List[Tuple[int, str]]:
    half = win // 2; L = len(seq); out: List[Tuple[int, str]] = []
    for c in centers:
        c = int(c); lo = max(0, c - half); hi = min(L, c + half + 1)
        if hi - lo == win: out.append((c, seq[lo:hi]))
    return out

def build_pwm_from_windows(windows: List[str], pseudocount: float = 0.5) -> Optional[np.ndarray]:
    if not windows: return None
    seqs = []
    for w in windows:
        w = w.upper().replace("U", "T")
        if len(w) != WIN or any(ch not in BASES for ch in w): continue
        seqs.append(w)
    if not seqs: return None
    counts = np.full((4, WIN), pseudocount, dtype=np.float64)
    for w in seqs:
        for j, ch in enumerate(w):
            counts[B2I[ch], j] += 1.0
    pwm = counts / counts.sum(axis=0, keepdims=True)
    return pwm

def write_pwm_csv(path: str, pwm: np.ndarray) -> None:
    pd.DataFrame(pwm, index=list(BASES)).to_csv(path, index=True)

def write_meme_many(path: str, named_pwms: List[Tuple[str, np.ndarray]],
                    bg: Tuple[float,float,float,float]=(0.25,0.25,0.25,0.25)) -> None:
    with open(path, "w") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= ACGT\n\n")
        f.write("strands: + -\n\n")
        f.write("Background letter frequencies:\n")
        f.write(f"A {bg[0]:.6f} C {bg[1]:.6f} G {bg[2]:.6f} T {bg[3]:.6f}\n\n")
        for name, pwm in named_pwms:
            L = pwm.shape[1]; nsites = 1000
            f.write(f"MOTIF {name}\n")
            f.write(f"letter-probability matrix: alength= 4 w= {L} nsites= {nsites} E= 0\n")
            for j in range(L):
                col = pwm[:, j]
                f.write(" ".join(f"{v:.6f}" for v in col) + "\n")
            f.write("\n")

# -------------------------- MEME reading (real) --------------------------
def read_meme_pwms(path: str) -> List[Tuple[str, np.ndarray]]:
    out: List[Tuple[str, np.ndarray]] = []
    with open(path, "r") as f:
        ms = meme_io.read(f)
    for m in ms:
        arr = np.zeros((4, m.length), dtype=np.float64)
        for i, b in enumerate(BASES): arr[i, :] = np.array(m.counts[b], dtype=np.float64)
        colsum = arr.sum(axis=0, keepdims=True); colsum[colsum == 0] = 1.0
        out.append((getattr(m, "name", f"motif_{len(out)}"), arr / colsum))
    return out

def load_name_map(path: str) -> Dict[str, List[str]]:
    df = pd.read_csv(path, sep="\t", header=None, names=["RBP", "Motif"])
    mp: Dict[str, List[str]] = defaultdict(list)
    for _, r in df.iterrows(): mp[str(r.RBP).strip()].append(str(r.Motif).strip())
    return dict(mp)

def select_candidates(all_real: List[Tuple[str,np.ndarray]], rbp: str, name_map: Optional[Dict[str,List[str]]]) -> List[Tuple[str,np.ndarray]]:
    if name_map and rbp in name_map:
        keys = set(k.lower() for k in name_map[rbp])
        cands = [(name, pwm) for (name, pwm) in all_real if name.lower() in keys]
        if cands: return cands
    rlow = rbp.lower()
    cands = [(name, pwm) for (name, pwm) in all_real if rlow in name.lower()]
    return cands if cands else all_real

# -------------------------- Similarity --------------------------
def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    p = np.clip(p, eps, 1.0); q = np.clip(q, eps, 1.0)
    p = p / p.sum(); q = q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b): return float((a * (np.log2(a) - np.log2(b))).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def pad_and_align(A: np.ndarray, B: np.ndarray, offset: int) -> Tuple[np.ndarray, np.ndarray]:
    LA, LB = A.shape[1], B.shape[1]
    L = max(LA + max(offset, 0), LB + max(-offset, 0))
    A_pad = np.zeros((4, L)); B_pad = np.zeros((4, L))
    a_start = max(offset, 0); A_pad[:, a_start:a_start+LA] = A
    b_start = max(-offset, 0); B_pad[:, b_start:b_start+LB] = B
    return A_pad, B_pad

def pwm_similarity(learned: np.ndarray, real: np.ndarray) -> Tuple[int, float, float]:
    maxL = max(learned.shape[1], real.shape[1])
    best = (0, float("inf"), -1.0)
    for off in range(-(maxL - 1), maxL):
        A, B = pad_and_align(learned, real, off)
        js_cols = [js_divergence(A[:, i], B[:, i]) for i in range(A.shape[1])]
        mean_js = float(np.mean(js_cols)) if js_cols else float("inf")
        Af, Bf = A.reshape(-1), B.reshape(-1)
        pear = 0.0 if (np.std(Af) < 1e-9 or np.std(Bf) < 1e-9) else float(np.corrcoef(Af, Bf)[0, 1])
        if (mean_js < best[1] - 1e-6) or (abs(mean_js - best[1]) <= 1e-6 and pear > best[2]):
            best = (off, mean_js, pear)
    return best

# -------------------------- Main --------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--outdir", default="./motifs_out_signal")
    ap.add_argument("--rbps", type=str, default=None)
    ap.add_argument("--split_per_rbp", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--debug", action="store_true")

    # Extraction params (win locked to 9)
    ap.add_argument("--top-pct", type=float, default=0.3,
                    help="<=1.0 treated as fraction (e.g., 0.3=30%), >1.0 as percent (e.g., 30=30%)")
    ap.add_argument("--min-pred-pctile", type=float, default=0.0)
    ap.add_argument("--nms-dist", type=int, default=6)
    ap.add_argument("--smooth-sigma", type=float, default=1.5)
    ap.add_argument("--min-entropy", type=float, default=0.2)
    ap.add_argument("--per-rbp-max", type=int, default=10000)
    ap.add_argument("--rna-fastas", action="store_true")

    # PWM + comparison
    ap.add_argument("--pseudocount", type=float, default=0.5)
    ap.add_argument("--real-meme", type=str, default=None)
    ap.add_argument("--name-map", type=str, default=None)
    args = ap.parse_args()

    win = WIN; half = win // 2

    # interpret top-pct
    top_frac = args.top_pct if args.top_pct <= 1.0 else (args.top_pct / 100.0)
    top_frac = float(np.clip(top_frac, 0.0, 1.0))

    os.makedirs(args.outdir, exist_ok=True)
    pwm_dir = os.path.join(args.outdir, "pwms"); os.makedirs(pwm_dir, exist_ok=True)

    rbp_filter = None
    if args.rbps:
        rbp_filter = {x.strip().lower() for x in args.rbps.split(",") if x.strip()}

    cfg = OmegaConf.load(args.config)
    cell = getattr(cfg.data, "cell_line", "Cell")
    back = getattr(cfg.model, "backend", getattr(cfg.data, "backend", "backend"))

    dm = RBPDataModule(cfg.data)
    tl = dm.get_test_loader()
    ds = tl.dataset

    ckpt = torch.load(args.ckpt, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(args.device).eval()
    module.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)

    pooled_path = os.path.join(args.outdir, f"{cell}_{back}_sig_top{int(top_frac*100)}pct_win{win}.fa")
    pooled = open(pooled_path, "w")
    per_rbp_fp: Dict[str, io.TextIOBase] = {}
    per_rbp_cnt: Dict[str, int] = defaultdict(int)

    rbp_windows: Dict[str, List[str]] = defaultdict(list)
    rows = []

    # Debug counters
    global_ctr = Counter()

    for batch in tl:
        if batch is None: continue
        tokens, attn, tracks_BR_L, tpm, rbp_names, tids, rbp_idx_list = batch

        # Filter RBPs if requested
        keep = list(range(len(rbp_names)))
        if rbp_filter:
            keep = [i for i, n in enumerate(rbp_names) if n.lower() in rbp_filter]
            if not keep: continue

        tokens = tokens[keep].to(args.device)
        attn = attn[keep].to(args.device)
        tids = [tids[i] for i in keep]
        rbp_names = [rbp_names[i] for i in keep]
        rbp_idx_list = [rbp_idx_list[i] for i in keep]
        if tpm is not None:
            tpm = tpm[keep].to(args.device)

        with torch.no_grad():
            out = module(tokens, attn, tpm)
            if isinstance(out, tuple) and len(out) >= 2:
                preds_LC, out_mask = out[0], out[1]
            else:
                preds_LC, out_mask = out, None

        # Mask fallback
        if out_mask is None:
            vm = attn.bool().detach().cpu().numpy()
        else:
            vm = out_mask.detach().cpu().numpy().astype(bool)

        preds = preds_LC.detach().cpu().numpy()  # (B,L,C)
        B, L, C = preds.shape

        for i in range(B):
            tid = tids[i]; rbp = rbp_names[i]
            seq = getattr(ds, "sequences", {}).get(tid, "")
            if not seq:
                global_ctr["no_seq"] += 1
                continue

            # Prefer per-sample rbp_idx from the batch if available
            ridx = None
            try:
                ri = int(rbp_idx_list[i])
                if 0 <= ri < C:
                    ridx = ri
            except Exception:
                ridx = None
            if ridx is None and hasattr(ds, "rbp_vocab"):
                ridx = ds.rbp_vocab.get(rbp, None)

            if ridx is None or ridx >= C:
                global_ctr["bad_rbp_idx"] += 1
                continue

            p = preds[i, :, ridx].astype(np.float32)
            m = vm[i]
            if m.shape[0] != p.shape[0]:
                # last-resort: infer mask from finite values
                m = np.isfinite(p)
            p[~m] = -np.inf
            if not np.isfinite(p).any():
                global_ctr["all_invalid"] += 1
                continue

            global_ctr["samples"] += 1

            ps = smooth(p, args.smooth_sigma)
            loc = local_max_mask(ps, half=half)
            idx = np.where(loc & np.isfinite(ps))[0]
            if idx.size == 0:
                global_ctr["no_local_max"] += 1
                continue

            # percentile filter (optional)
            kept_idx = idx
            if args.min_pred_pctile > 0 and m.any():
                thr = np.percentile(p[m], args.min_pred_pctile)
                kept_idx = kept_idx[p[kept_idx] > thr]
                if kept_idx.size == 0:
                    # fall back: keep the original idx; we'll prune later by top_frac
                    kept_idx = idx
                    global_ctr["pctile_fallback"] += 1

            # NMS
            kept_idx = nms_1d(kept_idx, ps[kept_idx], args.nms_dist)
            if kept_idx.size == 0:
                global_ctr["nms_empty"] += 1
                continue

            # top fraction of valid positions:
            k = max(1, int(np.ceil(m.sum() * top_frac)))
            if kept_idx.size > k:
                order = np.argsort(-ps[kept_idx]); kept_idx = kept_idx[order[:k]]
            if kept_idx.size == 0:
                global_ctr["topk_empty"] += 1
                continue

            wins_pos = extract_windows(seq, kept_idx, win=WIN)
            if not wins_pos:
                global_ctr["no_full_windows"] += 1
                continue

            # entropy
            if args.min_entropy > 0:
                before = len(wins_pos)
                wins_pos = [(c, w) for c, w in wins_pos if entropy(w) >= args.min_entropy]
                global_ctr["entropy_dropped"] += (before - len(wins_pos))
            if not wins_pos:
                global_ctr["all_dropped_entropy"] += 1
                continue

            # per-RBP cap
            if args.per_rbp_max > 0:
                used = per_rbp_cnt[rbp]; rem = max(0, args.per_rbp_max - used)
                if rem == 0:
                    global_ctr["per_rbp_capped"] += 1
                    continue
                wins_pos = wins_pos[:rem]; per_rbp_cnt[rbp] = used + len(wins_pos)

            # FASTA
            conv = (lambda s: s.replace("T", "U")) if args.rna_fastas else (lambda s: s)
            for pos, w in wins_pos:
                pooled.write(f">{tid}|{rbp}|pos={pos}\n{conv(w)}\n")



            if args.split_per_rbp:
                fp = per_rbp_fp.get(rbp)
                if fp is None:
                    path = os.path.join(args.outdir, f"{cell}_{back}_{rbp}_sig_top{int(top_frac*100)}pct_win{WIN}.fa")
                    fp = open(path, "w"); per_rbp_fp[rbp] = fp
                for pos, w in wins_pos:
                    per_rbp_fp[rbp].write(f">{tid}|{rbp}|pos={pos}\n{conv(w)}\n")

            rbp_windows[rbp].extend([w.upper().replace("U", "T") for _, w in wins_pos])
            rows.append({"TranscriptID": tid, "RBP": rbp, "n_win": len(wins_pos)})

    pooled.close()
    for fp in per_rbp_fp.values(): fp.close()

    # Build PWMs
    learned_named: List[Tuple[str, np.ndarray]] = []
    for rbp, wins in rbp_windows.items():
        pwm = build_pwm_from_windows(wins, pseudocount=args.pseudocount)
        if pwm is None: continue
        name = f"{rbp}_learned_win{WIN}"
        write_pwm_csv(os.path.join(pwm_dir, f"{rbp}_learned_pwm.csv"), pwm)
        learned_named.append((name, pwm))

    if learned_named:
        write_meme_many(os.path.join(pwm_dir, "learned_pwms_all.meme"), learned_named)

    # Compare to real motifs (optional)
    comp_rows = []
    if args.real_meme and os.path.isfile(args.real_meme) and learned_named:
        all_real = read_meme_pwms(args.real_meme)
        name_map = load_name_map(args.name_map) if (args.name_map and os.path.isfile(args.name_map)) else None
        for rbp, wins in rbp_windows.items():
            lpwm = build_pwm_from_windows(wins, pseudocount=args.pseudocount)
            if lpwm is None: continue
            cands = select_candidates(all_real, rbp, name_map)
            best_row, best = None, None
            for real_name, rpwm in cands:
                off, jsd, pear = pwm_similarity(lpwm, rpwm)
                row = {"RBP": rbp, "n_windows": len(wins), "learned_len": lpwm.shape[1],
                       "real_name": real_name, "real_len": rpwm.shape[1],
                       "best_offset": off, "js_div": jsd, "pearson_flat": pear}
                if (best is None) or (jsd < best[0] - 1e-6) or (abs(jsd - best[0]) <= 1e-6 and pear > best[1]):
                    best = (jsd, pear); best_row = row
            if best_row: comp_rows.append(best_row)

    cell_back = f"{cell}_{back}"
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, f"{cell_back}_signal_windows_summary.tsv"), sep="\t", index=False)
    if comp_rows:
        pd.DataFrame(comp_rows).to_csv(os.path.join(args.outdir, f"comparison_{cell_back}_win{WIN}.tsv"), sep="\t", index=False)

    # Debug print
    if args.debug:
        print("\n[DEBUG] Drop/flow counters:")
        for k, v in global_ctr.most_common():
            print(f"  {k:20s}: {v}")
        print(f"  learned_pwms      : {len(learned_named)}")
        print(f"  rbps_with_windows : {sum(len(v)>0 for v in rbp_windows.values())}")

    print(f"[ok] FASTAs → {args.outdir}")
    print(f"[ok] Learned PWMs → {pwm_dir}")

if __name__ == "__main__":
    main()
