#!/usr/bin/env python3
"""
Fit ONE global set of parameters (alpha, beta, theta) across ALL RBPs / transcripts.

Workflow per (RBP, transcript):
  1) Load control / br1 / br2 counts (TSV).
  2) Convert to RPM using mapped reads from matched BAMs.
  3) eCLIP_mean_RPM = average(br1_RPM, br2_RPM) if both exist, else the one present.
  4) Build peak/background masks from peaks .txt (for THIS RBP on THIS transcript).
  5) Estimate ONE global alpha over ALL background bases pooled (LS + tiny grid refine).
  6) With alpha fixed: diff = clip(e_mean_RPM - alpha * control_RPM, 0, None).
  7) Grid-search ONE (beta, theta) maximizing a contrast objective across ALL items.

Objectives:
  - ratio: mean(peak) / (mean(bg) + EPS)         [can blow up if bg → 0]
  - snr  : mean(peak) / (std(bg)  + tau), tau>0  [robust; recommended]
"""

import os, glob, csv, argparse
from typing import List, Tuple, Optional, Dict

import numpy as np
from scipy.special import expit
import pysam

# Optional (only needed if --ttype != all)
try:
    from Bio import SeqIO  # Biopython
except Exception:
    SeqIO = None

EPS = 1e-8  # numerical stabilizer for divisions

# -----------------------------
# TSV/BAM I/O and RPM
# -----------------------------
def read_vector_from_tsv(tsv_path: str, transcript_id: str) -> Optional[np.ndarray]:
    if not os.path.exists(tsv_path):
        return None
    want = transcript_id.strip()
    with open(tsv_path) as f:
        for line in f:
            if not line.strip():
                continue
            fields = line.rstrip().split("\t")
            if fields[0].strip() == want:
                if len(fields) < 2:
                    return np.zeros(0, dtype=float)
                return np.array(list(map(int, fields[1:])), dtype=float)
    return None

def load_tids_from_tsv_firstcol(tsv_path: str) -> set:
    tids = set()
    if not os.path.exists(tsv_path):
        return tids
    with open(tsv_path) as f:
        for line in f:
            if not line.strip():
                continue
            tids.add(line.split("\t", 1)[0].strip())
    return tids

def total_mapped_reads(bam_path: str) -> Optional[int]:
    if not os.path.exists(bam_path):
        return None
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        return bam.mapped

def counts_to_rpm(counts: np.ndarray, total_reads: Optional[int]) -> np.ndarray:
    if counts is None:
        return None
    if total_reads is None or total_reads == 0:
        denom = float(counts.sum())
        if denom < EPS:
            return np.zeros_like(counts, dtype=float)
        return (counts / denom) * 1_000_000.0
    return (counts / float(total_reads)) * 1_000_000.0

# -----------------------------
# Peaks (.txt) parsing
# -----------------------------
def read_peaks_txt(peaks_txt: str) -> Dict[str, List[str]]:
    peaks = {}
    if not peaks_txt or not os.path.exists(peaks_txt):
        return peaks
    with open(peaks_txt) as fh:
        for ln in fh:
            if not ln.strip():
                continue
            fields = ln.rstrip().split("\t")
            tid = fields[0].strip()
            toks = [f for f in fields[1:] if ":" in f]
            if toks:
                peaks[tid] = toks
    return peaks

def parse_peak_intervals(peak_tokens: List[str], selected_rbp: str) -> List[Tuple[int, int]]:
    out = []
    for tok in peak_tokens:
        try:
            if ":" not in tok:
                continue
            rbp, rest = tok.split(":", 1)
            if rbp != selected_rbp:
                continue
            pos = rest.split(":")[0]     # "start-end"
            start, end = map(int, pos.split("-"))
            if end > start:
                out.append((start, end))
        except Exception:
            continue
    return out

def tids_from_peaks_for_rbp(peaks_map: Dict[str, List[str]], rbp: str) -> List[str]:
    out = []
    for tid, toks in peaks_map.items():
        for tok in toks:
            if tok.startswith(rbp + ":"):
                out.append(tid)
                break
    return out

def masks_from_intervals(L: int, intervals: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    peak_mask = np.zeros(L, dtype=bool)
    for s, e in intervals:
        s = max(0, min(L, s)); e = max(0, min(L, e))
        peak_mask[s:e] = True
    bg_mask = ~peak_mask
    if not bg_mask.any():
        bg_mask[:] = True
    return peak_mask, bg_mask

# -----------------------------
# Transcript type filtering
# -----------------------------
def filter_tids_by_type(fasta_path: Optional[str], tids: List[str], ttype: str) -> List[str]:
    """
    Keep tids based on ttype:
      - 'all'   : return as-is
      - 'lncrna': only tids whose FASTA header contains 'lncRNA' (case-insensitive)
      - 'mrna'  : tids whose header does NOT contain 'lncRNA'
    Requires Biopython if ttype != 'all'.
    """
    if ttype == "all":
        return tids
    if SeqIO is None:
        raise RuntimeError("Biopython not available. Install 'biopython' or use --ttype all.")
    if not fasta_path or not os.path.exists(fasta_path):
        raise FileNotFoundError("FASTA is required for --ttype lncrna/mrna and was not found.")

    lnc_ids = set()
    mrna_ids = set()
    with open(fasta_path) as fh:
        for rec in SeqIO.parse(fh, "fasta"):
            tid = rec.id.split()[0]
            header = rec.description.lower()
            if "lncrna" in header:
                lnc_ids.add(tid)
            else:
                mrna_ids.add(tid)

    if ttype == "lncrna":
        return [tid for tid in tids if tid in lnc_ids]
    elif ttype == "mrna":
        return [tid for tid in tids if tid in mrna_ids]
    else:
        return tids

# -----------------------------
# Global alpha estimation
# -----------------------------
def global_alpha_ls(eclip_list: List[np.ndarray], ctrl_list: List[np.ndarray], bg_masks: List[np.ndarray]) -> float:
    num = 0.0
    den = 0.0
    for e, c, m in zip(eclip_list, ctrl_list, bg_masks):
        c_bg = c[m]; e_bg = e[m]
        num += float((c_bg * e_bg).sum())
        den += float((c_bg * c_bg).sum())
    den = den + 1e-8
    a = num / den
    return float(np.clip(a, 0.0, 10.0))

def refine_alpha_grid_global(eclip_list, ctrl_list, bg_masks, a0: float) -> float:
    grid = np.clip(a0 + np.linspace(-0.2, 0.2, 9), 0.0, 10.0)
    def pooled_mse(a):
        acc = 0.0; n = 0
        for e, c, m in zip(eclip_list, ctrl_list, bg_masks):
            r = (e - a * c)[m]
            if r.size:
                acc += float(np.mean(r * r))
                n += 1
        return acc / max(n, 1)
    return float(min(grid, key=pooled_mse))

# -----------------------------
# Gate & objectives
# -----------------------------
def gate(diff: np.ndarray, beta: float, theta: float) -> np.ndarray:
    return np.clip(diff * expit(beta * (diff - theta)), 0, None)

def obj_ratio(y: np.ndarray, peak_mask: np.ndarray, bg_mask: np.ndarray, tau: float) -> float:
    """Peak mean divided by BG mean (with floor)."""
    peak_mean = float(y[peak_mask].mean()) if peak_mask.any() else 0.0
    bg_mean   = float(y[bg_mask].mean())   if bg_mask.any() else 0.0
    return peak_mean / (bg_mean + max(EPS, tau))

def obj_snr(y: np.ndarray, peak_mask: np.ndarray, bg_mask: np.ndarray, tau: float) -> float:
    """Peak mean divided by BG std (with floor)."""
    peak_mean = float(y[peak_mask].mean()) if peak_mask.any() else 0.0
    bg_std    = float(y[bg_mask].std(ddof=0)) if bg_mask.any() else 0.0
    return peak_mean / (bg_std + max(EPS, tau))

# -----------------------------
# RBP detection & paths
# -----------------------------
def detect_all_rbps(cell: str, eclip_csv_dir: str) -> List[str]:
    pats = glob.glob(os.path.join(eclip_csv_dir, f"{cell}_*_eCLIP_GRCh38_br1.tsv"))
    rbps = []
    for p in pats:
        base = os.path.basename(p)
        parts = base.split("_")
        try:
            idx = parts.index("eCLIP")
            rbp = parts[idx-1]
            rbps.append(rbp)
        except ValueError:
            if len(parts) >= 5:
                rbps.append(parts[-5])
    return sorted(list(set(rbps)))

def make_paths(cell: str, rbp: str, dirs: Dict[str, str]) -> Dict[str, str]:
    return {
        "ctrl_tsv": os.path.join(dirs["ctrl_csv_dir"], f"{cell}_{rbp}_eCLIP_GRCh38_control.tsv"),
        "ctrl_bam": os.path.join(dirs["ctrl_bam_dir"], f"{cell}_{rbp}_eCLIP_GRCh38_control.bam"),
        "br1_tsv":  os.path.join(dirs["eclip_csv_dir"], f"{cell}_{rbp}_eCLIP_GRCh38_br1.tsv"),
        "br1_bam":  os.path.join(dirs["eclip_bam_dir"], f"{cell}_{rbp}_eCLIP_GRCh38_br1.bam"),
        "br2_tsv":  os.path.join(dirs["eclip_csv_dir"], f"{cell}_{rbp}_eCLIP_GRCh38_br2.tsv"),
        "br2_bam":  os.path.join(dirs["eclip_bam_dir"], f"{cell}_{rbp}_eCLIP_GRCh38_br2.bam"),
    }

# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell_line", required=True)
    ap.add_argument("--ctrl_csv_dir", required=True)
    ap.add_argument("--ctrl_bam_dir", required=True)
    ap.add_argument("--eclip_csv_dir", required=True)
    ap.add_argument("--eclip_bam_dir", required=True)
    ap.add_argument("--peaks_txt", required=True)

    ap.add_argument("--rbp_list", default=None, help="Optional file with one RBP per line to restrict processing")
    ap.add_argument("--max_tx_per_rbp", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=None, help="If set, use this fixed alpha and skip global alpha estimation (e.g., --alpha 1.0)")

    ap.add_argument("--objective", choices=["ratio", "snr"], default="snr",
                    help="Objective for (beta, theta) search: 'snr' recommended")
    ap.add_argument("--tau", type=float, default=1e-3,
                    help="Floor (RPM units) added to denominator of objectives for stability")

    ap.add_argument("--beta_min", type=float, default=0.5)
    ap.add_argument("--beta_max", type=float, default=10.0)
    ap.add_argument("--beta_steps", type=int,   default=40)
    ap.add_argument("--theta_mode", choices=["pct", "lin"], default="pct")
    ap.add_argument("--theta_min", type=float, default=50.0)
    ap.add_argument("--theta_max", type=float, default=99.5)
    ap.add_argument("--theta_steps", type=int, default=40)

    ap.add_argument("--ttype", choices=["all", "lncrna", "mrna"], default="all",
                    help="Transcript type filter (needs --fasta if not 'all')")
    ap.add_argument("--fasta", required=False, help="Transcriptome FASTA used to detect lncRNA vs mRNA")

    ap.add_argument("--missing_log", default="missing_in_csv_from_peaks.tsv")
    args = ap.parse_args()

    cell = args.cell_line
    dirs = {
        "ctrl_csv_dir": args.ctrl_csv_dir,
        "ctrl_bam_dir": args.ctrl_bam_dir,
        "eclip_csv_dir": args.eclip_csv_dir,
        "eclip_bam_dir": args.eclip_bam_dir,
    }

    # RBPs
    if args.rbp_list and os.path.exists(args.rbp_list):
        with open(args.rbp_list) as f:
            rbps = [ln.strip() for ln in f if ln.strip()]
    else:
        rbps = detect_all_rbps(cell, args.eclip_csv_dir)

    # Peaks
    peaks_map = read_peaks_txt(args.peaks_txt)
    if not peaks_map:
        raise FileNotFoundError("Peaks TXT is empty or unreadable.")

    # Collect arrays/masks for global alpha
    e_list, c_list, bg_list = [], [], []
    # Items for beta/theta scoring after alpha fixed
    items = []
    # Missing report
    missing_rows = []

    # Iterate RBPs
    for rbp in rbps:
        p = make_paths(cell, rbp, dirs)
        if not (os.path.exists(p["ctrl_tsv"]) and os.path.exists(p["br1_tsv"])):
            continue

        # Transcripts with peaks for THIS RBP
        tids_from_peaks = tids_from_peaks_for_rbp(peaks_map, rbp)
        if not tids_from_peaks:
            continue

        # Filter by transcript type if requested
        tids_from_peaks = filter_tids_by_type(args.fasta, tids_from_peaks, args.ttype)
        if not tids_from_peaks:
            continue

        # Intersect with those actually present in br1/control CSVs
        br1_tids_csv  = load_tids_from_tsv_firstcol(p["br1_tsv"])
        ctrl_tids_csv = load_tids_from_tsv_firstcol(p["ctrl_tsv"])
        csv_tids = br1_tids_csv & ctrl_tids_csv

        tx_ids_all = [tid for tid in tids_from_peaks if tid in csv_tids]
        missing_for_rbp = [tid for tid in tids_from_peaks if tid not in csv_tids]

        if args.max_tx_per_rbp and len(tx_ids_all) > args.max_tx_per_rbp:
            tx_ids = tx_ids_all[:args.max_tx_per_rbp]
        else:
            tx_ids = tx_ids_all

        for tid_m in missing_for_rbp:
            missing_rows.append([cell, rbp, tid_m])

        # BAM totals
        ctrl_total = total_mapped_reads(p["ctrl_bam"])
        br1_total  = total_mapped_reads(p["br1_bam"]) if os.path.exists(p["br1_bam"]) else None
        br2_total  = total_mapped_reads(p["br2_bam"]) if os.path.exists(p["br2_bam"]) else None

        # Per-transcript arrays
        for tid in tx_ids:
            # load counts vectors
            ctrl_counts = read_vector_from_tsv(p["ctrl_tsv"], tid)
            br1_counts  = read_vector_from_tsv(p["br1_tsv"],  tid)
            br2_counts  = read_vector_from_tsv(p["br2_tsv"],  tid) if os.path.exists(p["br2_tsv"]) else None
            if ctrl_counts is None or (br1_counts is None and br2_counts is None):
                continue

            # convert to RPM and length-match
            L = max(len(x) for x in [a for a in [ctrl_counts, br1_counts, br2_counts] if a is not None])
            ctrl_rpm = counts_to_rpm(ctrl_counts[:L], ctrl_total)
            e1_rpm   = counts_to_rpm(br1_counts[:L], br1_total) if br1_counts is not None else None
            e2_rpm   = counts_to_rpm(br2_counts[:L], br2_total) if br2_counts is not None else None
            e_mean   = (0.5 * (e1_rpm + e2_rpm)) if (e1_rpm is not None and e2_rpm is not None) else (e1_rpm if e1_rpm is not None else e2_rpm)

            # get intervals for THIS RBP on THIS transcript
            peak_tokens = peaks_map.get(tid, [])
            intervals = parse_peak_intervals(peak_tokens, rbp)
            if not intervals:
                continue
            peak_mask, bg_mask = masks_from_intervals(len(e_mean), intervals)

            # Store for global alpha
            e_list.append(e_mean)
            c_list.append(ctrl_rpm)
            bg_list.append(bg_mask)

            # Keep masks & arrays for later beta/theta search
            items.append({"e": e_mean, "c": ctrl_rpm, "peak_mask": peak_mask, "bg_mask": bg_mask})

    if len(items) == 0:
        raise RuntimeError("No (RBP, transcript) items collected. Check peaks TXT/CSV intersections and --ttype filter.")

    # ---- Global alpha (pooled background) OR fixed from CLI ----
    if args.alpha is not None:
        alpha = float(args.alpha)
    else:
        alpha_ls = global_alpha_ls(e_list, c_list, bg_list)
        alpha    = refine_alpha_grid_global(e_list, c_list, bg_list, alpha_ls)

    # ---- With alpha fixed, compute diff for each item ----
    all_pos = []
    for it in items:
        diff = np.clip(it["e"] - alpha * it["c"], 0, None)
        it["diff"] = diff
        if (diff > 0).any():
            all_pos.append(diff[diff > 0])
    all_pos = np.concatenate(all_pos) if len(all_pos) else np.array([])

    # ---- Global (beta, theta) grid search ----
    betas = np.linspace(args.beta_min, args.beta_max, args.beta_steps)

    if all_pos.size == 0:
        # degenerate
        print("best_score=0.000000")
        print(f"alpha={alpha:.6f}")
        print("beta=5.000000")
        print("theta=0.850000")
    else:
        if args.theta_mode == "pct":
            t_min = np.percentile(all_pos, args.theta_min)
            t_max = np.percentile(all_pos, args.theta_max)
            thetas = np.linspace(t_min, t_max, args.theta_steps)
        else:
            thetas = np.linspace(args.theta_min, args.theta_max, args.theta_steps)

        best = {"score": -np.inf, "beta": None, "theta": None}

        for b in betas:
            for t in thetas:
                acc = 0.0
                for it in items:
                    y = gate(it["diff"], b, t)
                    if args.objective == "snr":
                        acc += obj_snr(y, it["peak_mask"], it["bg_mask"], args.tau)
                    else:  # "ratio"
                        acc += obj_ratio(y, it["peak_mask"], it["bg_mask"], args.tau)
                score = acc / len(items)
                if score > best["score"]:
                    best.update({"score": float(score), "beta": float(b), "theta": float(t)})

        print(f"best_score={best['score']:.6f}")
        print(f"alpha={alpha:.6f}")
        print(f"beta={best['beta']:.6f}")
        print(f"theta={best['theta']:.6f}")

    # ---- Missing report (optional) ----
    if args.missing_log and 'missing_rows' in locals() and len(missing_rows) > 0:
        with open(args.missing_log, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(["CellLine", "RBP", "TranscriptID_missing_from_CSVs"])
            w.writerows(missing_rows)
        print(f"[info] wrote {args.missing_log} (n={len(missing_rows)})")

if __name__ == "__main__":
    main()
