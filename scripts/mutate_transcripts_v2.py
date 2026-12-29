#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Top-K in-silico mutagenesis from per-sample CSV → per-transcript heatmaps + global motif (LOGO).

Only changes vs your last version:
- Global motif is a *proper sequence logo* (information-content style), not a stacked bar.
- Per-transcript heatmap shows a *logo strip* above (one full-height letter per column).
- T is coerced to U for all displays.

Example:
python mut_scan_from_csv_motif.py \
  --config configs/config.yaml \
  --ckpt checkpoints/model.ckpt \
  --csv eval_out_mut/HepG2_rinalmo_peaks_mutstudy_per_sample.csv \
  --rbp ELAVL1 --metric Pearson --top_k 20 \
  --peaks_tsv peaks.tsv --peak_buffer 100 \
  --nuc_ids 6,7,8,9 --nuc_labels A,C,G,U \
  --flank 5 --delta_thresh -0.08 \
  --outdir motif_scan_ELAVL1
"""

import os, argparse
import numpy as np
import pandas as pd
import torch, torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch
from matplotlib.transforms import Affine2D
from matplotlib.font_manager import FontProperties

from omegaconf import OmegaConf
from Bio import SeqIO
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from bin.data import RBPDataModule
from bin.module import RBPTrainingModule
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


# -------------------------- styling --------------------------


plt.rcParams.update({
    "font.size": 12,          # base font
    "axes.titlesize": 14,     # keep titles readable
    "axes.labelsize": 14,     # <- axis labels size 14
    "xtick.labelsize": 12,    # <- tick labels 12
    "ytick.labelsize": 12,    # <- tick labels 12
    "legend.fontsize": 12
})


# ----------------------- small utils -------------------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def load_fasta_dict(fa_path):
    d = {}
    for rec in SeqIO.parse(fa_path, "fasta"):
        tid = rec.id.split("|")[0]
        d[tid] = str(rec.seq).upper().replace("T", "U")  # force RNA
    return d

def parse_nuc_ids_labels(nuc_ids_str, nuc_labels_str):
    nuc_ids = [int(x) for x in nuc_ids_str.split(",") if x.strip() != ""]
    if nuc_labels_str:
        nuc_labels = [s.strip().upper().replace("T","U") for s in nuc_labels_str.split(",")]
    else:
        nuc_labels = [str(i) for i in nuc_ids]
    return nuc_ids, nuc_labels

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

def parse_peak_regions(peak_strings, want_rbp: str|None):
    out = []
    for s in peak_strings:
        if ':' not in s:
            continue
        try:
            rbp, pos, score = s.split(':')
            if want_rbp and (rbp != want_rbp):
                continue
            start, end = map(int, pos.split('-'))
            out.append((start, end, float(score)))
        except Exception:
            continue
    return out

# ------------------------- metrics --------------------------
def robust_pearson_1d(pred, true, mask_bool):
    v = mask_bool.astype(bool)
    if v.sum() < 2: return np.nan
    p, t = pred[v].astype(np.float64), true[v].astype(np.float64)
    if p.var() <= 1e-12 or t.var() <= 1e-12: return np.nan
    den = p.std() * t.std()
    if den <= 0: return np.nan
    return float(np.clip(((p - p.mean()) * (t - t.mean())).mean() / den, -1.0, 1.0))

def robust_spearman_1d(pred, true, mask_bool):
    v = mask_bool.astype(bool)
    if v.sum() < 2: return np.nan
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=np.float64)
        r[order] = np.arange(1, len(x)+1)
        x_ord = x[order]
        _, idx, cnt = np.unique(x_ord, return_index=True, return_counts=True)
        for i, c in zip(idx, cnt):
            if c > 1: r[order[i:i+c]] = (i + 1 + i + c) / 2.0
        return r
    rp, rt = rank(pred[v]), rank(true[v])
    if rp.var() <= 1e-12 or rt.var() <= 1e-12: return np.nan
    den = rp.std() * rt.std()
    if den <= 0: return np.nan
    return float(np.clip(((rp - rp.mean()) * (rt - rt.mean())).mean() / den, -1.0, 1.0))

def compute_auc(metric_name, pred_vec, true_vec, mask_bool):
    from sklearn.metrics import roc_auc_score, average_precision_score
    v = mask_bool.astype(bool)
    y_true = (true_vec[v] > 0).astype(np.uint8)
    y_score = pred_vec[v]
    if len(np.unique(y_true)) < 2: return np.nan
    try:
        return float(roc_auc_score(y_true, y_score)) if metric_name.lower()=="auroc" \
               else float(average_precision_score(y_true, y_score))
    except Exception:
        return np.nan

def compute_metric(metric_name: str, pred_vec, true_vec, mask_bool):
    m = metric_name.lower()
    if m == "pearson":  return robust_pearson_1d(pred_vec, true_vec, mask_bool)
    if m == "spearman": return robust_spearman_1d(pred_vec, true_vec, mask_bool)
    if m in ("auroc","auprc"): return compute_auc(metric_name, pred_vec, true_vec, mask_bool)
    raise ValueError(f"Unsupported metric: {metric_name}")

# --------------------- LOGO utilities -----------------------
_FP = FontProperties(family="DejaVu Sans", weight="bold")
_BASE_COLORS = {"A":"#2ca02c", "C":"#1f77b4", "G":"#ff7f0e", "U":"#d62728"}
_ALPHABET = ["A","C","G","U"]

def _letter_path(letter):
    # TextPath normalized ~1 unit high
    return TextPath((0, 0), letter, size=1, prop=_FP)

def _add_letter(ax, letter, x, y, height, width=0.95, color=None):
    """Place a single letter (as a glyph path) at x with vertical size 'height' (data coords 0..1)."""
    path = _letter_path(letter)
    # Path extents:
    bb = path.get_extents()
    scale_y = height / (bb.height if bb.height > 0 else 1.0)
    scale_x = width / (bb.width if bb.width > 0 else 1.0)
    trans = Affine2D().scale(scale_x, scale_y).translate(x, y)
    patch = PathPatch(path, transform=trans + ax.transData,
                      facecolor=color or _BASE_COLORS.get(letter, "black"),
                      edgecolor="none")
    ax.add_patch(patch)

def draw_ic_logo_from_pwm(pwm_df, out_png, title="Motif"):
    """
    Draw an information-content logo from PWM (rows A,C,G,U; cols positions; values freq).
    IC_i = log2(4) - H_i, H_i = -sum_b p_bi log2 p_bi (ignore zeros).
    Each column stacks letters with total height IC_i (max 2.0).
    """
    pwm = pwm_df.copy()
    pwm = pwm.reindex(index=_ALPHABET).fillna(0.0)
    L = pwm.shape[1]

    # compute information content per column
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = -(pwm.replace(0, np.nan) * np.log2(pwm.replace(0, np.nan))).sum(axis=0).fillna(0.0)
    ic = 2.0 - ent.values  # log2(4)=2
    ic = np.clip(ic, 0.0, 2.0)

    # figure
    plt.figure(figsize=(max(6, 0.25*L), 2.6))
    ax = plt.gca()
    ax.set_xlim(0, L)
    ax.set_ylim(0, 2.0)
    ax.set_xticks(range(0, L, max(1, L//20)))
    ax.set_yticks([0, 1, 2])
    ax.set_ylabel("Information (bits)")
    ax.set_title(title)

    # draw stacked letters per column
    for j in range(L):
        col = pwm.iloc[:, j].to_dict()
        # order by height so smaller letters are drawn first
        items = sorted(col.items(), key=lambda kv: kv[1])
        y0 = 0.0
        for base, p in items:
            h = float(p) * ic[j]
            if h <= 0: 
                continue
            _add_letter(ax, base, x=j+0.025, y=y0, height=h, width=0.95, color=_BASE_COLORS[base])
            y0 += h

    sns.despine(left=True, right=True, top=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

def draw_sequence_logo_strip(ax, seq, y_base=1.05):
    """
    Draw a logo strip for a *single sequence*: one full-height (1.0) letter per position.
    y axis of the heatmap is 0..Nrows; we place the strip just above (in data coords).
    """
    seq = seq.upper().replace("T","U")
    L = len(seq)
    # We draw in a separate twin axis to avoid clipping
    ax2 = ax.figure.add_axes(ax.get_position(), sharex=ax, frameon=False)
    ax2.set_ylim(0, 1.0)
    ax2.set_yticks([])
    ax2.set_xticks([])
    for j, ch in enumerate(seq):
        if ch not in _ALPHABET: 
            continue
        _add_letter(ax2, ch, x=j, y=0.0, height=1.0, width=0.95, color=_BASE_COLORS[ch])
    ax2.set_xlim(ax.get_xlim())
    # push original axes’ title a bit up since we placed another axes on top
    return ax2

# --------------------- plotting helpers ---------------------
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.transforms import Affine2D
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

_FP = FontProperties(family="DejaVu Sans", weight="bold")
_COLORS = {"A":"#2ca02c","C":"#1f77b4","G":"#ff7f0e","U":"#d62728"}
_ALPH = ["A","C","G","U"]

def _glyph(letter):
    return TextPath((0, 0), letter, size=1, prop=_FP)

def _add_logo_letter(ax, letter, col_index, band_height=1.0):
    path = _glyph(letter)
    bb = path.get_extents()
    sy = band_height / (bb.height if bb.height > 0 else 1.0)
    sx = 0.9 / (bb.width if bb.width > 0 else 1.0)
    tx = (col_index + 0.5) - 0.5 * (bb.width * sx)
    ty = 0.0
    patch = PathPatch(path, transform=Affine2D().scale(sx, sy).translate(tx, ty) + ax.transData,
                      facecolor=_COLORS.get(letter, "grey"), edgecolor="none")
    ax.add_patch(patch)

def plot_transcript_heatmap(
    df_pos_alt: pd.DataFrame,
    seq_local: str,
    pos_start: int,
    out_png: str,
    title: str,
    delta_col="Delta",
    cap_delta=None,
    worst_span=None
):
    # ---- pivot to [A,C,G,U] x positions ----
    piv = df_pos_alt.pivot(index="AltLabel", columns="Position", values=delta_col)
    for b in _ALPH:
        if b not in piv.index:
            piv.loc[b] = 0.0
    piv = piv.loc[_ALPH]
    cols = sorted(piv.columns.values)
    piv = piv[cols]
    if cap_delta is not None:
        piv = piv.clip(lower=-abs(cap_delta), upper=abs(cap_delta))

    ncols = len(cols)
    seq = (seq_local or "N"*ncols).upper().replace("T","U")
    if len(seq) != ncols:
        seq = (seq[:ncols]) if (len(seq) > ncols) else (seq + "N"*(ncols-len(seq)))

    # ---- 2x2 GridSpec: left column shared x; right column reserved for cbar ----
    fig = plt.figure(figsize=(max(8, 0.18*ncols), 5))
    gs = fig.add_gridspec(nrows=2, ncols=2, width_ratios=[30, 1], height_ratios=[1, 6], wspace=0.05, hspace=0.02)

    ax_logo = fig.add_subplot(gs[0, 0])
    ax_hm   = fig.add_subplot(gs[1, 0], sharex=ax_logo)
    cax     = fig.add_subplot(gs[1, 1])  # colorbar axis (only for heatmap)

    # ---- logo band perfectly co-registered ----
    ax_logo.set_xlim(0, ncols)
    ax_logo.set_ylim(0, 1.0)
    ax_logo.axis("off")
    for j, ch in enumerate(seq):
        if ch in _ALPH:
            _add_logo_letter(ax_logo, ch, j, band_height=1.0)

    if worst_span is not None:
        a, b = map(int, worst_span)
        a = max(0, min(a, ncols-1)); b = max(0, min(b, ncols-1))
        ax_logo.add_patch(Rectangle((a, 0.86), (b - a + 1), 0.14,
                                    facecolor="limegreen", edgecolor="none", alpha=0.35))

    # ---- heatmap shares the exact x-axis with logo ----
    hm = sns.heatmap(
        piv, ax=ax_hm, cmap="coolwarm_r", center=0.0,
        cbar=True, cbar_ax=cax,  # <- put colorbar in the separate column
        xticklabels=False, yticklabels=True
    )

    # ax_hm.set_title(title)
    ax_hm.set_ylabel("Base", fontsize=14)
    ax_hm.set_xlabel("Position (0-based)", fontsize=14)
    ax_hm.tick_params(axis="both", labelsize=12)   # <- tick font 12
    ax_hm.set_xlim(0, ncols)

    cb = hm.collections[0].colorbar
    cb.set_label("ΔMetric (mutated − baseline)", fontsize=12)
    cb.ax.tick_params(labelsize=12)

    # x tick labels at cell centers
    step = max(1, ncols // 20)
    ax_hm.set_xticks([i + 0.5 for i in range(0, ncols, step)])
    ax_hm.set_xticklabels([str(pos_start + i) for i in range(0, ncols, step)], rotation=0)

    fig.subplots_adjust(wspace=0.05, hspace=0.02)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.15)

    # fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_min_delta_track(min_delta_by_pos, out_png, title, cap_delta=None):
    xs = np.array(sorted(min_delta_by_pos.keys()), dtype=int)
    ys = np.array([min_delta_by_pos[int(i)] for i in xs], dtype=float)
    if cap_delta is not None:
        ys = np.clip(ys, -abs(cap_delta), abs(cap_delta))
    plt.figure(figsize=(max(8, 0.18 * len(xs)), 2.4))
    plt.plot(xs, ys, linewidth=1.2)
    plt.axhline(0, linewidth=0.8)
    plt.xlabel("Position (0-based)",fontsize=12)
    plt.ylabel("Min ΔMetric",fontsize=12)
    plt.title(title)
    plt.tick_params(axis="both", labelsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()

# --------------------- simple PWM + MEME ---------------------
def collect_windows_for_pwm(global_hits, fasta_dict, flank):
    """global_hits: list of (tid, center_pos) tuples; return list of windows (RNA)."""
    seqs = []
    for tid, p in global_hits:
        seq = fasta_dict.get(tid, None)
        if not seq: 
            continue
        a = max(0, p - flank)
        b = min(len(seq), p + flank + 1)
        win = seq[a:b]
        if len(win) == 2*flank+1:
            seqs.append(win)
    return seqs

def build_pwm_from_windows(wins, alphabet="ACGU"):
    """Return PWM as pandas DataFrame (rows alphabet, cols positions) with frequencies."""
    if not wins:
        return None
    L = len(wins[0])
    counts = {b: np.zeros(L, dtype=float) for b in alphabet}
    for w in wins:
        w = w.upper().replace("T","U")
        for i, ch in enumerate(w):
            if ch in counts:
                counts[ch][i] += 1.0
    totals = np.maximum(1.0, sum(counts[b] for b in alphabet))
    pwm = {b: counts[b] / totals for b in alphabet}
    return pd.DataFrame(pwm, index=range(L)).T  # rows bases, cols positions

def write_meme(pwm_df, out_path, motif_name="motif1"):
    bases = _ALPHABET
    L = pwm_df.shape[1]
    with open(out_path, "w") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= ACGU\n\n")
        f.write("strands: + -\n\n")
        f.write("Background letter frequencies (from uniform background):\n")
        f.write("A 0.25 C 0.25 G 0.25 U 0.25\n\n")
        f.write(f"MOTIF {motif_name}\n")
        f.write("letter-probability matrix: alength= 4 w= %d nsites= %d E= 0\n" % (L, int(pwm_df.values.sum())))
        for j in range(L):
            vals = [pwm_df.loc[b, j] if b in pwm_df.index else 0.0 for b in bases]
            f.write(" " + " ".join(f"{float(v):.6f}" for v in vals) + "\n")

def plot_transcript_panel(
    df_pos_alt: pd.DataFrame,
    seq_local: str,
    pos_start: int,
    min_delta_by_pos: dict,
    out_png: str,
    title: str,
    metric_name: str,
    delta_col: str = "Delta",
    cap_delta: float | None = None,
    worst_span: tuple | None = None
):
    _ALPH = ["A","C","G","U"]

    piv = df_pos_alt.pivot(index="AltLabel", columns="Position", values=delta_col)
    for b in _ALPH:
        if b not in piv.index:
            piv.loc[b] = 0.0
    piv = piv.loc[_ALPH]
    cols = sorted(piv.columns.values)
    piv = piv[cols]
    if cap_delta is not None:
        piv = piv.clip(lower=-abs(cap_delta), upper=abs(cap_delta))

    ncols = len(cols)
    seq = (seq_local or "N"*ncols).upper().replace("T","U")
    if len(seq) != ncols:
        seq = (seq[:ncols]) if (len(seq) > ncols) else (seq + "N"*(ncols - len(seq)))

    # outer grid: [ top (logo+heatmap+cbar) ; bottom (track) ]
    fig = plt.figure(figsize=(max(10, 0.22 * ncols), 6.5))
    gs_outer = GridSpec(nrows=2, ncols=1, height_ratios=[7, 3], hspace=0.30, figure=fig)

    # nested grid for top panel
    gs_top = GridSpecFromSubplotSpec(
        nrows=2, ncols=2,
        height_ratios=[1, 6], width_ratios=[30, 1],
        wspace=0.05, hspace=0.02,
        subplot_spec=gs_outer[0]
    )

    ax_logo = fig.add_subplot(gs_top[0, 0])
    ax_hm   = fig.add_subplot(gs_top[1, 0], sharex=ax_logo)
    cax     = fig.add_subplot(gs_top[1, 1])
    ax_tr   = fig.add_subplot(gs_outer[1, 0], sharex=ax_hm)

    # logo strip
    ax_logo.set_xlim(0, ncols); ax_logo.set_ylim(0, 1.0); ax_logo.axis("off")
    for j, ch in enumerate(seq):
        if ch in _ALPH:
            _add_logo_letter(ax_logo, ch, j, band_height=1.0)
    if worst_span is not None:
        a, b = map(int, worst_span)
        a = max(0, min(a, ncols-1)); b = max(0, min(b, ncols-1))
        ax_logo.add_patch(Rectangle((a, 0.86), (b - a + 1), 0.14,
                                    facecolor="limegreen", edgecolor="none", alpha=0.35))

    # heatmap: red = most hurt (negative Δ)
    hm = sns.heatmap(
        piv, ax=ax_hm, cmap="RdBu_r", center=0.0,
        cbar=True, cbar_ax=cax, xticklabels=False, yticklabels=True
    )
    ax_hm.set_ylabel("Base", fontsize=14)
    ax_hm.set_xlabel("Position (0-based)", fontsize=14)
    ax_hm.tick_params(axis="both", labelsize=12)
    ax_hm.set_xlim(0, ncols)

    cb = hm.collections[0].colorbar
    cb.set_label(f"Δ{metric_name} (mutated − baseline)", fontsize=12)
    cb.ax.tick_params(labelsize=12)

    step = max(1, ncols // 20)
    ax_hm.set_xticks([i + 0.5 for i in range(0, ncols, step)])
    ax_hm.set_xticklabels([str(pos_start + i) for i in range(0, ncols, step)], rotation=0)

    # bottom track: min Δ per position
    xs = np.array(sorted(min_delta_by_pos.keys()), dtype=int)
    ys = np.array([min_delta_by_pos[int(i)] for i in xs], dtype=float)
    if cap_delta is not None:
        ys = np.clip(ys, -abs(cap_delta), abs(cap_delta))
    ax_tr.plot(xs, ys, linewidth=1.3)
    ax_tr.axhline(0, linewidth=0.9, color="k")
    ax_tr.set_xlabel("Position (0-based)", fontsize=14)
    ax_tr.set_ylabel(f"Min Δ{metric_name}", fontsize=14)
    ax_tr.tick_params(axis="both", labelsize=12)

    fig.suptitle(title, y=0.99, fontsize=14)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ----------------------- main routine -----------------------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    # Model/data
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # CSV + selection
    ap.add_argument("--csv", required=True, help="Per-sample CSV with baseline metrics")
    ap.add_argument("--rbp", required=True, help="RBP name to analyze")
    ap.add_argument("--baseline_metric", default="Pearson",
                    choices=["Pearson","Spearman","AUROC","AUPRC"],
                    help="Column in CSV to rank Top-K on (Condition=='Original')")
    ap.add_argument("--top_k", type=int, default=20)

    # Peaks
    ap.add_argument("--peaks_tsv", required=True)
    ap.add_argument("--peak_buffer", type=int, default=100)

    # Mutation alphabet
    ap.add_argument("--nuc_ids", required=True, help="Comma-separated token IDs, e.g. '6,7,8,9'")
    ap.add_argument("--nuc_labels", default="A,C,G,U")

    # Eval metric for Δ
    ap.add_argument("--metric", default="Pearson", choices=["Pearson","Spearman","AUROC","AUPRC"])

    # Speed / plotting
    ap.add_argument("--eval_batch", type=int, default=20)
    ap.add_argument("--cap_delta", type=float, default=None, help="Clip Δ for plotting to ±cap")

    # Motif collection
    ap.add_argument("--flank", type=int, default=5, help="Window half-size for motif (2*flank+1)")
    ap.add_argument("--delta_thresh", type=float, default=None,
                    help="Collect windows where min-Δ <= threshold; if not set, take 1 worst per transcript")

    ap.add_argument("--outdir", default="./motif_scan_out")

    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Load CSV and pick Top-K transcripts for this RBP on Original condition
    df_all = pd.read_csv(args.csv)
    if "Condition" in df_all.columns:
        base_rows = df_all[(df_all["RBP"] == args.rbp) & (df_all["Condition"]=="Original")]
    else:
        base_rows = df_all[(df_all["RBP"] == args.rbp)]
    if base_rows.empty:
        raise SystemExit(f"No rows found for RBP={args.rbp} in {args.csv}")

    if args.baseline_metric not in base_rows.columns:
        raise SystemExit(f"Baseline metric column '{args.baseline_metric}' not found in CSV.")

    base_rows = base_rows.sort_values(args.baseline_metric, ascending=False).head(args.top_k)
    selected_tids = set(map(str, base_rows["TranscriptID"].tolist()))
    print(f"[Select] RBP={args.rbp} Top-K={len(selected_tids)} transcripts from CSV.")

    # Build data/model
    cfg = OmegaConf.load(args.config)
    dm  = RBPDataModule(cfg.data)
    test_loader = dm.get_test_loader()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(args.device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    fasta_path = getattr(cfg.data, "fasta_file", None)
    fasta_dict = load_fasta_dict(fasta_path) if fasta_path else {}
    peaks_map = read_peaks(args.peaks_tsv)
    nuc_ids, nuc_labels = parse_nuc_ids_labels(args.nuc_ids, args.nuc_labels)

    global_hits = []   # list of (tid, pos)
    per_transcript_out = ensure_dir(os.path.join(args.outdir, f"{args.rbp}_pairs"))

    for batch in test_loader:
        if batch is None: continue
        tokens_B_L, attn_B_L, tracks_BR_L, tpm_B, rbp_names, tids, rbp_idx = batch

        idx_keep = [i for i in range(len(tids))
                    if (str(rbp_names[i]) == args.rbp) and (str(tids[i]) in selected_tids)]
        if not idx_keep: 
            continue

        tokens = tokens_B_L[idx_keep].to(args.device, non_blocking=True)
        attn   = attn_B_L[idx_keep].to(args.device, non_blocking=True)
        tracks = tracks_BR_L[idx_keep].to(args.device, non_blocking=True)
        tpm    = None if (tpm_B is None) else tpm_B[idx_keep].to(args.device, non_blocking=True)
        ttids  = [str(tids[i]) for i in idx_keep]
        r_idx  = torch.tensor([rbp_idx[i] for i in idx_keep], dtype=torch.long, device=args.device)

        preds_LC_base, mask_L = module(tokens, attn, tpm)  # (B,L,C), (B,L)
        true_L  = tracks[:, 0, :]
        valid_L = mask_L.bool()
        B, L, C = preds_LC_base.shape

        onehot = F.one_hot(r_idx, num_classes=C).to(preds_LC_base.dtype)
        preds_L_base = (preds_LC_base * onehot.unsqueeze(1)).sum(dim=2)  # (B,L)

        p_np_base = preds_L_base.detach().cpu().numpy()
        t_np      = true_L.detach().cpu().numpy()
        v_np      = valid_L.detach().cpu().numpy()
        tok_cpu   = tokens.detach().cpu().numpy()

        for i in range(p_np_base.shape[0]):
            tid = ttids[i]
            seq_full = fasta_dict.get(tid, "")

            # Peak mask
            pks = parse_peak_regions(peaks_map.get(tid, []), args.rbp)
            pmask = np.zeros(L, dtype=bool)
            for (s, e, _score) in pks:
                s = max(0, s - int(args.peak_buffer))
                e = min(L - 1, e + int(args.peak_buffer))
                if s <= e: pmask[s:e+1] = True
            pmask &= v_np[i].astype(bool)
            if pmask.sum() < 2:
                print(f"[Skip] {tid}: too few masked positions.")
                continue

            base_m = compute_metric(args.metric, p_np_base[i], t_np[i], pmask)
            if not np.isfinite(base_m):
                print(f"[Skip] {tid}: baseline metric not finite.")
                continue

            # Build all single-site variants
            pos_idx = np.nonzero(pmask)[0].astype(int)
            variants, which_pos, which_altid = [], [], []
            cur_tok = tok_cpu[i]
            for pos in pos_idx:
                cur_id = int(cur_tok[pos])
                alts = [nid for nid in nuc_ids if nid != cur_id]
                if not alts: continue
                for alt in alts:
                    var = torch.from_numpy(tokens[i].clone().cpu().numpy())
                    var[pos] = int(alt)
                    variants.append(var)
                    which_pos.append(int(pos))
                    which_altid.append(int(alt))
            if not variants:
                print(f"[Skip] {tid}: no variants constructed.")
                continue

            # Evaluate variants
            preds_list = []
            with torch.no_grad():
                for s in range(0, len(variants), args.eval_batch):
                    chunk = torch.stack(variants[s:s+args.eval_batch], dim=0).to(args.device)
                    attn_rep = attn[i].unsqueeze(0).expand(chunk.size(0), -1)
                    tpm_rep  = None if tpm is None else tpm[i].unsqueeze(0).expand(chunk.size(0), -1)
                    preds_mut_LC, _ = module(chunk, attn_rep, tpm_rep)
                    oh = F.one_hot(r_idx[i], num_classes=C).to(preds_mut_LC.dtype)
                    preds_mut_L = (preds_mut_LC * oh.view(1,1,C)).sum(dim=2)
                    preds_list.append(preds_mut_L.detach().cpu().numpy())
            preds_all = np.concatenate(preds_list, axis=0)

            # Per-position min Δ and per-(pos,alt) Δ
            id2label = {nid: (nuc_labels[k] if k < len(nuc_labels) else str(nid))
                        for k, nid in enumerate(nuc_ids)}
            recs = []
            for k in range(preds_all.shape[0]):
                mut_m = compute_metric(args.metric, preds_all[k], t_np[i], pmask)
                delta = mut_m - base_m
                recs.append({"Position": which_pos[k],
                             "AltID": which_altid[k],
                             "AltLabel": id2label.get(which_altid[k], str(which_altid[k])).replace("T","U"),
                             "Baseline": base_m,
                             "Mutated": mut_m,
                             "Delta": float(delta)})
            df_pos_alt = pd.DataFrame.from_records(recs)

            # Summaries
            positions = sorted(df_pos_alt["Position"].unique().tolist())
            grp = df_pos_alt.groupby("Position")["Delta"].min().to_dict()
            worst_pos = min(grp, key=lambda x: grp[x])
            span_a = max(positions[0], worst_pos - args.flank)
            span_b = min(positions[-1], worst_pos + args.flank)

            # Collect motif hit positions
            hit_positions = []
            if args.delta_thresh is not None:
                hit_positions = [int(p) for p, d in grp.items() if d <= float(args.delta_thresh)]
            else:
                hit_positions = [int(worst_pos)]
            for p in hit_positions:
                global_hits.append((tid, p))

            # Local plotting window (mask extent)
            mask_idx = np.where(pmask)[0]
            left, right = int(mask_idx.min()), int(mask_idx.max())
            local_positions = list(range(left, right+1))

            # Heatmap DF restricted to local window; ensure all rows exist
            df_plot = df_pos_alt[df_pos_alt["Position"].between(left, right)].copy()
            for lab in _ALPHABET:
                if lab not in df_plot["AltLabel"].unique():
                    for pos in local_positions:
                        df_plot = pd.concat([df_plot, pd.DataFrame(
                            [{"Position":pos,"AltID":-1,"AltLabel":lab,"Delta":0.0,
                              "Baseline":base_m,"Mutated":base_m}]
                        )], ignore_index=True)

            # sequence strip for that window (RNA)
            if seq_full and right < len(seq_full):
                seq_strip = seq_full[left:right+1]
            else:
                seq_strip = "N" * len(local_positions)

            pair_dir = ensure_dir(os.path.join(per_transcript_out, args.rbp))
            base = f"{tid}_{args.metric.lower()}"
            title = f"{args.rbp} — {tid} — {args.metric} (baseline={base_m:.3f})"

            png_heat = os.path.join(pair_dir, base + "_heatmap.pdf")
            worst_span_local = (max(0, span_a - left), min(len(local_positions)-1, span_b - left))
            plot_transcript_heatmap(
                df_plot, seq_strip, pos_start=left, out_png=png_heat, title=title,
                delta_col="Delta", cap_delta=args.cap_delta, worst_span=worst_span_local
            )

            png_track = os.path.join(pair_dir, base + "_track.pdf")
            plot_min_delta_track(grp, png_track, f"{args.rbp} — {tid} — min Δ{args.metric}", cap_delta=args.cap_delta)

            csv_path = os.path.join(pair_dir, f"{tid}_singlesite.csv")
            (df_pos_alt.sort_values(["Position","AltLabel"])
                        .reset_index(drop=True)).to_csv(csv_path, index=False)
            print(f"[OK] {tid} → heatmap+track saved.")

            # worst_span_local = (max(0, span_a - left), min(len(local_positions)-1, span_b - left))
            # png_panel = os.path.join(pair_dir, base + "_panel.pdf")

            # plot_transcript_panel(
            #     df_plot,
            #     seq_strip,
            #     pos_start=left,
            #     min_delta_by_pos=grp,
            #     out_png=png_panel,
            #     title=f"{args.rbp} — {tid} — {args.metric} (baseline={base_m:.3f})",
            #     metric_name=args.metric,
            #     delta_col="Delta",
            #     cap_delta=args.cap_delta,
            #     worst_span=worst_span_local
            # )


    # ----------------- Global motif from hits -----------------
    if not global_hits:
        print("[WARN] No strong-effect positions collected; skipping motif.")
        return

    print(f"[Motif] Collected {len(global_hits)} hit positions; building PWM from {2*args.flank+1}-nt windows.")
    wins = collect_windows_for_pwm(global_hits, fasta_dict, args.flank)
    if not wins:
        print("[WARN] No windows could be extracted from FASTA; motif skipped.")
        return

    pwm = build_pwm_from_windows(wins, alphabet="ACGU")
    if pwm is None:
        print("[WARN] PWM building failed.")
        return

    meme_path = os.path.join(args.outdir, f"{args.rbp}_motif.meme")
    write_meme(pwm, meme_path, motif_name=f"{args.rbp}_motif")
    print(f"[OK] MEME motif written → {meme_path}")

    logo_png = os.path.join(args.outdir, f"{args.rbp}_motif_logo.png")
    draw_ic_logo_from_pwm(pwm, logo_png, title=f"{args.rbp} motif")
    print(f"[OK] Motif logo → {logo_png}")

if __name__ == "__main__":
    main()
