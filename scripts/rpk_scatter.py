
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified RPK scatter:
  - mode=full:    RPK over all valid bases
  - mode=peaks:   RPK over peak bases for the same RBP (with optional buffer)

Computes per-transcript:
  RPK = (sum of masked coverage) / (effective length in kilobases)
Then plots log2(RPK_pred + 1) vs log2(RPK_true + 1) and annotates Pearson r and Spearman ρ.

Parquet cache schema (both modes):
  ['TranscriptID','RBP','PredSum','TrueSum','LenKb','Mode','PeakBuffer','CellLine','Backend']
"""

import os, re, argparse, numpy as np, pandas as pd
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from omegaconf import OmegaConf

from bin.data import RBPDataModule
from bin.module import RBPTrainingModule


# ---------------------- peaks I/O ---------------------- #
def read_peaks(tsv_path: str):
    peaks = {}
    with open(tsv_path) as fh:
        for ln in fh:
            fields = ln.rstrip().split('\t')
            tid   = fields[0]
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


# ---------------------- stats ---------------------- #
def spearman(a, b):
    if a.size < 2:
        return np.nan
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------- core collectors ---------------------- #
@torch.no_grad()
def collect_full(cfg_path, ckpt_path, device, cache_parquet=None):
    cfg = OmegaConf.load(cfg_path)
    dm = RBPDataModule(cfg.data)
    loader = dm.get_test_loader()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    cell = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.model, "backend", getattr(cfg.data, "backend", "unknown"))

    rows = []
    for batch in loader:
        if batch is None:
            continue
        tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        tokens = tokens.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        tracks_BR_L = tracks_BR_L.to(device, non_blocking=True)
        rbp_idx = rbp_idx.to(device, non_blocking=True)
        if tpm is not None:
            tpm = tpm.to(device, non_blocking=True)

        preds_LC, out_mask_L = module(tokens, attention_mask, tpm)  # (B,L,C),(B,L)
        onehot = F.one_hot(rbp_idx, num_classes=preds_LC.size(-1)).to(preds_LC.dtype)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)       # (B,L)
        true_L  = tracks_BR_L[:, 0, :]                              # (B,L)
        mask_L  = out_mask_L.bool()                                 # (B,L)

        pred_sum = (preds_L * mask_L).sum(dim=1).cpu().numpy()
        true_sum = (true_L  * mask_L).sum(dim=1).cpu().numpy()
        eff_len  = mask_L.sum(dim=1).float().cpu().numpy() / 1000.0  # kb

        for tid, rbp, ps, ts, lkb in zip(map(str, tids), map(str, rbp_names), pred_sum, true_sum, eff_len):
            rows.append((tid, rbp, float(ps), float(ts), float(lkb), "full", 0, cell, backend))

    df = pd.DataFrame(rows, columns=["TranscriptID","RBP","PredSum","TrueSum","LenKb","Mode","PeakBuffer","CellLine","Backend"])
    if cache_parquet:
        os.makedirs(os.path.dirname(cache_parquet) or ".", exist_ok=True)
        df.to_parquet(cache_parquet, index=False)
        print(f"[ok] cached FULL per-transcript → {cache_parquet}")
    return df


@torch.no_grad()
def collect_peaks(cfg_path, ckpt_path, peaks_tsv, peak_buffer, device, cache_parquet=None):
    """
    Peaks are treated as inclusive-end internally. We also apply ±peak_buffer expansion.
    Very short peak coverage is skipped via a small safeguard (peak_len >= 2).
    """
    cfg = OmegaConf.load(cfg_path)
    dm = RBPDataModule(cfg.data)
    loader = dm.get_test_loader()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    module = RBPTrainingModule(cfg.model).to(device).eval()
    module.load_state_dict(ckpt["state_dict"], strict=False)

    cell = getattr(cfg.data, "cell_line", "UnknownCell")
    backend = getattr(cfg.model, "backend", getattr(cfg.data, "backend", "unknown"))

    peaks_map = read_peaks(peaks_tsv)
    W = int(max(0, peak_buffer or 0))

    rows = []
    for batch in loader:
        if batch is None:
            continue
        tokens, attention_mask, tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        tokens = tokens.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)
        tracks_BR_L = tracks_BR_L.to(device, non_blocking=True)
        rbp_idx = rbp_idx.to(device, non_blocking=True)
        if tpm is not None:
            tpm = tpm.to(device, non_blocking=True)

        preds_LC, out_mask_L = module(tokens, attention_mask, tpm)  # (B,L,C),(B,L)
        onehot = F.one_hot(rbp_idx, num_classes=preds_LC.size(-1)).to(preds_LC.dtype)
        preds_L = (preds_LC * onehot.unsqueeze(1)).sum(dim=2)       # (B,L)
        true_L  = tracks_BR_L[:, 0, :]                              # (B,L)
        valid_L = out_mask_L.bool()                                 # (B,L)

        p_np = preds_L.detach().cpu().numpy()
        t_np = true_L.detach().cpu().numpy()
        m_np = valid_L.detach().cpu().numpy().astype(bool)

        B, L = p_np.shape
        for i in range(B):
            tid = str(tids[i]); rbp_name = str(rbp_names[i])

            peak_strings = peaks_map.get(tid, [])
            if not peak_strings:
                continue
            peaks_for_rbp = parse_peak_regions(peak_strings, {rbp_name})
            if not peaks_for_rbp:
                continue

            pmask = np.zeros(L, dtype=bool)
            for _, s, e, _ in peaks_for_rbp:
                s = max(0, int(s) - W)
                e = min(L - 1, int(e) + W)  # inclusive end
                if e >= s:
                    pmask[s:e+1] = True

            peak_mask = pmask & m_np[i]
            peak_len = int(peak_mask.sum())
            if peak_len < 2:  # small safeguard; no CLI arg
                continue

            pred_sum = float(p_np[i][peak_mask].sum())
            true_sum = float(t_np[i][peak_mask].sum())
            len_kb   = float(peak_len) / 1000.0

            rows.append((tid, rbp_name, pred_sum, true_sum, len_kb, "peaks", W, cell, backend))

    if not rows:
        raise RuntimeError("No usable peak-covered samples found; check peaks TSV and buffers.")

    df = pd.DataFrame(rows, columns=["TranscriptID","RBP","PredSum","TrueSum","LenKb","Mode","PeakBuffer","CellLine","Backend"])
    if cache_parquet:
        os.makedirs(os.path.dirname(cache_parquet) or ".", exist_ok=True)
        df.to_parquet(cache_parquet, index=False)
        print(f"[ok] cached PEAK per-transcript → {cache_parquet}")
    return df


# ---------------------- output naming ---------------------- #
def derive_tag_from_cfg(cfg_path, mode, df_meta=None):
    cell = None; backend = None
    if cfg_path and os.path.exists(cfg_path):
        cfg = OmegaConf.load(cfg_path)
        cell = getattr(cfg.data, "cell_line", None)
        backend = getattr(cfg.model, "backend", getattr(cfg.data, "backend", None))
    if (cell is None or backend is None) and df_meta is not None and len(df_meta):
        try:
            cell = cell or (df_meta["CellLine"].iloc[0] if "CellLine" in df_meta.columns else None)
            backend = backend or (df_meta["Backend"].iloc[0] if "Backend" in df_meta.columns else None)
        except Exception:
            pass
    cell = cell or "UnknownCell"
    backend = backend or "unknown"
    return f"{cell}_{backend}_{mode}"


# ---------------------- main ---------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "peaks"], required=True)
    ap.add_argument("--config", help="Hydra YAML config (required unless --from_parquet).")
    ap.add_argument("--ckpt", help="Lightning checkpoint (required unless --from_parquet).")
    ap.add_argument("--peaks_tsv", help="Required in peaks mode unless --from_parquet.")
    ap.add_argument("--peak_buffer", type=int, default=100, help="Expand peaks by ±N bases (peaks mode).")
    ap.add_argument("--from_parquet", help="Replot from cached parquet with unified schema.")
    ap.add_argument("--cache_parquet", help="Where to cache computed per-transcript sums.")
    ap.add_argument("--outdir", required=True, help="Directory for the scatter PNG.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Collect or load
    if args.from_parquet:
        df = pd.read_parquet(args.from_parquet)
        required = {"PredSum","TrueSum","LenKb","Mode"}
        if not required.issubset(df.columns):
            raise ValueError(f"Parquet missing required columns: {sorted(required)}")
        df = df[df["Mode"] == args.mode]
    else:
        if not args.config or not args.ckpt:
            raise ValueError("Provide --config and --ckpt (or use --from_parquet).")
        if args.mode == "full":
            df = collect_full(args.config, args.ckpt, args.device, cache_parquet=args.cache_parquet)
        else:
            if not args.peaks_tsv:
                raise ValueError("--peaks_tsv is required for peaks mode (unless --from_parquet).")
            df = collect_peaks(
                cfg_path=args.config,
                ckpt_path=args.ckpt,
                peaks_tsv=args.peaks_tsv,
                peak_buffer=args.peak_buffer,
                device=args.device,
                cache_parquet=args.cache_parquet
            )

    # Compute log2(RPK+1)
    eps = 1e-12
    rpk_pred = (df["PredSum"].to_numpy() / (df["LenKb"].to_numpy() + eps))
    rpk_true = (df["TrueSum"].to_numpy() / (df["LenKb"].to_numpy() + eps))
    x = np.log2(rpk_pred + 1.0)
    y = np.log2(rpk_true + 1.0)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]

    # ---- SWAP AXES: X = true, Y = pred ----
    x, y = y, x

    # Correlations (after swap doesn't change values, just clarity)
    r   = float(np.corrcoef(x, y)[0, 1]) if x.size and y.size else np.nan
    rho = spearman(x, y) if x.size and y.size else np.nan

    # Title / output path
    tag = derive_tag_from_cfg(args.config if not args.from_parquet else None, args.mode, df)
    buf_txt = f"_buf{int(args.peak_buffer)}" if (args.mode == "peaks" and not args.from_parquet and int(args.peak_buffer) > 0) else ""
    outpng = os.path.join(args.outdir, f"{tag}_rpkm_scatter{buf_txt}.png")

    # Plot
    plt.figure(figsize=(6, 4.5))
    plt.scatter(x, y, s=6, c="black", alpha=0.7, linewidths=0)

    # Axis labels (now x=true, y=pred)
    if args.mode == "peaks":
        plt.xlabel(r"$\log_2(\mathrm{RPKM}_{\mathrm{true,peak}} + 1)$", fontsize=12)
        plt.ylabel(r"$\log_2(\mathrm{RPKM}_{\mathrm{pred,peak}} + 1)$", fontsize=12)
    else:
        plt.xlabel(r"$\log_2(\mathrm{RPKM}_{\mathrm{true}} + 1)$", fontsize=12)
        plt.ylabel(r"$\log_2(\mathrm{RPKM}_{\mathrm{pred}} + 1)$", fontsize=12)

    plt.xticks(fontsize=12); plt.yticks(fontsize=12)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_major_formatter(ScalarFormatter())

    # Force axes to start at 0 and autoscale upper bounds a bit
    xmax = float(np.nanmax(x)) if x.size else 6.0
    ymax = float(np.nanmax(y)) if y.size else 6.0
    plt.xlim(0.0, xmax * 1.02)
    plt.ylim(0.0, ymax * 1.02)
    

    # # Best-fit line (y = a*x + b)
    # if x.size >= 2 and y.size >= 2:
    #     a, b = np.polyfit(x, y, 1)
    #     xx = np.linspace(0.0, plt.xlim()[1], 200)
    #     yy = a * xx + b
    #     plt.plot(xx, yy, linewidth=1.2)

    # Optional identity line (commented out)
    # lim = min(plt.xlim()[1], plt.ylim()[1])
    # plt.plot([0, lim], [0, lim], linewidth=0.8)

    # Correlation text (after limits so it lands correctly)
    xmin, xmax_lim = plt.xlim(); ymin, ymax_lim = plt.ylim()
    txt = f"r = {r:.3f}\n$\\rho$ = {rho:.3f}"
    plt.text(xmin + 0.03*(xmax_lim-xmin),
             ymax_lim - 0.06*(ymax_lim-ymin),
             txt, ha="left", va="top", fontsize=11)

    plt.tight_layout()
    plt.savefig(outpng, dpi=300)
    plt.close()
    print(f"[ok] wrote: {outpng}")


if __name__ == "__main__":
    main()
