#!/usr/bin/env python3
"""
Inference & top-K-by-Pearson plotting for multi-head RBP model — with peak spans.

Usage:
  python inference_topk_by_pearson.py \
      --config configs/config.yaml \
      --ckpt checkpoints/your.ckpt \
      --transcript ENST00000499732.3 \
      --topk 6 \
      --outdir ./inference_out

Outputs:
- <outdir>/<TranscriptID>_pearson_scores.csv
- <outdir>/<TranscriptID>_topK_pearson.png
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.rcParams["axes.titlelocation"] = "center"
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from Bio import SeqIO
from omegaconf import OmegaConf
from mmap_ninja import RaggedMmap
from multimolecule import RnaTokenizer

from bin.module import RBPTrainingModule
from bin.peak_utils import read_peaks  # expects same format you use in display_predplots


# ------------------------ small helpers ------------------------

def load_vocab(vocab_path: str):
    if not vocab_path or not os.path.exists(vocab_path):
        raise FileNotFoundError(f"RBP vocab file not found: {vocab_path}")
    names = []
    with open(vocab_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                names.append(ln)
    idx2name = names
    name2idx = {n: i for i, n in enumerate(names)}
    return idx2name, name2idx

def load_fasta_seq(fasta_path: str, transcript_id: str) -> str:
    tid_base = transcript_id.split("|")[0]
    for rec in SeqIO.parse(fasta_path, "fasta"):
        if rec.id.split("|")[0] == tid_base:
            return str(rec.seq)
    raise ValueError(f"TranscriptID '{transcript_id}' not in FASTA: {fasta_path}")

def build_tokenizer(backend, model_id, cache_dir, add_special_tokens, max_len):
    hf_model_id = model_id or {
        "rinalmo":  "multimolecule/rinalmo-giga",
        "aido":     "multimolecule/aido.rna-1.6b",
        "ernierna": "multimolecule/ernierna",
        "rnafm":    "multimolecule/rnafm",
    }[backend]
    tok = RnaTokenizer.from_pretrained(hf_model_id, cache_dir=cache_dir)
    if tok.pad_token_id is None:
        for tkn in (tok.eos_token, tok.sep_token, tok.cls_token, tok.bos_token):
            if tkn is not None:
                tok.pad_token = tkn
                break
        if tok.pad_token_id is None:
            tok.add_special_tokens({"pad_token": "[PAD]"})
    pad_id = int(tok.pad_token_id)

    def encode(seq: str) -> torch.LongTensor:
        enc = tok(
            seq[:max_len],
            add_special_tokens=add_special_tokens,
            truncation=True,
            max_length=max_len,
            return_tensors=None,
        )
        return torch.tensor(enc["input_ids"], dtype=torch.long)

    return tok, pad_id, encode

def load_tpm_vec(tpm_file, tpm_dim, transcript_id):
    if not tpm_file or not os.path.exists(tpm_file):
        return None
    df = pd.read_csv(tpm_file, sep="\t")
    # normalize like training
    arr = pd.to_numeric(df.iloc[:, 1:1 + tpm_dim].stack(), errors="coerce").unstack().fillna(1e-7).values
    mean, std = arr.mean(axis=0), arr.std(axis=0) + 1e-7
    df.iloc[:, 1:1 + tpm_dim] = (arr - mean) / std
    row = df[df["Transcript ID"] == transcript_id]
    if len(row) == 0:
        base = transcript_id.split("|")[0]
        row = df[df["Transcript ID"].astype(str).str.split("|").str[0] == base]
        if len(row) == 0:
            return None
    vec = pd.to_numeric(row.iloc[0, 1:1 + tpm_dim], errors="coerce").fillna(1e-7).values.astype(np.float32)
    return torch.tensor(vec, dtype=torch.float32)

def maybe_orient_RL(track_2d: np.ndarray, L_expected: int) -> np.ndarray:
    """
    Ensure final shape is (R, L) (R typically 1), with L aligned to token length.
    Handles (1,L) or (L,1) inputs; crops/pads along L as needed.
    """
    if track_2d.ndim != 2:
        raise ValueError(f"Track must be 2D, got {track_2d.shape}")
    a, b = track_2d.shape
    # prefer the dim closer to L_expected as length
    if abs(b - L_expected) <= abs(a - L_expected):
        out = track_2d
        if b < L_expected:
            out = np.pad(out, ((0, 0), (0, L_expected - b)))
        elif b > L_expected:
            out = out[:, :L_expected]
        return out
    out = track_2d.T
    a2, b2 = out.shape
    if b2 < L_expected:
        out = np.pad(out, ((0, 0), (0, L_expected - b2)))
    elif b2 > L_expected:
        out = out[:, :L_expected]
    return out

def robust_pearson(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    v = mask.astype(bool)
    if v.sum() < 2:
        return np.nan
    p = pred[v].astype(np.float64)
    t = true[v].astype(np.float64)
    vp = np.var(p)
    vt = np.var(t)
    if not np.isfinite(vp) or not np.isfinite(vt) or vp <= 1e-12 or vt <= 1e-12:
        return np.nan
    pz = p - p.mean()
    tz = t - t.mean()
    r = (pz * tz).mean() / (np.sqrt(vp) * np.sqrt(vt))
    return float(np.clip(r, -1.0, 1.0))

def gather_truth_for_transcript(mmap_dir, cell_line, transcript_id, name2idx, L_model):
    """
    Returns:
      true_C_L (C, L_model), present_mask (C,)
    Scans *_{split}_index.csv across train/val/test.
    """
    C = len(name2idx)
    true_C_L = np.zeros((C, L_model), dtype=np.float32)
    present = np.zeros(C, dtype=bool)

    csvs = []
    for split in ["train", "val", "test"]:
        p = os.path.join(mmap_dir, f"{cell_line}_{split}_index.csv")
        if os.path.exists(p):
            csvs.append(p)
    if not csvs:
        raise FileNotFoundError(f"No index CSVs found in {mmap_dir} for {cell_line}_<split>_index.csv")

    mmap = RaggedMmap(mmap_dir, mode="r")
    for csv in csvs:
        df = pd.read_csv(csv)
        sel = df["TranscriptID"].astype(str) == transcript_id
        if not sel.any():
            base = transcript_id.split("|")[0]
            sel = df["TranscriptID"].astype(str).str.split("|").str[0] == base
        df_sel = df[sel]
        for _, r in df_sel.iterrows():
            rbp_name = str(r["RBP Name"])
            if rbp_name not in name2idx:
                continue
            c = name2idx[rbp_name]
            mm_idx = int(r["Position"])
            arr = np.array(mmap[mm_idx], dtype=np.float32)
            arr = maybe_orient_RL(arr, L_expected=L_model)  # (R, L_model); R should be 1
            tr = arr.sum(axis=0)                            # robust if R>1
            true_C_L[c, :] = tr
            present[c] = True

    return true_C_L, present

def make_peak_getter(peaks_path):
    """
    Returns a function get_spans(tid, rbp, L) -> list[(s,e)],
    using the same parsing convention as display_predplots.
    """
    if not peaks_path or not os.path.exists(peaks_path):
        return lambda tid, rbp, L: []
    peaks_data = read_peaks(peaks_path) or {}

    def get_spans(tid: str, rbp_name: str, L: int):
        out = []
        if tid not in peaks_data:
            # try base id
            base = tid.split("|")[0]
            if base not in peaks_data:
                return out
            tid_key = base
        else:
            tid_key = tid
        for entry in peaks_data[tid_key]:  # e.g. "RBP:start-end:score"
            try:
                rbp, pos, *_ = entry.split(":")
                if rbp != rbp_name:
                    continue
                s, e = map(int, pos.split("-"))
                # clip to [0, L)
                s = max(0, min(s, L - 1))
                e = max(0, min(e, L))
                if e > s:
                    out.append((s, e))
            except Exception:
                continue
        return out

    return get_spans


# ------------------------ main ------------------------

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # load config
    cfg = OmegaConf.load(args.config)
    dcfg = cfg.data
    mcfg = cfg.model

    # peaks file (same source as your training module)
    peaks_path = getattr(mcfg, "peaks_file", None) or getattr(dcfg, "peaks_file", None)
    get_spans = make_peak_getter(peaks_path)

    # vocab
    idx2name, name2idx = load_vocab(getattr(dcfg, "rbp_vocab_path", None))
    C = len(idx2name)

    # tokenizer (match data.py behavior)
    backend   = getattr(dcfg, "backend", getattr(mcfg, "backend", "rinalmo"))
    model_id  = getattr(dcfg, "model_id", getattr(mcfg, "model_id", None))
    cache_dir = getattr(dcfg, "cache_dir", getattr(mcfg, "cache_dir", os.environ.get("HF_HOME", None)))
    add_special_tokens = getattr(dcfg, "add_special_tokens", True)
    max_len = int(getattr(dcfg, "max_len", getattr(dcfg, "max_rna_len", 4096)))

    tok, pad_id, encode = build_tokenizer(backend, model_id, cache_dir, add_special_tokens, max_len)

    # sequence → tokens/mask
    seq = load_fasta_seq(dcfg.fasta_file, args.transcript)
    tokens = encode(seq).unsqueeze(0)               # (1, L)
    attention_mask = tokens.ne(pad_id)              # (1, L)

    # tpm (optional)
    tpm = None
    if bool(getattr(dcfg, "use_tpm", False)):
        tpm_vec = load_tpm_vec(dcfg.tpm_file, int(getattr(dcfg, "tpm_dim", 4)), args.transcript)
        if tpm_vec is not None:
            tpm = tpm_vec.unsqueeze(0)             # (1, tpm_dim)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokens = tokens.to(device)
    attention_mask = attention_mask.to(device)
    if tpm is not None:
        tpm = tpm.to(device)

    # model
    lit = RBPTrainingModule.load_from_checkpoint(args.ckpt, cfg=mcfg)
    lit = lit.to(device).eval()

    # forward
    out = lit(tokens, attention_mask, tpm)
    if isinstance(out, (list, tuple)) and len(out) == 2:
        preds_LC, out_mask_L = out
    else:
        preds_LC = out
        out_mask_L = attention_mask

    preds_LC = preds_LC[0].detach().cpu().numpy()            # (L, C)
    valid_mask = out_mask_L[0].detach().cpu().numpy().astype(bool)
    L_model = preds_LC.shape[0]

    # ground truth for this transcript across splits
    true_C_L, present = gather_truth_for_transcript(
        mmap_dir=dcfg.mmap_file,
        cell_line=dcfg.cell_line,
        transcript_id=args.transcript,
        name2idx=name2idx,
        L_model=L_model,
    )
    have_truth = present.any()

    # pearson per RBP
    if not have_truth:
        print(f"[warn] no ground-truth rows found for {args.transcript}; ranking by Pearson is not possible.")
        pearsons = np.full(C, np.nan, dtype=np.float64)
    else:
        pearsons = np.full(C, np.nan, dtype=np.float64)
        for c in np.where(present)[0]:
            pearsons[c] = robust_pearson(preds_LC[:, c], true_C_L[c], valid_mask)

    # top-K by pearson (finite only)
    scored_idx = np.where(np.isfinite(pearsons))[0]
    if scored_idx.size == 0:
        top_idx = np.array([], dtype=int)
    else:
        order = scored_idx[np.argsort(-pearsons[scored_idx])]
        top_idx = order[: max(1, min(args.topk, order.size))]

    # save CSV of all pearsons
    # rows = []
    # for i in range(C):
    #     rows.append({"RBP": idx2name[i], "index": i, "pearson": float(pearsons[i]) if np.isfinite(pearsons[i]) else np.nan})
    # csv_path = os.path.join(args.outdir, f"{args.transcript}_pearson_scores.csv")
    # pd.DataFrame(rows).to_csv(csv_path, index=False)
    # print(f"[ok] wrote {csv_path}")

    # plot top-K: True=blue, Pred=orange; shade peaks for each RBP
    if top_idx.size > 0:
        K = top_idx.size
        fig, axes = plt.subplots(K, 1, figsize=(14, max(2.8*K, 3.5)), sharex=True)
        if K == 1:
            axes = [axes]
        x = np.arange(L_model)
        for i, ax in enumerate(axes):
            c = int(top_idx[i])
            name = idx2name[c]

            # --- spans from peaks file (clip to [0, L_model)) ---
            # for s, e in get_spans(args.transcript, name, L_model):
                # ax.axvspan(s, e, color="orange", alpha=0.25, linewidth=0)  # same style as display_predplots

            # True (blue) then Pred (orange)
            if have_truth and present[c]:
                true = true_C_L[c].copy()
                true[~valid_mask] = np.nan
                ax.plot(x, true, label="True", linewidth=1.3, color="C0")  # blue

                r = pearsons[c]
                title_r = f"{np.nan_to_num(r):.2f}"
            else:
                title_r = "N/A"

            pred = preds_LC[:, c].copy()
            pred[~valid_mask] = np.nan
            ax.plot(x, pred, label="Predicted", linestyle="--", linewidth=1.3, color="C1")  # orange

            ax.set_title(f"{name}  |  r={title_r}", fontsize=16)
            ax.set_ylabel("Signal", fontsize=16)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend(fontsize=16, loc="upper right")

        axes[-1].set_xlabel("Position (nt)",fontsize=16)
        for ax in axes:
            ax.tick_params(axis="x", labelsize=13)
            ax.tick_params(axis="y", labelsize=13)

        plt.suptitle(f" mRNA Binding   |   Cell Line: {dcfg.cell_line}  |  Transcript: {args.transcript}", fontsize=17)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        png_path = os.path.join(args.outdir, f"{backend}_{args.transcript}_top{K}_pearson.pdf")
        plt.savefig(png_path, dpi=150)
        plt.close()
        print(f"[ok] wrote {png_path}")
    else:
        print("[note] no top-K to plot (no finite Pearson values).")


if __name__ == "__main__":
    main()
