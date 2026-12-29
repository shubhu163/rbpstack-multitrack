# data.py — HF multimolecule tokenizer + RaggedMmap loader
import os
import random
from typing import Optional, Tuple, List

import torch
import pandas as pd
import numpy as np
from Bio import SeqIO
from torch.utils.data import Dataset, DataLoader, Sampler
from mmap_ninja import RaggedMmap

# Hugging Face (multimolecule)
from multimolecule import RnaTokenizer

# ----------------------------- Tokenizer Wrapper -----------------------------
class TokenizerWrapper:
    """
    Unified tokenizer for Hugging Face (multimolecule) RNA LMs:
      - RiNALMo   (backend='rinalmo',   default id: multimolecule/rinalmo-giga)
      - AIDO.RNA  (backend='aido',      default id: multimolecule/aido.rna-1.6b)
      - ErnieRNA  (backend='ernierna',  default id: multimolecule/ernierna)
      - RNA-FM    (backend='rnafm',     default id: multimolecule/rnafm)
    """
    _DEFAULT_IDS = {
        "rinalmo":  os.environ.get("RBPTRACK_RINALMO_SNAPSHOT", "models/rinalmo-giga"),
        "aido":     "multimolecule/aido.rna-1.6b",
        "ernierna": "multimolecule/ernierna",
        "rnafm":    "multimolecule/rnafm",
    }

    def __init__(
        self,
        backend: str,
        max_rna_len: int,
        hf_model_id: Optional[str] = None,
        cache_dir: Optional[str] = None,
        add_special_tokens: bool = True,
    ):
        backend = backend.lower()
        if backend not in self._DEFAULT_IDS:
            raise ValueError(f"Unsupported backend: {backend} (choose from {list(self._DEFAULT_IDS)})")
        self.backend = backend
        self.max_len_nt = max_rna_len
        self.add_special_tokens = add_special_tokens

        model_id = hf_model_id or self._DEFAULT_IDS[backend]
        self.hf_model_id = model_id

        self.hf_tokenizer = RnaTokenizer.from_pretrained(model_id, cache_dir=cache_dir)

        # Ensure PAD token exists without changing vocab size if possible
        if self.hf_tokenizer.pad_token_id is None:
            for tkn in (self.hf_tokenizer.eos_token,
                        self.hf_tokenizer.sep_token,
                        self.hf_tokenizer.cls_token,
                        self.hf_tokenizer.bos_token):
                if tkn is not None:
                    self.hf_tokenizer.pad_token = tkn
                    break
            if self.hf_tokenizer.pad_token_id is None:
                self.hf_tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        self.pad_token_id = int(self.hf_tokenizer.pad_token_id)

    def encode_ids(self, seq: str) -> torch.LongTensor:
        seq = seq[: self.max_len_nt]
        enc = self.hf_tokenizer(
            seq,
            add_special_tokens=self.add_special_tokens,
            truncation=True,
            max_length=self.max_len_nt,
            return_tensors=None,
        )
        ids = enc["input_ids"]
        return torch.tensor(ids, dtype=torch.long)

    def token_length(self, seq: str) -> int:
        seq = seq[: self.max_len_nt]
        return len(self.hf_tokenizer(seq, add_special_tokens=self.add_special_tokens, truncation=True,
                                     max_length=self.max_len_nt)["input_ids"])


# --------------------------------- Dataset ----------------------------------
class RBPDataset(Dataset):
    def __init__(
        self,
        fasta_file: str,
        rbp2idx:dict,
        structure_file: str | None,      # kept for API parity; ignored
        mmap_dir: str,
        index_file: str,
        tokenizer: TokenizerWrapper,
        tpm_file: str | None = None,
        max_len: int = 4096,
        tpm_dim: int = 4,
        use_tpm: bool = True,
        add_tpm_token: bool = False,
      
    ):
        self.tk = tokenizer
        self.pad_idx = tokenizer.pad_token_id
        self.max_len = max_len
        self.use_tpm = use_tpm
        self.tpm_dim = tpm_dim
        self.add_tpm_token = add_tpm_token
        self.rbp2idx = rbp2idx


        # core data
        self.sequences = self._load_sequences(fasta_file)        # dict[tid] -> raw nt string
        self.binding_tracks = RaggedMmap(mmap_dir, mode="r")
        df = pd.read_csv(index_file)

        self.indices        = df["Position"].tolist()
        self.transcript_ids = df["TranscriptID"].tolist()
        self.rbp_names      = df["RBP Name"].tolist()

        # TPM features (optional)
        self.tpm_values = None
        if tpm_file and use_tpm:
            tpm_df = pd.read_csv(tpm_file, sep="\t")
            arr = pd.to_numeric(tpm_df.iloc[:, 1:1 + tpm_dim].stack(), errors="coerce").unstack().fillna(1e-7).values
            mean, std = arr.mean(axis=0), arr.std(axis=0) + 1e-7
            tpm_df.iloc[:, 1:1 + tpm_dim] = (arr - mean) / std
            self.tpm_values = {
                row["Transcript ID"]: torch.tensor(
                    pd.to_numeric(row[1:1 + tpm_dim], errors="coerce").fillna(1e-7).values,
                    dtype=torch.float32
                )
                for _, row in tpm_df.iterrows()
            }

        # cache tokenized lengths for dynamic batching
        # self.seq_lengths = []
        # for tid in self.transcript_ids:
        #     seq = self.sequences.get(tid, "")
        #     if not seq:
        #         self.seq_lengths.append(1)
        #     else:
        #         self.seq_lengths.append(min(self.tk.token_length(seq), self.max_len))


        # ==================== CACHE TOKEN LENGTHS (FAST) ==================== #

        uniq_tids = list(set(self.transcript_ids))
        len_cache = {}

        for tid in uniq_tids:
            seq = self.sequences.get(tid, "")
            if not seq:
                len_cache[tid] = 1
            else:
                # only call tokenizer ONCE per unique transcript
                len_cache[tid] = min(self.tk.token_length(seq), self.max_len)

        # now map cached lengths back for all items
        self.seq_lengths = [len_cache[tid] for tid in self.transcript_ids]
        # ==================================================================== #


        

    def _load_sequences(self, fasta_file: str) -> dict[str, str]:
        d = {}
        for rec in SeqIO.parse(fasta_file, "fasta"):
            d[rec.id.split("|")[0]] = str(rec.seq)
        return d

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        mmap_index = self.indices[idx]
        tid        = self.transcript_ids[idx]
        rbp_name   = self.rbp_names[idx]
        rbp_idx    = self.rbp2idx[rbp_name]   # <— fixed index


        raw_seq = self.sequences.get(tid, "")
        token_ids = self.tk.encode_ids(raw_seq)[: self.max_len]   # (L,)
        tokens = torch.as_tensor(token_ids, dtype=torch.long)

        # binding track is (R, L) or (L, R); we’ll align in collate
        bind_track = torch.tensor(self.binding_tracks[mmap_index], dtype=torch.float32)

        tpm = None
        if self.use_tpm:
            tpm = self.tpm_values.get(tid, torch.zeros(self.tpm_dim, dtype=torch.float32))

        return tokens, bind_track, tpm, rbp_name, tid,rbp_idx




def dynamic_collate_fn(
    batch,
    pad_idx: int,
    max_seq_len: int,
    num_tracks: int,
    add_tpm_token: bool = False,
    collapse_mode: str = "sum",
    debug: bool = False,
    always_transpose: bool = True,   # force (L,R)->(R,L)
    # --- NEW: windowing controls (train-time) ---
    windowing: bool = False,         # if True, restrict attention to top-K windows
    window_len: int = 1024,          # window length (in positions)
    window_stride: int = 256,        # stride between candidate window starts
    top_k_windows: int = 1,          # number of top windows to keep
):
    """
    Returns:
        tokens_padded: LongTensor[B, L_pad]
        attention_mask: BoolTensor[B, L_pad]
        tracks_padded: FloatTensor[B, num_tracks, L_pad]
        tpm_tensor: FloatTensor[B, tpm_dim] or None
        names: list[str]
        tids:  list[str]
        rbp_idx: LongTensor[B]
    """
    items = []
    raw_window_masks = []  # NEW: per-sample window masks before padding

    for sample in batch:
        toks, bt, tpm, name, tid, rbp_id = sample

        toks = toks.long()[:max_seq_len]
        if toks.numel() == 0:
            continue

        L_tok = int(toks.size(0))
        bt = bt.float()

        # --- orientation -> (R, L_tok-ish) ---
        if always_transpose:
            bt = bt.transpose(0, 1)
        else:
            d0, d1 = bt.shape
            if abs(d0 - L_tok) < abs(d1 - L_tok):
                bt = bt.transpose(0, 1)

        # --- align track length to token length (pre-pad) ---
        Rch, L_bt = bt.shape
        if L_bt < L_tok:
            bt = torch.cat([bt, torch.zeros(Rch, L_tok - L_bt, dtype=bt.dtype)], dim=1)
        elif L_bt > L_tok:
            bt = bt[:, :L_tok]

        if windowing:
            W = min(int(window_len), L_tok)
            if W <= 0:
                wmask = torch.zeros(L_tok, dtype=torch.bool)
            elif L_tok <= W:
                # shorter than a window → use whole sequence
                wmask = torch.ones(L_tok, dtype=torch.bool)
            else:
                # score positions by summed binding signal across channels
                scores = bt.sum(dim=0)  # (L_tok,)
                s = scores.view(1, 1, -1)  # (1,1,L)
                k = torch.ones(1, 1, W, dtype=s.dtype, device=s.device)
                conv = torch.nn.functional.conv1d(s, k, stride=int(window_stride)).flatten()  # (N,)
                if conv.numel() == 0:
                    wmask = torch.ones(L_tok, dtype=torch.bool)
                else:
                    K = max(1, min(int(top_k_windows), conv.numel()))
                    _, top_idx = torch.topk(conv, k=K, largest=True, sorted=True)
                    wmask = torch.zeros(L_tok, dtype=torch.bool)
                    for t in top_idx.tolist():
                        start = t * int(window_stride)
                        end = min(start + W, L_tok)
                        wmask[start:end] = True
        else:
            # full transcript (val/test or disabled)
            wmask = torch.ones(L_tok, dtype=torch.bool)

        items.append((toks, bt, tpm, name, tid, int(rbp_id)))
        raw_window_masks.append(wmask)

    if not items:
        return None

    tokens, tracks, tpms, names, tids, rbp_ids = zip(*items)

    # ---- pad tokens ----
    tokens_padded = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=pad_idx)
    if add_tpm_token:
        prepend = torch.full((tokens_padded.size(0), 1), pad_idx, dtype=tokens_padded.dtype)
        tokens_padded = torch.cat([prepend, tokens_padded], dim=1)

    attention_mask = tokens_padded.ne(pad_idx)  # base (True where not PAD)

    B, L_pad = tokens_padded.shape
    track_pad = []
    window_masks_padded = []  # NEW

    for i, bt in enumerate(tracks):
        if add_tpm_token:
            bt = torch.cat([torch.zeros(bt.size(0), 1, dtype=bt.dtype), bt], dim=1)

        # pad/crop tracks to L_pad
        if bt.size(1) < L_pad:
            bt = torch.cat([bt, torch.zeros(bt.size(0), L_pad - bt.size(1), dtype=bt.dtype)], dim=1)
        elif bt.size(1) > L_pad:
            bt = bt[:, :L_pad]

        # collapse/limit channels to num_tracks (your loss expects this shape)
        if num_tracks == 1:
            bt = (bt.sum(dim=0, keepdim=True) if collapse_mode == "sum"
                  else bt.mean(dim=0, keepdim=True))
        else:
            Rcur = bt.size(0)
            if Rcur < num_tracks:
                bt = torch.cat([bt, torch.zeros(num_tracks - Rcur, L_pad, dtype=bt.dtype)], dim=0)
            elif Rcur > num_tracks:
                bt = bt[:num_tracks, :]

        track_pad.append(bt)

        # --- pad the window mask to L_pad (shift if TPM token added) ---
        w = raw_window_masks[i]
        if add_tpm_token:
            w = torch.cat([torch.zeros(1, dtype=torch.bool), w], dim=0)
        if w.size(0) < L_pad:
            w = torch.cat([w, torch.zeros(L_pad - w.size(0), dtype=torch.bool)], dim=0)
        elif w.size(0) > L_pad:
            w = w[:L_pad]
        window_masks_padded.append(w)

    tracks_padded = torch.stack(track_pad, dim=0)  # (B, num_tracks, L_pad)

    # --- restrict attention to union of top-K windows (only when windowing=True) ---
    if windowing:
        print(f"WINDOW MODE ACTIVE — len={window_len}, top_k={top_k_windows}, stride={window_stride}")
        wm = torch.stack(window_masks_padded, dim=0)  # (B, L_pad)
        attention_mask = attention_mask & wm

    tpm_tensor = None if tpms[0] is None else torch.stack(tpms, dim=0).float()
    rbp_idx = torch.tensor(rbp_ids, dtype=torch.long)

    if debug:
        print(f"[collate] tokens {tuple(tokens_padded.shape)}  mask {tuple(attention_mask.shape)}  "
              f"tracks {tuple(tracks_padded.shape)}  rbp_idx {tuple(rbp_idx.shape)}  windowing={windowing}")

    return tokens_padded, attention_mask, tracks_padded, tpm_tensor, list(names), list(tids), rbp_idx




class BatchBucketSampler(Sampler):
    def __init__(self, batch_indices):
        self.batch_indices = batch_indices
    def __iter__(self):
        for b in self.batch_indices:
            yield b
    def __len__(self):
        return len(self.batch_indices)


class RBPDataModule:
    """
    Minimal DataModule-like wrapper (no Lightning dependency) that returns PyTorch DataLoaders.
    """
    def __init__(self, cfg):
        # configs under cfg.data
        self.fasta_file     = cfg.fasta_file
        self.mmap_dir       = cfg.mmap_file
        self.tpm_file       = cfg.tpm_file
        self.batch_size     = cfg.batch_size
        self.max_len        = cfg.max_len
        self.tpm_dim        = cfg.tpm_dim
        self.use_tpm        = cfg.use_tpm
        self.cell_line      = cfg.cell_line
        self.num_tracks     = cfg.num_tracks
        self.num_workers    = cfg.num_workers
        self.max_tokens     = cfg.max_tokens
        self.add_tpm_token  = getattr(cfg, "add_tpm_token", False)
        self.rbp_vocab_path = getattr(cfg, "rbp_vocab_path", None)
        self.rbp2idx, self.idx2rbp = self._load_rbp_vocab()
        self.windows_train  = cfg.windows_train   # NEW
        self.window_len     = getattr(cfg, "window_len", 1024)       # NEW
        self.top_k_windows  = getattr(cfg, "top_k_windows", 1)       # NEW
        self.window_stride  = getattr(cfg, "window_stride", 256)

        # tokenizer config (HF)
        self.backend   = getattr(cfg, "backend", "rinalmo")
        self.model_id  = getattr(cfg, "model_id", None)
        self.cache_dir = getattr(cfg, "cache_dir", os.environ.get("HF_HOME", None))
        self.add_special_tokens = getattr(cfg, "add_special_tokens", True)

        self.tk = TokenizerWrapper(
            backend=self.backend,
            max_rna_len=self.max_len,
            hf_model_id=self.model_id,
            cache_dir=self.cache_dir,
            add_special_tokens=self.add_special_tokens,
        )
        self.pad_idx = self.tk.pad_token_id

    def _load_rbp_vocab(self):
        if self.rbp_vocab_path and os.path.exists(self.rbp_vocab_path):
            # text file: one RBP per line
            with open(self.rbp_vocab_path) as f:
                names = [ln.strip() for ln in f if ln.strip()]
        else:
            # derive deterministically from all splits
            names = set()
            for split in ["train", "val", "test"]:
                df = pd.read_csv(self._index_csv(split))
                names.update(map(str, df["RBP Name"].tolist()))
            names = sorted(names)   # deterministic

        rbp2idx = {n: i for i, n in enumerate(names)}
        idx2rbp = {i: n for n, i in rbp2idx.items()}
        print(f"[RBP vocab] {len(names)} RBPs loaded.")
        return rbp2idx, idx2rbp

    def _index_csv(self, split: str) -> str:
        fp = os.path.join(self.mmap_dir, f"{self.cell_line}_{split}_index.csv")
        if not os.path.exists(fp):
            raise FileNotFoundError(fp)
        return fp

    def _get_batch_indices(self, dataset, toks_per_batch=50_000, extra_toks_per_seq=0, max_rna_len=4096, max_batch_size=16):
        sizes = sorted((min(l, max_rna_len) + extra_toks_per_seq, i) for i, l in enumerate(dataset.seq_lengths))
        batches, buf, cur_max = [], [], 0
        for length, idx in sizes:
            if max(length, cur_max) * (len(buf)+1) > toks_per_batch or len(buf) >= max_batch_size:
                if buf:
                    batches.append(buf)
                buf, cur_max = [], 0
            cur_max = max(cur_max, length)
            buf.append(idx)
        if buf:
            batches.append(buf)
        random.shuffle(batches)
        return batches

    def _make_loader(self, split: str) -> DataLoader:
        ds = RBPDataset(
            fasta_file=self.fasta_file,
            rbp2idx=self.rbp2idx,
            structure_file=None,
            mmap_dir=self.mmap_dir,
            index_file=self._index_csv(split),
            tokenizer=self.tk,
            tpm_file=self.tpm_file,
            max_len=self.max_len,
            tpm_dim=self.tpm_dim,
            use_tpm=self.use_tpm,
            add_tpm_token=self.add_tpm_token,
        )
        batch_indices = self._get_batch_indices(ds, toks_per_batch=self.max_tokens, max_rna_len=self.max_len, max_batch_size=self.batch_size)
        sampler = BatchBucketSampler(batch_indices)
        return DataLoader(
            ds,
            batch_sampler=sampler,
            collate_fn=lambda b: dynamic_collate_fn(
                b,
                pad_idx=self.pad_idx,
                max_seq_len=self.max_len,
                num_tracks=self.num_tracks,
                add_tpm_token=self.add_tpm_token,
                windowing=(split == "train" and self.windows_train),  
                window_len=self.window_len,     
                window_stride=self.window_stride,                 # NEW
                top_k_windows=self.top_k_windows,       
            ),
            num_workers=self.num_workers,
            pin_memory=True
        )

    def get_train_loader(self): return self._make_loader("train")
    def get_val_loader(self):   return self._make_loader("val")
    def get_test_loader(self):  return self._make_loader("test")


# ------------------------------- Debug helpers ------------------------------
def debug_print_batch(batch):
    if batch is None:
        print("Batch is empty (all filtered out).")
        return
    tokens_padded, attn_mask, tracks_padded, tpm_tensor, rbp_names, tids, rbp_idx = batch


    print("\n=== DEBUG BATCH ===")
    print(f"tokens_padded: {tokens_padded.shape} dtype={tokens_padded.dtype}")
    print(f"attention_mask: {attn_mask.shape} dtype={attn_mask.dtype} true_count={attn_mask.sum().item()}")
    print(f"tracks_padded: {tracks_padded.shape} dtype={tracks_padded.dtype}")
    if tpm_tensor is not None:
        print(f"tpm_tensor:    {tpm_tensor.shape} dtype={tpm_tensor.dtype}")
    else:
        print("tpm_tensor:    None")

    print("\nFirst item debug:")
    print(f"  Transcript ID: {tids[0]}")
    print(f"  RBP Name:      {rbp_names[0]}")
    print(f"  tokens (first 20): {tokens_padded[0, :20].tolist()}")
    print(f"  mask (first 20):   {attn_mask[0, :20].tolist()}")
    print(f"  binding track (shape {tracks_padded[0].shape}):")
    print(tracks_padded[0])


if __name__ == "__main__":
    import argparse
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    dm = RBPDataModule(cfg.data)

    loader = {
        "train": dm.get_train_loader,
        "val": dm.get_val_loader,
        "test": dm.get_test_loader,
    }[args.split]()

    for batch in loader:
        debug_print_batch(batch)
        break
