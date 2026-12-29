# module.py — Lightning module for RBP binding regression (HF backbones)
# with index-based full-region non-target penalty (no peaks required)

import os
from collections import defaultdict

import torch
import torch.nn.functional as F
import torch.optim as optim
import torchmetrics
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pytorch_lightning import LightningModule

from bin.model import RBPBindingPredictor
# peaks are optional (kept for your existing plotting utils)
from bin.peak_utils import read_peaks


def multinomial_nll_loss(pred_counts, true_counts, valid_mask):
    """
    Multinomial NLL across L with masking; kept for completeness (used in borzoi loss).
    Shapes:
      pred_counts, true_counts: (B, L, R)
      valid_mask:               (B, L, R) boolean
    """
    eps = 1e-5
    pred = pred_counts.masked_fill(~valid_mask, 0.0)     # (B,L,R)
    true = true_counts.masked_fill(~valid_mask, 0.0)
    pred_cov = pred.sum(dim=1, keepdim=True)             # (B,1,R)
    log_probs = torch.log(pred + eps) - torch.log(pred_cov + eps)   # (B,L,R)

    log_fact_sum  = torch.lgamma(true.sum(dim=1) + 1)    # (B,R)
    log_prod_fact = torch.lgamma(true + 1).sum(dim=1)    # (B,R)
    log_prod_exp  = (true * log_probs).sum(dim=1)        # (B,R)
    return -(log_fact_sum - log_prod_fact + log_prod_exp).mean()


class RBPTrainingModule(LightningModule):
    """
    Multi-head per-position regression with optional index-based suppression:
      For a batch (Transcript T, target RBP r*), we lightly penalize
      non-target heads that DO NOT have a training track for T.
      Co-binder heads (those that DO have tracks for T) are not penalized.
    """
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_rbps = cfg.num_rbps
        self.use_tpm  = cfg.use_tpm

        # --- Model ---
        self.model = RBPBindingPredictor(
            num_rbps=self.num_rbps,
            backend=cfg.backend,
            model_id=cfg.model_id,
            cache_dir=getattr(cfg, "cache_dir", None),
            embed_dim=cfg.embedding_dim,
            freeze_backbone=cfg.freeze_backbone,
            n_bytenet_layers=cfg.hybrid_params.n_bytenet_layers,
            n_transformer_layers=cfg.hybrid_params.n_transformer_layers,
            nhead=cfg.hybrid_params.nhead,
            dropout=cfg.hybrid_params.dropout,
            add_tpm_token=getattr(cfg, "add_tpm_token", False),
            tpm_dim=cfg.tpm_dim,
        )

        # --- Optim / loss choices ---
        self.loss_type     = cfg.loss_type
        self.learning_rate = cfg.learning_rate
        self.weight_decay  = cfg.weight_decay

        # --- Metrics ---
        self.mae     = torchmetrics.MeanAbsoluteError()
        self.r2      = torchmetrics.R2Score()
        self.pearson = torchmetrics.PearsonCorrCoef()

        # --- Optional peaks (only for plotting; not required for training) ---
        self.peaks_data = read_peaks(cfg.peaks_file) if hasattr(cfg, "peaks_file") and cfg.peaks_file else {}
        self.m = defaultdict(list)

        # ================= NEW: Regularization & index maps =================
        # Config:
        # model.regularization.use_roundrobin_index_penalty: bool
        # model.regularization.lambda_roundrobin: float
        # model.regularization.head_only_ft: bool
        self.reg_cfg = getattr(cfg, "regularization", None)

        # RBP vocab: name -> idx (must align with data/rbp_vocab_path)
        self.rbp2idx = None
        rbp_vocab_path = getattr(cfg, "rbp_vocab_path", None)
        if rbp_vocab_path and os.path.exists(rbp_vocab_path):
            with open(rbp_vocab_path) as f:
                names = [ln.strip() for ln in f if ln.strip()]
            self.rbp2idx = {n: i for i, n in enumerate(names)}

        # Transcript -> set(RBPs) that have training tracks (from train index CSV)
        # Expected columns: "TranscriptID", "RBP Name"
        self.transcript_rbps = {}
        train_index_csv = getattr(cfg, "train_index_csv", None)
        if train_index_csv and os.path.exists(train_index_csv):
            try:
                df = pd.read_csv(train_index_csv)
                grp = df.groupby("TranscriptID")["RBP Name"].apply(lambda s: set(map(str, s)))
                self.transcript_rbps = {tid: set(rbps) for tid, rbps in grp.items()}
                print(f"[index penalty] Loaded train index map for {len(self.transcript_rbps)} transcripts.")
            except Exception as e:
                print(f"[index penalty] Failed to read train_index_csv='{train_index_csv}': {e}")
                self.transcript_rbps = {}
        else:
            if train_index_csv:
                print(f"[index penalty] train_index_csv not found at: {train_index_csv}")
            self.transcript_rbps = {}
        # ====================================================================

    # ------------------------------- Forward ---------------------------------
    def forward(self, tokens, attention_mask, tpm=None):
        """
        Returns:
          preds_LC:   (B, L, num_rbps)
          out_mask_L: (B, L) boolean
        """
        return self.model(tokens, attention_mask, tpm)

    

    # ------------------------------- Losses ----------------------------------
    def borzoi_loss(self, y_pred_LR, y_true_LR, valid_mask_L):
        """
        Borzoi-style shape + coverage loss for a single selected channel (R=1).
        y_pred_LR / y_true_LR: (B, L, 1)
        valid_mask_L:          (B, L)
        """
        mask_LR  = valid_mask_L.unsqueeze(-1).expand_as(y_true_LR)  # (B,L,1)
        shape    = multinomial_nll_loss(y_pred_LR, y_true_LR, mask_LR)
        eps      = 1e-5
        cov_pred = y_pred_LR.masked_fill(~mask_LR, 0.0).sum(dim=1)  # (B,1)
        cov_true = y_true_LR.masked_fill(~mask_LR, 0.0).sum(dim=1)  # (B,1)
        cov_loss = torch.nn.functional.poisson_nll_loss(cov_pred + eps, cov_true + eps, log_input=False)
        return 10.0 * shape + 5.0 * cov_loss

    def _select_channel(self, preds_LC: torch.Tensor, rbp_idx: torch.Tensor) -> torch.Tensor:
        """
        Select per-sample channel from (B, L, C) using rbp_idx (B,).
        Returns (B, L).
        """
        B, L, C = preds_LC.shape
        onehot = torch.nn.functional.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)  # (B,C)
        return (preds_LC * onehot[:, None, :]).sum(dim=2)  # (B,L)

    def _compute_loss_single(self, preds_L: torch.Tensor, true_BR_L: torch.Tensor, mask_L: torch.Tensor):
        """
        Compute loss on the selected channel only.
        preds_L:   (B, L)
        true_BR_L: (B, R, L) labels (usually R=1 after collate collapse)
        mask_L:    (B, L)
        """
        true_L = true_BR_L[:, 0, :] if true_BR_L.dim() == 3 else true_BR_L  # (B, L)
        m = mask_L

        if self.loss_type == "mae":
            return F.l1_loss(preds_L[m], true_L[m])

        if self.loss_type == "borzoi":
            return self.borzoi_loss(preds_L.unsqueeze(-1), true_L.unsqueeze(-1), mask_L)

        return F.mse_loss(preds_L[m], true_L[m])

    # ------------------------------- Metrics ---------------------------------
    def _pearson_single(self, preds_L: torch.Tensor, true_BR_L: torch.Tensor, mask_L: torch.Tensor):
        """
        Robust Pearson on the selected channel:
        per-sample Pearson over valid L, skipping zero-variance.
        Returns (mean_r, used, zero_var, empty).
        """
        true_L = true_BR_L[:, 0, :] if true_BR_L.dim() == 3 else true_BR_L  # (B, L)
        used, zero_var, empty = [], 0, 0
        B, _ = preds_L.shape

        for i in range(B):
            valid = mask_L[i]
            nv = int(valid.sum().item())
            if nv < 2:
                empty += 1
                continue
            p = preds_L[i, valid].float()
            t = true_L[i, valid].float()
            vp = torch.var(p, unbiased=False)
            vt = torch.var(t, unbiased=False)
            if not torch.isfinite(vp) or not torch.isfinite(vt) or vp <= 1e-12 or vt <= 1e-12:
                zero_var += 1
                continue
            pz = p - p.mean()
            tz = t - t.mean()
            r = (pz * tz).mean() / (vp.sqrt() * vt.sqrt())
            r = torch.clamp(r, -1.0, 1.0)
            used.append(r)

        mean_r = torch.stack(used).mean() if used else torch.tensor(0.0, device=preds_L.device)
        return mean_r, len(used), zero_var, empty

    def _flat_metrics_single(self, preds_L: torch.Tensor, true_BR_L: torch.Tensor, mask_L: torch.Tensor):
        """MAE/R2 on masked elements + robust Pearson for the selected channel."""
        true_L = true_BR_L[:, 0, :] if true_BR_L.dim() == 3 else true_BR_L
        m = mask_L
        p = preds_L[m]
        t = true_L[m]

        mae = self.mae(p, t)
        r2  = self.r2(p, t)
        pear, n_used, n_zero_var, n_empty = self._pearson_single(preds_L, true_BR_L, mask_L)

        self.log("dbg/pear_used",     float(n_used),     prog_bar=False, batch_size=preds_L.size(0))
        self.log("dbg/pear_zero_var", float(n_zero_var), prog_bar=False, batch_size=preds_L.size(0))
        self.log("dbg/pear_empty",    float(n_empty),    prog_bar=False, batch_size=preds_L.size(0))
        return pear, mae, r2

    # ------------------------------- Train/Val/Test --------------------------
    def training_step(self, batch, batch_idx):
        tokens, attention_mask, binding_tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        preds_LC, out_mask_L = self(tokens, attention_mask, tpm)  # (B, L, C), (B, L)
        preds_L = self._select_channel(preds_LC, rbp_idx)         # (B, L)

        self.log("dbg/valid_tokens", out_mask_L.sum().detach().float(), prog_bar=False, batch_size=tokens.size(0))

        # Main task loss (target channel only)
        loss = self._compute_loss_single(preds_L, binding_tracks_BR_L, out_mask_L)

        # ---------- NEW: Index-based full-region penalty (no peaks) ----------
        # Penalize non-target heads that DO NOT have a training track for this transcript.
        if (self.reg_cfg
            and getattr(self.reg_cfg, "use_roundrobin_index_penalty", False)
            and self.rbp2idx is not None
            and self.transcript_rbps):

            lam = float(self.reg_cfg.lambda_roundrobin)
            B, L, C = preds_LC.shape
            pen_val, used = 0.0, 0

            for i in range(B):
                v = out_mask_L[i]     # (L,) valid-token mask
                if not bool(v.any()):
                    continue

                tid = tids[i]
                tgt_idx = int(rbp_idx[i].item())

                # RBPs that have TRAIN tracks for this transcript (possible co-binders)
                cand_set = self.transcript_rbps.get(tid, set())
                if not cand_set:
                    # no info: skip to avoid false suppression
                    continue

                # Map to channel indices
                cand_idx = { self.rbp2idx[r] for r in cand_set if r in self.rbp2idx }

                # Penalize only heads that are neither target nor candidate co-binders
                neg_idx = [c for c in range(C) if c != tgt_idx and c not in cand_idx]
                if not neg_idx:
                    continue

                # Mean prediction of non-target non-candidate heads over ALL valid positions
                pi = preds_LC[i, v, :][:, neg_idx]   # (Lv, Hneg)
                pen_val = pen_val + pi.mean()
                used += 1

            if used > 0:
                pen_val = pen_val / used
                loss = loss + lam * pen_val
                self.log("train_rr_index_pen", pen_val.detach(), prog_bar=True, on_step=True, batch_size=tokens.size(0))
        # ---------------------------------------------------------------------

        pear, mae, r2 = self._flat_metrics_single(preds_L, binding_tracks_BR_L, out_mask_L)

        B = tokens.size(0)
        self.log("train_loss",    loss, prog_bar=True,  batch_size=B)
        self.log("train_mae",     mae,  prog_bar=True,  batch_size=B)
        self.log("train_r2",      r2,   prog_bar=False, batch_size=B)
        self.log("train_pearson", pear, prog_bar=False, batch_size=B)
        return loss

    def validation_step(self, batch, batch_idx):
        if batch is None:
            return
        tokens, attention_mask, binding_tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        preds_LC, out_mask_L = self(tokens, attention_mask, tpm)
        preds_L = self._select_channel(preds_LC, rbp_idx)

        self.log("dbg/valid_tokens", out_mask_L.sum().detach().float(), prog_bar=False, batch_size=tokens.size(0))

        loss = self._compute_loss_single(preds_L, binding_tracks_BR_L, out_mask_L)
        pear, mae, r2 = self._flat_metrics_single(preds_L, binding_tracks_BR_L, out_mask_L)

        B = tokens.size(0)
        self.log("val_loss",    loss, prog_bar=True, batch_size=B)
        self.log("val_mae",     mae,  prog_bar=True, batch_size=B)
        self.log("val_r2",      r2,   prog_bar=True, batch_size=B)
        self.log("val_pearson", pear, prog_bar=True, batch_size=B)
        return loss

    def test_step(self, batch, batch_idx):
        if batch is None:
            return None

        tokens, attention_mask, binding_tracks_BR_L, tpm, rbp_names, transcript_ids, rbp_idx = batch
        B = tokens.size(0)

        if batch_idx == 0:
            print("\n[TEST DEBUG] ===== Batch 0 data snapshot =====")
            print(f"[TEST DEBUG] tokens shape: {tuple(tokens.shape)}  mask shape: {tuple(attention_mask.shape)}")
            print(f"[TEST DEBUG] binding_tracks shape: {tuple(binding_tracks_BR_L.shape)} (B,R,L)")
            print(f"[TEST DEBUG] tpm shape: {None if tpm is None else tuple(tpm.shape)}")

        preds_LC, out_mask_L = self(tokens, attention_mask, tpm)  # (B,L,C)
        preds_L = self._select_channel(preds_LC, rbp_idx)         # (B,L)

        loss = self._compute_loss_single(preds_L, binding_tracks_BR_L, out_mask_L)
        pear, mae, r2 = self._flat_metrics_single(preds_L, binding_tracks_BR_L, out_mask_L)

        self.log("test_loss",    loss, prog_bar=True, batch_size=B)
        self.log("test_mae",     mae,  prog_bar=True, batch_size=B)
        self.log("test_r2",      r2,   prog_bar=True, batch_size=B)
        self.log("test_pearson", pear, prog_bar=True, batch_size=B)

        # quick plots for first few batches (selected channel)
        if batch_idx < 10:
            pred_RL = preds_L.unsqueeze(1).detach().cpu().numpy()      # (B,1,L)
            true_RL = binding_tracks_BR_L.detach().cpu().numpy()       # (B,R,L) usually R=1
            vm = out_mask_L.detach().cpu().numpy()                     # (B,L)

            for i in range(B):
                pid = transcript_ids[i]
                rbp_name = rbp_names[i]
                pi = pred_RL[i, 0]
                ti = true_RL[i, 0]
                vi = vm[i].astype(bool)
                pi[~vi] = np.nan
                ti[~vi] = np.nan
                self.display_predplots(
                    transcript_id=pid,
                    rbp_names=rbp_name,
                    pred_profiles=pi[None, :],
                    true_profiles=ti[None, :],
                    output_dir="./test_visualizations",
                )

        return {"loss": loss, "test_pearson": pear}

    # -------------------------------- Plots ----------------------------------
    def display_predplots(self, transcript_id, rbp_names, pred_profiles, true_profiles, output_dir="./test_visualizations"):
        """
        pred_profiles: (R, L)  numpy (NaNs already applied on invalid positions)
        true_profiles: (R, L)  numpy
        rbp_names: str or list[str]
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import os

        os.makedirs(output_dir, exist_ok=True)
        rbp_list = rbp_names.split(",") if isinstance(rbp_names, str) else rbp_names
        num_rbps = min(len(rbp_list), pred_profiles.shape[0])
        L = pred_profiles.shape[1]

        def get_peak_intervals(tid, rbp):
            out = []
            if not hasattr(self, "peaks_data") or tid not in self.peaks_data:
                return out
            for entry in self.peaks_data[tid]:  # e.g., "RBP:start-end:score"
                try:
                    rbp_name, pos, *_ = entry.split(":")
                    if rbp_name != rbp:
                        continue
                    s, e = map(int, pos.split("-"))
                    s = max(0, min(s, L - 1))
                    e = max(0, min(e, L))
                    if e > s:
                        out.append((s, e))
                except Exception:
                    continue
            return out

        def _nan_pearson(a, b):
            v = np.isfinite(a) & np.isfinite(b)
            if v.sum() < 2: return np.nan
            if np.nanstd(a[v]) == 0 or np.nanstd(b[v]) == 0: return np.nan
            return np.corrcoef(a[v], b[v])[0, 1]

        fig, axes = plt.subplots(num_rbps, 1, figsize=(15, 3 * num_rbps), sharex=True)
        if num_rbps == 1:
            axes = [axes]

        r_vals = []
        for i, ax in enumerate(axes):
            true = true_profiles[i]
            pred = pred_profiles[i]
            r_val = _nan_pearson(pred, true)
            r_vals.append(r_val)

            ax.plot(true, label="Actual", linewidth=1.3)
            ax.plot(pred, label="Predicted", linestyle="--", linewidth=1.3)

            spans = get_peak_intervals(transcript_id, rbp_list[i])
            for s, e in spans:
                ax.axvspan(s, e, color="orange", alpha=0.25, linewidth=0)

            ax.set_title(f"{rbp_list[i]}  |  r = {np.nan_to_num(r_val):.2f}", fontsize=12)
            ax.set_ylabel("RPM", fontsize=11)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend(fontsize=10)

        axes[-1].set_xlabel("Nucleotide position", fontsize=11)
        mean_r = np.nanmean(r_vals) if len(r_vals) else np.nan
        fig.suptitle(f"Transcript: {transcript_id}", fontsize=14)
        plt.tight_layout(rect=[0, 0.04, 1, 0.95])

        out_path = os.path.join(output_dir, f"{transcript_id}-{np.nan_to_num(mean_r):.2f}_comparison.pdf")
        plt.savefig(out_path)
        plt.close()
        print(f"[plot] saved  {out_path}")

    # --------------------------- Optimizer / Scheduler -----------------------
    def configure_optimizers(self):
        # Optional head-only fine-tune (safe start)
        params = self.parameters()
        if self.reg_cfg and getattr(self.reg_cfg, "head_only_ft", False):
            # freeze the backbone & internal layers; train the final head only
            for p in self.model.backbone.parameters():
                p.requires_grad = False
            for p in self.model.backbone.bytenet.parameters():
                p.requires_grad = False
            if self.model.backbone.transformer is not None:
                for p in self.model.backbone.transformer.parameters():
                    p.requires_grad = False
            params = list(self.model.head.parameters())

        opt = optim.AdamW(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50, T_mult=2, eta_min=1e-5)
        return {"optimizer": opt, "lr_scheduler": sch}
