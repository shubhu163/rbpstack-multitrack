# module.py — Lightning module for RBP binding regression (HF backbones)
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
import torch.optim as optim
import torchmetrics
import numpy as np
import matplotlib.pyplot as plt
from pytorch_lightning import LightningModule

from bin.model import RBPBindingPredictor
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
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_rbps = cfg.num_rbps
        self.use_tpm  = cfg.use_tpm

        # --- Multi-head predictor: outputs (B, L, num_rbps) ---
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

        self.loss_type     = cfg.loss_type
        self.learning_rate = cfg.learning_rate
        self.weight_decay  = cfg.weight_decay

        self.mae     = torchmetrics.MeanAbsoluteError()
        self.r2      = torchmetrics.R2Score()
        self.pearson = torchmetrics.PearsonCorrCoef()

        self.peaks_data = read_peaks(cfg.peaks_file) if hasattr(cfg, "peaks_file") else {}
        self.m = defaultdict(list)

    # ------------------------------- Forward ---------------------------------
    def forward(self, tokens, attention_mask, tpm=None):
        """
        Returns:
          preds_LC:   (B, L, num_rbps)
          out_mask_L: (B, L) boolean
        """
        return self.model(tokens, attention_mask, tpm)

    def forward_with_inputs_embeds(self, inputs_embeds, attention_mask, tpm=None):
        """
        Accepts precomputed token embeddings (B, L, D) and returns:
            logits:   (B, L, C)
            out_mask: (B, L) boolean
        Routing order:
          1) self.model.forward_with_inputs_embeds(...)
          2) self.model(inputs_embeds=..., attention_mask=..., tpm=...)
          3) self.model.backbone(...) → hidden → self.model.head(...)
        """
        mdl = self.model

        # (1) Preferred: predictor exposes a dedicated path
        if hasattr(mdl, "forward_with_inputs_embeds") and callable(mdl.forward_with_inputs_embeds):
            return mdl.forward_with_inputs_embeds(inputs_embeds, attention_mask, tpm)

        # (2) Try calling forward with inputs_embeds kwarg
        try:
            return mdl(inputs_embeds=inputs_embeds, attention_mask=attention_mask, tpm=tpm)
        except TypeError:
            pass  # fall through to (3)

        # (3) Fallback: decompose into backbone → head inside the predictor
        backbone = getattr(mdl, "backbone", None) or getattr(mdl, "encoder", None) or getattr(mdl, "model", None)
        if backbone is None:
            raise AttributeError(
                "RBPBindingPredictor has no 'forward_with_inputs_embeds', and forward() "
                "does not accept inputs_embeds, and no .backbone/.encoder/.model was found."
            )

        # Call backbone with inputs_embeds
        try:
            out = backbone(inputs_embeds=inputs_embeds, attention_mask=attention_mask, return_dict=True)
            hidden = out.last_hidden_state
        except TypeError:
            out = backbone(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

        # Map hidden -> logits via predictor's head (preferred) or module head if present
        if hasattr(mdl, "head") and callable(mdl.head):
            head_out = mdl.head(hidden, attention_mask, tpm)
            if isinstance(head_out, (tuple, list)) and len(head_out) == 2:
                return head_out  # (logits, mask)
            else:
                return head_out, attention_mask.bool()
        if hasattr(self, "head") and callable(self.head):
            head_out = self.head(hidden, attention_mask, tpm)
            if isinstance(head_out, (tuple, list)) and len(head_out) == 2:
                return head_out
            else:
                return head_out, attention_mask.bool()

        raise AttributeError(
            "Could not locate a 'head' to convert hidden states to (B,L,C). "
            "Please expose mdl.head(hidden, attention_mask, tpm) or adapt this method "
            "to mirror your forward() post-backbone logic."
        )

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
        cov_loss = F.poisson_nll_loss(cov_pred + eps, cov_true + eps, log_input=False)
        return 10.0 * shape + 5.0 * cov_loss

    def _select_channel(self, preds_LC: torch.Tensor, rbp_idx: torch.Tensor) -> torch.Tensor:
        """
        Select per-sample channel from (B, L, C) using rbp_idx (B,).
        Returns (B, L).
        """
        B, L, C = preds_LC.shape
        onehot = torch.nn.functional.one_hot(rbp_idx, num_classes=C).to(preds_LC.dtype)  # (B,C)
        return (preds_LC * onehot[:, None, :]).sum(dim=2)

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
            return self.borzoi_loss(
                preds_L.unsqueeze(-1),
                true_L.unsqueeze(-1),
                mask_L
            )

        # default: MSE
        return F.mse_loss(preds_L[m], true_L[m])

    # ------------------------------- Metrics ---------------------------------
    def _pearson_single(self, preds_L: torch.Tensor, true_BR_L: torch.Tensor, mask_L: torch.Tensor):
        """
        Robust Pearson on the selected channel:
        - per-sample Pearson over valid L,
        - skip zero-variance or empty-mask cases.
        Returns (mean_r, used, zero_var, empty).
        """
        true_L = true_BR_L[:, 0, :] if true_BR_L.dim() == 3 else true_BR_L  # (B, L)
        used, zero_var, empty = [], 0, 0
        B, L = preds_L.shape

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

    def _spearman_single(self, preds_L: torch.Tensor, true_BR_L: torch.Tensor, mask_L: torch.Tensor):
        """
        Robust Spearman on the selected channel:
        - per-sample Spearman over valid L (mask),
        - skip zero-variance or empty-mask cases.
        Returns (mean_rho, used, zero_var, empty).
        """
        true_L = true_BR_L[:, 0, :] if true_BR_L.dim() == 3 else true_BR_L  # (B, L)
        used, zero_var, empty = [], 0, 0
        B, L = preds_L.shape

        def _rankdata_ties_average(x: torch.Tensor) -> torch.Tensor:
            """
            Rank with average ties, like scipy.stats.rankdata(method='average').
            x: (N,)
            returns ranks in [1..N] float32
            """
            # stable sort
            sorted_x, order = torch.sort(x, stable=True)
            ranks_sorted = torch.empty_like(sorted_x, dtype=torch.float32)

            n = sorted_x.numel()
            i = 0
            # assign average rank for tie groups
            while i < n:
                j = i + 1
                while j < n and sorted_x[j] == sorted_x[i]:
                    j += 1
                # ranks are 1-indexed
                avg_rank = (i + 1 + j) / 2.0
                ranks_sorted[i:j] = avg_rank
                i = j

            ranks = torch.empty_like(ranks_sorted)
            ranks[order] = ranks_sorted
            return ranks

        for i in range(B):
            valid = mask_L[i]
            nv = int(valid.sum().item())
            if nv < 2:
                empty += 1
                continue

            p = preds_L[i, valid].float()
            t = true_L[i, valid].float()

            # Spearman undefined if constant
            if torch.var(p, unbiased=False) <= 1e-12 or torch.var(t, unbiased=False) <= 1e-12:
                zero_var += 1
                continue

            pr = _rankdata_ties_average(p)
            tr = _rankdata_ties_average(t)

            vp = torch.var(pr, unbiased=False)
            vt = torch.var(tr, unbiased=False)
            if vp <= 1e-12 or vt <= 1e-12:
                zero_var += 1
                continue

            pz = pr - pr.mean()
            tz = tr - tr.mean()
            rho = (pz * tz).mean() / (vp.sqrt() * vt.sqrt())
            rho = torch.clamp(rho, -1.0, 1.0)
            used.append(rho)

        mean_rho = torch.stack(used).mean() if used else torch.tensor(0.0, device=preds_L.device)
        return mean_rho, len(used), zero_var, empty


    def _flat_metrics_single(self, preds_L: torch.Tensor, true_BR_L: torch.Tensor, mask_L: torch.Tensor):
        """
        MAE/R2 on masked elements + robust Pearson/Spearman for the selected channel.
        """
        true_L = true_BR_L[:, 0, :] if true_BR_L.dim() == 3 else true_BR_L  # (B, L)
        m = mask_L
        p = preds_L[m]
        t = true_L[m]

        mae = self.mae(p, t)
        r2  = self.r2(p, t)

        pear, n_used_p, n_zero_p, n_empty_p = self._pearson_single(preds_L, true_BR_L, mask_L)
        spm,  n_used_s, n_zero_s, n_empty_s = self._spearman_single(preds_L, true_BR_L, mask_L)

        # Debug logs
        self.log("dbg/pear_used",     float(n_used_p), prog_bar=False, batch_size=preds_L.size(0))
        self.log("dbg/pear_zero_var", float(n_zero_p), prog_bar=False, batch_size=preds_L.size(0))
        self.log("dbg/pear_empty",    float(n_empty_p), prog_bar=False, batch_size=preds_L.size(0))

        self.log("dbg/spm_used",      float(n_used_s), prog_bar=False, batch_size=preds_L.size(0))
        self.log("dbg/spm_zero_var",  float(n_zero_s), prog_bar=False, batch_size=preds_L.size(0))
        self.log("dbg/spm_empty",     float(n_empty_s), prog_bar=False, batch_size=preds_L.size(0))

        return pear, spm, mae, r2



    # ------------------------------- Steps -----------------------------------
    def training_step(self, batch, batch_idx):
        tokens, attention_mask, binding_tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        preds_LC, out_mask_L = self(tokens, attention_mask, tpm)  # (B, L, C), (B, L)
        preds_L = self._select_channel(preds_LC, rbp_idx)         # (B, L)

        self.log("dbg/valid_tokens", out_mask_L.sum().detach().float(), prog_bar=False, batch_size=tokens.size(0))

        loss = self._compute_loss_single(preds_L, binding_tracks_BR_L, out_mask_L)
        pear, spm, mae, r2 = self._flat_metrics_single(preds_L, binding_tracks_BR_L, out_mask_L)


        B = tokens.size(0)
        self.log("train_loss",    loss, prog_bar=True,  batch_size=B)
        self.log("train_mae",     mae,  prog_bar=True,  batch_size=B)
        self.log("train_r2",      r2,   prog_bar=False, batch_size=B)
        self.log("train_pearson", pear, prog_bar=False, batch_size=B)
        self.log("train_spearman", spm, prog_bar=False, batch_size=B)

        return loss

    def validation_step(self, batch, batch_idx):
        if batch is None:
            return
        tokens, attention_mask, binding_tracks_BR_L, tpm, rbp_names, tids, rbp_idx = batch
        preds_LC, out_mask_L = self(tokens, attention_mask, tpm)
        preds_L = self._select_channel(preds_LC, rbp_idx)

        self.log("dbg/valid_tokens", out_mask_L.sum().detach().float(), prog_bar=False, batch_size=tokens.size(0))

        loss = self._compute_loss_single(preds_L, binding_tracks_BR_L, out_mask_L)
        pear,spm, mae, r2 = self._flat_metrics_single(preds_L, binding_tracks_BR_L, out_mask_L)

        B = tokens.size(0)
        self.log("val_loss",    loss, prog_bar=True, batch_size=B)
        self.log("val_mae",     mae,  prog_bar=True, batch_size=B)
        self.log("val_r2",      r2,   prog_bar=True, batch_size=B)
        self.log("val_pearson", pear, prog_bar=True, batch_size=B)
        self.log("val_spearman", spm, prog_bar=True, batch_size=B)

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
        pear,spm, mae, r2 = self._flat_metrics_single(preds_L, binding_tracks_BR_L, out_mask_L)

        self.log("test_loss",    loss, prog_bar=True, batch_size=B)
        self.log("test_mae",     mae,  prog_bar=True, batch_size=B)
        self.log("test_r2",      r2,   prog_bar=True, batch_size=B)
        self.log("test_pearson", pear, prog_bar=True, batch_size=B)
        self.log("test_spearman", spm, prog_bar=True, batch_size=B)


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
                    pred_profiles=pi[None, :],   # (1,L)
                    true_profiles=ti[None, :],   # (1,L)
                    output_dir="./test_visualizations",
                )

        return {"loss": loss, "test_pearson": pear, "test_spearman": spm}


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



        def _nan_cov_error(a, b, eps=1e-8):
            """
            Returns:
            abs_cov_err : |sum(pred) - sum(true)|
            rel_cov_err : |sum(pred) - sum(true)| / (sum(true) + eps)
            """
            v = np.isfinite(a) & np.isfinite(b)
            if v.sum() == 0:
                return np.nan, np.nan

            ap = np.clip(a[v], 0, None)   # predicted mass
            bp = np.clip(b[v], 0, None)   # true mass

            abs_err = float(np.abs(ap.sum() - bp.sum()))
            rel_err = float(abs_err / (bp.sum() + eps))


            return float(np.abs(ap.sum() - bp.sum()) / (bp.sum() + eps))

            return abs_err


        def _nan_mae(a, b):
            v = np.isfinite(a) & np.isfinite(b)
            if v.sum() == 0:
                return np.nan
            return float(np.mean(np.abs(a[v] - b[v])))


        def _rank_avg_ties(x):
            # x is 1D numpy array
            order = np.argsort(x, kind="mergesort")
            ranks = np.empty_like(order, dtype=np.float32)
            ranks[order] = np.arange(1, len(x) + 1, dtype=np.float32)

            # average ties
            xs = x[order]
            i = 0
            while i < len(xs):
                j = i + 1
                while j < len(xs) and xs[j] == xs[i]:
                    j += 1
                if j - i > 1:
                    avg = (i + 1 + j) / 2.0
                    ranks[order[i:j]] = avg
                i = j
            return ranks

        def _nan_spearman(a, b):
            v = np.isfinite(a) & np.isfinite(b)
            if v.sum() < 2: return np.nan
            av = a[v].astype(np.float64, copy=False)
            bv = b[v].astype(np.float64, copy=False)
            if np.std(av) == 0 or np.std(bv) == 0: return np.nan
            ar = _rank_avg_ties(av)
            br = _rank_avg_ties(bv)
            if np.std(ar) == 0 or np.std(br) == 0: return np.nan
            return np.corrcoef(ar, br)[0, 1]


        fig, axes = plt.subplots(num_rbps, 1, figsize=(15, 3 * num_rbps), sharex=True,   constrained_layout=True)
        if num_rbps == 1:
            axes = [axes]

        r_vals = []
        for i, ax in enumerate(axes):
            true = true_profiles[i]
            pred = pred_profiles[i]

            # Metrics always available
            mae = _nan_mae(pred, true)
            cov_err = _nan_cov_error(pred, true)

            # Determine whether to show correlation metrics
            v = np.isfinite(true)
            true_sum = float(np.nansum(np.clip(true[v], 0, None))) if v.sum() > 0 else 0.0
            low_binding = (true_sum < 50.0)

            if low_binding:
                # For low-binding: don't show Pearson/Spearman
                title = f"{rbp_list[i]}  |  MAE={np.nan_to_num(mae):.3f}  CovErr={np.nan_to_num(cov_err):.2f}  (TrueSum={true_sum:.1f})"
            else:
                r_val = _nan_pearson(pred, true)
                s_val = _nan_spearman(pred, true)
                r_vals.append(r_val)
                title = f"{rbp_list[i]}  |  r={np.nan_to_num(r_val):.2f}  ρ={np.nan_to_num(s_val):.2f}  MAE={np.nan_to_num(mae):.3f}  CovErr={np.nan_to_num(cov_err):.2f}"

            ax.plot(true, label="Actual", linewidth=1.3)
            ax.plot(pred, label="Predicted", linestyle="--", linewidth=1.3)

            spans = get_peak_intervals(transcript_id, rbp_list[i])
            for s, e in spans:
                ax.axvspan(s, e, color="orange", alpha=0.25, linewidth=0)

            ax.set_title(title, fontsize=13)
            ax.set_ylabel("RPM", fontsize=13)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend(fontsize=10)


        axes[-1].set_xlabel("Nucleotide position", fontsize=13)
        mean_r = np.nanmean(r_vals) if len(r_vals) else np.nan
        fig.suptitle(f"Transcript: {transcript_id}", fontsize=13)
        # plt.tight_layout(rect=[0, 0.04, 1, 0.95])

        out_path = os.path.join(output_dir, f"{transcript_id}-{np.nan_to_num(mean_r):.2f}_comparison.pdf")
        plt.savefig(out_path)
        plt.close()
        print(f"[plot] saved  {out_path}")

    # --------------------------- Optimizer / Scheduler -----------------------
    def configure_optimizers(self):
        opt = optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        sch = optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=30, T_mult=2, eta_min=1e-6)
        return {"optimizer": opt, "lr_scheduler": sch}
