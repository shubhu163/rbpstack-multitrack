# model.py — HF multimolecule backbone + Hybrid ByteNet/Transformer head
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# Hugging Face (multimolecule) backbones
from multimolecule import (
    RiNALMoModel,
    AidoRnaModel,
    ErnieRnaModel,
    RnaFmModel,
)

BACKEND_TO_CLASS = {
    "rinalmo":  RiNALMoModel,
    "aido":     AidoRnaModel,
    "ernierna": ErnieRnaModel,
    "rnafm":    RnaFmModel,
}

def _infer_hidden_size_from_config(cfg):
    for k in ("hidden_size", "d_model", "embed_dim", "hidden_dim"):
        if hasattr(cfg, k):
            return int(getattr(cfg, k))
    return None


class ByteNetLayer(nn.Module):
    def __init__(self, dim=512, dilation_rate=1, dropout=0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.dw    = nn.Conv1d(dim, dim, kernel_size=5, padding="same", dilation=dilation_rate, groups=dim)
        self.pw1   = nn.Conv1d(dim, dim, kernel_size=1)
        self.pw2   = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):   # x: (B, L, D)
        residual = x
        x = self.norm1(x)
        x = F.gelu(x)
        x = x.transpose(1, 2)                 # (B, D, L)
        x = self.dw(x)
        x = F.gelu(self.pw1(x))
        x = self.pw2(x)
        x = x.transpose(1, 2)                 # (B, L, D)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        x = residual + self.dropout(x)
        return x


class HybridBackbone(nn.Module):
    def __init__(
        self,
        backend: str = "rinalmo",
        model_id: str | None = None,
        cache_dir: str | None = None,
        embed_dim: int = 512,
        n_bytenet_layers: int = 7,
        n_transformer_layers: int = 0,
        nhead: int = 8,
        dropout: float = 0.3,
        freeze_backbone: bool = True,
        add_tpm_token: bool = False,
        tpm_dim: int = 4,
    ):
        super().__init__()
        backend = backend.lower()
        if backend not in BACKEND_TO_CLASS:
            raise ValueError(f"Unsupported backend '{backend}'. Choose from {list(BACKEND_TO_CLASS)}")

        ModelCls = BACKEND_TO_CLASS[backend]
        self.backbone = ModelCls.from_pretrained(model_id or self._default_model_id(backend), cache_dir=cache_dir)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # hidden size from config or a quick probe
        hidden_size = _infer_hidden_size_from_config(self.backbone.config)
        if hidden_size is None:
            with torch.no_grad():
                dummy_ids = torch.ones(1, 2, dtype=torch.long)
                out = self.backbone(input_ids=dummy_ids)
                hidden_size = out.last_hidden_state.size(-1)

        self.add_tpm_token = add_tpm_token
        self.tpm_dim = tpm_dim

        if self.add_tpm_token:
            self.tpm_proj = nn.Linear(self.tpm_dim, hidden_size)

        self.in_proj = nn.Linear(hidden_size, embed_dim) if hidden_size != embed_dim else nn.Identity()
        self.bytenet = nn.ModuleList([ByteNetLayer(dim=embed_dim, dilation_rate=2**i, dropout=dropout)
                                      for i in range(n_bytenet_layers)])

        if n_transformer_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=nhead, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_transformer_layers)
        else:
            self.transformer = None

        self.out_norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _default_model_id(backend: str) -> str:
        if backend == "rinalmo":
            return os.environ.get("RBPTRACK_RINALMO_SNAPSHOT", "models/rinalmo-giga")
        if backend == "aido":
            return "multimolecule/aido.rna-1.6b"
        if backend == "ernierna":
            return "multimolecule/ernierna"
        if backend == "rnafm":
            return "multimolecule/rnafm"
        raise ValueError(backend)

    def forward(self, tokens, attention_mask, tpm=None):
        """
        tokens: (B, L) long
        attention_mask: (B, L) bool (True=valid)
        """
        outputs = self.backbone(input_ids=tokens, attention_mask=attention_mask)
        x = outputs.last_hidden_state            # (B, L, D_backbone)

        out_mask = attention_mask.clone()

        # Optional TPM token
        if self.add_tpm_token and tpm is not None:
            tpm_vec = self.tpm_proj(tpm).unsqueeze(1)     # (B,1,D_backbone)
            x = torch.cat([tpm_vec, x], dim=1)            # (B,L+1,D_backbone)
            tpm_mask = torch.ones((out_mask.size(0), 1), dtype=torch.bool, device=out_mask.device)
            out_mask = torch.cat([tpm_mask, out_mask], dim=1)

        x = self.in_proj(x)

        for layer in self.bytenet:
            x = layer(x, out_mask)

        if self.transformer is not None:
            x = self.transformer(x, src_key_padding_mask=~out_mask)

        x = self.out_norm(x)
        return x, out_mask


class RBPBindingPredictor(nn.Module):
    """
    Produces per-position, per-RBP predictions with non-negative outputs (softplus).
    """
    def __init__(
        self,
        num_rbps: int,
        backend: str = "rinalmo",
        model_id: str | None = None,
        cache_dir: str | None = None,
        embed_dim: int = 512,
        freeze_backbone: bool = True,
        n_bytenet_layers: int = 7,
        n_transformer_layers: int = 0,
        nhead: int = 8,
        dropout: float = 0.3,
        add_tpm_token: bool = False,
        tpm_dim: int = 4,
    ):
        super().__init__()
        self.add_tpm_token = add_tpm_token
        self.num_rbps = num_rbps

        self.backbone = HybridBackbone(
            backend=backend,
            model_id=model_id,
            cache_dir=cache_dir,
            embed_dim=embed_dim,
            n_bytenet_layers=n_bytenet_layers,
            n_transformer_layers=n_transformer_layers,
            nhead=nhead,
            dropout=dropout,
            freeze_backbone=freeze_backbone,
            add_tpm_token=add_tpm_token,
            tpm_dim=tpm_dim,
        )
        self.head = nn.Linear(embed_dim, num_rbps)

    def forward(self, tokens, attention_mask, tpm=None):
        x, out_mask = self.backbone(tokens, attention_mask, tpm)
        if self.add_tpm_token:
            x        = x[:, 1:, :]
            out_mask = out_mask[:, 1:]

        logits = self.head(x)               # (B, L, R)
        preds  = F.softplus(logits)
        return preds, out_mask
