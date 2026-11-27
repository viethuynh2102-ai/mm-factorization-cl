"""Fusion modules for CoMM-style methods.

Each modality feature is mapped by a *latent converter* to `tokens` tokens of width d;
a missing (masked) modality is replaced by learned mask tokens. A Transformer over
[CLS, tokens...] gives a fused vector (non-linear -> can represent synergy). The
`linear` variant (concat -> linear) is the CoMM ablation that cannot capture XOR-like
synergy.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class TransformerFusion(nn.Module):
    def __init__(self, in_dims: Dict[str, int], d_model: int = 256, layers: int = 2, heads: int = 4,
                 tokens: int = 4, **_):
        super().__init__()
        self.mods = list(in_dims)
        self.tokens = tokens
        self.conv = nn.ModuleDict({m: nn.Linear(in_dims[m], d_model * tokens) for m in self.mods})
        self.mod_emb = nn.ParameterDict({m: nn.Parameter(torch.randn(1, tokens, d_model) * 0.02) for m in self.mods})
        self.mask_tok = nn.ParameterDict({m: nn.Parameter(torch.randn(1, tokens, d_model) * 0.02) for m in self.mods})
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, 0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, feats: Dict[str, Optional[torch.Tensor]]) -> torch.Tensor:
        b = next(v for v in feats.values() if v is not None).shape[0]
        seq = [self.cls.expand(b, -1, -1)]
        for m in self.mods:
            f = feats.get(m)
            if f is None:
                t = self.mask_tok[m].expand(b, -1, -1)
            else:
                t = self.conv[m](f).view(b, self.tokens, -1)
            seq.append(t + self.mod_emb[m])
        x = self.enc(torch.cat(seq, 1))
        return self.ln(x[:, 0])


class LinearFusion(nn.Module):
    def __init__(self, in_dims: Dict[str, int], d_model: int = 256, **_):
        super().__init__()
        self.mods = list(in_dims)
        self.proj = nn.ModuleDict({m: nn.Linear(in_dims[m], d_model) for m in self.mods})
        self.mask = nn.ParameterDict({m: nn.Parameter(torch.zeros(1, d_model)) for m in self.mods})
        self.out_dim = d_model

    def forward(self, feats):
        b = next(v for v in feats.values() if v is not None).shape[0]
        out = 0
        for m in self.mods:
            f = feats.get(m)
            out = out + (self.mask[m].expand(b, -1) if f is None else self.proj[m](f))
        return out


def build_fusion(cfg: dict, in_dims: Dict[str, int]) -> nn.Module:
    cfg = dict(cfg or {})
    kind = cfg.pop("name", "transformer")
    return {"transformer": TransformerFusion, "linear": LinearFusion}[kind](in_dims, **cfg)
