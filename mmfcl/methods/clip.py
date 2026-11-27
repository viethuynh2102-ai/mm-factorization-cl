"""CLIP ("Cross") and SLIP ("Cross + Self").

CLIP  : symmetric InfoNCE between modality embeddings; learns redundancy R only
        (CoMM Lemma 1, FactorCL Thm 1). Optional NegCLIP-style text hard negatives.
SLIP  : CLIP + SimCLR NT-Xent on `self_modalities` with separate MLP heads (Mu et al. 2022).
"""
from __future__ import annotations

import torch.nn as nn

from ..losses import LogitScale, clip_loss, nt_xent
from ..models import head_from_cfg
from .base import BaseMethod, normalize


class CLIP(BaseMethod):
    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.m1, self.m2 = self.mods[:2]
        dim = self.mcfg.get("embed_dim", 256)
        pcfg = dict(self.mcfg.get("proj", {}) or {})
        pcfg.setdefault("out_dim", dim)
        self.proj = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), pcfg, dim, 1) for m in self.mods[:2]})
        self.scale = LogitScale(self.mcfg.get("tau", 0.07), self.mcfg.get("learn_tau", True))
        # default: follow data.text.hard_negatives (negatives are generated in the dataset)
        self.hard_negatives = self.mcfg.get("hard_negatives", cfg.get_path("data.text.hard_negatives", False))

    def cross_loss(self, batch):
        x1 = self.views(batch, self.m1, "cross")[0]
        x2 = self.views(batch, self.m2, "cross")[0]
        z1 = self.proj[self.m1](self.encoders[self.m1](x1))
        z2 = self.proj[self.m2](self.encoders[self.m2](x2))
        zneg = None
        if self.hard_negatives and f"{self.m2}_neg" in batch:
            zneg = self.proj[self.m2](self.encoders[self.m2](batch[f"{self.m2}_neg"]))
        return clip_loss(z1, z2, self.scale(), zneg)

    def training_step(self, batch):
        l = self.cross_loss(batch)
        return l, {"cross": l.detach(), "logit_scale": self.scale().detach()}

    def embed(self, m, x):
        return normalize(self.proj[m](self.encoders[m](x)))


class SLIP(CLIP):
    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.self_mods = self.mcfg.get("self_modalities") or [self.m1]
        self.self_tau = self.mcfg.get("self_tau", 0.1)
        self.self_weight = self.mcfg.get("self_weight", 1.0)
        hcfg = self.mcfg.get("self_head", {"layers": 3, "hidden": 2048, "out_dim": 256})
        self.self_heads = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), hcfg, 256, 3) for m in self.self_mods})

    def training_step(self, batch):
        lc = self.cross_loss(batch)
        loss, logs = lc, {"cross": lc.detach(), "logit_scale": self.scale().detach()}
        for m in self.self_mods:
            ha, hb = self.encode_views(m, self.views(batch, m, "self", 2))
            ls = nt_xent(self.self_heads[m](ha), self.self_heads[m](hb), self.self_tau)
            logs[f"self_{m}"] = ls.detach()
            loss = loss + self.self_weight * ls
        return loss, logs
