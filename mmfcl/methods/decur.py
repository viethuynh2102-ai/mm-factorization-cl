"""DeCUR (Wang et al., ECCV 2024): decouple common / unique dimensions with Barlow-Twins losses.

Projector output (D dims) of each modality is split into common [0:Dc] and unique [Dc:D].
  cross-modal   C(z1_c, z2_c) -> I   (common dims aligned)
                C(z1_u, z2_u) -> 0   (unique dims decorrelated across modalities)
  intra-modal   C(z_i, z_i')  -> I   on all D dims (keeps unique dims from collapsing)
The fixed common ratio (`common_ratio`, ~0.8 in the paper) is the limitation that the
adaptive gate of FactorCLIP (G5) tries to remove.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..losses import barlow_terms, cross_correlation
from ..models import head_from_cfg
from .base import BaseMethod, normalize


class DeCUR(BaseMethod):
    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.m1, self.m2 = self.mods[:2]
        d = self.mcfg.get("proj_dim", 512)
        self.dc = int(round(d * self.mcfg.get("common_ratio", 0.8)))
        hcfg = dict(self.mcfg.get("head", {"layers": 3, "hidden": 1024}) or {})
        hcfg["out_dim"] = d
        self.proj = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), hcfg, d, 3) for m in self.mods[:2]})
        self.lambd = self.mcfg.get("lambd", 0.0051)
        self.w_intra = self.mcfg.get("intra_weight", 1.0)
        self.scale = self.mcfg.get("loss_scale", 1.0 / 32)  # keeps magnitude comparable to InfoNCE

    def training_step(self, batch):
        z = {}
        for m in (self.m1, self.m2):
            ha, hb = self.encode_views(m, self.views(batch, m, "self", 2))
            z[m] = (self.proj[m](ha), self.proj[m](hb))
        dc = self.dc
        zero = z[self.m1][0].new_zeros(())
        loss_c, loss_u, loss_i = zero, zero, zero
        for v in range(2):
            a, b = z[self.m1][v], z[self.m2][v]
            loss_c = loss_c + barlow_terms(cross_correlation(a[:, :dc], b[:, :dc]), 1.0, self.lambd)
            if dc < a.shape[1]:
                loss_u = loss_u + barlow_terms(cross_correlation(a[:, dc:], b[:, dc:]), 0.0, self.lambd)
        for m in (self.m1, self.m2):
            loss_i = loss_i + barlow_terms(cross_correlation(*z[m]), 1.0, self.lambd)
        loss = self.scale * (loss_c + loss_u + self.w_intra * loss_i)
        return loss, {"common": loss_c.detach(), "unique": loss_u.detach(), "intra": loss_i.detach()}

    def embed(self, m, x):
        return normalize(self.proj[m](self.encoders[m](x))[:, : self.dc])

    def pair_features(self, xs):
        h = {m: self.encoders[m](xs[m]) for m in self.mods[:2]}
        p = {m: self.proj[m](h[m]) for m in h}
        return {"backbone": torch.cat([h[self.m1], h[self.m2]], 1),
                "proj": torch.cat([p[self.m1], p[self.m2]], 1)}

    def factor_blocks(self, xs):
        out = {}
        for m in self.mods[:2]:
            p = self.proj[m](self.encoders[m](xs[m]))
            out[m] = (p[:, : self.dc], p[:, self.dc:])
        return out
