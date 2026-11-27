"""CoMM (Dufumier et al., ICLR 2025): contrast multimodal *fused* representations.

Z = proj(fusion({m: enc_m(x_m)}));  Z', Z'' from two multimodal augmentations (`fused` views).
Z_i = proj(fusion(only modality i, others replaced by mask tokens)).
    L = -I(Z';Z'') - 1/2 sum_i [ I(Z_i^a;Z'') + I(Z_i^b;Z') ]
The first term targets R + S + sum U_i, the unimodal terms R + U_i. Z_i^a (from view a)
is contrasted with Z'' (built from view b) and vice versa so no term is trivially solved
by matching identical inputs. Synergy needs the non-linear `transformer` fusion; the
`linear` fusion is the CoMM ablation (synergy stays at chance).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..losses import nt_xent
from ..models import build_fusion, head_from_cfg
from .base import BaseMethod, normalize


class CoMM(BaseMethod):
    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.fusion = build_fusion(self.mcfg.get("fusion", {}), {m: self.out_dim(m) for m in self.mods})
        self.head = head_from_cfg(self.fusion.out_dim, self.mcfg.get("head", {"layers": 2, "hidden": 512}), 128, 2)
        self.tau = self.mcfg.get("tau", 0.1)
        self.uni_weight = self.mcfg.get("unimodal_weight", 1.0)

    def _fuse(self, feats):
        return self.head(self.fusion(feats))

    def training_step(self, batch):
        ha, hb = {}, {}
        for m in self.mods:
            ha[m], hb[m] = self.encode_views(m, self.views(batch, m, "fused", 2))
        za, zb = self._fuse(ha), self._fuse(hb)
        l_mm = nt_xent(za, zb, self.tau)
        loss, logs = l_mm, {"mm": l_mm.detach()}
        for m in self.mods:
            zia = self._fuse({k: (ha[k] if k == m else None) for k in self.mods})
            zib = self._fuse({k: (hb[k] if k == m else None) for k in self.mods})
            l_m = 0.5 * (nt_xent(zia, zb, self.tau) + nt_xent(zib, za, self.tau))
            logs[f"uni_{m}"] = l_m.detach()
            loss = loss + self.uni_weight * l_m
        return loss, logs

    def embed(self, m, x):
        h = self.encoders[m](x)
        return normalize(self._fuse({k: (h if k == m else None) for k in self.mods}))

    def pair_features(self, xs):
        h = {m: self.encoders[m](xs[m]) for m in self.mods}
        return {"fused": self.fusion(h), "backbone": torch.cat([h[m] for m in self.mods], 1)}
