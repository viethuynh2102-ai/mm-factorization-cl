"""SimCLR (Chen et al., ICML 2020): intra-modal NT-Xent only ("Self" in CoMM's terminology).

Single modality (CIFAR, Phase 0) or applied independently to every modality of a pair
(multimodal "SimCLR" baseline: no cross-modal term at all).
"""
from __future__ import annotations

import torch.nn as nn

from ..losses import nt_xent
from ..models import head_from_cfg
from .base import BaseMethod


class SimCLR(BaseMethod):
    requires_pairs = False

    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.tau = self.mcfg.get("tau", 0.2)
        self.self_mods = self.mcfg.get("self_modalities") or self.mods
        self.heads = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), self.mcfg.get("head"), 128, 2)
                                    for m in self.self_mods})

    def training_step(self, batch):
        loss, logs = 0.0, {}
        for m in self.self_mods:
            ha, hb = self.encode_views(m, self.views(batch, m, "self", 2))
            l = nt_xent(self.heads[m](ha), self.heads[m](hb), self.tau)
            logs[f"self_{m}"] = l.detach()
            loss = loss + l
        return loss, logs
