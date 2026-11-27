"""FactorCLIP (proposal G5 of the research note).

Each encoder -> projector -> z_i in R^D, split by a gate g in [0,1]^D shared by both modalities:
    shared  z_S,i = g * z_i            -> cross-modal CLIP InfoNCE (keeps CLIP's zero-shot space)
    unique  z_U,i = (1 - g) * z_i
    self    SimCLR NT-Xent on head(z_i) for two `self` views (uses all D dims -> keeps image-unique info)
    indep   HSIC(z_S,i, z_U,i)  (or NCE-CLUB upper bound) -> shared / unique carry different information
Gate modes
    fixed    g = [1]*round(r*D) + [0]*rest     (DeCUR-like fixed ratio r)
    learned  g = sigmoid(alpha / T)             (adaptive ratio; binarised by the HSIC term and an
                                                 optional penalty  mean(g(1-g)) )
Loss = L_cross + w_self * sum_i L_self,i + w_ind * sum_i Ind_i + w_bin * mean(g(1-g))
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..losses import LogitScale, SeparableCritic, clip_loss, hsic, nt_xent
from ..models import head_from_cfg
from .base import BaseMethod, normalize


class FactorCLIP(BaseMethod):
    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.m1, self.m2 = self.mods[:2]
        D = self.mcfg.get("embed_dim", 256)
        self.D = D
        pcfg = dict(self.mcfg.get("proj", {}) or {})
        pcfg["out_dim"] = D
        self.proj = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), pcfg, D, 1) for m in self.mods[:2]})
        self.scale = LogitScale(self.mcfg.get("tau", 0.07), self.mcfg.get("learn_tau", True))
        self.gate_mode = self.mcfg.get("gate", "learned")
        ratio = self.mcfg.get("shared_ratio", 0.5)
        if self.gate_mode == "fixed":
            k = int(round(ratio * D))
            self.register_buffer("fixed_gate", torch.cat([torch.ones(k), torch.zeros(D - k)]))
        else:
            init = math.log(ratio / (1 - ratio))
            self.alpha = nn.Parameter(torch.full((D,), init) + 0.01 * torch.randn(D))
            self.gate_T = self.mcfg.get("gate_temperature", 1.0)
        self.self_mods = self.mcfg.get("self_modalities") or self.mods[:2]
        hcfg = self.mcfg.get("self_head", {"layers": 2, "hidden": 1024, "out_dim": 128})
        self.self_heads = nn.ModuleDict({m: head_from_cfg(D, hcfg, 128, 2) for m in self.self_mods})
        self.self_tau = self.mcfg.get("self_tau", 0.1)
        self.w_self = self.mcfg.get("self_weight", 1.0)
        self.indep = self.mcfg.get("independence", "hsic")
        self.w_ind = self.mcfg.get("independence_weight", 1.0)
        self.w_bin = self.mcfg.get("binarize_weight", 0.1)
        # optional floor on the unique fraction (prevents the trivial all-shared gate)
        self.min_unique = self.mcfg.get("min_unique_ratio", 0.0)
        # default: follow data.text.hard_negatives (negatives are generated in the dataset)
        self.hard_negatives = self.mcfg.get("hard_negatives", cfg.get_path("data.text.hard_negatives", False))
        if self.indep == "club":
            self.club = nn.ModuleDict({m: SeparableCritic(D, D, hidden=512, out_dim=128) for m in self.mods[:2]})

    def gate(self) -> torch.Tensor:
        if self.gate_mode == "fixed":
            return self.fixed_gate
        return torch.sigmoid(self.alpha / self.gate_T)

    def _z(self, m, h):
        return self.proj[m](h).float()

    def training_step(self, batch):
        g = self.gate()
        logs = {}
        # cross-modal on the shared part
        x1 = self.views(batch, self.m1, "cross")[0]
        x2 = self.views(batch, self.m2, "cross")[0]
        z1 = self._z(self.m1, self.encoders[self.m1](x1))
        z2 = self._z(self.m2, self.encoders[self.m2](x2))
        zneg = None
        if self.hard_negatives and f"{self.m2}_neg" in batch:
            zneg = g * self._z(self.m2, self.encoders[self.m2](batch[f"{self.m2}_neg"]))
        l_cross = clip_loss(g * z1, g * z2, self.scale(), zneg)
        loss = l_cross
        logs["cross"] = l_cross.detach()
        # intra-modal on the full factorized vector
        for m in self.self_mods:
            ha, hb = self.encode_views(m, self.views(batch, m, "self", 2))
            l_s = nt_xent(self.self_heads[m](self._z(m, ha)), self.self_heads[m](self._z(m, hb)), self.self_tau)
            loss = loss + self.w_self * l_s
            logs[f"self_{m}"] = l_s.detach()
        # independence between shared and unique blocks
        if self.indep != "none" and self.w_ind > 0:
            for m, z in ((self.m1, z1), (self.m2, z2)):
                zs, zu = g * z, (1 - g) * z
                if self.indep == "hsic":
                    ind = hsic(zs, zu)
                else:
                    ind = self.club[m].club(zs, zu) + self.club[m].learning_loss(zs, zu)
                loss = loss + self.w_ind * ind
                logs[f"ind_{m}"] = ind.detach()
        if self.gate_mode == "learned" and self.w_bin > 0:
            loss = loss + self.w_bin * (g * (1 - g)).mean()
        if self.gate_mode == "learned" and self.min_unique > 0:
            loss = loss + torch.relu(self.min_unique - (1 - g).mean()) * 10.0
        logs["shared_ratio"] = (g > 0.5).float().mean().detach()
        logs["gate_mean"] = g.mean().detach()
        return loss, logs

    def embed(self, m, x):
        return normalize(self.gate() * self._z(m, self.encoders[m](x)))

    def pair_features(self, xs):
        g = self.gate()
        h = {m: self.encoders[m](xs[m]) for m in self.mods[:2]}
        z = {m: self._z(m, h[m]) for m in h}
        keep = g > 0.5
        return {"backbone": torch.cat([h[self.m1], h[self.m2]], 1),
                "factorized": torch.cat([z[self.m1], z[self.m2]], 1),
                "shared": torch.cat([z[self.m1][:, keep], z[self.m2][:, keep]], 1),
                "unique": torch.cat([z[self.m1][:, ~keep], z[self.m2][:, ~keep]], 1)}

    def factor_blocks(self, xs):
        keep = self.gate() > 0.5
        out = {}
        for m in self.mods[:2]:
            z = self._z(m, self.encoders[m](xs[m]))
            out[m] = (z[:, keep], z[:, ~keep])
        return out

    def extra_logs(self):
        g = self.gate().detach()
        return {"shared_ratio": float((g > 0.5).float().mean()), "gate_mean": float(g.mean())}
