"""FactorCL-SSL (Liang et al., NeurIPS 2023), self-supervised variant.

Per modality i: shared head S_i and unique head U_i on top of the encoder.
x_i  : `cross` view,  x_i' : `unique` view (FactorCL's "unique augmentation": flip/colour, no crop)

  S   >= I_NCE(S1;S2) - I_CLUB(S1,S1' ; S2,S2')                       (conditional on augmentation)
  U_i >= I_NCE(U_i;U_i') - I_CLUB(U1;U2) + I_NCE(U1,U1' ; U2,U2')
  loss = -(S + U_1 + U_2)  (+ InfoNCE learning losses of the two CLUB critics)

Conditional MI uses the concatenation critic g([z, z'])^T h([w, w']) (separable).
Representation for probes: concat[S1, S2, U1, U2] ("heads") and backbone features.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..losses import SeparableCritic
from ..models import head_from_cfg
from .base import BaseMethod, normalize


class FactorCL(BaseMethod):
    def __init__(self, cfg, modalities, info, augmenter):
        super().__init__(cfg, modalities, info, augmenter)
        self.m1, self.m2 = self.mods[:2]
        ds, du = self.mcfg.get("shared_dim", 128), self.mcfg.get("unique_dim", 128)
        hcfg = dict(self.mcfg.get("head", {"layers": 2, "hidden": 512}) or {})
        self.shared = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), {**hcfg, "out_dim": ds}, ds, 2) for m in self.mods[:2]})
        self.unique = nn.ModuleDict({m: head_from_cfg(self.out_dim(m), {**hcfg, "out_dim": du}, du, 2) for m in self.mods[:2]})
        ccfg = dict(hidden=self.mcfg.get("critic_hidden", 512), out_dim=self.mcfg.get("critic_dim", 128),
                    layers=self.mcfg.get("critic_layers", 2), tau=self.mcfg.get("tau", 0.1))
        self.c_s = SeparableCritic(ds, ds, **ccfg)                 # I_NCE(S1;S2)
        self.c_s_cond = SeparableCritic(2 * ds, 2 * ds, **ccfg)    # I_CLUB(S1S1';S2S2')
        self.c_u_self = nn.ModuleDict({m: SeparableCritic(du, du, **ccfg) for m in self.mods[:2]})  # I_NCE(Ui;Ui')
        self.c_u_club = SeparableCritic(du, du, **ccfg)            # I_CLUB(U1;U2)
        self.c_u_cond = SeparableCritic(2 * du, 2 * du, **ccfg)    # I_NCE(U1U1';U2U2')
        self.w_club = self.mcfg.get("club_weight", 1.0)

    def _heads(self, m, h):
        return self.shared[m](h), self.unique[m](h)

    def training_step(self, batch):
        h, ha = {}, {}
        for m in (self.m1, self.m2):
            x = self.views(batch, m, "cross")[0]
            xa = self.views(batch, m, "unique")[0]
            h[m], ha[m] = self.encode_views(m, [x, xa])
        (s1, u1), (s2, u2) = self._heads(self.m1, h[self.m1]), self._heads(self.m2, h[self.m2])
        (s1a, u1a), (s2a, u2a) = self._heads(self.m1, ha[self.m1]), self._heads(self.m2, ha[self.m2])

        cat = lambda a, b: torch.cat([a, b], 1)  # noqa: E731
        i_s = self.c_s.infonce(s1, s2)
        club_s_cond = self.c_s_cond.club(cat(s1, s1a), cat(s2, s2a))
        i_u1 = self.c_u_self[self.m1].infonce(u1, u1a)
        i_u2 = self.c_u_self[self.m2].infonce(u2, u2a)
        club_u = self.c_u_club.club(u1, u2)
        i_u_cond = self.c_u_cond.infonce(cat(u1, u1a), cat(u2, u2a))

        bound_s = i_s - self.w_club * club_s_cond
        bound_u1 = i_u1 - self.w_club * club_u + i_u_cond
        bound_u2 = i_u2 - self.w_club * club_u + i_u_cond
        critic_loss = self.c_s_cond.learning_loss(cat(s1, s1a), cat(s2, s2a)) + self.c_u_club.learning_loss(u1, u2)
        loss = -(bound_s + bound_u1 + bound_u2) + critic_loss
        logs = {"I_s": i_s.detach(), "club_s_cond": club_s_cond.detach(), "I_u1": i_u1.detach(),
                "I_u2": i_u2.detach(), "club_u": club_u.detach(), "I_u_cond": i_u_cond.detach()}
        return loss, logs

    def embed(self, m, x):
        s = self.shared[m](self.encoders[m](x))
        e = self.c_s.embed_a(s) if m == self.m1 else self.c_s.embed_b(s)
        return normalize(e)

    def pair_features(self, xs):
        h = {m: self.encoders[m](xs[m]) for m in self.mods[:2]}
        s = {m: self.shared[m](h[m]) for m in h}
        u = {m: self.unique[m](h[m]) for m in h}
        return {"backbone": torch.cat([h[self.m1], h[self.m2]], 1),
                "heads": torch.cat([s[self.m1], s[self.m2], u[self.m1], u[self.m2]], 1),
                "shared": torch.cat([s[self.m1], s[self.m2]], 1),
                "unique": torch.cat([u[self.m1], u[self.m2]], 1)}

    def factor_blocks(self, xs):
        out = {}
        for m in self.mods[:2]:
            h = self.encoders[m](xs[m])
            out[m] = (self.shared[m](h), self.unique[m](h))
        return out
