"""Contrastive objectives: SimCLR NT-Xent and CLIP symmetric InfoNCE (+ optional hard negatives)."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """SimCLR loss over 2N samples, 2(N-1) negatives per anchor."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / tau
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def clip_loss(za: torch.Tensor, zb: torch.Tensor, scale: torch.Tensor | float,
              zb_neg: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Symmetric InfoNCE. `zb_neg` (N_neg, d): extra text-side hard negatives for a->b."""
    za, zb = F.normalize(za.float(), dim=1), F.normalize(zb.float(), dim=1)
    logits = scale * za @ zb.t()
    target = torch.arange(za.shape[0], device=za.device)
    logits_ab = logits
    if zb_neg is not None:
        logits_ab = torch.cat([logits, scale * za @ F.normalize(zb_neg.float(), dim=1).t()], 1)
    return 0.5 * (F.cross_entropy(logits_ab, target) + F.cross_entropy(logits.t(), target))


def infonce_lower_bound(scores: torch.Tensor) -> torch.Tensor:
    """I(A;B) >= E[s(a_i,b_i)] - E_i[log mean_j exp s(a_i,b_j)]   (scores: B x B critic values)."""
    n = scores.shape[0]
    return scores.diag().mean() - (torch.logsumexp(scores, dim=1) - math.log(n)).mean()


class LogitScale(torch.nn.Module):
    """CLIP learnable temperature (log-parametrised, clamped at 100) or a fixed tau."""

    def __init__(self, tau: float = 0.07, learnable: bool = True, max_scale: float = 100.0):
        super().__init__()
        self.learnable, self.max_scale = learnable, max_scale
        v = torch.tensor(math.log(1.0 / tau))
        if learnable:
            self.log_scale = torch.nn.Parameter(v)
        else:
            self.register_buffer("log_scale", v)

    def forward(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=self.max_scale)
