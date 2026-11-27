"""Mutual-information critics used by FactorCL (Liang et al., NeurIPS 2023).

Separable critic  s(a, b) = g(a)^T h(b) / tau.
    lower bound  I_NCE(A;B)  = mean diag(S) - mean_i logmeanexp_j S_ij          (maximised)
    upper bound  I_CLUB(A;B) = mean diag(S) - mean_ij S_ij                       (minimised)
NCE-CLUB plugs the InfoNCE-optimal critic into CLUB: the critic of an upper bound is
trained separately to *maximise* InfoNCE on detached inputs (`learning_loss`), while
the encoders receive gradients of the CLUB estimate through a parameter-detached copy
of the critic, so minimising the bound never "un-trains" the critic.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .infonce import infonce_lower_bound


class DetachableMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int = 2):
        super().__init__()
        dims = [in_dim] + [hidden] * (layers - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x, detach_params: bool = False):
        for i, l in enumerate(self.layers):
            w, b = (l.weight.detach(), l.bias.detach()) if detach_params else (l.weight, l.bias)
            x = F.linear(x, w, b)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


class SeparableCritic(nn.Module):
    def __init__(self, dim_a: int, dim_b: int, hidden: int = 512, out_dim: int = 128, layers: int = 2,
                 tau: float = 0.1, normalize: bool = True):
        super().__init__()
        self.g = DetachableMLP(dim_a, hidden, out_dim, layers)
        self.h = DetachableMLP(dim_b, hidden, out_dim, layers)
        self.tau, self.normalize = tau, normalize

    def embed_a(self, a, detach_params=False):
        e = self.g(a.float(), detach_params)
        return F.normalize(e, dim=1) if self.normalize else e

    def embed_b(self, b, detach_params=False):
        e = self.h(b.float(), detach_params)
        return F.normalize(e, dim=1) if self.normalize else e

    def scores(self, a, b, detach_params=False):
        return self.embed_a(a, detach_params) @ self.embed_b(b, detach_params).t() / self.tau

    # lower bound (critic trained jointly, maximised)
    def infonce(self, a, b):
        return infonce_lower_bound(self.scores(a, b))

    # upper bound (critic params detached; gradient only to inputs)
    def club(self, a, b):
        s = self.scores(a, b, detach_params=True)
        return s.diag().mean() - s.mean()

    def learning_loss(self, a, b):
        return -infonce_lower_bound(self.scores(a.detach(), b.detach()))
