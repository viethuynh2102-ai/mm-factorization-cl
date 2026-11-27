"""Statistical dependence measures / penalties between representation blocks."""
from __future__ import annotations

import torch


def _center(k: torch.Tensor) -> torch.Tensor:
    n = k.shape[0]
    h = torch.eye(n, device=k.device) - 1.0 / n
    return h @ k @ h


def _rbf(x: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
    d = torch.cdist(x, x) ** 2
    if sigma is None:
        sigma2 = d.detach()[d.detach() > 0].median().clamp(min=1e-6) if (d > 0).any() else torch.tensor(1.0, device=x.device)
    else:
        sigma2 = torch.tensor(sigma ** 2, device=x.device)
    return torch.exp(-d / (2 * sigma2))


def hsic(x: torch.Tensor, y: torch.Tensor, kernel: str = "rbf") -> torch.Tensor:
    """Biased HSIC estimator (Gretton et al. 2005). ~0 iff independent (characteristic kernel)."""
    x, y = x.float(), y.float()
    n = x.shape[0]
    if kernel == "linear":
        kx, ky = x @ x.t(), y @ y.t()
    else:
        kx, ky = _rbf(x), _rbf(y)
    return (_center(kx) * ky).sum() / (n - 1) ** 2


def normalized_hsic(x, y, kernel: str = "rbf") -> torch.Tensor:
    return hsic(x, y, kernel) / (hsic(x, x, kernel).sqrt() * hsic(y, y, kernel).sqrt() + 1e-8)


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x.float() - x.float().mean(0)
    y = y.float() - y.float().mean(0)
    xy = (x.t() @ y).norm() ** 2
    return xy / ((x.t() @ x).norm() * (y.t() @ y).norm() + 1e-8)


def cross_correlation(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    z1 = (z1.float() - z1.float().mean(0)) / (z1.float().std(0) + 1e-5)
    z2 = (z2.float() - z2.float().mean(0)) / (z2.float().std(0) + 1e-5)
    return z1.t() @ z2 / z1.shape[0]


def barlow_terms(c: torch.Tensor, target_diag: float, lambd: float) -> torch.Tensor:
    """sum_i (c_ii - target)^2 + lambd * sum_{i!=j} c_ij^2  (Barlow Twins / DeCUR)."""
    on = (torch.diagonal(c) - target_diag).pow(2).sum()
    off = (c - torch.diag(torch.diagonal(c))).pow(2).sum()
    return on + lambd * off
