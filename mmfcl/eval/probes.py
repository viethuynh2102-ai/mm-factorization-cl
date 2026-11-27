"""Frozen-feature read-outs: logistic-regression probe, weighted kNN, ridge R^2."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def _standardize(xtr, xte):
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    return (xtr - mu) / sd, (xte - mu) / sd


def _fit_logreg(x, y, n_cls, wd, epochs, lr, bs, device):
    clf = torch.nn.Linear(x.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            loss = F.cross_entropy(clf(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return clf


@torch.no_grad()
def _acc(clf, x, y):
    return (clf(x).argmax(1) == y).float().mean().item()


def linear_probe(xtr, ytr, xte, yte, device, epochs: int = 100, lr: float = 1e-3, bs: int = 1024,
                 wds: Sequence[float] = (0.0, 1e-4, 1e-2), val_frac: float = 0.1, seed: int = 0) -> float:
    """Top-1 accuracy of a linear classifier; weight decay picked on a held-out train split."""
    g = torch.Generator().manual_seed(seed)
    xtr, xte = _standardize(xtr.float(), xte.float())
    xtr, ytr, xte, yte = xtr.to(device), ytr.to(device).long(), xte.to(device), yte.to(device).long()
    n_cls = int(max(ytr.max(), yte.max()).item()) + 1
    if len(wds) > 1:
        perm = torch.randperm(xtr.shape[0], generator=g).to(device)
        nv = max(1, int(val_frac * xtr.shape[0]))
        vi, ti = perm[:nv], perm[nv:]
        best = max(wds, key=lambda wd: _acc(_fit_logreg(xtr[ti], ytr[ti], n_cls, wd, max(10, epochs // 2), lr, bs, device),
                                            xtr[vi], ytr[vi]))
    else:
        best = wds[0]
    clf = _fit_logreg(xtr, ytr, n_cls, best, epochs, lr, bs, device)
    return _acc(clf, xte, yte)


@torch.no_grad()
def knn_accuracy(xtr, ytr, xte, yte, device, k: int = 200, t: float = 0.1, chunk: int = 1024) -> float:
    xtr = F.normalize(xtr.float(), dim=1).to(device)
    xte = F.normalize(xte.float(), dim=1).to(device)
    ytr, yte = ytr.to(device).long(), yte.to(device).long()
    n_cls = int(max(ytr.max(), yte.max()).item()) + 1
    k = min(k, xtr.shape[0])
    correct = 0
    for s in range(0, xte.shape[0], chunk):
        sim = xte[s:s + chunk] @ xtr.t()
        w, idx = sim.topk(k, dim=1)
        w = (w / t).exp()
        votes = torch.zeros(sim.shape[0], n_cls, device=device).scatter_add_(1, ytr[idx], w)
        correct += (votes.argmax(1) == yte[s:s + chunk]).sum().item()
    return correct / xte.shape[0]


@torch.no_grad()
def ridge_r2(xtr, ytr, xte, yte, lam: float = 1e-2) -> float:
    """Mean R^2 over target dims of a closed-form ridge regression (targets: ground-truth latents)."""
    xtr, xte = _standardize(xtr.double(), xte.double())
    ytr, yte = ytr.double(), yte.double()
    ym = ytr.mean(0, keepdim=True)
    xtr1 = torch.cat([xtr, torch.ones(xtr.shape[0], 1, dtype=xtr.dtype)], 1)
    xte1 = torch.cat([xte, torch.ones(xte.shape[0], 1, dtype=xte.dtype)], 1)
    reg = lam * xtr.shape[0] * torch.eye(xtr1.shape[1], dtype=xtr.dtype)
    reg[-1, -1] = 0
    w = torch.linalg.solve(xtr1.t() @ xtr1 + reg, xtr1.t() @ (ytr - ym))
    pred = xte1 @ w + ym
    ss_res = ((yte - pred) ** 2).sum(0)
    ss_tot = ((yte - yte.mean(0)) ** 2).sum(0) + 1e-12
    return float((1 - ss_res / ss_tot).clamp(min=0).mean())
