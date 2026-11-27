"""Retrieval, geometry (modality gap, alignment/uniformity, effective rank) and pairwise choice."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def retrieval_metrics(img: torch.Tensor, txt: torch.Tensor, txt2img: np.ndarray, ks=(1, 5, 10)) -> dict:
    img, txt = F.normalize(img.float(), dim=1), F.normalize(txt.float(), dim=1)
    t2i = torch.as_tensor(txt2img)
    sim = txt @ img.t()  # (T, I)
    # text -> image
    ranks_t = (sim > sim[torch.arange(len(t2i)), t2i].unsqueeze(1)).sum(1)
    # image -> text: rank of its best-scoring ground-truth caption
    pos_sim = sim[torch.arange(len(t2i)), t2i]
    best = torch.full((img.shape[0],), float("-inf")).scatter_reduce(0, t2i, pos_sim, reduce="amax")
    ranks_i = (sim.t() > best.unsqueeze(1)).sum(1)
    out = {}
    for k in ks:
        out[f"t2i_R@{k}"] = (ranks_t < k).float().mean().item() * 100
        out[f"i2t_R@{k}"] = (ranks_i < k).float().mean().item() * 100
    out["rsum"] = sum(v for kk, v in out.items() if "R@" in kk)
    return out


@torch.no_grad()
def modality_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    """||mean(a) - mean(b)|| of L2-normalised embeddings (Liang et al., 2022)."""
    a, b = F.normalize(a.float(), dim=1), F.normalize(b.float(), dim=1)
    return (a.mean(0) - b.mean(0)).norm().item()


@torch.no_grad()
def alignment(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = F.normalize(a.float(), dim=1), F.normalize(b.float(), dim=1)
    return (a - b).pow(2).sum(1).mean().item()


@torch.no_grad()
def uniformity(x: torch.Tensor, t: float = 2.0, max_n: int = 4096) -> float:
    x = F.normalize(x.float()[:max_n], dim=1)
    d = torch.pdist(x).pow(2)
    return d.mul(-t).exp().mean().log().item()


@torch.no_grad()
def spectrum(x: torch.Tensor) -> np.ndarray:
    x = x.float()
    x = x - x.mean(0)
    s = torch.linalg.svdvals(x / max(1, x.shape[0] - 1) ** 0.5)
    return s.cpu().numpy()


def effective_rank(sv: np.ndarray) -> float:
    """exp(entropy of normalised singular values) (Roy & Vetterli 2007) - dimensional collapse."""
    p = sv / (sv.sum() + 1e-12)
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


@torch.no_grad()
def choice_accuracy(img: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor) -> tuple:
    """Fraction where s(img, pos) > s(img, neg); also the image-blind variant using the mean image."""
    img, pos, neg = (F.normalize(t.float(), dim=1) for t in (img, pos, neg))
    acc = ((img * pos).sum(1) > (img * neg).sum(1)).float()
    mu = F.normalize(img.mean(0, keepdim=True), dim=1)
    blind = ((mu * pos).sum(1) > (mu * neg).sum(1)).float()
    return acc, blind
