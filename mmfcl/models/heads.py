from __future__ import annotations

import torch.nn as nn


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int = 2, bn: bool = True, last_bn: bool = False) -> nn.Module:
    """SimCLR-style projection head. layers=1 -> linear projection (CLIP)."""
    if layers <= 1:
        return nn.Linear(in_dim, out_dim, bias=False)
    mods, d = [], in_dim
    for _ in range(layers - 1):
        mods.append(nn.Linear(d, hidden, bias=not bn))
        if bn:
            mods.append(nn.BatchNorm1d(hidden))
        mods.append(nn.ReLU(inplace=True))
        d = hidden
    mods.append(nn.Linear(d, out_dim, bias=not last_bn))
    if last_bn:
        mods.append(nn.BatchNorm1d(out_dim, affine=False))
    return nn.Sequential(*mods)


def head_from_cfg(in_dim: int, cfg: dict, default_out: int = 128, default_layers: int = 2) -> nn.Module:
    cfg = cfg or {}
    return mlp(in_dim, cfg.get("hidden", 2048), cfg.get("out_dim", default_out), cfg.get("layers", default_layers),
               cfg.get("bn", True), cfg.get("last_bn", False))
