"""Common interface for all methods.

Training:   loss, logs = method.training_step(batch)        (batch already on device)
Evaluation (inputs already passed through augmenter.eval):
    method.encode(m, x)          backbone feature (B, D)             -> linear probe / kNN
    method.embed(m, x)           joint image-text space or None       -> zero-shot / retrieval / ARO
    method.pair_features(xs)     dict name -> (B, D) for multimodal probes (R/U/S, synthetic latents)
    method.factor_blocks(xs)     dict name -> (shared, unique) for independence diagnostics
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import build_encoder


class BaseMethod(nn.Module):
    requires_pairs = True

    def __init__(self, cfg, modalities: Dict[str, str], info: dict, augmenter):
        super().__init__()
        self.full_cfg = cfg
        self.mcfg = cfg.get("method", {})
        self.kinds = dict(modalities)
        self.mods: List[str] = list(modalities)
        if self.requires_pairs and len(self.mods) < 2:
            raise ValueError(f"{type(self).__name__} needs two modalities, data has {self.mods}")
        self.aug = augmenter
        enc_cfg = cfg.get("model", {}).get("encoders", {})
        self.encoders = nn.ModuleDict({m: build_encoder(enc_cfg.get(m), k, info, m) for m, k in modalities.items()})

    # ------------------------------------------------------------------ helpers
    def out_dim(self, m: str) -> int:
        return self.encoders[m].out_dim

    def encode_views(self, m: str, views: list) -> list:
        """Encode several views; image/vector views share one forward pass (shared BN statistics)."""
        if torch.is_tensor(views[0]):
            h = self.encoders[m](torch.cat(views))
            return list(h.chunk(len(views)))
        return [self.encoders[m](v) for v in views]

    def views(self, batch, m, branch, n=1):
        return self.aug.views(batch, m, branch, n)

    # ------------------------------------------------------------------ API
    def training_step(self, batch) -> tuple:
        raise NotImplementedError

    def encode(self, m: str, x) -> torch.Tensor:
        return self.encoders[m](x)

    def embed(self, m: str, x) -> Optional[torch.Tensor]:
        return None

    def pair_features(self, xs: Dict[str, object]) -> Dict[str, torch.Tensor]:
        return {"backbone": torch.cat([self.encode(m, xs[m]) for m in self.mods], 1)}

    def factor_blocks(self, xs) -> Dict[str, tuple]:
        return {}

    def extra_logs(self) -> Dict[str, float]:
        return {}


def normalize(x):
    return F.normalize(x.float(), dim=1)
