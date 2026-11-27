"""Batch collation: stacks tensors, tokenizes text keys, optional MixGen."""
from __future__ import annotations

import random
from typing import Optional

import torch


def _stack(values):
    v0 = values[0]
    if torch.is_tensor(v0):
        return torch.stack(values)
    if isinstance(v0, (int, float)):
        return torch.tensor(values)
    if isinstance(v0, dict):
        return {k: _stack([v[k] for v in values]) for k in v0}
    if isinstance(v0, str):
        return list(values)
    if isinstance(v0, (list, tuple)):  # list of views -> list over views of batched values
        return [_stack([v[i] for v in values]) for i in range(len(v0))]
    raise TypeError(type(v0))


class Collator:
    """`text_keys`: keys whose (lists of) strings are tokenized with `tokenizer`."""

    def __init__(self, tokenizer=None, text_keys=("m2", "m2_views", "m2_neg"), mixgen: Optional[dict] = None):
        self.tok = tokenizer
        self.text_keys = set(text_keys)
        self.mixgen = mixgen if mixgen and mixgen.get("enabled") else None

    def _mixgen(self, out):
        # MixGen (Hao et al. 2022): image interpolation + caption concatenation for a fraction of the batch
        b = out["m1"].shape[0]
        k = int(b * self.mixgen.get("ratio", 0.25))
        if k == 0 or b < 2 * k:
            return
        lam = self.mixgen.get("lam", 0.5)
        img = out["m1"].float()
        img[:k] = lam * img[:k] + (1 - lam) * img[k:2 * k]
        out["m1"] = img.round().clamp(0, 255).to(torch.uint8)
        caps = out["m2"]
        out["m2"] = [caps[i] + " " + caps[i + k] if i < k else caps[i] for i in range(b)]

    def __call__(self, items):
        out = {k: _stack([it[k] for it in items]) for k in items[0]}
        if self.mixgen is not None and "m1" in out and isinstance(out.get("m2"), list):
            self._mixgen(out)
        if self.tok is not None:
            for k in list(out):
                if k not in self.text_keys:
                    continue
                v = out[k]
                if isinstance(v, list) and v and isinstance(v[0], str):
                    out[k] = self.tok(v)
                elif isinstance(v, list) and v and isinstance(v[0], list):
                    out[k] = [self.tok(x) for x in v]
        return out


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    import numpy as np

    np.random.seed(s)
