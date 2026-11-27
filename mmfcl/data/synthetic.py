"""FactorCL-style synthetic bimodal data with controllable shared / unique information.

Latent blocks (all ~ N(0, I)):
    w_s    shared, task-relevant         -> in x1 and x2
    w_irr  shared, task-irrelevant       -> in x1 and x2 (I(X1;X2|Y) term of FactorCL)
    w_1    unique to modality 1
    w_2    unique to modality 2
    n_1/2  private nuisance (not in label)
    x_i = T_i([w_s, w_irr, w_i, n_i]) + eps,   T_i a fixed random 2-layer tanh MLP
    y   = 1[ a_s <v_s,w_s> + a_1 <v_1,w_1> + a_2 <v_2,w_2> > 0 ]
The label weights (a_s, a_1, a_2) set how much of I(X1,X2;Y) is redundancy vs uniqueness.
Ground-truth latents are kept so probes can measure how much of each block a
representation retains (R^2 of a linear read-out).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

PRESETS = {
    "balanced": {"shared": 1.0, "u1": 1.0, "u2": 1.0},
    "redundant": {"shared": 1.0, "u1": 0.15, "u2": 0.15},   # multi-view redundancy holds
    "unique": {"shared": 0.15, "u1": 1.0, "u2": 1.0},       # redundancy assumption violated
}


def _random_mlp(rng, d_in, d_hidden, d_out):
    w1 = rng.normal(0, 1 / np.sqrt(d_in), (d_in, d_hidden))
    w2 = rng.normal(0, 1 / np.sqrt(d_hidden), (d_hidden, d_out))
    return lambda z: np.tanh(z @ w1) @ w2


class SyntheticFactor:
    def __init__(self, n_train=20000, n_test=5000, d_shared=10, d_irr=10, d_unique=10, d_noise=5,
                 dim_x=100, noise=0.1, label="balanced", label_weights: Dict[str, float] = None,
                 seed=0, **_):
        rng = np.random.default_rng(seed)
        self.dims = dict(shared=d_shared, irr=d_irr, u1=d_unique, u2=d_unique)
        lw = dict(PRESETS[label]) if label_weights is None else dict(label_weights)
        n = n_train + n_test
        z = {k: rng.normal(size=(n, d)).astype(np.float32) for k, d in self.dims.items()}
        n1, n2 = rng.normal(size=(n, d_noise)), rng.normal(size=(n, d_noise))
        d_in = d_shared + d_irr + d_unique + d_noise
        t1, t2 = _random_mlp(rng, d_in, 4 * dim_x, dim_x), _random_mlp(rng, d_in, 4 * dim_x, dim_x)
        x1 = t1(np.concatenate([z["shared"], z["irr"], z["u1"], n1], 1))
        x2 = t2(np.concatenate([z["shared"], z["irr"], z["u2"], n2], 1))
        x1 += noise * rng.normal(size=x1.shape)
        x2 += noise * rng.normal(size=x2.shape)
        x1 = (x1 - x1[:n_train].mean(0)) / (x1[:n_train].std(0) + 1e-6)
        x2 = (x2 - x2[:n_train].mean(0)) / (x2[:n_train].std(0) + 1e-6)
        score = np.zeros(n)
        for key, name in (("shared", "shared"), ("u1", "u1"), ("u2", "u2")):
            v = rng.normal(size=self.dims[name])
            score += lw[key] * (z[name] @ v) / np.linalg.norm(v)
        y = (score > np.median(score[:n_train])).astype(np.int64)
        self.label_weights = lw
        self.split = {}
        for s, sl in (("train", slice(0, n_train)), ("test", slice(n_train, n))):
            self.split[s] = dict(m1=x1[sl].astype(np.float32), m2=x2[sl].astype(np.float32), y=y[sl],
                                 latents={k: v[sl] for k, v in z.items()})

    def dataset(self, split: str) -> "SyntheticDataset":
        return SyntheticDataset(self.split[split])


class SyntheticDataset(Dataset):
    def __init__(self, d):
        self.d = d

    def __len__(self):
        return len(self.d["y"])

    def __getitem__(self, i):
        return {"m1": torch.from_numpy(self.d["m1"][i]), "m2": torch.from_numpy(self.d["m2"][i]),
                "label": int(self.d["y"][i]), "index": i}
