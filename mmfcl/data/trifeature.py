"""Bimodal Trifeature (procedural re-implementation of the CoMM benchmark design).

Each modality is an image with (shape, texture, color) drawn from 10 x 10 x 10 options.
For a pair (x1, x2):
    shape      identical in x1 and x2               -> redundancy R   (probe: shape)
    texture_i  independent per modality              -> uniqueness U_i (probe: texture1 / texture2)
    synergy    syn ~ Bern(0.5); if syn: color2 = M[texture1] (fixed random map), else color2 != M[texture1]
               -> the label `syn` is only predictable from texture1 AND color2 jointly (S).
Optional `shortcut_bits` draws the same random k-bit code (k small squares) in both
images: an easy shared feature used to test feature suppression (limitation L3).
Images are generated once and cached as .npz under <data_root>/prepared/trifeature/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils import paths

COLORS = np.array([
    [230, 25, 25], [40, 180, 60], [30, 80, 230], [240, 220, 30], [220, 40, 220],
    [40, 220, 220], [250, 140, 20], [130, 40, 200], [245, 245, 245], [140, 90, 40]], dtype=np.float32)


def _polygon(name: str):
    def reg(k, rot=-math.pi / 2):
        return [(math.cos(rot + 2 * math.pi * i / k), math.sin(rot + 2 * math.pi * i / k)) for i in range(k)]
    if name == "circle":
        return reg(48)
    if name == "triangle":
        return reg(3)
    if name == "square":
        return [(-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8)]
    if name == "pentagon":
        return reg(5)
    if name == "hexagon":
        return reg(6, 0)
    if name == "star":
        pts = []
        for i in range(10):
            r = 1.0 if i % 2 == 0 else 0.42
            a = -math.pi / 2 + math.pi * i / 5
            pts.append((r * math.cos(a), r * math.sin(a)))
        return pts
    if name == "cross":
        a, b = 0.3, 0.95
        return [(-a, -b), (a, -b), (a, -a), (b, -a), (b, a), (a, a), (a, b), (-a, b), (-a, a), (-b, a), (-b, -a), (-a, -a)]
    if name == "diamond":
        return [(0, -1), (0.6, 0), (0, 1), (-0.6, 0)]
    if name == "ellipse":
        return [(math.cos(2 * math.pi * i / 48), 0.5 * math.sin(2 * math.pi * i / 48)) for i in range(48)]
    if name == "arrow":
        return [(-0.9, -0.3), (0.2, -0.3), (0.2, -0.75), (0.95, 0), (0.2, 0.75), (0.2, 0.3), (-0.9, 0.3)]
    raise ValueError(name)


SHAPES = ["circle", "triangle", "square", "pentagon", "hexagon", "star", "cross", "diamond", "ellipse", "arrow"]
TEXTURES = ["solid", "hstripes", "vstripes", "diagonal", "checker", "dots", "grid", "rings", "waves", "noise"]


def _texture(name: str, size: int, rng) -> np.ndarray:
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size
    f = 6.0
    ph = rng.uniform(0, 1)
    if name == "solid":
        t = np.ones_like(u)
    elif name == "hstripes":
        t = (np.sin(2 * np.pi * (f * v + ph)) > 0).astype(np.float32)
    elif name == "vstripes":
        t = (np.sin(2 * np.pi * (f * u + ph)) > 0).astype(np.float32)
    elif name == "diagonal":
        t = (np.sin(2 * np.pi * (f * (u + v) / 1.4 + ph)) > 0).astype(np.float32)
    elif name == "checker":
        t = ((np.floor(f * u + ph) + np.floor(f * v + ph)) % 2).astype(np.float32)
    elif name == "dots":
        cu, cv = (f * u + ph) % 1 - 0.5, (f * v + ph) % 1 - 0.5
        t = (cu ** 2 + cv ** 2 < 0.09).astype(np.float32)
    elif name == "grid":
        cu, cv = (f * u + ph) % 1, (f * v + ph) % 1
        t = ((cu < 0.25) | (cv < 0.25)).astype(np.float32)
    elif name == "rings":
        r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
        t = (np.sin(2 * np.pi * (2 * f * r + ph)) > 0).astype(np.float32)
    elif name == "waves":
        t = (np.sin(2 * np.pi * (f * v + 0.15 * np.sin(2 * np.pi * (2 * u + ph)) * 3)) > 0).astype(np.float32)
    elif name == "noise":
        k = max(2, size // 8)
        t = rng.integers(0, 2, (k, k)).astype(np.float32)
        t = np.kron(t, np.ones((size // k + 1, size // k + 1)))[:size, :size].astype(np.float32)
    else:
        raise ValueError(name)
    return 0.3 + 0.7 * t


def render(shape: int, texture: int, color: int, size: int, rng, code=None) -> np.ndarray:
    from PIL import Image, ImageDraw

    scale = rng.uniform(0.32, 0.45) * size
    cx = size / 2 + rng.uniform(-0.1, 0.1) * size
    cy = size / 2 + rng.uniform(-0.1, 0.1) * size
    pts = [(cx + scale * x, cy + scale * y) for x, y in _polygon(SHAPES[shape])]
    mask_img = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask_img).polygon(pts, fill=255)
    mask = np.asarray(mask_img, dtype=np.float32)[..., None] / 255.0
    tex = _texture(TEXTURES[texture], size, rng)[..., None]
    img = mask * tex * COLORS[color][None, None, :]
    if code is not None:  # shortcut: k-bit code as small squares on the top row
        b = max(2, size // 16)
        for j, bit in enumerate(code):
            img[1:1 + b, 1 + j * (b + 1): 1 + j * (b + 1) + b] = 255.0 if bit else 90.0
    return np.clip(img, 0, 255).astype(np.uint8)


def generate(n: int, size: int, seed: int, shortcut_bits: int = 0, mapping_seed: int = 1234):
    rng = np.random.default_rng(seed)
    mapping = np.random.default_rng(mapping_seed).permutation(10)  # texture1 -> color2
    shape = rng.integers(0, 10, n)
    tex1, tex2 = rng.integers(0, 10, n), rng.integers(0, 10, n)
    col1 = rng.integers(0, 10, n)
    syn = rng.integers(0, 2, n)
    col2 = np.empty(n, dtype=np.int64)
    for i in range(n):
        if syn[i]:
            col2[i] = mapping[tex1[i]]
        else:
            col2[i] = rng.choice([c for c in range(10) if c != mapping[tex1[i]]])
    x1 = np.zeros((n, size, size, 3), np.uint8)
    x2 = np.zeros((n, size, size, 3), np.uint8)
    for i in range(n):
        code = rng.integers(0, 2, shortcut_bits) if shortcut_bits else None
        x1[i] = render(shape[i], tex1[i], col1[i], size, rng, code)
        x2[i] = render(shape[i], tex2[i], col2[i], size, rng, code)
    labels = dict(shape=shape, texture1=tex1, texture2=tex2, color1=col1, color2=col2, syn=syn)
    return x1, x2, {k: v.astype(np.int64) for k, v in labels.items()}


def load_trifeature(split: str, n_train=10000, n_test=4096, size=64, seed=0, shortcut_bits=0, **_):
    key = json.dumps(dict(n_train=n_train, n_test=n_test, size=size, seed=seed, sc=shortcut_bits), sort_keys=True)
    tag = hashlib.md5(key.encode()).hexdigest()[:8]
    path = os.path.join(paths.prepared_dir("trifeature"), f"{split}_{tag}.npz")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = n_train if split == "train" else n_test
        s = seed * 2 + (0 if split == "train" else 1)
        print(f"[trifeature] generating {split} ({n} pairs, {size}px) -> {path}")
        x1, x2, labels = generate(n, size, s, shortcut_bits)
        np.savez(path, x1=x1, x2=x2, **labels)
    d = np.load(path)
    labels = {k: d[k] for k in ("shape", "texture1", "texture2", "color1", "color2", "syn")}
    return TrifeatureDataset(d["x1"], d["x2"], labels)


class TrifeatureDataset(Dataset):
    def __init__(self, x1, x2, labels):
        self.x1, self.x2, self.labels = x1, x2, labels

    def __len__(self):
        return len(self.x1)

    def __getitem__(self, i):
        return {"m1": torch.from_numpy(self.x1[i]).permute(2, 0, 1),
                "m2": torch.from_numpy(self.x2[i]).permute(2, 0, 1),
                "label": {k: int(v[i]) for k, v in self.labels.items()}, "index": i}
