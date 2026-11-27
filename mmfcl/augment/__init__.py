"""Augmentation presets and the `Augmenter` that methods query for views.

Config (per modality, per *branch*):
    augment:
      m1: {cross: light, self: simclr, unique: unique, fused: simclr}
      m2: {cross: light, ...}                 # for text: handled in the dataset (data.text.*)
    a value is a preset name or {preset: simclr, blur_p: 0.0, ...overrides}

Branches used by methods
    cross   view fed to the cross-modal (CLIP) term
    self    views for intra-modal SimCLR terms
    unique  FactorCL x' ("unique augmentation": flip + color, no crop)
    fused   views for CoMM's multimodal augmentations
"""
from __future__ import annotations

from typing import Dict, List

from .gpu import GPUImageAugment, VectorAugment

IMAGE_PRESETS = {
    "none":      dict(crop_scale=(1.0, 1.0), flip_p=0.0, jitter_p=0.0, gray_p=0.0, blur_p=0.0),
    "flip":      dict(crop_scale=(1.0, 1.0), flip_p=0.5, jitter_p=0.0, gray_p=0.0, blur_p=0.0),
    "light":     dict(crop_scale=(0.5, 1.0), flip_p=0.5, jitter_p=0.0, gray_p=0.0, blur_p=0.0),
    "crop":      dict(crop_scale=(0.08, 1.0), flip_p=0.5, jitter_p=0.0, gray_p=0.0, blur_p=0.0),
    "unique":    dict(crop_scale=(1.0, 1.0), flip_p=0.5, jitter_p=0.8, gray_p=0.2, blur_p=0.0),
    "simclr":    dict(crop_scale=(0.08, 1.0), flip_p=0.5, jitter_p=0.8, brightness=0.4, contrast=0.4,
                      saturation=0.4, hue=0.1, gray_p=0.2, blur_p=0.5),
    # SimCLR CIFAR recipe: no blur, stronger jitter
    "simclr_cifar": dict(crop_scale=(0.08, 1.0), flip_p=0.5, jitter_p=0.8, brightness=0.4, contrast=0.4,
                         saturation=0.4, hue=0.1, gray_p=0.2, blur_p=0.0),
    # same as simclr but without colour change (keeps colour attributes the caption may mention)
    "simclr_nocolor": dict(crop_scale=(0.08, 1.0), flip_p=0.5, jitter_p=0.0, gray_p=0.0, blur_p=0.5),
}
VECTOR_PRESETS = {
    "none": dict(sigma=0.0, drop_p=0.0),
    "light": dict(sigma=0.05, drop_p=0.0),
    "noise": dict(sigma=0.1, drop_p=0.1),
    "strong": dict(sigma=0.3, drop_p=0.3),
}
DEFAULT_BRANCHES = {"cross": "light", "self": "simclr", "unique": "unique", "fused": "simclr"}


def _resolve(spec, presets):
    if isinstance(spec, str):
        return dict(presets[spec])
    spec = dict(spec)
    base = dict(presets[spec.pop("preset", "none")])
    base.update(spec)
    return base


class Augmenter:
    def __init__(self, modalities: Dict[str, str], aug_cfg: dict, image_size: int = 32):
        self.modalities = modalities
        self.pipes: Dict[str, Dict[str, object]] = {}
        self.eval_pipes: Dict[str, object] = {}
        aug_cfg = aug_cfg or {}
        for m, kind in modalities.items():
            branches = dict(DEFAULT_BRANCHES)
            if kind == "vector":
                branches = {k: "noise" for k in branches}
                branches["cross"] = "light"
                branches["unique"] = "light"
            branches.update(aug_cfg.get(m, {}) or {})
            if kind == "image":
                self.pipes[m] = {b: GPUImageAugment(image_size, **_resolve(s, IMAGE_PRESETS)) for b, s in branches.items()}
                self.eval_pipes[m] = GPUImageAugment(image_size, **IMAGE_PRESETS["none"])
            elif kind == "vector":
                self.pipes[m] = {b: VectorAugment(**_resolve(s, VECTOR_PRESETS)) for b, s in branches.items()}
                self.eval_pipes[m] = VectorAugment(**VECTOR_PRESETS["none"])

    def views(self, batch: dict, m: str, branch: str, n: int = 1) -> List:
        kind = self.modalities[m]
        if kind == "text":
            # text views are produced in the dataset (string-level) and tokenized in collate
            if branch == "cross" and n == 1:
                return [batch[m]]
            views = batch.get(f"{m}_views")
            if views is None or len(views) < n:
                raise ValueError(f"need {n} text views for {m}; set data.text.n_views >= {n}")
            return list(views[:n])
        pipe = self.pipes[m][branch]
        return [pipe(batch[m]) for _ in range(n)]

    def eval(self, m: str, x):
        kind = self.modalities[m]
        if kind == "text":
            return x
        return self.eval_pipes[m].eval(x) if kind == "image" else x
