"""Torch datasets over the prepared caches (CIFAR, Flickr30k, COCO val2017, ARO, SugarCrepe)."""
from __future__ import annotations

import json
import os
import random
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..augment.text import augment_caption, hard_negative
from ..utils import paths


def _need(path: str, hint: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run: python -m mmfcl.data.prepare --datasets {hint}")
    return path


def load_images(path: str) -> np.ndarray:
    return np.load(paths.local_copy(path), mmap_mode="r")


def to_chw(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).permute(2, 0, 1)


# --------------------------------------------------------------------------- CIFAR
class ArrayImageDataset(Dataset):
    """uint8 NHWC array (+ optional labels) -> {'m1': CHW uint8, 'label'}"""

    def __init__(self, images: np.ndarray, labels: Optional[np.ndarray] = None):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        d = {"m1": to_chw(self.images[i]), "index": i}
        if self.labels is not None:
            d["label"] = int(self.labels[i])
        return d


def load_cifar(name: str, split: str, max_items: int = 0) -> ArrayImageDataset:
    root = paths.prepared_dir(name)
    x = load_images(_need(os.path.join(root, f"{split}_x.npy"), name))  # local copy (Drive random reads are slow)
    y = np.load(os.path.join(root, f"{split}_y.npy"))
    if max_items:
        x, y = x[:max_items], y[:max_items]
    return ArrayImageDataset(x, y)


def cifar_classes(name: str) -> List[str]:
    with open(os.path.join(paths.prepared_dir(name), "classes.json"), encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- image-text
class ImageTextCorpus:
    """Prepared Flickr30k / COCO / MM-IMDb cache: images (N,S,S,3) + list of captions per image
    (+ optional `labels` (N,C) for MM-IMDb genres and `image_ids` for COCO)."""

    def __init__(self, name: str, image_size: int):
        root = paths.prepared_dir(name)
        with open(_need(os.path.join(root, "meta.json"), name), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.images = load_images(_need(os.path.join(root, f"images_{image_size}.npy"), name))
        self.captions: List[List[str]] = self.meta["captions"]
        self.filenames: List[str] = self.meta["filenames"]
        split = self.meta.get("split")
        self.split = split if split is not None else ["test"] * len(self.filenames)
        self.image_ids = self.meta.get("image_ids")
        lab = os.path.join(root, "labels.npy")
        self.labels = np.load(lab) if os.path.exists(lab) else None

    def indices(self, split: str) -> List[int]:
        return [i for i, s in enumerate(self.split) if s == split]


class ImageTextTrain(Dataset):
    """One random caption per image per step + text views (+ optional hard negative).

    Returned keys: m1 (uint8 CHW), m2 (str, cross-modal caption), m2_views (list[str]),
    m2_neg (str, only if hard negatives are on), index.
    """

    def __init__(self, corpus: ImageTextCorpus, indices: Sequence[int], text_cfg: dict,
                 rewrites: Optional[dict] = None):
        self.c, self.idx = corpus, list(indices)
        self.cross_mode = text_cfg.get("cross", "none")
        self.view_mode = text_cfg.get("views", "eda")
        self.n_views = text_cfg.get("n_views", 2)
        self.hard_neg = text_cfg.get("hard_negatives", False)
        self.eda_kw = text_cfg.get("eda", {}) or {}
        self.rewrites = rewrites or {}

    def __len__(self):
        return len(self.idx)

    def _aug(self, mode, cap, caps, rng, key):
        kw = self.eda_kw if "eda" in mode else {}
        return augment_caption(mode, cap, caps, rng, rewrites=self.rewrites.get(key), **kw)

    def __getitem__(self, i):
        rng = random  # python RNG is re-seeded per DataLoader worker by torch
        j = self.idx[i]
        caps = self.c.captions[j]
        cap = rng.choice(caps)
        key = self.c.filenames[j]
        cross = self._aug(self.cross_mode, cap, caps, rng, key)
        d = {"m1": to_chw(self.c.images[j]), "m2": cross,
             "m2_views": [self._aug(self.view_mode, cap, caps, rng, key) for _ in range(self.n_views)],
             "index": j}
        if self.hard_neg:
            d["m2_neg"] = hard_negative(cross, rng)
        return d


class RetrievalSet:
    """images[k] for k in idx + flattened captions with caption->image mapping."""

    def __init__(self, corpus: ImageTextCorpus, indices: Sequence[int], max_caps_per_image: int = 5):
        self.images = ArrayImageDataset(corpus.images[np.asarray(indices)] if len(indices) < 10000
                                        else _Subset(corpus.images, indices))
        self.texts, self.txt2img = [], []
        for k, j in enumerate(indices):
            for c in corpus.captions[j][:max_caps_per_image]:
                self.texts.append(c)
                self.txt2img.append(k)
        self.txt2img = np.asarray(self.txt2img)


class _Subset:
    def __init__(self, arr, idx):
        self.arr, self.idx = arr, list(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.arr[self.idx[i]]


class PairChoiceSet:
    """Image + (true caption, false caption) pairs: ARO VG-Relation/Attribution, SugarCrepe."""

    def __init__(self, images, true_caps: List[str], false_caps: List[str], groups: List[str], name: str):
        self.images = ArrayImageDataset(images)
        self.true_caps, self.false_caps, self.groups, self.name = true_caps, false_caps, groups, name

    def __len__(self):
        return len(self.true_caps)


def load_aro(subset: str, image_size: int) -> PairChoiceSet:
    root = paths.prepared_dir("aro")
    imgs = load_images(_need(os.path.join(root, f"{subset}_{image_size}.npy"), "aro"))
    with open(os.path.join(root, f"{subset}_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return PairChoiceSet(imgs, [m["true_caption"] for m in meta], [m["false_caption"] for m in meta],
                         [m["group"] for m in meta], subset)


def load_sugarcrepe(subset: str, coco: ImageTextCorpus) -> PairChoiceSet:
    path = _need(os.path.join(paths.prepared_dir("sugarcrepe"), f"{subset}.json"), "sugarcrepe")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    f2i = {fn: i for i, fn in enumerate(coco.filenames)}
    items = [v for _, v in sorted(data.items(), key=lambda kv: int(kv[0]))]
    items = [v for v in items if v["filename"] in f2i]
    idx = [f2i[v["filename"]] for v in items]
    return PairChoiceSet(_Subset(coco.images, idx), [v["caption"] for v in items],
                         [v["negative_caption"] for v in items], [subset] * len(items), f"sugarcrepe/{subset}")


def load_rewrites(path: Optional[str]) -> Optional[dict]:
    """Optional LaCLIP-style rewrites: json {filename: [rewrite, ...]}."""
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
