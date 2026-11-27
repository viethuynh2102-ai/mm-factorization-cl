"""cfg.data -> training dataset, collator, modality kinds and shared info."""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from torch.utils.data import Dataset, Subset

from ..utils import paths
from .collate import Collator
from .datasets import ImageTextCorpus, ImageTextTrain, cifar_classes, load_cifar, load_rewrites
from .synthetic import SyntheticFactor
from .tokenizer import build_tokenizer
from .trifeature import load_trifeature

IMAGE_TEXT = ("flickr30k", "coco_karpathy", "mmimdb")
ZS_PROMPT_WORDS = ["a photo of a", "a picture of a", "an image of a", "car", "plane", "ship", "truck"]


@dataclass
class DataBundle:
    train: Dataset
    collate: Collator
    modalities: Dict[str, str]                    # m1 -> image|vector|text
    info: Dict[str, Any] = field(default_factory=dict)
    tokenizer: Any = None
    source: Any = None                            # object the evaluator reuses (corpus, generator...)


def _subsample(ds: Dataset, n: int, seed: int) -> Dataset:
    if not n or n >= len(ds):
        return ds
    idx = random.Random(seed).sample(range(len(ds)), n)
    return Subset(ds, sorted(idx))


def build_data(cfg) -> DataBundle:
    d = cfg.data
    name = d.name
    seed = cfg.get("seed", 0)
    if name in ("cifar10", "cifar100"):
        ds = load_cifar(name, "train")
        return DataBundle(_subsample(ds, d.get("max_train", 0), seed), Collator(), {"m1": "image"},
                          {"native_size": 32, "num_classes": 10 if name == "cifar10" else 100})
    if name == "synthetic":
        gen = SyntheticFactor(seed=d.get("gen_seed", 0), **d.get("synthetic", {}))
        ds = gen.dataset("train")
        dim = ds.d["m1"].shape[1]
        return DataBundle(_subsample(ds, d.get("max_train", 0), seed), Collator(), {"m1": "vector", "m2": "vector"},
                          {"input_dims": {"m1": dim, "m2": dim}}, source=gen)
    if name == "trifeature":
        tcfg = d.get("trifeature", {})
        ds = load_trifeature("train", **tcfg)
        return DataBundle(_subsample(ds, d.get("max_train", 0), seed), Collator(), {"m1": "image", "m2": "image"},
                          {"native_size": tcfg.get("size", 64)})
    if name in IMAGE_TEXT:
        size = d.get("cache_size", 144)
        corpus = ImageTextCorpus(name, size)
        train_idx = corpus.indices("train")
        if name == "coco_karpathy" and d.get("exclude_val2017", True):
            # COCO 2017 re-splits the 2014 images: drop train images that are in val2017, which is
            # used for SugarCrepe and the val2017 retrieval eval (prevents test leakage)
            meta = os.path.join(paths.prepared_dir("coco_val2017"), "meta.json")
            if os.path.exists(meta):
                with open(meta, encoding="utf-8") as f:
                    banned = set(json.load(f)["image_ids"])
                before = len(train_idx)
                train_idx = [i for i in train_idx if corpus.image_ids[i] not in banned]
                print(f"[data] coco_karpathy: removed {before - len(train_idx)} train images that are in val2017")
            else:
                print("[data] warning: coco_val2017 not prepared - cannot exclude val2017 images from training")
        if d.get("max_train", 0):
            train_idx = sorted(random.Random(seed).sample(train_idx, min(d.max_train, len(train_idx))))
        tcfg = d.get("tokenizer", {})
        extra = list(ZS_PROMPT_WORDS)
        for zs in ("cifar10", "cifar100"):
            if os.path.exists(os.path.join(paths.prepared_dir(zs), "classes.json")):
                extra += cifar_classes(zs)
        vocab_path = os.path.join(paths.prepared_dir(name), f"vocab_{tcfg.get('name', 'word')}_{tcfg.get('min_freq', 2)}.json")
        tok = build_tokenizer(tcfg, (c for j in corpus.indices("train") for c in corpus.captions[j]), vocab_path, extra)
        text_cfg = d.get("text", {})
        ds = ImageTextTrain(corpus, train_idx, text_cfg, load_rewrites(text_cfg.get("rewrite_file")))
        coll = Collator(tok, mixgen=d.get("mixgen"))
        return DataBundle(ds, coll, {"m1": "image", "m2": "text"},
                          {"native_size": size, "vocab_size": tok.vocab_size}, tokenizer=tok, source=corpus)
    raise ValueError(f"unknown data.name {name!r}")
