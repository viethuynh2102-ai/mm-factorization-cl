"""String-level text augmentation and rule-based hard negatives.

Augmentations (decide what counts as "shared" for the text side):
    none          caption unchanged
    eda           random deletion / swap / masking of words (EDA-style)
    multi_caption another human caption of the same image (free paraphrase, LaCLIP-like)
    rewrite       a pre-computed rewrite (e.g. LLM paraphrases) from data.text.rewrite_file
Hard negatives (NegCLIP-style, cheap rules, no parser):
    swap two content words (order), replace an attribute (color / number / size),
    replace a spatial relation (on <-> under, ...).
"""
from __future__ import annotations

import random
import re
from typing import List, Optional, Sequence

MASK = "<mask>"
STOP = set("a an the of on in at to and with is are while for from by his her their its this that it".split())
COLORS = ["red", "blue", "green", "yellow", "black", "white", "brown", "orange", "pink", "purple", "gray", "grey"]
NUMBERS = ["two", "three", "four", "five", "several", "many", "one"]
SIZES = ["big", "small", "large", "little", "tall", "short", "young", "old"]
RELATIONS = [("on", "under"), ("in front of", "behind"), ("above", "below"), ("inside", "outside"),
             ("left", "right"), ("near", "far from"), ("up", "down")]
_WORD = re.compile(r"[A-Za-z']+|[^\sA-Za-z']")


def tokenize_words(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def eda(text: str, rng: random.Random, p_del=0.1, p_swap=0.1, p_mask=0.1) -> str:
    words = text.split()
    if len(words) < 2:
        return text
    words = [w for w in words if rng.random() > p_del] or [rng.choice(words)]
    for _ in range(max(1, int(p_swap * len(words)))):
        if len(words) > 1 and rng.random() < 0.5:
            i, j = rng.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
    words = [MASK if rng.random() < p_mask else w for w in words]
    return " ".join(words)


def augment_caption(mode: str, caption: str, all_captions: Sequence[str], rng: random.Random,
                    rewrites: Optional[Sequence[str]] = None, **kw) -> str:
    if mode == "none":
        return caption
    if mode == "eda":
        return eda(caption, rng, **kw)
    if mode == "multi_caption":
        others = [c for c in all_captions if c != caption]
        return rng.choice(others) if others else caption
    if mode == "rewrite":
        return rng.choice(list(rewrites)) if rewrites else caption
    if mode == "multi_caption+eda":
        return eda(augment_caption("multi_caption", caption, all_captions, rng), rng, **kw)
    raise ValueError(f"unknown text augmentation {mode!r}")


def _replace_from(words: List[str], vocab: List[str], rng) -> Optional[List[str]]:
    idx = [i for i, w in enumerate(words) if w.lower() in vocab]
    if not idx:
        return None
    i = rng.choice(idx)
    words = list(words)
    words[i] = rng.choice([v for v in vocab if v != words[i].lower()])
    return words


def hard_negative(caption: str, rng: random.Random) -> str:
    words = caption.split()
    strategies = ["relation", "attribute", "swap"]
    rng.shuffle(strategies)
    low = " " + caption.lower() + " "
    for s in strategies:
        if s == "relation":
            for a, b in RELATIONS:
                for x, y in ((a, b), (b, a)):
                    if f" {x} " in low:
                        return low.replace(f" {x} ", f" {y} ", 1).strip()
        elif s == "attribute":
            for vocab in (COLORS, NUMBERS, SIZES):
                out = _replace_from(words, vocab, rng)
                if out is not None:
                    return " ".join(out)
        elif s == "swap":
            content = [i for i, w in enumerate(words) if w.lower().strip(".,") not in STOP and len(w) > 2]
            if len(content) >= 2:
                i, j = rng.sample(content, 2)
                out = list(words)
                out[i], out[j] = out[j], out[i]
                if out != words:
                    return " ".join(out)
    out = list(words)
    rng.shuffle(out)
    return " ".join(out)
