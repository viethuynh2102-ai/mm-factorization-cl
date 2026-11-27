"""Tokenizers for the from-scratch text encoder.

`word` (default): lower-cased word-level vocabulary built from the training captions
(no download, fully reproducible).  `bert`: HuggingFace `bert-base-uncased` WordPiece.
Both return {"input_ids": LongTensor[B,L], "attention_mask": LongTensor[B,L]} with a
<cls> token at position 0 (used for pooling).
"""
from __future__ import annotations

import collections
import json
import os
from typing import Iterable, List, Sequence

import torch

from ..augment.text import MASK, tokenize_words

SPECIALS = ["<pad>", "<unk>", "<cls>", "<eos>", MASK]


class WordTokenizer:
    pad_id, unk_id, cls_id, eos_id, mask_id = 0, 1, 2, 3, 4

    def __init__(self, vocab: List[str], max_len: int = 48):
        self.itos = list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.max_len = max_len

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: Iterable[str], min_freq: int = 2, extra: Sequence[str] = (), max_len: int = 48):
        cnt = collections.Counter()
        for t in texts:
            cnt.update(tokenize_words(t))
        vocab = list(SPECIALS) + sorted(w for w, c in cnt.items() if c >= min_freq and w not in SPECIALS)
        for e in extra:
            for w in tokenize_words(e):
                if w not in vocab:
                    vocab.append(w)
        return cls(vocab, max_len)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.itos, "max_len": self.max_len}, f)

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["vocab"], d["max_len"])

    def encode_one(self, text: str) -> List[int]:
        text = text.replace(MASK, " maskplaceholder ")
        ids = [self.cls_id]
        for w in tokenize_words(text):
            ids.append(self.mask_id if w == "maskplaceholder" else self.stoi.get(w, self.unk_id))
        ids = ids[: self.max_len - 1] + [self.eos_id]
        return ids

    def __call__(self, texts: Sequence[str]) -> dict:
        seqs = [self.encode_one(t) for t in texts]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad_id, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
        return {"input_ids": ids, "attention_mask": (ids != self.pad_id).long()}


class HFTokenizer:
    def __init__(self, name: str = "bert-base-uncased", max_len: int = 48):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.max_len = max_len

    @property
    def vocab_size(self) -> int:
        return self.tok.vocab_size

    def __call__(self, texts: Sequence[str]) -> dict:
        texts = [t.replace(MASK, self.tok.mask_token) for t in texts]
        out = self.tok(list(texts), padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        return {"input_ids": out["input_ids"], "attention_mask": out["attention_mask"]}


def build_tokenizer(cfg, train_texts: Iterable[str], cache_path: str, extra: Sequence[str] = ()):
    name = cfg.get("name", "word")
    max_len = cfg.get("max_len", 48)
    if name == "bert":
        return HFTokenizer(cfg.get("hf_name", "bert-base-uncased"), max_len)
    if os.path.exists(cache_path):
        return WordTokenizer.load(cache_path)
    tok = WordTokenizer.build(train_texts, cfg.get("min_freq", 2), extra, max_len)
    tok.save(cache_path)
    return tok
