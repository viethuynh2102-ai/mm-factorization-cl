from __future__ import annotations

import json
import os
import random
import time
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def native_bf16() -> bool:
    """bf16 autocast only on GPUs with native bf16 (Ampere+, sm >= 80).

    torch.cuda.is_bf16_supported() also returns True on T4 / V100 via *emulation*, which makes
    bf16 autocast many times slower than fp16 there.
    """
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


def batch_size_of(obj: Any) -> int:
    if torch.is_tensor(obj):
        return obj.shape[0]
    if isinstance(obj, dict):
        return batch_size_of(next(iter(obj.values())))
    if isinstance(obj, (list, tuple)):
        return batch_size_of(obj[0])
    raise TypeError(type(obj))


def dump_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    return str(o)


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
