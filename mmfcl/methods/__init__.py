from .base import BaseMethod
from .simclr import SimCLR
from .clip import CLIP, SLIP
from .factorcl import FactorCL
from .decur import DeCUR
from .comm import CoMM
from .factorclip import FactorCLIP

METHODS = {
    "simclr": SimCLR,       # Self only
    "clip": CLIP,           # Cross
    "slip": SLIP,           # Cross + Self
    "factorcl": FactorCL,   # factorized MI lower/upper bounds
    "decur": DeCUR,         # common / unique dims (Barlow)
    "comm": CoMM,           # contrast fused representations (R + U + S)
    "factorclip": FactorCLIP,  # G5: CLIP + self + gated shared/unique + independence
}


def build_method(cfg, modalities, info, augmenter) -> BaseMethod:
    name = cfg.method.name
    if name not in METHODS:
        raise ValueError(f"unknown method {name!r}; available: {sorted(METHODS)}")
    return METHODS[name](cfg, modalities, info, augmenter)
