from __future__ import annotations

import math

import torch

NO_DECAY_KEYS = ("bias", "alpha", "log_scale", "pos", "cls", "mask_tok", "mod_emb", "mask.")


class LARS(torch.optim.Optimizer):
    """LARS (You et al. 2017) as used by SimCLR; biases / norms excluded through param groups."""

    def __init__(self, params, lr, momentum=0.9, weight_decay=0.0, eta=0.001, lars=True):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta, lars=lars))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                d = p.grad
                if g["weight_decay"]:
                    d = d.add(p, alpha=g["weight_decay"])
                if g["lars"]:
                    pn, dn = p.norm(), d.norm()
                    q = torch.where((pn > 0) & (dn > 0), g["eta"] * pn / dn, torch.ones_like(pn))
                    d = d.mul(q)
                st = self.state[p]
                if "mu" not in st:
                    st["mu"] = torch.zeros_like(p)
                mu = st["mu"].mul_(g["momentum"]).add_(d)
                p.add_(mu, alpha=-g["lr"])


def param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or any(k in n for k in NO_DECAY_KEYS):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0, "lars": False}]


def build_optimizer(model, cfg, batch_size: int):
    name = cfg.get("name", "adamw")
    lr = cfg.get("lr", 1e-3)
    if cfg.get("scale_lr", False):  # linear scaling rule: lr * B / 256
        lr = lr * batch_size / 256
    wd = cfg.get("weight_decay", 1e-4)
    groups = param_groups(model, wd)
    if name == "adamw":
        for g in groups:
            g.pop("lars", None)
        return torch.optim.AdamW(groups, lr=lr, betas=tuple(cfg.get("betas", (0.9, 0.98))), eps=1e-6), lr
    if name == "sgd":
        for g in groups:
            g.pop("lars", None)
        return torch.optim.SGD(groups, lr=lr, momentum=cfg.get("momentum", 0.9), nesterov=True), lr
    if name == "lars":
        return LARS(groups, lr=lr, momentum=cfg.get("momentum", 0.9)), lr
    raise ValueError(name)


def cosine_with_warmup(step: int, total: int, warmup: int, final_ratio: float = 0.0) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
