"""Generic, resumable trainer.

- AMP (fp16 + GradScaler on T4/V100, bf16 on A100/L4), gradient clipping, cosine LR with warmup
- checkpoint `last.pt` every `save_every` epochs into the run dir (on Drive) -> a disconnected
  Colab session resumes where it stopped by re-running the same command
- `history.jsonl` with step losses and periodic monitor metrics
"""
from __future__ import annotations

import json
import math
import os
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader

from ..data.collate import seed_worker
from ..utils.misc import Timer, native_bf16, to_device
from .optim import build_optimizer, cosine_with_warmup


def amp_dtype(device: torch.device, pref: str = "auto"):
    if device.type != "cuda" or pref in (False, "none", "off"):
        return None
    if pref == "bf16" or (pref == "auto" and native_bf16()):
        return torch.bfloat16
    return torch.float16


class Trainer:
    def __init__(self, cfg, method: torch.nn.Module, bundle, run_dir: str, device: torch.device,
                 monitor: Optional[Callable] = None):
        self.cfg, self.tcfg = cfg, cfg.trainer
        self.method, self.bundle, self.run_dir, self.device = method, bundle, run_dir, device
        self.monitor = monitor
        self.dtype = amp_dtype(device, self.tcfg.get("amp", "auto"))
        use_scaler = self.dtype == torch.float16
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        except (AttributeError, TypeError):  # torch < 2.3
            self.scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
        bs = self.tcfg.batch_size
        self.opt, self.base_lr = build_optimizer(method, cfg.get("optim", {}), bs)
        nw = self.tcfg.get("num_workers", 2)
        self.loader = DataLoader(bundle.train, batch_size=bs, shuffle=True, drop_last=True,
                                 num_workers=nw, collate_fn=bundle.collate, pin_memory=device.type == "cuda",
                                 persistent_workers=nw > 0, worker_init_fn=seed_worker)
        if len(self.loader) == 0:
            raise ValueError(f"dataset ({len(bundle.train)}) smaller than batch size {bs}")
        self.epochs = self.tcfg.epochs
        self.total = self.epochs * len(self.loader)
        self.warmup = int(self.tcfg.get("warmup_epochs", 0) * len(self.loader))
        self.ckpt = os.path.join(run_dir, "last.pt")
        self.hist_path = os.path.join(run_dir, "history.jsonl")
        self.start_epoch, self.step = 0, 0

    # ------------------------------------------------------------------ checkpoints
    def save(self, epoch: int):
        tmp = self.ckpt + ".tmp"
        torch.save({"model": self.method.state_dict(), "opt": self.opt.state_dict(),
                    "scaler": self.scaler.state_dict(), "epoch": epoch, "step": self.step}, tmp)
        os.replace(tmp, self.ckpt)

    def maybe_resume(self):
        if not os.path.exists(self.ckpt):
            if os.path.exists(self.hist_path):  # fresh start: drop history of an aborted attempt
                os.remove(self.hist_path)
            return
        st = torch.load(self.ckpt, map_location=self.device)
        self.method.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        if st.get("scaler") and self.scaler.is_enabled():  # empty when saved without fp16 (bf16 / fp32 / CPU)
            self.scaler.load_state_dict(st["scaler"])
        self.start_epoch, self.step = st["epoch"] + 1, st["step"]
        print(f"[trainer] resumed from epoch {st['epoch'] + 1}/{self.epochs}")

    def log(self, rec: dict):
        with open(self.hist_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------ loop
    def fit(self):
        self.maybe_resume()
        log_every = self.tcfg.get("log_every", 50)
        clip = self.tcfg.get("grad_clip", 0.0)
        final_ratio = self.cfg.get("optim", {}).get("final_lr_ratio", 0.0)
        eval_every = self.tcfg.get("eval_every", 0)
        save_every = self.tcfg.get("save_every", 1)
        timer, skipped = Timer(), 0
        dev = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "cpu"
        print(f"[trainer] device={dev} amp={self.dtype} steps/epoch={len(self.loader)}", flush=True)
        for epoch in range(self.start_epoch, self.epochs):
            self.method.train()
            agg, n = {}, 0
            ep_timer = Timer()
            for batch in self.loader:
                lr = self.base_lr * cosine_with_warmup(self.step, self.total, self.warmup, final_ratio)
                for g in self.opt.param_groups:
                    g["lr"] = lr
                batch = to_device(batch, self.device)
                with torch.autocast(self.device.type, dtype=self.dtype or torch.float32, enabled=self.dtype is not None):
                    loss, logs = self.method.training_step(batch)
                if not torch.isfinite(loss):
                    skipped += 1
                    self.opt.zero_grad(set_to_none=True)
                    if skipped > 50:
                        raise RuntimeError("too many non-finite losses")
                    continue
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                if clip:
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.method.parameters(), clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.step += 1
                n += 1
                logs = {"loss": loss.detach(), **logs}
                for k, v in logs.items():
                    agg[k] = agg.get(k, 0.0) + float(v)
                if self.step % log_every == 0:
                    msg = " ".join(f"{k}={float(v):.4f}" for k, v in logs.items())
                    print(f"[ep {epoch + 1}/{self.epochs} step {self.step}/{self.total}] lr={lr:.2e} {msg} "
                          f"({timer.elapsed() / 60:.1f} min)", flush=True)
            ep_sec = ep_timer.elapsed()
            rec = {"epoch": epoch + 1, "step": self.step, "epoch_sec": round(ep_sec, 1),
                   "samples_per_sec": round(n * self.tcfg.batch_size / max(ep_sec, 1e-6), 1),
                   **{k: v / max(1, n) for k, v in agg.items()},
                   **self.method.extra_logs()}
            if self.monitor is not None and eval_every and ((epoch + 1) % eval_every == 0):
                rec["monitor"] = self.monitor(self.method)
                print(f"[monitor ep {epoch + 1}] {rec['monitor']}", flush=True)
            self.log(rec)
            if (epoch + 1) % save_every == 0 or epoch + 1 == self.epochs:
                self.save(epoch)
        return {"train_minutes": timer.elapsed() / 60, "skipped_steps": skipped, "steps": self.step}
