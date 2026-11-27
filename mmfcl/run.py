"""Single experiment run.

    python -m mmfcl.run --config configs/trifeature.yaml method.name=clip seed=1
    python -m mmfcl.run --config configs/flickr30k.yaml --name my_run method.name=slip

Run dir = <output_root>/<exp_name>/<run_name>; run_name defaults to the overrides
(e.g. "method.name=clip,seed=1"). A finished run (results.json present) is skipped unless
--force; an interrupted run resumes from last.pt.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

import torch

from .augment import Augmenter
from .data import build_data
from .eval import Evaluator
from .methods import build_method
from .train import Trainer
from .utils import count_params, dump_json, get_device, load_config, paths, save_config, seed_everything


def run_name_from(overrides) -> str:
    if not overrides:
        return "default"
    parts = []
    for o in overrides:
        k, _, v = o.partition("=")
        ks = k.split(".")
        short = "method" if k == "method.name" else (".".join(ks[-2:]) if ks[0] in ("augment", "model") else ks[-1])
        parts.append(f"{short}={v}")
    name = re.sub(r"[^A-Za-z0-9_.,=+-]", "_", ",".join(parts))
    if len(name) > 90:  # keep paths short (Windows / Drive limits); hash keeps names unique
        import hashlib
        name = name[:80] + "-" + hashlib.md5(name.encode()).hexdigest()[:8]
    return name


def run(config: str, overrides=(), name: str = None, force: bool = False, eval_only: bool = False) -> dict:
    cfg = load_config(config, overrides)
    exp = cfg.get("exp_name", os.path.splitext(os.path.basename(config))[0])
    run_dir = os.path.join(cfg.get("output_root") or paths.output_root(), exp, name or run_name_from(overrides))
    res_path = os.path.join(run_dir, "results.json")
    if os.path.exists(res_path) and not force:
        print(f"[run] done already: {res_path}")
        from .utils import load_json
        return load_json(res_path)
    os.makedirs(run_dir, exist_ok=True)
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    seed_everything(cfg.get("seed", 0))
    device = get_device(cfg.get("device", "auto"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    bundle = build_data(cfg)
    image_size = cfg.get("model", {}).get("image_size", bundle.info.get("native_size", 32))
    bundle.info["image_size"] = image_size
    augmenter = Augmenter(bundle.modalities, cfg.get("augment", {}), image_size)
    method = build_method(cfg, bundle.modalities, bundle.info, augmenter).to(device)
    n_params = count_params(method)
    print(f"[run] {exp}/{os.path.basename(run_dir)}  method={cfg.method.name}  params={n_params / 1e6:.2f}M  "
          f"train={len(bundle.train)}  device={device}")

    evaluator = Evaluator(cfg, bundle, augmenter, device, run_dir)
    monitor_tasks = cfg.get("eval", {}).get("monitor_tasks", [])
    monitor = (lambda m: evaluator.run(m, monitor_tasks)) if monitor_tasks else None

    t0 = time.time()
    train_stats = {}
    if not eval_only:
        trainer = Trainer(cfg, method, bundle, run_dir, device, monitor)
        train_stats = trainer.fit()
    else:
        st = torch.load(os.path.join(run_dir, "last.pt"), map_location=device)
        method.load_state_dict(st["model"])
    results = evaluator.run(method, cfg.get("eval", {}).get("tasks", []))
    results.update({f"train/{k}": v for k, v in train_stats.items()})
    results.update({f"final/{k}": v for k, v in method.extra_logs().items()})
    results["params_M"] = n_params / 1e6
    results["total_minutes"] = (time.time() - t0) / 60
    out = {"exp": exp, "run": os.path.basename(run_dir), "overrides": list(overrides),
           "method": cfg.method.name, "seed": cfg.get("seed", 0), "results": results}
    dump_json(out, res_path)
    if not cfg.get("trainer", {}).get("keep_checkpoint", True):
        try:
            os.remove(os.path.join(run_dir, "last.pt"))
        except FileNotFoundError:
            pass
    print(f"[run] results -> {res_path}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("overrides", nargs="*", help="dotted key=value overrides")
    a = ap.parse_args(argv)
    run(a.config, a.overrides, a.name, a.force, a.eval_only)


if __name__ == "__main__":
    sys.exit(main())
