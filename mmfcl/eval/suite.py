"""Evaluation suite. `cfg.eval.tasks` is a list of task strings:

    knn:<cifar10|cifar100>         weighted kNN on frozen image backbone features
    linear:<cifar10|cifar100>      linear probe on frozen image backbone features
    zeroshot:<cifar10|cifar100>    prompt-ensemble zero-shot classification (image-text models)
    retrieval:<flickr30k|coco|coco_karpathy>  R@1/5/10 both directions
                                   (Flickr30k 1k test, COCO val2017 5k, COCO Karpathy 5k test)
    mmimdb                         MM-IMDb genre multilabel linear probe on pair features (F1)
    aro                            VG-Relation / VG-Attribution  (+ image-blind baseline)
    sugarcrepe                     7 subsets (+ image-blind baseline)
    probe:synthetic                ridge R^2 per latent block + label accuracy
    probe:trifeature               linear probe accuracy for R (shape), U1/U2 (texture), S (syn)
    geometry                       modality gap, alignment, uniformity, effective rank (spectra saved)
    independence                   linear CKA / normalised HSIC between shared and unique blocks
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.collate import Collator
from ..data.datasets import (ArrayImageDataset, ImageTextCorpus, RetrievalSet, _Subset, cifar_classes, load_aro,
                             load_cifar, load_sugarcrepe)
from ..data.registry import SUGARCREPE_SUBSETS
from ..data.trifeature import load_trifeature
from ..losses import linear_cka, normalized_hsic
from ..utils.misc import to_device
from .metrics import (alignment, choice_accuracy, effective_rank, modality_gap, retrieval_metrics, spectrum,
                      uniformity)
from .probes import knn_accuracy, linear_probe, multilabel_probe, ridge_r2

TEMPLATES = ["a photo of a {}.", "a picture of a {}.", "an image of a {}.", "a {} in the picture.", "a {}."]


class Evaluator:
    def __init__(self, cfg, bundle, augmenter, device, run_dir: str = ""):
        self.cfg, self.ecfg = cfg, cfg.get("eval", {})
        self.bundle, self.aug, self.device, self.run_dir = bundle, augmenter, device, run_dir
        self.bs = self.ecfg.get("batch_size", 512)
        self.nw = cfg.trainer.get("num_workers", 2)
        self.tok = bundle.tokenizer
        self._cache: Dict[str, object] = {}
        self.dtype = None
        if device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # ------------------------------------------------------------------ helpers
    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self.dtype or torch.float32, enabled=self.dtype is not None)

    def _loader(self, ds, collate=None):
        return DataLoader(ds, batch_size=self.bs, shuffle=False, num_workers=self.nw, collate_fn=collate or Collator())

    @torch.no_grad()
    def image_feats(self, method, ds, kind: str = "encode", m: str = "m1") -> torch.Tensor:
        out = []
        for b in self._loader(ds):
            x = self.aug.eval(m, b["m1"].to(self.device, non_blocking=True))
            with self._autocast():
                f = method.encode(m, x) if kind == "encode" else method.embed(m, x)
            out.append(f.float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def text_embed(self, method, texts: List[str], m: str = "m2") -> torch.Tensor:
        out = []
        for s in range(0, len(texts), self.bs):
            tok = to_device(self.tok(texts[s:s + self.bs]), self.device)
            with self._autocast():
                out.append(method.embed(m, tok).float().cpu())
        return torch.cat(out)

    @torch.no_grad()
    def pair_outputs(self, method, ds, fn) -> Dict[str, torch.Tensor]:
        """Run fn(method, xs) over a paired dataset; concatenates the dict outputs."""
        acc: Dict[str, list] = {}
        coll = Collator(self.tok) if self.bundle.modalities.get("m2") == "text" else Collator()
        for b in self._loader(ds, coll):
            b = to_device(b, self.device)
            xs = {m: self.aug.eval(m, b[m]) for m in self.bundle.modalities}
            with self._autocast():
                out = fn(method, xs)
            for k, v in out.items():
                if isinstance(v, tuple):
                    acc.setdefault(k, []).append(tuple(t.float().cpu() for t in v))
                else:
                    acc.setdefault(k, []).append(v.float().cpu())
        res = {}
        for k, vs in acc.items():
            res[k] = tuple(torch.cat(p) for p in zip(*vs)) if isinstance(vs[0], tuple) else torch.cat(vs)
        return res

    def _corpus(self, name: str):
        if name not in self._cache:
            if name == self.cfg.data.name and self.bundle.source is not None:
                self._cache[name] = self.bundle.source
            else:
                self._cache[name] = ImageTextCorpus(name, self.cfg.data.get("cache_size", 144))
        return self._cache[name]

    def _retrieval_set(self, name: str) -> RetrievalSet:
        key = f"ret:{name}"
        if key not in self._cache:
            if name in ("flickr30k", "coco_karpathy", "mmimdb"):
                c = self._corpus(name)
                idx = c.indices("test")
            else:
                c = self._corpus("coco_val2017")
                idx = list(range(len(c.filenames)))
            mx = self.ecfg.get("max_retrieval_images", 0)
            self._cache[key] = RetrievalSet(c, idx[:mx] if mx else idx)
        return self._cache[key]

    def _pair_eval_set(self):
        """Paired test data for geometry / independence on the current dataset."""
        d = self.cfg.data
        if d.name == "synthetic":
            return self.bundle.source.dataset("test")
        if d.name == "trifeature":
            return load_trifeature("test", **d.get("trifeature", {}))
        if d.name in ("flickr30k", "coco_karpathy", "mmimdb"):
            rs = self._retrieval_set(d.name)
            first = {}
            for t, i in zip(rs.texts, rs.txt2img):
                first.setdefault(int(i), t)
            return _ImageCaptionPairs(rs.images, [first[i] for i in range(len(rs.images))])
        return None

    @staticmethod
    def has_joint_space(method) -> bool:
        from ..methods.base import BaseMethod
        return type(method).embed is not BaseMethod.embed and "m2" in getattr(method, "kinds", {})             and method.kinds["m2"] == "text"

    # ------------------------------------------------------------------ tasks
    def task_knn(self, method, name):
        mx = self.ecfg.get("max_train_probe", 0)
        tr, te = load_cifar(name, "train", mx), load_cifar(name, "test")
        xtr, xte = self.image_feats(method, tr), self.image_feats(method, te)
        return {f"knn_{name}": knn_accuracy(xtr, torch.as_tensor(tr.labels), xte, torch.as_tensor(te.labels),
                                            self.device, k=self.ecfg.get("knn_k", 200)) * 100}

    def task_linear(self, method, name):
        mx = self.ecfg.get("max_train_probe", 0)
        tr, te = load_cifar(name, "train", mx), load_cifar(name, "test")
        xtr, xte = self.image_feats(method, tr), self.image_feats(method, te)
        acc = linear_probe(xtr, torch.as_tensor(tr.labels), xte, torch.as_tensor(te.labels), self.device,
                           epochs=self.ecfg.get("probe_epochs", 100))
        return {f"linear_{name}": acc * 100}

    def task_zeroshot(self, method, name):
        if not self.has_joint_space(method):
            return {}
        classes = cifar_classes(name)
        te = load_cifar(name, "test")
        img = self.image_feats(method, te, kind="embed")
        cls = []
        for c in classes:
            e = self.text_embed(method, [t.format(c) for t in TEMPLATES])
            cls.append(torch.nn.functional.normalize(e.mean(0), dim=0))
        cls = torch.stack(cls)
        pred = (torch.nn.functional.normalize(img, dim=1) @ cls.t()).argmax(1)
        return {f"zeroshot_{name}": (pred == torch.as_tensor(te.labels)).float().mean().item() * 100}

    def task_retrieval(self, method, name):
        if not self.has_joint_space(method):
            return {}
        rs = self._retrieval_set(name)
        img = self.image_feats(method, rs.images, kind="embed")
        txt = self.text_embed(method, rs.texts)
        return {f"{name}_{k}": v for k, v in retrieval_metrics(img, txt, rs.txt2img).items()}

    def _choice(self, method, pcs, prefix):
        img = self.image_feats(method, pcs.images, kind="embed")
        acc, blind = choice_accuracy(img, self.text_embed(method, pcs.true_caps), self.text_embed(method, pcs.false_caps))
        groups = np.asarray(pcs.groups)
        macro = np.mean([acc[groups == g].mean().item() for g in np.unique(groups)])
        return {f"{prefix}_acc": acc.mean().item() * 100, f"{prefix}_macro": macro * 100,
                f"{prefix}_blind": blind.mean().item() * 100}

    def task_mmimdb(self, method, _=None):
        """CoMM protocol: frozen (poster, plot) features -> linear multilabel probe, weighted-F1 on test."""
        c = self._corpus("mmimdb")
        if c.labels is None:
            raise FileNotFoundError("mmimdb labels.npy missing - run prepare --datasets mmimdb")
        fn = lambda mth, xs: mth.pair_features(xs)  # noqa: E731
        feats, labels = {}, {}
        for sp in ("train", "val", "test"):
            idx = c.indices(sp)
            mx = self.ecfg.get("max_mmimdb_items", 0)
            idx = idx[:mx] if mx else idx
            ds = _ImageCaptionPairs(ArrayImageDataset(_Subset(c.images, idx)), [c.captions[i][0] for i in idx])
            feats[sp] = self.pair_outputs(method, ds, fn)
            labels[sp] = torch.as_tensor(c.labels[idx])
        out = {}
        for feat in feats["train"]:
            r = multilabel_probe(feats["train"][feat], labels["train"], feats["val"][feat], labels["val"],
                                 feats["test"][feat], labels["test"], self.device,
                                 epochs=self.ecfg.get("probe_epochs", 100))
            out.update({f"mmimdb/{feat}/{k}": v * 100 for k, v in r.items()})
        return out

    def task_aro(self, method, _=None):
        if not self.has_joint_space(method):
            return {}
        out = {}
        size = self.cfg.data.get("cache_size", 144)
        for subset in ("vg_relation", "vg_attribution"):
            out.update(self._choice(method, load_aro(subset, size), f"aro_{subset}"))
        return out

    def task_sugarcrepe(self, method, _=None):
        if not self.has_joint_space(method):
            return {}
        coco = self._corpus("coco_val2017")
        out = {}
        for s in SUGARCREPE_SUBSETS:
            r = self._choice(method, load_sugarcrepe(s, coco), f"sugarcrepe_{s}")
            out[f"sugarcrepe_{s}"] = r[f"sugarcrepe_{s}_acc"]
            out[f"sugarcrepe_{s}_blind"] = r[f"sugarcrepe_{s}_blind"]
        out["sugarcrepe_mean"] = float(np.mean([out[f"sugarcrepe_{s}"] for s in SUGARCREPE_SUBSETS]))
        out["sugarcrepe_blind_mean"] = float(np.mean([out[f"sugarcrepe_{s}_blind"] for s in SUGARCREPE_SUBSETS]))
        return out

    def task_probe(self, method, name):
        fn = lambda mth, xs: mth.pair_features(xs)  # noqa: E731
        if name == "synthetic":
            gen = self.bundle.source
            ftr = self.pair_outputs(method, gen.dataset("train"), fn)
            fte = self.pair_outputs(method, gen.dataset("test"), fn)
            tr, te = gen.split["train"], gen.split["test"]
            out = {}
            for feat in ftr:
                for lat in ("shared", "irr", "u1", "u2"):
                    out[f"{feat}/R2_{lat}"] = ridge_r2(ftr[feat], torch.as_tensor(tr["latents"][lat]),
                                                       fte[feat], torch.as_tensor(te["latents"][lat]))
                out[f"{feat}/acc_y"] = 100 * linear_probe(ftr[feat], torch.as_tensor(tr["y"]), fte[feat],
                                                          torch.as_tensor(te["y"]), self.device,
                                                          epochs=self.ecfg.get("probe_epochs", 100))
            return out
        if name == "trifeature":
            tcfg = self.cfg.data.get("trifeature", {})
            tr, te = load_trifeature("train", **tcfg), load_trifeature("test", **tcfg)
            ftr, fte = self.pair_outputs(method, tr, fn), self.pair_outputs(method, te, fn)
            targets = {"R_shape": "shape", "U1_texture1": "texture1", "U2_texture2": "texture2", "S_syn": "syn"}
            out = {}
            for feat in ftr:
                for key, lab in targets.items():
                    out[f"{feat}/{key}"] = 100 * linear_probe(
                        ftr[feat], torch.as_tensor(tr.labels[lab]), fte[feat], torch.as_tensor(te.labels[lab]),
                        self.device, epochs=self.ecfg.get("probe_epochs", 100))
            return out
        raise ValueError(name)

    def task_geometry(self, method, _=None):
        out = {}
        if len(self.bundle.modalities) == 1:  # single-modality SimCLR: dimensional collapse of backbone
            te = load_cifar(self.cfg.data.name, "test")
            sv = spectrum(self.image_feats(method, te))
            self._save_np("spectrum_backbone.npy", sv)
            return {"eff_rank_backbone": effective_rank(sv)}
        ds = self._pair_eval_set()
        if ds is None:
            return {}

        def fn(mth, xs):
            r = dict(mth.pair_features(xs))
            for m in xs:
                e = mth.embed(m, xs[m])
                if e is not None:
                    r[f"embed_{m}"] = e
            return r

        feats = self.pair_outputs(method, ds, fn)
        for k, v in feats.items():
            sv = spectrum(v)
            self._save_np(f"spectrum_{k.replace('/', '_')}.npy", sv)
            out[f"eff_rank_{k}"] = effective_rank(sv)
        if "embed_m1" in feats and "embed_m2" in feats:
            a, b = feats["embed_m1"], feats["embed_m2"]
            out.update(modality_gap=modality_gap(a, b), alignment=alignment(a, b),
                       uniformity_m1=uniformity(a), uniformity_m2=uniformity(b))
        return out

    def task_independence(self, method, _=None):
        ds = self._pair_eval_set()
        if ds is None:
            return {}
        blocks = self.pair_outputs(method, ds, lambda mth, xs: mth.factor_blocks(xs))
        out = {}
        mx = 2048
        for m, (s, u) in blocks.items():
            if s.shape[1] == 0 or u.shape[1] == 0:
                continue
            out[f"cka_shared_unique_{m}"] = linear_cka(s[:mx], u[:mx]).item()
            out[f"nhsic_shared_unique_{m}"] = normalized_hsic(s[:mx], u[:mx]).item()
        return out

    def _save_np(self, name, arr):
        if self.run_dir:
            np.save(os.path.join(self.run_dir, name), arr)

    # ------------------------------------------------------------------ entry
    def run(self, method, tasks: List[str]) -> dict:
        method.eval()
        results = {}
        for t in tasks:
            kind, _, arg = t.partition(":")
            fn = getattr(self, f"task_{kind}", None)
            if fn is None:
                raise ValueError(f"unknown eval task {t!r}")
            try:
                r = fn(method, arg or None)
                results.update(r)
                print(f"[eval] {t}: " + ", ".join(f"{k}={v:.2f}" for k, v in r.items() if isinstance(v, float)), flush=True)
            except FileNotFoundError as e:
                print(f"[eval] skip {t}: {e}")
                results[f"skipped:{t}"] = str(e)
        method.train()
        return results


class _ImageCaptionPairs(torch.utils.data.Dataset):
    def __init__(self, images, captions):
        self.images, self.captions = images, captions

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, i):
        return {"m1": self.images[i]["m1"], "m2": self.captions[i]}
