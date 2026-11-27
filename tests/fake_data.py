"""Write tiny fake prepared caches so the whole pipeline can be tested without downloads."""
from __future__ import annotations

import json
import os

import numpy as np

WORDS = "a man woman dog cat red blue green on under in front of behind the street ball park two three".split()


def _caps(rng, n):
    return [" ".join(rng.choice(WORDS, rng.integers(4, 9))) for _ in range(n)]


def make(root: str, size: int = 144, n_img: int = 96):
    rng = np.random.default_rng(0)
    # cifar
    for name, k in (("cifar10", 10), ("cifar100", 100)):
        d = os.path.join(root, "prepared", name)
        os.makedirs(d, exist_ok=True)
        for split, n in (("train", 256), ("test", 128)):
            np.save(os.path.join(d, f"{split}_x.npy"), rng.integers(0, 255, (n, 32, 32, 3), dtype=np.uint8))
            np.save(os.path.join(d, f"{split}_y.npy"), rng.integers(0, k, n).astype(np.int64))
        json.dump([f"class{i}" for i in range(k)], open(os.path.join(d, "classes.json"), "w"))
    # flickr30k
    d = os.path.join(root, "prepared", "flickr30k")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"images_{size}.npy"), rng.integers(0, 255, (n_img, size, size, 3), dtype=np.uint8))
    split = ["train"] * (n_img - 32) + ["val"] * 16 + ["test"] * 16
    json.dump({"filenames": [f"{i}.jpg" for i in range(n_img)], "captions": [_caps(rng, 5) for _ in range(n_img)],
               "split": split}, open(os.path.join(d, "meta.json"), "w"))
    # coco
    d = os.path.join(root, "prepared", "coco_val2017")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"images_{size}.npy"), rng.integers(0, 255, (40, size, size, 3), dtype=np.uint8))
    fns = [f"{i:012d}.jpg" for i in range(40)]
    json.dump({"filenames": fns, "image_ids": list(range(40)), "captions": [_caps(rng, 5) for _ in range(40)]},
              open(os.path.join(d, "meta.json"), "w"))
    # sugarcrepe
    d = os.path.join(root, "prepared", "sugarcrepe")
    os.makedirs(d, exist_ok=True)
    for s in ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]:
        items = {str(i): {"filename": fns[i], "caption": _caps(rng, 1)[0], "negative_caption": _caps(rng, 1)[0]}
                 for i in range(20)}
        json.dump(items, open(os.path.join(d, f"{s}.json"), "w"))
    # coco karpathy (image ids 0..19 overlap the fake val2017 ids -> exercised by exclude_val2017)
    d = os.path.join(root, "prepared", "coco_karpathy")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"images_{size}.npy"), rng.integers(0, 255, (n_img, size, size, 3), dtype=np.uint8))
    json.dump({"filenames": [f"train2014/COCO_train2014_{i:012d}.jpg" for i in range(n_img)],
               "image_ids": list(range(n_img)), "captions": [_caps(rng, 5) for _ in range(n_img)],
               "split": split}, open(os.path.join(d, "meta.json"), "w"))
    # mmimdb
    d = os.path.join(root, "prepared", "mmimdb")
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, f"images_{size}.npy"), rng.integers(0, 255, (n_img, size, size, 3), dtype=np.uint8))
    lab = (rng.random((n_img, 23)) < 0.2).astype(np.uint8)
    lab[:, 0] = 1
    np.save(os.path.join(d, "labels.npy"), lab)
    json.dump({"filenames": [f"{i:07d}" for i in range(n_img)], "captions": [_caps(rng, 2) for _ in range(n_img)],
               "split": split, "genres": [f"g{i}" for i in range(23)]}, open(os.path.join(d, "meta.json"), "w"))
    # aro
    d = os.path.join(root, "prepared", "aro")
    os.makedirs(d, exist_ok=True)
    for subset in ("vg_relation", "vg_attribution"):
        np.save(os.path.join(d, f"{subset}_{size}.npy"), rng.integers(0, 255, (30, size, size, 3), dtype=np.uint8))
        json.dump([{"true_caption": _caps(rng, 1)[0], "false_caption": _caps(rng, 1)[0], "group": f"g{i % 3}"}
                   for i in range(30)], open(os.path.join(d, f"{subset}_meta.json"), "w"))
