"""Download (gdown) + convert raw datasets into compact caches on Drive.

    python -m mmfcl.data.prepare --datasets cifar10 cifar100 flickr30k coco_val2017 aro sugarcrepe
    python -m mmfcl.data.prepare --datasets flickr30k --image_size 144 --delete_raw

Caches (under <data_root>/prepared/<name>/):
  cifar10/100   train_x.npy (N,32,32,3 uint8)  train_y.npy  test_x.npy  test_y.npy  classes.json
  flickr30k     images_<S>.npy (N,S,S,3 uint8)  meta.json {filenames, captions[[5]], split}
  coco_val2017  images_<S>.npy                  meta.json {filenames, captions[[>=5]], image_ids}
  aro           vg_relation_<S>.npy / vg_attribution_<S>.npy + *_meta.json (bbox crops)
  sugarcrepe    <subset>.json copied; images are looked up in coco_val2017 cache
Images are stored resized (short side -> S) and center-cropped to SxS, so training
reads a single memory-mapped array instead of tens of thousands of JPEGs on Drive.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pickle
import shutil
import tarfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Sequence

import numpy as np

from ..utils import paths
from ..utils.misc import dump_json
from .download import fetch
from .registry import DATASETS, SUGARCREPE_SUBSETS


# --------------------------------------------------------------------------- images
def resize_center_crop(img, size: int):
    from PIL import Image

    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - size) // 2, (nh - size) // 2
    return np.asarray(img.crop((left, top, left + size, top + size)), dtype=np.uint8)


def _load_from_zip(args):
    zip_path, members, size, boxes = args
    from PIL import Image

    out = np.zeros((len(members), size, size, 3), dtype=np.uint8)
    with zipfile.ZipFile(zip_path) as z:
        for i, m in enumerate(members):
            img = Image.open(io.BytesIO(z.read(m)))
            if boxes is not None:
                x, y, w, h = boxes[i]
                img = img.crop((x, y, x + max(w, 1), y + max(h, 1)))
            out[i] = resize_center_crop(img, size)
    return out


def images_from_zip(zip_path: str, members: Sequence[str], size: int, out_path: str,
                    boxes: Optional[Sequence] = None, workers: int = 0, chunk: int = 256) -> None:
    """Decode `members` of a zip into an (N,S,S,3) uint8 .npy (written chunk by chunk)."""
    n = len(members)
    tmp = out_path + ".part.npy"
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    jobs = []
    for s in range(0, n, chunk):
        jobs.append((zip_path, list(members[s:s + chunk]), size,
                     None if boxes is None else list(boxes[s:s + chunk])))
    workers = workers or max(1, (os.cpu_count() or 2))
    from tqdm.auto import tqdm

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for j, block in enumerate(tqdm(ex.map(_load_from_zip, jobs), total=len(jobs), desc=os.path.basename(out_path))):
            arr[j * chunk: j * chunk + len(block)] = block
    arr.flush()
    del arr
    os.replace(tmp, out_path)


def _to_local(path: str) -> str:
    """Big archives are copied from Drive to local disk before random-access decoding."""
    return paths.local_copy(path)


def _basename_index(names: Sequence[str]) -> dict:
    return {os.path.basename(n): n for n in names if not n.endswith("/")}


# --------------------------------------------------------------------------- per dataset
def download(name: str) -> str:
    spec = DATASETS[name]
    rd = paths.raw_dir(name)
    for f in spec["files"]:
        fetch(f["sources"], os.path.join(rd, f["name"]), md5=f.get("md5"))
    return rd


def prepare_cifar(name: str) -> None:
    out = paths.prepared_dir(name)
    if os.path.exists(os.path.join(out, "test_y.npy")):
        print(f"[prepare] {name} ready")
        return
    rd = download(name)
    archive = os.path.join(rd, DATASETS[name]["files"][0]["name"])
    os.makedirs(out, exist_ok=True)
    with tarfile.open(archive) as t:
        def load(member):
            return pickle.load(t.extractfile(member), encoding="latin1")
        names = t.getnames()
        if name == "cifar10":
            base = "cifar-10-batches-py"
            tr = [load(f"{base}/data_batch_{i}") for i in range(1, 6)]
            te = [load(f"{base}/test_batch")]
            classes = load(f"{base}/batches.meta")["label_names"]
            key = "labels"
        else:
            base = "cifar-100-python"
            tr, te = [load(f"{base}/train")], [load(f"{base}/test")]
            classes = load(f"{base}/meta")["fine_label_names"]
            key = "fine_labels"
        assert any(n.startswith(base) for n in names)
    for split, batches in (("train", tr), ("test", te)):
        x = np.concatenate([b["data"] for b in batches]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y = np.concatenate([np.asarray(b[key]) for b in batches]).astype(np.int64)
        np.save(os.path.join(out, f"{split}_x.npy"), np.ascontiguousarray(x, dtype=np.uint8))
        np.save(os.path.join(out, f"{split}_y.npy"), y)
    dump_json([c.replace("_", " ") for c in classes], os.path.join(out, "classes.json"))
    print(f"[prepare] {name} -> {out}")


def prepare_flickr30k(size: int, delete_raw: bool = False) -> None:
    out = paths.prepared_dir("flickr30k")
    img_path = os.path.join(out, f"images_{size}.npy")
    if os.path.exists(img_path) and os.path.exists(os.path.join(out, "meta.json")):
        print("[prepare] flickr30k ready")
        return
    rd = download("flickr30k")
    os.makedirs(out, exist_ok=True)
    filenames, captions, split = [], [], []
    with open(os.path.join(rd, "flickr_annotations_30k.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            filenames.append(row["filename"])
            captions.append(json.loads(row["raw"]))
            split.append(row["split"])
    zip_local = _to_local(os.path.join(rd, "flickr30k-images.zip"))
    with zipfile.ZipFile(zip_local) as z:
        index = _basename_index(z.namelist())
    members = [index[fn] for fn in filenames]
    images_from_zip(zip_local, members, size, img_path)
    dump_json({"filenames": filenames, "captions": captions, "split": split}, os.path.join(out, "meta.json"))
    if delete_raw:
        os.remove(os.path.join(rd, "flickr30k-images.zip"))
    print(f"[prepare] flickr30k -> {out}  ({len(filenames)} images)")


def prepare_coco_val2017(size: int) -> None:
    out = paths.prepared_dir("coco_val2017")
    img_path = os.path.join(out, f"images_{size}.npy")
    if os.path.exists(img_path) and os.path.exists(os.path.join(out, "meta.json")):
        print("[prepare] coco_val2017 ready")
        return
    rd = download("coco_val2017")
    os.makedirs(out, exist_ok=True)
    with zipfile.ZipFile(os.path.join(rd, "annotations_trainval2017.zip")) as z:
        ann = json.loads(z.read("annotations/captions_val2017.json"))
    id2file = {im["id"]: im["file_name"] for im in ann["images"]}
    caps: dict = {}
    for a in ann["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    image_ids = sorted(id2file)
    filenames = [id2file[i] for i in image_ids]
    zip_local = _to_local(os.path.join(rd, "val2017.zip"))
    with zipfile.ZipFile(zip_local) as z:
        index = _basename_index(z.namelist())
    images_from_zip(zip_local, [index[f] for f in filenames], size, img_path)
    dump_json({"filenames": filenames, "image_ids": image_ids,
               "captions": [caps[i] for i in image_ids]}, os.path.join(out, "meta.json"))
    print(f"[prepare] coco_val2017 -> {out}  ({len(filenames)} images)")


def prepare_aro(size: int, max_items: int = 5000, seed: int = 0) -> None:
    out = paths.prepared_dir("aro")
    subsets = (("vg_relation", "visual_genome_relation.json"), ("vg_attribution", "visual_genome_attribution.json"))
    if all(os.path.exists(os.path.join(out, f"{s}_{size}.npy")) for s, _ in subsets):
        print("[prepare] aro ready")
        return
    rd = download("aro")
    os.makedirs(out, exist_ok=True)
    zip_local = _to_local(os.path.join(rd, "vgr_vga_images.zip"))
    with zipfile.ZipFile(zip_local) as z:
        index = _basename_index(z.namelist())
    for subset, fname in subsets:
        img_path = os.path.join(out, f"{subset}_{size}.npy")
        meta_path = os.path.join(out, f"{subset}_meta.json")
        if os.path.exists(img_path) and os.path.exists(meta_path):
            print(f"[prepare] aro/{subset} ready")
            continue
        with open(os.path.join(rd, fname), encoding="utf-8") as f:
            items = json.load(f)
        if max_items and len(items) > max_items:
            rng = np.random.default_rng(seed)
            keep = np.sort(rng.choice(len(items), size=max_items, replace=False))
            items = [items[i] for i in keep]
        members = [index[os.path.basename(it["image_path"])] for it in items]
        boxes = [(it["bbox_x"], it["bbox_y"], it["bbox_w"], it["bbox_h"]) for it in items]
        images_from_zip(zip_local, members, size, img_path, boxes=boxes)
        meta = [{"true_caption": it["true_caption"], "false_caption": it["false_caption"],
                 "group": it.get("relation_name") or "_".join(it.get("attributes", []))} for it in items]
        dump_json(meta, meta_path)
        print(f"[prepare] aro/{subset} -> {img_path} ({len(items)} items)")


def prepare_sugarcrepe(size: int) -> None:
    prepare_coco_val2017(size)
    rd = download("sugarcrepe")
    out = paths.prepared_dir("sugarcrepe")
    os.makedirs(out, exist_ok=True)
    for s in SUGARCREPE_SUBSETS:
        shutil.copyfile(os.path.join(rd, f"{s}.json"), os.path.join(out, f"{s}.json"))
    print(f"[prepare] sugarcrepe -> {out}")


def prepare(names: List[str], size: int = 144, delete_raw: bool = False, aro_max_items: int = 5000) -> None:
    for n in names:
        if n in ("cifar10", "cifar100"):
            prepare_cifar(n)
        elif n == "flickr30k":
            prepare_flickr30k(size, delete_raw)
        elif n == "coco_val2017":
            prepare_coco_val2017(size)
        elif n == "aro":
            prepare_aro(size, aro_max_items)
        elif n == "sugarcrepe":
            prepare_sugarcrepe(size)
        elif n in ("synthetic", "trifeature"):
            print(f"[prepare] {n} is generated on the fly - nothing to download")
        else:
            raise ValueError(f"unknown dataset {n}; available: {sorted(DATASETS)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--image_size", type=int, default=144)
    ap.add_argument("--delete_raw", action="store_true", help="delete big raw zips after caching")
    ap.add_argument("--aro_max_items", type=int, default=5000, help="0 = all items")
    a = ap.parse_args(argv)
    print(f"data_root = {paths.data_root()}")
    prepare(a.datasets, a.image_size, a.delete_raw, a.aro_max_items)


if __name__ == "__main__":
    main()
