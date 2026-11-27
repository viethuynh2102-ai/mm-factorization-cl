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
from .registry import DATASETS, MMIMDB_GENRES, SUGARCREPE_SUBSETS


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
            try:
                img = Image.open(io.BytesIO(z.read(m)))
                if boxes is not None:
                    x, y, w, h = boxes[i]
                    img = img.crop((x, y, x + max(w, 1), y + max(h, 1)))
                out[i] = resize_center_crop(img, size)
            except Exception as e:  # corrupt image -> black, keep going
                print(f"[prepare] warning: could not decode {m}: {e!r}")
    return out


def images_from_zip(zip_path, members: Sequence[str], size: int, out_path: str,
                    boxes: Optional[Sequence] = None, workers: int = 0, chunk: int = 256) -> None:
    """Decode zip members into an (N,S,S,3) uint8 .npy.

    `zip_path` is one path, or a list with one zip path per member (e.g. COCO train2014 +
    val2014). The array is written on local disk and copied to `out_path` (Drive) at the end.
    """
    n = len(members)
    zips = [zip_path] * n if isinstance(zip_path, str) else list(zip_path)
    tmp = os.path.join(paths.local_root(), "tmp", os.path.basename(out_path) + ".part.npy")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))
    jobs, starts, s = [], [], 0
    while s < n:  # chunks never straddle two zips
        e = s
        while e < n and e - s < chunk and zips[e] == zips[s]:
            e += 1
        jobs.append((zips[s], list(members[s:e]), size, None if boxes is None else list(boxes[s:e])))
        starts.append(s)
        s = e
    workers = workers or max(1, (os.cpu_count() or 2))
    from tqdm.auto import tqdm

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for st, block in tqdm(zip(starts, ex.map(_load_from_zip, jobs)), total=len(jobs),
                              desc=os.path.basename(out_path)):
            arr[st: st + len(block)] = block
    arr.flush()
    del arr
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    if os.path.abspath(tmp) != os.path.abspath(out_path):
        shutil.copyfile(tmp, out_path + ".part")
        os.replace(out_path + ".part", out_path)
        os.remove(tmp)


def _to_local(path: str) -> str:
    """Big archives are copied from Drive to local disk before random-access decoding."""
    return paths.local_copy(path)


def _drop_local(local_path: str, original: str) -> None:
    """Free Colab local disk after a dataset is cached (the archive stays on Drive)."""
    if os.path.abspath(local_path) != os.path.abspath(original) and os.path.exists(local_path):
        os.remove(local_path)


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
    _drop_local(zip_local, os.path.join(rd, "flickr30k-images.zip"))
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
    _drop_local(zip_local, os.path.join(rd, "val2017.zip"))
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
    _drop_local(zip_local, os.path.join(rd, "vgr_vga_images.zip"))


def prepare_sugarcrepe(size: int) -> None:
    prepare_coco_val2017(size)
    rd = download("sugarcrepe")
    out = paths.prepared_dir("sugarcrepe")
    os.makedirs(out, exist_ok=True)
    for s in SUGARCREPE_SUBSETS:
        shutil.copyfile(os.path.join(rd, f"{s}.json"), os.path.join(out, f"{s}.json"))
    print(f"[prepare] sugarcrepe -> {out}")


def prepare_coco_karpathy(size: int, delete_raw: bool = False) -> None:
    """COCO 2014 with the Karpathy split: train (incl. restval) 113,287 / val 5,000 / test 5,000."""
    out = paths.prepared_dir("coco_karpathy")
    img_path = os.path.join(out, f"images_{size}.npy")
    if os.path.exists(img_path) and os.path.exists(os.path.join(out, "meta.json")):
        print("[prepare] coco_karpathy ready")
        return
    rd = download("coco_karpathy")
    os.makedirs(out, exist_ok=True)
    filenames, captions, split = [], [], []
    with open(os.path.join(rd, "coco_karpathy_train.json"), encoding="utf-8") as f:
        train = json.load(f)  # one entry per caption: {image, caption, image_id}
    pos = {}
    for e in train:
        if e["image"] not in pos:
            pos[e["image"]] = len(filenames)
            filenames.append(e["image"])
            captions.append([])
            split.append("train")
        captions[pos[e["image"]]].append(e["caption"].strip())
    for sp in ("val", "test"):
        with open(os.path.join(rd, f"coco_karpathy_{sp}.json"), encoding="utf-8") as f:
            for e in json.load(f):  # {image, caption: [..]}
                filenames.append(e["image"])
                captions.append([c.strip() for c in e["caption"]])
                split.append(sp)
    zips = {}
    for name in ("train2014", "val2014"):
        local = _to_local(os.path.join(rd, f"{name}.zip"))
        with zipfile.ZipFile(local) as z:
            zips[name] = (local, _basename_index(z.namelist()))
    order = sorted(range(len(filenames)), key=lambda i: filenames[i].split("/")[0])  # group by zip (stable)
    members = [zips[filenames[i].split("/")[0]][1][os.path.basename(filenames[i])] for i in order]
    zip_of = [zips[filenames[i].split("/")[0]][0] for i in order]
    filenames, captions, split = [filenames[i] for i in order], [captions[i] for i in order], [split[i] for i in order]
    images_from_zip(zip_of, members, size, img_path)
    for name in ("train2014", "val2014"):
        _drop_local(zips[name][0], os.path.join(rd, f"{name}.zip"))
    image_ids = [int(os.path.splitext(fn)[0].split("_")[-1]) for fn in filenames]
    dump_json({"filenames": filenames, "image_ids": image_ids, "captions": captions, "split": split},
              os.path.join(out, "meta.json"))
    if delete_raw:
        for name in ("train2014", "val2014"):
            os.remove(os.path.join(rd, f"{name}.zip"))
    n = {s: split.count(s) for s in ("train", "val", "test")}
    print(f"[prepare] coco_karpathy -> {out}  {n}")


def prepare_mmimdb(size: int, delete_raw: bool = False) -> None:
    """MM-IMDb (Arevalo et al. 2017): poster + plot, 23-genre multilabel, train/dev/test from split.json."""
    from PIL import Image

    out = paths.prepared_dir("mmimdb")
    img_path = os.path.join(out, f"images_{size}.npy")
    if os.path.exists(img_path) and os.path.exists(os.path.join(out, "meta.json")):
        print("[prepare] mmimdb ready")
        return
    rd = download("mmimdb")
    os.makedirs(out, exist_ok=True)
    tar_local = _to_local(os.path.join(rd, "mmimdb.tar.gz"))
    images, info, split_ids = {}, {}, None
    from tqdm.auto import tqdm

    with tarfile.open(tar_local, "r:gz") as t:  # sequential stream (no random access in .tar.gz)
        for m in tqdm(t, desc="mmimdb.tar.gz", unit=" files"):
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            stem, ext = os.path.splitext(base)
            data = t.extractfile(m).read()
            if base == "split.json":
                split_ids = json.loads(data)
            elif ext == ".json":
                j = json.loads(data)
                plots = j.get("plot") or j.get("plot outline") or [j.get("title", "")]
                plots = [plots] if isinstance(plots, str) else plots
                info[stem] = {"plots": [p.split("::")[0].strip() for p in plots][:5], "genres": j.get("genres", [])}
            elif ext in (".jpeg", ".jpg"):
                try:
                    images[stem] = resize_center_crop(Image.open(io.BytesIO(data)), size)
                except Exception as e:
                    print(f"[prepare] warning: poster {base}: {e!r}")
    if split_ids is None:
        raise RuntimeError("split.json not found in mmimdb.tar.gz")
    _drop_local(tar_local, os.path.join(rd, "mmimdb.tar.gz"))
    ids, split = [], []
    for sp, name in (("train", "train"), ("dev", "val"), ("test", "test")):
        for i in split_ids[sp]:
            if i in info:
                ids.append(i)
                split.append(name)
    missing = sum(i not in images for i in ids)
    blank = np.zeros((size, size, 3), np.uint8)
    tmp = os.path.join(paths.local_root(), "tmp", os.path.basename(img_path))
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    np.save(tmp, np.stack([images.get(i, blank) for i in ids]))
    shutil.copyfile(tmp, img_path)
    os.remove(tmp)
    g2i = {g: k for k, g in enumerate(MMIMDB_GENRES)}
    labels = np.zeros((len(ids), len(MMIMDB_GENRES)), np.uint8)
    for r, i in enumerate(ids):
        for g in info[i]["genres"]:
            if g in g2i:
                labels[r, g2i[g]] = 1
    np.save(os.path.join(out, "labels.npy"), labels)
    dump_json({"filenames": ids, "captions": [info[i]["plots"] for i in ids], "split": split,
               "genres": MMIMDB_GENRES}, os.path.join(out, "meta.json"))
    if delete_raw:
        os.remove(os.path.join(rd, "mmimdb.tar.gz"))
    n = {s: split.count(s) for s in ("train", "val", "test")}
    print(f"[prepare] mmimdb -> {out}  {n}  (missing posters: {missing})")


def prepare(names: List[str], size: int = 144, delete_raw: bool = False, aro_max_items: int = 5000) -> None:
    for n in names:
        if n in ("cifar10", "cifar100"):
            prepare_cifar(n)
        elif n == "flickr30k":
            prepare_flickr30k(size, delete_raw)
        elif n == "coco_val2017":
            prepare_coco_val2017(size)
        elif n == "coco_karpathy":
            prepare_coco_karpathy(size, delete_raw)
        elif n == "mmimdb":
            prepare_mmimdb(size, delete_raw)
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
