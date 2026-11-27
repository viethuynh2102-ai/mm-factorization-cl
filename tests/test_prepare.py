"""Converters of mmfcl.data.prepare on tiny fake *raw* archives (no network).

    python tests/test_prepare.py
"""
from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import tempfile
import zipfile


def _jpeg(rng, h=60, w=80):
    import numpy as np
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(b, "JPEG")
    return b.getvalue()


def build_raw(root):
    import numpy as np

    rng = np.random.default_rng(0)
    # COCO Karpathy: 6 train images (one from val2014 = restval), 2 val, 2 test
    rd = os.path.join(root, "raw", "coco_karpathy")
    os.makedirs(rd, exist_ok=True)
    tr = [f"train2014/COCO_train2014_{i:012d}.jpg" for i in range(5)] + ["val2014/COCO_val2014_000000000100.jpg"]
    va = ["val2014/COCO_val2014_000000000101.jpg", "val2014/COCO_val2014_000000000102.jpg"]
    te = ["val2014/COCO_val2014_000000000103.jpg", "val2014/COCO_val2014_000000000104.jpg"]
    json.dump([{"image": p, "caption": f"cap {k} of {p}", "image_id": p} for p in tr for k in range(5)],
              open(os.path.join(rd, "coco_karpathy_train.json"), "w"))
    json.dump([{"image": p, "caption": [f"c{k}" for k in range(5)]} for p in va], open(os.path.join(rd, "coco_karpathy_val.json"), "w"))
    json.dump([{"image": p, "caption": [f"c{k}" for k in range(5)]} for p in te], open(os.path.join(rd, "coco_karpathy_test.json"), "w"))
    for name in ("train2014", "val2014"):
        with zipfile.ZipFile(os.path.join(rd, f"{name}.zip"), "w") as z:
            for p in tr + va + te:
                if p.startswith(name):
                    z.writestr(p, _jpeg(rng))
    # MM-IMDb
    rd = os.path.join(root, "raw", "mmimdb")
    os.makedirs(rd, exist_ok=True)
    ids = [f"{i:07d}" for i in range(6)]
    with tarfile.open(os.path.join(rd, "mmimdb.tar.gz"), "w:gz") as t:
        def add(name, data):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
        add("mmimdb/split.json", json.dumps({"train": ids[:3], "dev": ids[3:4], "test": ids[4:]}).encode())
        for k, i in enumerate(ids):
            add(f"mmimdb/dataset/{i}.json", json.dumps({"plot": [f"plot of {i}::author", "second plot"],
                                                        "genres": ["Drama", "Comedy"] if k % 2 else ["Horror", "News"]}).encode())
            if k != 5:  # one movie without poster -> blank image
                add(f"mmimdb/dataset/{i}.jpeg", _jpeg(rng, 90, 60))


def main():
    tmp = tempfile.mkdtemp(prefix="mmfcl_prep_")
    os.environ["MMFCL_DATA"] = os.path.join(tmp, "data")
    os.environ["MMFCL_LOCAL"] = os.path.join(tmp, "local")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import numpy as np

    from mmfcl.data import prepare

    build_raw(os.environ["MMFCL_DATA"])
    prepare.prepare(["coco_karpathy", "mmimdb"], size=32)
    out = os.path.join(os.environ["MMFCL_DATA"], "prepared")
    m = json.load(open(os.path.join(out, "coco_karpathy", "meta.json")))
    x = np.load(os.path.join(out, "coco_karpathy", "images_32.npy"))
    assert x.shape == (10, 32, 32, 3) and x.reshape(10, -1).std(1).min() > 0, x.shape
    assert m["split"].count("train") == 6 and m["split"].count("test") == 2
    assert all(len(c) == 5 for c in m["captions"]) and 100 in m["image_ids"]
    i = m["filenames"].index("val2014/COCO_val2014_000000000100.jpg")
    assert m["captions"][i][0].endswith("COCO_val2014_000000000100.jpg") and m["split"][i] == "train"
    m = json.load(open(os.path.join(out, "mmimdb", "meta.json")))
    y = np.load(os.path.join(out, "mmimdb", "labels.npy"))
    x = np.load(os.path.join(out, "mmimdb", "images_32.npy"))
    assert x.shape == (6, 32, 32, 3) and m["split"] == ["train"] * 3 + ["val"] + ["test"] * 2
    assert m["captions"][0][0] == "plot of 0000000" and y.shape == (6, 23)
    assert y[1, 0] == 1 and y[1, 1] == 1 and y[0, 7] == 1 and y[0].sum() == 1  # 'News' not in the 23 genres
    assert x[5].max() == 0  # missing poster
    print("PREPARE OK")


if __name__ == "__main__":
    main()
