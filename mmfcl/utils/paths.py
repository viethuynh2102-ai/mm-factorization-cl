"""Where things live.

On Colab (Drive mounted):
    MMFCL_DATA  = /content/drive/MyDrive/mmfcl/data      raw downloads + prepared caches (persistent)
    MMFCL_OUT   = /content/drive/MyDrive/mmfcl/outputs   checkpoints / results (persistent)
    MMFCL_LOCAL = /content/mmfcl_local                   fast local scratch (unzip, copies of caches)
Locally the defaults fall back to ./data, ./outputs, ./.cache .
"""
from __future__ import annotations

import os
import shutil

DRIVE_BASE = "/content/drive/MyDrive/mmfcl"


def _default(sub: str, local: str) -> str:
    if os.path.isdir("/content/drive/MyDrive"):
        return os.path.join(DRIVE_BASE, sub)
    return os.path.abspath(local)


def data_root() -> str:
    return os.environ.get("MMFCL_DATA", _default("data", "data"))


def output_root() -> str:
    return os.environ.get("MMFCL_OUT", _default("outputs", "outputs"))


def local_root() -> str:
    if "MMFCL_LOCAL" in os.environ:
        return os.environ["MMFCL_LOCAL"]
    return "/content/mmfcl_local" if os.path.isdir("/content") else os.path.abspath(".cache")


def raw_dir(name: str) -> str:
    return os.path.join(data_root(), "raw", name)


def prepared_dir(name: str) -> str:
    return os.path.join(data_root(), "prepared", name)


def local_copy(path: str) -> str:
    """Copy a (large, Drive-hosted) file to local disk once and return the local path.

    Reading a 2 GB .npy through the Drive FUSE mount with random access is slow;
    one sequential copy to /content is much faster.
    """
    if not path.startswith("/content/drive"):
        return path
    dst = os.path.join(local_root(), "copies", os.path.relpath(path, "/content/drive"))
    if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(path):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".part"
        shutil.copyfile(path, tmp)
        os.replace(tmp, dst)
    return dst
