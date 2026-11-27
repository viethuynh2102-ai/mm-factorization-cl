"""Download helpers built on gdown.

gdown handles both Google-Drive ids (large-file confirmation, cookies) and plain
http(s) URLs, so every file in the registry goes through `fetch()`. Files land in
`<data_root>/raw/<dataset>/` (on Drive when mounted), so a dataset is downloaded once
and reused across Colab sessions.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import urllib.request
import zipfile
from typing import Iterable, Optional


def md5sum(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _gdown_one(source: str, dest: str, quiet: bool) -> None:
    import gdown  # imported lazily: only needed when downloading

    is_drive_id = "/" not in source and "." not in source
    kwargs = dict(output=dest, quiet=quiet)
    try:
        if is_drive_id:
            out = gdown.download(id=source, resume=True, **kwargs)
        else:
            out = gdown.download(url=source, fuzzy=True, resume=True, **kwargs)
    except TypeError:  # very old gdown without resume / id kwargs
        url = f"https://drive.google.com/uc?id={source}" if is_drive_id else source
        out = gdown.download(url, dest, quiet=quiet)
    if out is None or not os.path.exists(dest):
        raise RuntimeError(f"gdown failed for {source}")


def _hf_one(source: str, dest: str) -> None:
    # source: "hf://<repo_id>/<filename>"  (dataset repos)
    from huggingface_hub import hf_hub_download

    rest = source[len("hf://"):]
    repo_id, filename = rest.rsplit("/", 1) if rest.count("/") >= 2 else (rest, None)
    if filename is None:
        raise ValueError(source)
    p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset",
                        local_dir=os.path.dirname(dest))
    if os.path.abspath(p) != os.path.abspath(dest):
        shutil.move(p, dest)


def _urllib_one(source: str, dest: str) -> None:
    tmp = dest + ".part"
    urllib.request.urlretrieve(source, tmp)
    os.replace(tmp, dest)


def fetch(sources: Iterable[str], dest: str, md5: Optional[str] = None, quiet: bool = False) -> str:
    """Download `dest` from the first working source. Skips if already present (and md5 ok)."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        if md5 is None or md5sum(dest) == md5:
            print(f"[fetch] exists: {dest}")
            return dest
        print(f"[fetch] md5 mismatch, re-downloading {dest}")
        os.remove(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    errors = []
    for src in sources:
        try:
            print(f"[fetch] {src} -> {dest}")
            if src.startswith("hf://"):
                _hf_one(src, dest)
            else:
                try:
                    _gdown_one(src, dest, quiet)
                except ImportError:
                    _urllib_one(src, dest)
            if md5 is not None and md5sum(dest) != md5:
                raise RuntimeError("md5 mismatch after download")
            return dest
        except Exception as e:  # try next mirror
            errors.append(f"{src}: {e!r}")
            if os.path.exists(dest):
                os.remove(dest)
    raise RuntimeError("all sources failed for %s:\n  %s" % (dest, "\n  ".join(errors)))


def extract(archive: str, out_dir: str, members: Optional[Iterable[str]] = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir, members=members)
    elif archive.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            t.extractall(out_dir)
    else:
        raise ValueError(archive)
    return out_dir
