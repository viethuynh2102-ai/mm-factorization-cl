"""End-to-end smoke tests on CPU with fake caches (1 epoch, tiny models).

    python -m pytest tests -q          or         python tests/test_smoke.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TMP = tempfile.mkdtemp(prefix="mmfcl_test_")
os.environ["MMFCL_DATA"] = os.path.join(TMP, "data")
os.environ["MMFCL_OUT"] = os.path.join(TMP, "out")
os.environ["MMFCL_LOCAL"] = os.path.join(TMP, "local")

import torch  # noqa: E402

from tests import fake_data  # noqa: E402

fake_data.make(os.environ["MMFCL_DATA"])

from mmfcl.run import run  # noqa: E402

CFG = os.path.join(ROOT, "configs")
FAST = ["trainer.epochs=1", "trainer.num_workers=0", "trainer.log_every=1", "eval.probe_epochs=2", "eval.batch_size=64"]


def _ok(out):
    for k, v in out["results"].items():
        if isinstance(v, float):
            assert math.isfinite(v), (k, v)
    return out["results"]


def test_components():
    from mmfcl.augment.gpu import GPUImageAugment, hsv_to_rgb, rgb_to_hsv
    from mmfcl.losses import SeparableCritic, clip_loss, hsic, nt_xent
    x = torch.rand(4, 3, 16, 16)
    assert torch.allclose(hsv_to_rgb(rgb_to_hsv(x)), x, atol=1e-4)
    aug = GPUImageAugment(24, blur_p=1.0)
    assert aug((x * 255).to(torch.uint8)).shape == (4, 3, 24, 24)
    z = torch.randn(8, 16)
    assert nt_xent(z, z + 0.01).item() < nt_xent(z, torch.randn(8, 16)).item()
    assert clip_loss(z, z, 10.0).item() < clip_loss(z, torch.randn(8, 16), 10.0).item()
    c = SeparableCritic(16, 16, 32, 8)
    assert torch.isfinite(c.infonce(z, z) + c.club(z, z) + c.learning_loss(z, z))
    assert hsic(z, z).item() > hsic(z, torch.randn(8, 16)).item()
    from mmfcl.eval.metrics import retrieval_metrics
    import numpy as np
    r = retrieval_metrics(torch.eye(5), torch.eye(5).repeat_interleave(2, 0), np.repeat(np.arange(5), 2))
    assert r["t2i_R@1"] == 100 and r["i2t_R@1"] == 100


def test_synthetic_all_methods():
    for m in ["simclr", "clip", "slip", "factorcl", "decur", "comm", "factorclip"]:
        r = _ok(run(os.path.join(CFG, "synthetic.yaml"), FAST + [f"method.name={m}",
                    "data.synthetic.n_train=512", "data.synthetic.n_test=256", "trainer.batch_size=128"]))
        assert "backbone/R2_shared" in r, r.keys()


def test_trifeature():
    for m in ["clip", "comm", "factorclip", "factorcl"]:
        r = _ok(run(os.path.join(CFG, "trifeature.yaml"), FAST + [f"method.name={m}",
                    "data.trifeature.n_train=256", "data.trifeature.n_test=128", "data.trifeature.size=32",
                    "data.trifeature.shortcut_bits=4", "model.image_size=32", "trainer.batch_size=64",
                    "model.encoders.m1.width=8", "model.encoders.m2.width=8"]))
        assert "backbone/S_syn" in r


def test_cifar_simclr():
    r = _ok(run(os.path.join(CFG, "cifar_simclr.yaml"), FAST + ["trainer.batch_size=64", "trainer.eval_every=1"]))
    assert "knn_cifar10" in r and "linear_cifar10" in r


def test_flickr_all_methods():
    small = FAST + ["trainer.batch_size=16", "model.image_size=32", "model.encoders.m1.name=convnet",
                    "model.encoders.m1.width=8", "model.encoders.m2.width=32", "model.encoders.m2.layers=1",
                    "eval.monitor_tasks=[]"]
    for m, extra in [("clip", ["data.text.hard_negatives=true", "data.mixgen.enabled=true", "method.hard_negatives=true"]),
                     ("slip", []), ("factorcl", []), ("decur", []), ("comm", []),
                     ("factorclip", ["data.text.cross=multi_caption", "method.hard_negatives=true",
                                     "data.text.hard_negatives=true"]),
                     ("factorclip", ["method.gate=fixed", "method.independence=club"])]:
        r = _ok(run(os.path.join(CFG, "flickr30k.yaml"), small + [f"method.name={m}"] + extra,
                    name=f"{m}_{len(extra)}"))
        assert "flickr30k_rsum" in r and "sugarcrepe_mean" in r and "aro_vg_relation_acc" in r, r.keys()
        assert "zeroshot_cifar10" in r and "modality_gap" in r


SMALL_IT = FAST + ["trainer.batch_size=16", "model.image_size=32", "model.encoders.m1.name=convnet",
                   "model.encoders.m1.width=8", "model.encoders.m2.width=32", "model.encoders.m2.layers=1",
                   "eval.monitor_tasks=[]"]


def test_coco_karpathy():
    r = _ok(run(os.path.join(CFG, "coco.yaml"), SMALL_IT + ["method.name=slip"]))
    assert "coco_karpathy_rsum" in r and "flickr30k_rsum" in r and "sugarcrepe_mean" in r, r.keys()


def test_mmimdb():
    for m in ["clip", "comm", "factorclip"]:
        r = _ok(run(os.path.join(CFG, "mmimdb.yaml"), SMALL_IT + [f"method.name={m}"]))
        assert "mmimdb/backbone/f1_weighted" in r, r.keys()


def test_resume():
    args = FAST + ["data.synthetic.n_train=512", "data.synthetic.n_test=256", "trainer.batch_size=128",
                   "trainer.epochs=2", "trainer.save_every=1"]
    out = run(os.path.join(CFG, "synthetic.yaml"), args, name="resume")
    again = run(os.path.join(CFG, "synthetic.yaml"), args, name="resume")  # skipped: results exist
    assert out["results"] == again["results"]


if __name__ == "__main__":
    for fn in [test_components, test_synthetic_all_methods, test_trifeature, test_cifar_simclr,
               test_flickr_all_methods, test_coco_karpathy, test_mmimdb, test_resume]:
        print(f"===== {fn.__name__}")
        fn()
    print("ALL OK")
