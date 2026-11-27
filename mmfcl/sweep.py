"""Grid sweep: cartesian product of override lists, each run in a fresh subprocess.

    python -m mmfcl.sweep --config configs/trifeature.yaml \
        --grid method.name=simclr,clip,slip,factorcl,comm,factorclip seed=0,1,2 \
        --fixed trainer.epochs=100

Finished runs are skipped (results.json), interrupted ones resume -> safe to re-run after
a Colab disconnect. Values containing commas (lists) must be written in YAML brackets and
quoted: 'method.self_modalities=[m1,m2]' is split on top-level commas only.
"""
from __future__ import annotations

import argparse
import itertools
import subprocess
import sys


def split_top(s: str):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def expand(grid):
    keys, values = [], []
    for g in grid:
        k, v = g.split("=", 1)
        keys.append(k)
        values.append(split_top(v))
    for combo in itertools.product(*values):
        yield [f"{k}={v}" for k, v in zip(keys, combo)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid", nargs="+", required=True)
    ap.add_argument("--fixed", nargs="*", default=[], help="overrides applied to every run (not in run name)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--stop_on_error", action="store_true")
    a = ap.parse_args(argv)
    runs = list(expand(a.grid))
    print(f"[sweep] {len(runs)} runs")
    failed = []
    for i, ov in enumerate(runs):
        from .run import run_name_from

        name = run_name_from(ov)
        cmd = [sys.executable, "-m", "mmfcl.run", "--config", a.config, "--name", name] + \
              (["--force"] if a.force else []) + list(a.fixed) + ov
        print(f"\n[sweep {i + 1}/{len(runs)}] {' '.join(ov)}", flush=True)
        if a.dry:
            print(" ".join(cmd))
            continue
        r = subprocess.run(cmd)
        if r.returncode != 0:
            failed.append(name)
            if a.stop_on_error:
                break
    print(f"[sweep] done. failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
