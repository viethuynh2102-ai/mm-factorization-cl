"""Collect results.json of an experiment into a table (mean ± std over seeds).

    python -m mmfcl.experiments.aggregate --exp trifeature --metrics "backbone/R_shape" "fused/S_syn"
    python -m mmfcl.experiments.aggregate --exp flickr30k --out results/flickr30k.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import List, Optional

import pandas as pd

from ..utils import paths


def load_runs(exp: str, root: Optional[str] = None) -> pd.DataFrame:
    root = root or paths.output_root()
    rows = []
    for p in glob.glob(os.path.join(root, exp, "*", "results.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        row = {"run": r["run"], "method": r.get("method"), "seed": r.get("seed", 0)}
        for ov in r.get("overrides", []):
            k, _, v = ov.partition("=")
            row[f"cfg:{k}"] = v
        for k, v in r["results"].items():
            if isinstance(v, (int, float)):
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, metrics: Optional[List[str]] = None, group: Optional[List[str]] = None) -> pd.DataFrame:
    if df.empty:
        return df
    group = group or [c for c in df.columns if c.startswith("cfg:") and c != "cfg:seed"] or ["method"]
    group = [g for g in group if g in df.columns]
    if metrics:
        cols = [c for c in df.columns if any(re.fullmatch(m.replace("*", ".*"), c) for m in metrics)]
    else:
        cols = [c for c in df.columns if c not in group + ["run", "seed", "method"] and not c.startswith("cfg:")]
    g = df.groupby(group, dropna=False)[cols]
    mean, std, n = g.mean(), g.std(), g.size().rename("n_seeds")
    out = pd.concat({"mean": mean, "std": std}, axis=1)
    out.columns = [f"{c}_{s}" for s, c in out.columns]
    out = out.join(n)
    return out.reset_index()


def pretty(summary: pd.DataFrame, digits: int = 2) -> pd.DataFrame:
    """'mean ± std' string table for reports."""
    base = [c for c in summary.columns if not c.endswith(("_mean", "_std")) and c != "n_seeds"]
    out = summary[base + ["n_seeds"]].copy()
    for c in summary.columns:
        if c.endswith("_mean"):
            m = c[:-5]
            sd = summary.get(f"{m}_std")
            out[m] = [f"{a:.{digits}f} ± {b:.{digits}f}" if pd.notna(b) else f"{a:.{digits}f}"
                      for a, b in zip(summary[c], sd if sd is not None else [float("nan")] * len(summary))]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--metrics", nargs="*", default=None, help="regex-ish column names, * wildcard")
    ap.add_argument("--group", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    df = load_runs(a.exp)
    s = summarize(df, a.metrics, a.group)
    with pd.option_context("display.max_columns", 50, "display.width", 250):
        print(pretty(s).to_string(index=False))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        s.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
