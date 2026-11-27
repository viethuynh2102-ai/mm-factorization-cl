"""Limitation L8: bias / variance of the MI estimators FactorCL relies on, vs ground truth.

Correlated Gaussians a, b in R^d with per-dim correlation rho have
    I(A;B) = -d/2 * log(1 - rho^2)   (nats).
For each batch size we train a separable critic with InfoNCE and report the InfoNCE
lower bound and the NCE-CLUB upper estimate (mean ± std over repeats).  InfoNCE is capped
at log(batch) - so it saturates for large true MI and small batches.

    python -m mmfcl.experiments.mi_check --batch_sizes 64 128 256 512 --mi 2 4 8 --repeats 3
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch

from ..losses import SeparableCritic
from ..utils import dump_json, paths


def sample(n, d, rho, device):
    a = torch.randn(n, d, device=device)
    b = rho * a + math.sqrt(1 - rho ** 2) * torch.randn(n, d, device=device)
    return a, b


def estimate(true_mi, d, batch, steps, device, seed):
    torch.manual_seed(seed)
    rho = math.sqrt(1 - math.exp(-2 * true_mi / d))
    critic = SeparableCritic(d, d, hidden=256, out_dim=64, tau=0.1).to(device)
    opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    for _ in range(steps):
        a, b = sample(batch, d, rho, device)
        loss = -critic.infonce(a, b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        nce, club = [], []
        for _ in range(50):
            a, b = sample(batch, d, rho, device)
            nce.append(critic.infonce(a, b).item())
            club.append(critic.club(a, b).item())
    return float(np.mean(nce)), float(np.std(nce)), float(np.mean(club)), float(np.std(club))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=20)
    ap.add_argument("--mi", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    ap.add_argument("--batch_sizes", type=int, nargs="+", default=[32, 64, 128, 256, 512])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for mi in a.mi:
        for bs in a.batch_sizes:
            reps = [estimate(mi, a.dim, bs, a.steps, device, s) for s in range(a.repeats)]
            r = dict(true_mi=mi, batch=bs, log_batch=math.log(bs),
                     infonce_mean=float(np.mean([x[0] for x in reps])), infonce_seed_std=float(np.std([x[0] for x in reps])),
                     infonce_batch_std=float(np.mean([x[1] for x in reps])),
                     club_mean=float(np.mean([x[2] for x in reps])), club_seed_std=float(np.std([x[2] for x in reps])),
                     club_batch_std=float(np.mean([x[3] for x in reps])))
            rows.append(r)
            print(f"MI={mi:.1f} B={bs:4d} | InfoNCE {r['infonce_mean']:.2f}±{r['infonce_batch_std']:.2f} "
                  f"(cap {r['log_batch']:.2f}) | NCE-CLUB {r['club_mean']:.2f}±{r['club_batch_std']:.2f}", flush=True)
    out = a.out or os.path.join(paths.output_root(), "mi_check", "results.json")
    dump_json(rows, out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
