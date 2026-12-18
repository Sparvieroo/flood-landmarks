"""Covering radius of random landmarks (Section 6.1).

X is a uniform sample of N_X points of each shape of code/common.py, and the landmarks
are independent uniform draws from X. For each scale delta, the script draws landmarks
one at a time and records the cover time T, the first n with delta_L <= delta. The
number of landmarks needed for q_n(delta) <= ALPHA is the (1 - ALPHA) quantile of T over
TRIALS trials. It is compared with three thresholds, where m = m_mu(delta) is the
minimal mass of a closed ball of radius delta:
  necessary (Corollary 4):   log(ALPHA) / log(1 - m)
  sufficient (Corollary 4):  log(N_X / ALPHA) / m
  standard (Proposition 5):  (2^b / (a delta^b)) log(4^b / (ALPHA a delta^b))
Proposition 5 holds at each delta for every (a, b, r_0) that makes mu standard with
delta > 4 r_0; for each delta the script takes b the dimension of the shape,
r_0 = (1 - 1e-3) delta / 4, and a the largest constant with
mu(X cap B_rho(x)) >= min{1, a rho^b} for every x in X and every rho > r_0 (open balls),
computed exactly from the sorted distances of every point of X.

The grid of delta has N_DELTA values in geometric progression, from the smallest delta
at which every closed ball of radius delta centred in X holds K_MIN points of X to the
smallest delta at which every such ball holds N_X / 20 points.

Usage, from the folder flood-landmarks:
    python -B code/covering.py              (computes, writes the CSV and the figures)
    python -B code/covering.py --plot-only  (figures from the existing CSV)
    python -B code/covering.py --standard-only  (recomputes the columns b, r0, a, standard
                                            of the existing CSV, then the figures)
Output (overwritten if it exists): results/covering.csv, figures/covering_<shape>.pdf.
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy import sparse
from scipy.spatial import KDTree

from common import SHAPES, sample_X

ROOT = Path(__file__).resolve().parent.parent
ALPHA = 0.01
TRIALS = 5000
SEED = 0
N_X, K_MIN, N_DELTA = 5000, 5, 8
CURVES = {"monte_carlo": ("Monte Carlo", "o-", "k"),
          "necessary": ("necessary", ".--", "#5B8C5A"),
          "sufficient": ("sufficient", ".--", "#B4593C"),
          "standard": ("Prop. 5", ".--", "#2E4A6B")}


def balls(tree, X, r):
    """CSR matrix whose row x marks the points of X in the closed ball of radius r at x."""
    nb = tree.query_ball_point(X, r, return_sorted=False)
    indptr = np.concatenate([[0], np.cumsum([len(v) for v in nb])])
    indices = np.concatenate(nb).astype(np.int64)
    return sparse.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(X), len(X)))


def min_mass(A, mu):
    return float((A @ mu).min())


def cover_times(A, mu, m, rng):
    """Cover times of TRIALS independent sequences of draws from mu (A is symmetric)."""
    N = A.shape[0]
    K0 = int(np.ceil(2 * np.log(N / ALPHA) / m))
    out = np.empty(TRIALS)
    for i in range(TRIALS):
        K = K0
        while True:
            seq = rng.choice(N, size=K, p=mu)
            drawn, first = np.unique(seq, return_index=True)
            rows = A[drawn]
            cov = np.full(N, np.inf)
            np.minimum.at(cov, rows.indices, np.repeat(first + 1.0, np.diff(rows.indptr)))
            if np.isfinite(cov).all():
                out[i] = cov.max()
                break
            K *= 2
    return out


def needed(T):
    return float(np.quantile(T, 1 - ALPHA, method="higher"))


def sharp_a(X, b, r0s, chunk=500):
    """For each r0 in r0s, the largest a with mu(X cap B_rho(x)) >= min{1, a rho^b} for
    all x in X and rho > r0, mu uniform on X.

    For x in X, with sorted distances d_1 = 0 < d_2 < ... < d_N, the open ball of radius
    rho in (d_k, d_{k+1}] holds k points, and k / (N rho^b) is smallest at rho = d_{k+1}."""
    N = len(X)
    k = np.arange(1, N)
    a = np.full(len(r0s), np.inf)
    for s in range(0, N, chunk):
        D = np.sort(np.linalg.norm(X[s:s + chunk, None, :] - X[None, :, :], axis=2), axis=1)[:, 1:]
        ratio = k / (N * D**b)
        for i, r0 in enumerate(r0s):
            a[i] = min(a[i], float(np.where(D > r0, ratio, np.inf).min()))
    return a


def add_standard(df):
    """Adds b, r0, a and the threshold of Proposition 5 to every row."""
    df = df.drop(columns=["b", "r0", "a", "standard"], errors="ignore")
    parts = []
    for shape, d in df.groupby("shape", sort=False):
        d = d.copy()
        b = SHAPES[shape]["D"] - 1
        d["b"] = b
        d["r0"] = (1 - 1e-3) * d["delta"] / 4
        d["a"] = sharp_a(sample_X(shape, int(d["N"].iloc[0]), SEED), b, d["r0"].to_numpy())
        ad = d["a"] * d["delta"] ** b
        d["standard"] = 2**b / ad * np.log(4**b / (ALPHA * ad))
        print(f"{shape}: b = {b}, a from {d['a'].min():.4f} to {d['a'].max():.4f}")
        parts.append(d)
    return pd.concat(parts)


def compute():
    rows = []
    for shape in SHAPES:
        X = sample_X(shape, N_X, SEED)
        tree = KDTree(X)
        dk = tree.query(X, k=[K_MIN, N_X // 20])[0]
        deltas = np.geomspace(dk[:, 0].max(), dk[:, 1].max(), N_DELTA)
        mu = np.full(N_X, 1 / N_X)
        rng = np.random.default_rng(SEED + 3)
        for delta in deltas:
            t0 = time.time()
            A = balls(tree, X, delta)
            m = min_mass(A, mu)
            T = cover_times(A, mu, m, rng)
            rows.append({"shape": shape, "N": N_X, "delta": delta, "m": m,
                         "monte_carlo": needed(T),
                         "necessary": np.log(ALPHA) / np.log(1 - m),
                         "sufficient": np.log(N_X / ALPHA) / m})
            print(f"{shape}: delta = {delta:.4f}, m = {m:.5f}, Monte Carlo n = {rows[-1]['monte_carlo']:.0f}"
                  f" ({time.time() - t0:.1f} s)")
    df = add_standard(pd.DataFrame(rows))
    df.to_csv(ROOT / "results" / "covering.csv", index=False)
    return df


def log_ticks(ax):
    coarse = [k * 10.0**e for e in range(-5, 7) for k in (1, 2, 5)]
    fine = [k * 10.0**e for e in range(-5, 7) for k in (1, 1.5, 2, 3, 5, 7)]
    for axis, (lo, hi) in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
        ticks = [t for t in coarse if lo <= t <= hi]
        if len(ticks) < 3:
            ticks = [t for t in fine if lo <= t <= hi]
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(NullLocator())


def plot(df):
    for shape, d in df.groupby("shape", sort=False):
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        for col, (label, style, color) in CURVES.items():
            ax.plot(d["delta"], d[col], style, color=color, label=label)
        ax.set(xscale="log", yscale="log", xlabel=r"$\delta$", ylabel=r"$n$")
        log_ticks(ax)
        ax.legend(fontsize=8)
        path = ROOT / "figures" / f"covering_{shape}.pdf"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        print(f"written {path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--standard-only", action="store_true")
    args = parser.parse_args()
    path = ROOT / "results" / "covering.csv"
    if args.standard_only:
        df = add_standard(pd.read_csv(path))
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path) if args.plot_only else compute()
    plot(df)


if __name__ == "__main__":
    main()
