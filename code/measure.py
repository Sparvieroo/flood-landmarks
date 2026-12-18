"""Choice of the measure on an uneven point cloud (Section 6.2).

X is the unit circle sampled with N_X points, with density KAPPA times higher on one
third of it than on the other two thirds. For a fixed scale DELTA, three measures mu on
X are compared:
  uniform:  mu(x) = 1 / N_X;
  inverse:  mu(x) proportional to 1 / |X cap closed ball of radius DELTA at x|;
  optimal:  a measure maximising m_mu(DELTA), found by a linear program, mixed with 1%
            of the uniform measure so that it has full support.
For each measure, the script draws landmarks one at a time from mu and records the cover
time T, the first n with delta_L <= DELTA; the number of landmarks needed for
q_n(DELTA) <= ALPHA is the (1 - ALPHA) quantile of T over TRIALS trials. It also records
the necessary threshold of Corollary 4, log(ALPHA) / log(1 - m_mu(DELTA)).

The figure shows, for each measure, the Monte Carlo value (solid) and the necessary
threshold (dashed) against kappa.

Usage, from the folder flood-landmarks:
    python -B code/measure.py              (computes, writes the CSV and the figure)
    python -B code/measure.py --plot-only  (figure from the existing CSV)
Output (overwritten if it exists): results/measure.csv, figures/measure.pdf.
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial import KDTree

from covering import ALPHA, SEED, balls, cover_times, log_ticks, min_mass, needed

ROOT = Path(__file__).resolve().parent.parent
N_X, DELTA, KAPPAS = 2000, 0.1, [1, 2, 5, 10, 20, 50, 100]
COLORS = {"uniform": "#B4593C", "inverse": "#5B8C5A", "optimal": "#2E4A6B"}


def uneven_circle(kappa, N, rng):
    dense = rng.random(N) < kappa / (kappa + 2)
    t = np.where(dense, 2 * np.pi / 3 * rng.random(N), 2 * np.pi / 3 + 4 * np.pi / 3 * rng.random(N))
    return np.stack([np.cos(t), np.sin(t)], axis=1)


def optimal_measure(A):
    N = A.shape[0]
    c = np.zeros(N + 1)
    c[-1] = -1.0
    A_ub = sparse.hstack([-A, sparse.csr_matrix(np.ones((N, 1)))]).tocsr()
    A_eq = sparse.csr_matrix(np.concatenate([np.ones(N), [0.0]])[None, :])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(N), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * (N + 1), method="highs")
    mu = np.clip(res.x[:N], 0, None)
    return 0.99 * mu / mu.sum() + 0.01 / N


def compute():
    rows = []
    for kappa in KAPPAS:
        X = uneven_circle(kappa, N_X, np.random.default_rng(SEED + 4))
        A = balls(KDTree(X), X, DELTA)
        counts = np.asarray(A.sum(axis=1)).ravel()
        measures = {"uniform": np.full(N_X, 1 / N_X),
                    "inverse": (1 / counts) / (1 / counts).sum(),
                    "optimal": optimal_measure(A)}
        rng = np.random.default_rng(SEED + 5)
        for name, mu in measures.items():
            t0 = time.time()
            m = min_mass(A, mu)
            T = cover_times(A, mu, m, rng)
            rows.append({"kappa": kappa, "N": N_X, "delta": DELTA, "measure": name, "m": m,
                         "monte_carlo": needed(T),
                         "necessary": np.log(ALPHA) / np.log(1 - m)})
            print(f"kappa = {kappa}, {name}: m = {m:.5f}, Monte Carlo n = {rows[-1]['monte_carlo']:.0f}"
                  f" ({time.time() - t0:.1f} s)")
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "measure.csv", index=False)
    return df


def plot(df):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for name, d in df.groupby("measure", sort=False):
        ax.plot(d["kappa"], d["monte_carlo"], "o-", color=COLORS[name], label=name)
        ax.plot(d["kappa"], d["necessary"], "--", color=COLORS[name], lw=1)
    ax.plot([], [], "k-", marker="o", label="Monte Carlo")
    ax.plot([], [], "k--", lw=1, label="necessary")
    ax.set(xscale="log", yscale="log", xlabel=r"$\kappa$", ylabel=r"$n$")
    log_ticks(ax)
    ax.legend(fontsize=8)
    path = ROOT / "figures" / "measure.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"written {path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    plot(pd.read_csv(ROOT / "results" / "measure.csv") if args.plot_only else compute())


if __name__ == "__main__":
    main()
