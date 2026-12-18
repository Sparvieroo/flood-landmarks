"""Flood with random landmarks against methods that average over subsamples, on real data.

Compared methods, all on the same point cloud X of N points:
  Flood     Flood(X, L), L = the distinct points among n uniform draws from X with repetition,
            as in Section 6.3 (code/quadratic.py).
  Chazal    Chazal et al. (ICML 2015): average of the first landscapes of Alpha(S_1), ...,
            Alpha(S_B).
  CaoMonod  Cao and Monod (arXiv 2204.09155): mean persistence measure
            (1/B) sum_i Dgm(Alpha(S_i)).
  Blumberg  Blumberg et al. (arXiv 1206.4581): median over i of a statistic of Alpha(S_i).
Each S_i is a set of n points of X drawn uniformly without repetition, independently of the
others and of L, as in the competitors' papers. Alpha is used on the subsamples, in radii, as
for Alpha(X).

For every dataset and every degree k < 3: distance from the target D_X = Dgm_k(Alpha(X)), each
competitor in the metric of its own theorem and Flood in the same metric (see code/metrics.py):
  Chazal    sup_t |mean_i lambda_{S_i}(t) - lambda_X(t)|            vs  Flood landscape_sup
  CaoMonod  OT_2(mean measure, D_X), bars of persistence >= ot_min_pers only
                                                                    vs  Flood OT_2
  Blumberg  median_i d_B(Dgm_k(Alpha(S_i)), D_X)                    vs  Flood d_B
The OT distances are computed only on Knot and Lock, with the same threshold ot_min_pers in
every degree; Cao-Monod is not compared on the magnetometer data.

For each dataset, n runs over a geometric grid of ratio sqrt(2). For each n and each
repetition, one set of landmarks and B_MAX subsamples are drawn; the averages for B in B_LIST
use the first B subsamples of that repetition. The figures show B = B_PLOT.

Datasets (D = 3):
  knot, lock                       data/knot.ply and data/grayloc.ply of
                                   github.com/YueqiCao/PD-subsample, rescaled to [-1, 1] on
                                   each axis as in their ApproxPH.rescale_points.
  mag_walking, mag_stepper,        UCI Daily and Sports Activities, subject p1, left-leg
  mag_crosstrainer, mag_jumping    magnetometer (columns 43-45 of 45), segments s01-s60
                                   concatenated: 7500 points in R^3, as in Chazal et al.
                                   Activities a09, a13, a14, a18. Not rescaled.
Repeated points of X are removed before anything else.

Flood runs on a GPU if one is available, otherwise on the CPU (see code/common.py).

Usage, from the folder flood-landmarks:
    python -B code/subsampling.py run --dataset knot --data-dir path/to/PD-subsample/data
    python -B code/subsampling.py run --dataset mag_walking --data-dir path/to/uci
    python -B code/subsampling.py figures
--data-dir is the folder with knot.ply and grayloc.ply, or the extracted UCI folder that
contains a01, ..., a19 (directly or inside a folder data/).
--jobs sets the number of processes for the bottleneck distances (default: all CPUs).
--n runs only that value of the grid (one job per dataset and n); it writes
results/subsampling_<dataset>_n<n>_*, and the figures read these files too. The draws for a
given n depend only on SEED and n, so splitting by n gives the same values.
Output (overwritten if it exists): results/subsampling_<dataset>_distances.csv,
results/subsampling_<dataset>_diagrams.csv, figures/subsampling_<dataset>_<metric>.pdf.
"""

import argparse
import csv
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import POINTS_PER_EDGE, longest
from metrics import finite_bars, landscape_sup, ot_dist, bottleneck
import gudhi

ROOT = Path(__file__).resolve().parent.parent
SEED = 0
D = 3
B_MAX = 30
B_LIST = (1, 5, 10, 25, 30)
B_PLOT = 30            # the figures show the competitors only for this B
OT_P = 2

# Grid of n (n_min * sqrt(2)^k, k < n_steps), repetitions, OT threshold (None: no OT).
# ot_min_pers = 0.009 on Knot and Lock: the same in every degree, D_X has bars above it in
# every degree, and the OT problems stay of tractable size.
DATASETS = {
    "knot": {"n_min": 600, "n_steps": 9, "reps": 10, "ot_min_pers": 0.009},
    "lock": {"n_min": 600, "n_steps": 9, "reps": 10, "ot_min_pers": 0.009},
    "mag_walking": {"n_min": 100, "n_steps": 9, "reps": 20, "ot_min_pers": None},
    "mag_stepper": {"n_min": 100, "n_steps": 9, "reps": 20, "ot_min_pers": None},
    "mag_crosstrainer": {"n_min": 100, "n_steps": 9, "reps": 20, "ot_min_pers": None},
    "mag_jumping": {"n_min": 100, "n_steps": 9, "reps": 20, "ot_min_pers": None},
}
UCI_ACTIVITY = {"mag_walking": "a09", "mag_stepper": "a13",
                "mag_crosstrainer": "a14", "mag_jumping": "a18"}
UCI_COLUMNS = [42, 43, 44]  # LL_xmag, LL_ymag, LL_zmag (0-based)


# ---------------------------------------------------------------------------- data

def rescale_points(P):
    """Each coordinate mapped affinely onto [-1, 1] (Cao and Monod, ApproxPH.rescale_points)."""
    P = np.array(P, dtype=float, copy=True)
    for i in range(P.shape[1]):
        lo, hi = P[:, i].min(), P[:, i].max()
        P[:, i] = 0.0 if hi == lo else 2 * (P[:, i] - lo) / (hi - lo) - 1
    return P


def load_ply(path):
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]
    return np.column_stack([v[a] for a in ("x", "y", "z")]).astype(float)


def load_uci(root, activity):
    root = Path(root)
    base = root / "data" if (root / "data" / activity).is_dir() else root
    segs = []
    for s in range(1, 61):
        A = np.loadtxt(base / activity / "p1" / f"s{s:02d}.txt", delimiter=",", ndmin=2)
        if A.shape != (125, 45):
            raise ValueError(f"{activity}/p1/s{s:02d}.txt has shape {A.shape}, expected (125, 45)")
        segs.append(A[:, UCI_COLUMNS])
    return np.concatenate(segs)


def load_X(name, data_dir):
    if data_dir is None:
        raise SystemExit(f"--data-dir is needed for {name}")
    if name in ("knot", "lock"):
        file = "knot.ply" if name == "knot" else "grayloc.ply"
        return rescale_points(load_ply(Path(data_dir) / file))
    return load_uci(data_dir, UCI_ACTIVITY[name])


# --------------------------------------------------------------------- persistence

def alpha_all(P):
    """Finite bars of Alpha(P) in degrees 0, ..., D-1, as radii (gudhi returns squared radii,
    as in code/common.py)."""
    st = gudhi.AlphaComplex(points=P).create_simplex_tree()
    st.compute_persistence()
    return [finite_bars(np.sqrt(np.asarray(st.persistence_intervals_in_dimension(k),
                                           dtype=float).reshape(-1, 2))) for k in range(D)]


def flood_all(X_t, L):
    """Finite bars of Flood(X, L) in degrees 0, ..., D-1 (code/common.py, one call per
    degree would recompute the complex, so the simplex tree is built once here)."""
    from flooder import flood_complex
    if torch.cuda.is_available():
        X_t = X_t.to("cuda")
    L_t = torch.as_tensor(L, dtype=torch.float64, device=X_t.device)
    st = flood_complex(X_t, L_t, points_per_edge=POINTS_PER_EDGE,
                       use_triton=X_t.is_cuda, return_simplex_tree=True)
    st.compute_persistence()
    return [finite_bars(st.persistence_intervals_in_dimension(k)) for k in range(D)]


def above(iv, t):
    return iv[iv[:, 1] - iv[:, 0] >= t]


def longest_bar(iv):
    k = longest(iv)
    return (np.nan, np.nan) if k is None else (iv[k, 0], iv[k, 1])


# ----------------------------------------------------------------------------- run

_DX = None


def _init(DX):
    global _DX
    _DX = DX


def _bottleneck_to_X(args):
    k, Dg = args
    return bottleneck(Dg, _DX[k])


def run(name, data_dir, jobs, only_n=None):
    cfg = DATASETS[name]
    X = np.unique(load_X(name, data_dir), axis=0)
    N = len(X)
    X_t = torch.as_tensor(X, dtype=torch.float64)
    grid = [int(round(cfg["n_min"] * np.sqrt(2) ** k)) for k in range(cfg["n_steps"])]
    grid = [n for n in grid if D + 1 <= n <= N]
    if only_n is not None:
        if only_n not in grid:
            raise SystemExit(f"--n {only_n} is not in the grid of {name}: {grid}")
        grid = [only_n]
    thr = cfg["ot_min_pers"]
    with_ot = thr is not None

    t0 = time.time()
    DX = alpha_all(X)
    DX_ot = [above(iv, thr) for iv in DX] if with_ot else None
    t_alphaX = time.time() - t0
    print(f"{name}: N = {N} distinct points, Alpha(X) in {t_alphaX:.1f} s, bars "
          + ", ".join(f"H{k}: {len(DX[k])}"
                      + (f" ({len(DX_ot[k])} with persistence >= {thr})" if with_ot else "")
                      for k in range(D)), flush=True)
    # The exact bottleneck distances to D_X dominate the time when D_X is large (about 40 s
    # each in degree 0 on Knot); they are computed in parallel, with the same values.
    pool = ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init, initargs=(DX,))

    tag = name if only_n is None else f"{name}_n{only_n}"
    out_d = ROOT / "results" / f"subsampling_{tag}_distances.csv"
    out_g = ROOT / "results" / f"subsampling_{tag}_diagrams.csv"
    common_fields = {"dataset": name, "N": N, "seed": SEED, "points_per_edge": POINTS_PER_EDGE,
                     "alphaX_seconds": t_alphaX}
    f_d_fields = list(common_fields) + ["n", "rep", "degree", "method", "B", "metric", "value",
                                        "ot_p", "ot_min_pers"]
    f_g_fields = list(common_fields) + ["n", "rep", "method", "index", "n_unique", "seconds",
                                        "degree", "birth_longest", "death_longest",
                                        "bottleneck_to_X"]
    with open(out_d, "w", newline="") as fd, open(out_g, "w", newline="") as fg:
        wd = csv.DictWriter(fd, fieldnames=f_d_fields)
        wg = csv.DictWriter(fg, fieldnames=f_g_fields)
        wd.writeheader()
        wg.writeheader()

        def dist(n, rep, k, method, B, metric, value):
            ot_info = {"ot_p": OT_P, "ot_min_pers": thr} if metric == "ot" else {}
            wd.writerow({**common_fields, "n": n, "rep": rep, "degree": k, "method": method,
                         "B": B, "metric": metric, "value": value, **ot_info})

        for n in grid:
            rng = np.random.default_rng([SEED, 3, n])      # subsamples
            rng_L = np.random.default_rng([SEED, 4, n])    # landmarks
            t_n = time.time()
            for rep in range(cfg["reps"]):
                L = np.unique(X[rng_L.integers(0, N, size=n)], axis=0)
                t1 = time.time()
                DF = flood_all(X_t, L)
                t_flood = time.time() - t1
                subs = []
                for i in range(B_MAX):
                    S = X[rng.choice(N, size=n, replace=False)]
                    t1 = time.time()
                    subs.append((alpha_all(S), time.time() - t1))

                todo = [(k, DF[k]) for k in range(D)]
                todo += [(k, DS[k]) for DS, _ in subs for k in range(D)]
                dBs = list(pool.map(_bottleneck_to_X, todo))
                dB_flood = dBs[:D]
                dB_sub = np.array(dBs[D:]).reshape(B_MAX, D)

                for k in range(D):
                    b, d = longest_bar(DF[k])
                    wg.writerow({**common_fields, "n": n, "rep": rep, "method": "flood",
                                 "index": 0, "n_unique": len(L), "seconds": t_flood,
                                 "degree": k, "birth_longest": b, "death_longest": d,
                                 "bottleneck_to_X": dB_flood[k]})
                    dist(n, rep, k, "Flood", 1, "landscape_sup",
                         landscape_sup([DF[k]], [1.0], DX[k]))
                    if with_ot:
                        dist(n, rep, k, "Flood", 1, "ot",
                             ot_dist([above(DF[k], thr)], [1.0], DX_ot[k], OT_P))
                    dist(n, rep, k, "Flood", 1, "bottleneck", dB_flood[k])

                    dB_S = []
                    for i, (DS, sec) in enumerate(subs):
                        dB_S.append(float(dB_sub[i, k]))
                        b, d = longest_bar(DS[k])
                        wg.writerow({**common_fields, "n": n, "rep": rep, "method": "alpha_sub",
                                     "index": i, "n_unique": n, "seconds": sec, "degree": k,
                                     "birth_longest": b, "death_longest": d,
                                     "bottleneck_to_X": dB_S[-1]})
                    for B in B_LIST:
                        Ds = [DS[k] for DS, _ in subs[:B]]
                        w = [1.0 / B] * B
                        dist(n, rep, k, "Chazal", B, "landscape_sup", landscape_sup(Ds, w, DX[k]))
                        if with_ot:
                            dist(n, rep, k, "CaoMonod", B, "ot",
                                 ot_dist([above(Di, thr) for Di in Ds], w, DX_ot[k], OT_P))
                        dist(n, rep, k, "Blumberg", B, "bottleneck", float(np.median(dB_S[:B])))
                fd.flush()
                fg.flush()
            print(f"{name}: n = {n} done ({time.time() - t_n:.1f} s)", flush=True)
    pool.shutdown()
    print(f"written {out_d}\nwritten {out_g}")


# ------------------------------------------------------------------------- figures

METRIC_OF = {"Chazal": "landscape_sup", "CaoMonod": "ot", "Blumberg": "bottleneck"}
COMPETITOR_COLOR = "#0B2545"
FLOOD_COLOR = "#B4593C"


def save(fig, name):
    path = ROOT / "figures" / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  written {path.name}")


def distance_figures(name, df):
    """For each competitor: one panel per degree, median over repetitions against n, with the
    5% and 95% quantiles as a band; Flood in the competitor's metric. Competitors are shown
    only for B = B_PLOT (the curves for the B in B_LIST were indistinguishable)."""
    from quadratic import log_ticks
    degrees = sorted(df["degree"].unique())
    for method, metric in METRIC_OF.items():
        if not (df["metric"] == metric).any():
            continue    # no OT on the magnetometer data
        fig, axes = plt.subplots(1, len(degrees), figsize=(4.0 * len(degrees), 3.3), squeeze=False)
        for ax, k in zip(axes[0], degrees):
            sel = (df["degree"] == k) & (df["metric"] == metric)
            for meth, B, color, ls in [("Flood", 1, FLOOD_COLOR, "-"),
                                       (method, B_PLOT, COMPETITOR_COLOR, "--")]:
                g = df[sel & (df["method"] == meth) & (df["B"] == B)].groupby("n")["value"]
                if g.ngroups == 0:
                    continue
                med, lo, hi = g.median(), g.quantile(0.05), g.quantile(0.95)
                ax.plot(med.index, med.values, ls, color=color, lw=1.2, label=meth)
                ax.fill_between(med.index, lo.values, hi.values, color=color, alpha=0.15, lw=0)
            ax.set(xscale="log", yscale="log", xlabel=r"$n$", title=f"degree {k}")
            log_ticks(ax)
        axes[0][0].set_ylabel(metric)
        axes[0][0].legend(fontsize=7)
        save(fig, f"subsampling_{name}_{metric}")


def figures():
    res = ROOT / "results"
    for name in DATASETS:
        ps = sorted(res.glob(f"subsampling_{name}_distances.csv")) \
            + sorted(res.glob(f"subsampling_{name}_n*_distances.csv"))
        if ps:
            print(name, [p.name for p in ps])
            distance_figures(name, pd.concat([pd.read_csv(p) for p in ps], ignore_index=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["run", "figures"])
    parser.add_argument("--dataset", choices=list(DATASETS))
    parser.add_argument("--data-dir")
    parser.add_argument("--n", type=int, help="run only this n of the grid")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(),
                        help="processes for the bottleneck distances (default: all CPUs)")
    args = parser.parse_args()
    if args.part == "figures":
        figures()
    elif args.dataset is None:
        parser.error("run needs --dataset")
    else:
        run(args.dataset, args.data_dir, args.jobs, args.n)


if __name__ == "__main__":
    main()
