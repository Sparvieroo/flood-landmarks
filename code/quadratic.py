"""Homology of the sampled set at quadratic scale (Section 6.3).

X is a uniform sample of N points of a shape M of code/common.py, of reach tau, and the
landmarks L are n independent uniform draws from X (with repetition). D is the ambient
dimension and the bars are taken in degree D - 1. eps_X = max_{p in M} d(p, X) is
estimated on a dense deterministic sample of M.

births:   for every n on a geometric grid of ratio sqrt(2) and every repetition, records
          the covering radius delta_L = max_{x in X} d(x, L), the longest bar of
          Flood(X, L) and of Alpha(L), and, for Flood, the largest
          min(d, tau) - max(b, s_*) over the other bars born before tau, where
          s_* = eps_X + tau - sqrt(tau^2 - (eps_X + delta_L)^2).
required: for a grid of scales eta, fixed as fractions of tau and the same for both
          complexes, records the birth of the longest bar over R draws of n landmarks,
          for n on a geometric grid. For each complex, the grid starts at a fixed n,
          goes down until the 95% quantile of the births is above the largest eta, and
          goes up until it is below the smallest eta. A draw without a bar counts as an
          infinite birth.
figures:  from the CSVs of all shapes, writes the births against delta_L for each
          shape, the number of landmarks needed against eta / tau for all shapes
          (colour for the shape, solid line for Flood, dashed line for Alpha), and the
          largest excess of the other Flood bars over eps_X; prints the fitted log-log
          slopes and the check of Theorem 10 (iii). Slopes are fitted only where
          delta_L <= FIT_MAX * tau and the Flood birth is at least FLOOR * eps_X.

Flood runs on a GPU if one is available, otherwise on the CPU (see code/common.py).

Usage, from the folder flood-landmarks:
    python -B code/quadratic.py births --shape circle      (circle, ellipse, sphere, torus)
    python -B code/quadratic.py required --shape circle
    python -B code/quadratic.py figures
Output (overwritten if it exists): results/quadratic_<shape>_births.csv,
results/quadratic_<shape>_required.csv, figures/quadratic_births_<shape>.pdf,
figures/quadratic_required.pdf, figures/quadratic_excess.pdf.
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.spatial import KDTree

from common import (SHAPES, POINTS_PER_EDGE, sample_X, eps_X, flood_intervals,
                    alpha_intervals, longest, s_star, excess)

ROOT = Path(__file__).resolve().parent.parent
SEED = 0
BIRTHS = {
    "circle": {"N": 20_000, "n_min": 8, "n_steps": 11, "reps": 50},
    "ellipse": {"N": 20_000, "n_min": 8, "n_steps": 13, "reps": 50},
    "sphere": {"N": 20_000, "n_min": 16, "n_steps": 11, "reps": 20},
    "torus": {"N": 120_000, "n_min": 32, "n_steps": 15, "reps": 10},
}
REQUIRED = {
    "circle": {"N": 20_000, "reps": 50, "eta": (0.01, 0.3, 8),
               "start": {"flood": 8, "alpha": 8}, "ratio": {"flood": 2**0.25, "alpha": 2**0.25}},
    "ellipse": {"N": 20_000, "reps": 50, "eta": (0.02, 0.3, 8),
                "start": {"flood": 8, "alpha": 8}, "ratio": {"flood": 2**0.25, "alpha": 2**0.25}},
    "sphere": {"N": 20_000, "reps": 20, "eta": (0.13, 0.3, 5),
               "start": {"flood": 32, "alpha": 16}, "ratio": {"flood": 2**0.5, "alpha": 2**0.25}},
    "torus": {"N": 120_000, "reps": 10, "eta": (0.13, 0.3, 5),
              "start": {"flood": 64, "alpha": 32}, "ratio": {"flood": 2**0.5, "alpha": 2**0.25}},
}
LEVEL = 0.95
FLOOD_COLOR, ALPHA_COLOR = "#B4593C", "#2E4A6B"
SHAPE_STYLE = {"circle": ("#2E4A6B", "o"), "ellipse": ("#B4593C", "s"),
               "sphere": ("#5B8C5A", "^"), "torus": ("#8E6BB0", "D")}
FIT_MAX = 0.3
FLOOR = 2.0
Y_MIN = -5.0  # lower limit of the y axis of quadratic_excess.pdf


# ----------------------------------------------------------------------------- births

def births(shape):
    cfg, shp = BIRTHS[shape], SHAPES[shape]
    N, reps, tau = cfg["N"], cfg["reps"], shp["tau"]
    deg = shp["D"] - 1
    grid = [int(round(cfg["n_min"] * np.sqrt(2) ** k)) for k in range(cfg["n_steps"])]

    t0 = time.time()
    X = sample_X(shape, N, SEED)
    X_t = torch.as_tensor(X, dtype=torch.float64)
    eX = eps_X(shape, X)
    iv = alpha_intervals(X, deg)
    aX = iv[longest(iv), 0]
    print(f"{shape}: tau = {tau}, eps_X = {eX:.4f}, birth in Alpha(X) = {aX:.4f}"
          f" ({time.time() - t0:.1f} s)")
    rng = np.random.default_rng(SEED + 2)

    out = ROOT / "results" / f"quadratic_{shape}_births.csv"
    fields = ["shape", "N", "seed", "points_per_edge", "tau", "eps_X", "alphaX_birth",
              "n", "rep", "n_unique", "delta_L", "s_star", "flood_birth", "flood_death",
              "flood_excess", "alpha_birth", "alpha_death", "flood_seconds"]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for n in grid:
            t_n = time.time()
            for rep in range(reps):
                L = np.unique(X[rng.integers(0, N, size=n)], axis=0)
                delta_L = KDTree(L).query(X)[0].max()
                s = s_star(delta_L, eX, tau, shp["nu"])
                t1 = time.time()
                fiv = flood_intervals(X_t, L, deg)
                t_flood = time.time() - t1
                aiv = alpha_intervals(L, deg)
                kf, ka = longest(fiv), longest(aiv)
                writer.writerow({
                    "shape": shape, "N": N, "seed": SEED,
                    "points_per_edge": POINTS_PER_EDGE, "tau": tau, "eps_X": eX,
                    "alphaX_birth": aX, "n": n, "rep": rep, "n_unique": len(L),
                    "delta_L": delta_L, "s_star": s,
                    "flood_birth": np.nan if kf is None else fiv[kf, 0],
                    "flood_death": np.nan if kf is None else fiv[kf, 1],
                    "flood_excess": excess(fiv, kf, s, tau, shp["nu"]),
                    "alpha_birth": np.nan if ka is None else aiv[ka, 0],
                    "alpha_death": np.nan if ka is None else aiv[ka, 1],
                    "flood_seconds": t_flood,
                })
            f.flush()
            print(f"{shape}: n = {n} done ({time.time() - t_n:.1f} s)")
    print(f"written {out}")


# --------------------------------------------------------------------------- required

def quantile(births):
    """95% quantile of the births; a draw without a bar in degree D-1 counts as infinite."""
    b = np.asarray(births, dtype=float)
    return np.quantile(np.where(np.isnan(b), np.inf, b), LEVEL, method="higher")


def required(shape):
    cfg, shp = REQUIRED[shape], SHAPES[shape]
    N, reps, tau, D = cfg["N"], cfg["reps"], shp["tau"], shp["D"]
    deg = D - 1
    eta_min, eta_max, n_eta = tau * cfg["eta"][0], tau * cfg["eta"][1], cfg["eta"][2]

    X = sample_X(shape, N, SEED)
    X_t = torch.as_tensor(X, dtype=torch.float64)
    rng = np.random.default_rng(SEED + 1)

    out = ROOT / "results" / f"quadratic_{shape}_required.csv"
    fields = ["shape", "N", "seed", "points_per_edge", "level", "eta_min", "eta_max", "n_eta",
              "complex", "n", "rep", "n_unique", "delta_L", "birth"]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for cplx in ["flood", "alpha"]:

            def run(n):
                t_n = time.time()
                births = []
                for rep in range(reps):
                    L = np.unique(X[rng.integers(0, N, size=n)], axis=0)
                    delta_L = KDTree(L).query(X)[0].max()
                    iv = flood_intervals(X_t, L, deg) if cplx == "flood" else alpha_intervals(L, deg)
                    k = longest(iv)
                    b = np.nan if k is None else iv[k, 0]
                    births.append(b)
                    writer.writerow({
                        "shape": shape, "N": N, "seed": SEED,
                        "points_per_edge": POINTS_PER_EDGE, "level": LEVEL,
                        "eta_min": eta_min, "eta_max": eta_max, "n_eta": n_eta,
                        "complex": cplx, "n": n, "rep": rep, "n_unique": len(L),
                        "delta_L": delta_L, "birth": b,
                    })
                f.flush()
                q = quantile(births)
                print(f"{shape}, {cplx}: n = {n}, 95% quantile of the birth = {q:.4f}"
                      f" ({time.time() - t_n:.1f} s)")
                return q

            ratio = cfg["ratio"][cplx]
            n_start = cfg["start"][cplx]
            q_start = run(n_start)
            # downwards, until the quantile is above the largest eta
            n_real, q = float(n_start), q_start
            while q <= eta_max and int(round(n_real / ratio)) >= D + 1:
                n_real /= ratio
                q = run(int(round(n_real)))
            # upwards, until the quantile is below the smallest eta
            n_real, q = float(n_start), q_start
            while q >= eta_min:
                n_real *= ratio
                n = int(round(n_real))
                if n > N // 2:
                    print(f"{shape}, {cplx}: stopped at n = {n} > N/2")
                    break
                q = run(n)
    print(f"written {out}")


# ---------------------------------------------------------------------------- figures

def s_star_curve(delta, eX, tau, nu=0.0):
    t = eX + delta + nu
    out = np.full_like(t, np.nan, dtype=float)
    ok = t < tau
    out[ok] = eX + nu + tau - np.sqrt(tau**2 - t[ok] ** 2)
    return out


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 2:
        return np.nan
    return np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0]


def required_n(q, etas):
    """Smallest n with 95% quantile <= eta, interpolated in log-log between grid points."""
    ns, qs = q.index.to_numpy(float), q.to_numpy(float)
    out = []
    for eta in etas:
        hit = np.nonzero(qs <= eta)[0]
        if len(hit) == 0:
            out.append(np.nan)
            continue
        i = hit[0]
        if i == 0 or not np.isfinite(qs[i - 1]):
            out.append(ns[i])
            continue
        t = (np.log(eta) - np.log(qs[i - 1])) / (np.log(qs[i]) - np.log(qs[i - 1]))
        out.append(np.exp(np.log(ns[i - 1]) + t * (np.log(ns[i]) - np.log(ns[i - 1]))))
    return np.array(out)


def log_ticks(ax, which="xy"):
    coarse = [k * 10.0**e for e in range(-5, 5) for k in (1, 2, 5)]
    fine = [k * 10.0**e for e in range(-5, 5) for k in (1, 1.5, 2, 3, 5, 7)]
    axes = [(ax.xaxis, ax.get_xlim())] if "x" in which else []
    axes += [(ax.yaxis, ax.get_ylim())] if "y" in which else []
    for axis, (lo, hi) in axes:
        ticks = [t for t in coarse if lo <= t <= hi]
        if len(ticks) < 3:
            ticks = [t for t in fine if lo <= t <= hi]
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(NullLocator())


def report(name, sf, sa, ef, ea):
    ratio = sf / sa if abs(ef) > abs(ea) else sa / sf
    print(f"  {name}: Flood {sf:.3f}, Alpha {sa:.3f}, ratio {ratio:.2f}"
          f" (without log factors: {ef:.3f}, {ea:.3f}, ratio 2)")


def save(fig, name):
    path = ROOT / "figures" / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  written {path.name}")


def births_figure(shape, df):
    tau = SHAPES[shape]["tau"]
    b = SHAPES[shape]["D"] - 1  # dimension of M
    eX, aX = df["eps_X"].iloc[0], df["alphaX_birth"].iloc[0]
    floor = FLOOR * eX
    print(f"  eps_X = {eX:.4f}, birth in Alpha(X) = {aX:.4f}")

    meds = {col: df.groupby("n")[col].median() for col in ["flood_birth", "alpha_birth"]}
    dmed = df.groupby("n")["delta_L"].median()
    keep = (dmed <= FIT_MAX * tau) & (meds["flood_birth"] >= floor)
    ns = dmed.index[keep].to_numpy()
    report(f"birth against n, n in {[int(v) for v in ns]}",
           slope(ns, meds["flood_birth"][keep]), slope(ns, meds["alpha_birth"][keep]),
           -2 / b, -1 / b)

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.scatter(df["delta_L"], df["flood_birth"], s=6, color=FLOOD_COLOR, alpha=0.5, label="Flood")
    ax.scatter(df["delta_L"], df["alpha_birth"], s=6, color=ALPHA_COLOR, alpha=0.5, label="Alpha")
    d = np.geomspace(df["delta_L"].min(), df["delta_L"].max(), 300)
    ax.plot(d, s_star_curve(d, eX, tau, SHAPES[shape]["nu"]), "k--", lw=1, label=r"$s_*(\delta_L)$")
    ax.plot(d, d, "k:", lw=1, label=r"$\delta_L$")
    ax.axhline(aX, color="k", lw=0.8, ls="-.", label=r"Alpha$(X)$")
    ax.set(xscale="log", yscale="log", xlabel=r"$\delta_L$", ylabel="birth")
    log_ticks(ax)
    ax.legend(fontsize=8)
    save(fig, f"quadratic_births_{shape}")
    sel = (df["delta_L"] <= FIT_MAX * tau) & (df["flood_birth"] >= floor)
    report("birth against delta_L",
           slope(df.loc[sel, "delta_L"], df.loc[sel, "flood_birth"]),
           slope(df.loc[sel, "delta_L"], df.loc[sel, "alpha_birth"]), 2.0, 1.0)


def required_numbers(shape, req):
    tau = SHAPES[shape]["tau"]
    b = SHAPES[shape]["D"] - 1
    level = float(req["level"].iloc[0])
    etas = np.geomspace(req["eta_min"].iloc[0], req["eta_max"].iloc[0], int(req["n_eta"].iloc[0]))
    nreq = {}
    for cplx in ["flood", "alpha"]:
        q = (req[req["complex"] == cplx].groupby("n")["birth"]
             .apply(lambda v: np.quantile(v.fillna(np.inf), level, method="higher"))
             .sort_index())
        nreq[cplx] = required_n(q, etas)
        print(f"  required n, {cplx}: " + ", ".join(
            f"{e:.3g}: {v:.0f}" for e, v in zip(etas, nreq[cplx])))
    report("required n against eta", slope(etas, nreq["flood"]),
           slope(etas, nreq["alpha"]), -b / 2, -b)
    return etas / tau, nreq


def required_figure(reqs):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for shape, (x, nreq) in reqs.items():
        c, m = SHAPE_STYLE[shape]
        ax.plot(x, nreq["flood"], "-", marker=m, color=c, ms=4, lw=1.2)
        ax.plot(x, nreq["alpha"], "--", marker=m, color=c, ms=4, lw=1.2, mfc="none")
    handles = [plt.Line2D([], [], color=SHAPE_STYLE[s][0], marker=SHAPE_STYLE[s][1], ls="", label=s)
               for s in reqs]
    handles += [plt.Line2D([], [], color="k", ls="-", label="Flood"),
                plt.Line2D([], [], color="k", ls="--", label="Alpha")]
    ax.set(xscale="log", yscale="log", xlabel=r"$\eta/\tau$", ylabel=r"$n$")
    ax.set_ylim(top=2e5)
    log_ticks(ax)
    ax.legend(handles=handles, fontsize=8, loc="upper left", ncol=2)
    save(fig, "quadratic_required")


def excess_figure(dfs):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    print("check of Theorem 10 (iii): bars other than the class of M, excess / eps_X")
    y_top = 2.0
    for shape, df in dfs.items():
        tau = SHAPES[shape]["tau"]
        ok = df["flood_excess"].notna()
        x = df.loc[ok, "delta_L"] / tau
        y = df.loc[ok, "flood_excess"] / (df["eps_X"].iloc[0] + SHAPES[shape]["nu"])
        c, m = SHAPE_STYLE[shape]
        ax.scatter(x, y, s=8, color=c, marker=m, alpha=0.6, label=shape)
        y_top = max(y_top, 1.1 * y.max())
        print(f"  {shape}: {ok.sum()} draws with other bars, max {y.max():.2f},"
              f" above 1: {(y > 1).sum()}, below {Y_MIN:g} (not shown): {(y < Y_MIN).sum()}")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_ylim(bottom=Y_MIN, top=y_top)
    ax.set(xscale="log", xlabel=r"$\delta_L/\tau$",
           ylabel=r"$(\min(d,\tau-\nu)-\max(b,s_*))/(\varepsilon_X+\nu)$")
    log_ticks(ax, "x")
    ax.legend(fontsize=8)
    save(fig, "quadratic_excess")


def figures():
    dfs, reqs = {}, {}
    for shape in SHAPES:
        p1 = ROOT / "results" / f"quadratic_{shape}_births.csv"
        p2 = ROOT / "results" / f"quadratic_{shape}_required.csv"
        if not (p1.exists() or p2.exists()):
            continue
        print(f"{shape} (b = {SHAPES[shape]['D'] - 1}, tau = {SHAPES[shape]['tau']})")
        if p1.exists():
            dfs[shape] = pd.read_csv(p1)
            births_figure(shape, dfs[shape])
        if p2.exists():
            reqs[shape] = required_numbers(shape, pd.read_csv(p2))
    if reqs:
        required_figure(reqs)
    if dfs:
        excess_figure(dfs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["births", "required", "figures"])
    parser.add_argument("--shape", choices=list(SHAPES))
    args = parser.parse_args()
    if args.part == "figures":
        figures()
    elif args.shape is None:
        parser.error(f"{args.part} needs --shape")
    else:
        (births if args.part == "births" else required)(args.shape)


if __name__ == "__main__":
    main()
