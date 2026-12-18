"""Exact distances between persistence diagrams and their averages (objective (b)).

All diagrams are arrays of shape (k, 2) of finite bars [b, d) with b < d; essential bars and
bars of length zero are removed by finite_bars() before any distance is computed.

landscape_sup(diagrams, weights, ref)
    sup_t |sum_i w_i lambda_{D_i}(t) - lambda_ref(t)|, with lambda_D = lambda_D(1, .) the
    first persistence landscape (Chazal et al. 2015, eq. (3) with k = 1). Computed exactly,
    without a grid: see the comments in _envelope().
ot_dist(diagrams, weights, ref, p)
    OT_p between the measure sum_i w_i sum_{x in D_i} delta_x and the diagram ref, with the
    L-infinity ground metric and the diagonal as a reservoir (the partial transport of Cao and
    Monod, ApproxPH.wass_dist, without their 50 x 50 grid and without Sinkhorn
    regularization). Returns the p-th root. With a single diagram of weight 1 it is the
    p-Wasserstein distance between diagrams with internal_p = inf.
bottleneck(D, ref)
    gudhi.bottleneck_distance with the default e (exact, up to the smallest positive
    double); e = 0 gives the same value but is up to 40 times slower on 20000 bars.
"""

import gudhi
import numpy as np
import ot


def finite_bars(iv):
    iv = np.asarray(iv, dtype=float).reshape(-1, 2)
    return iv[np.isfinite(iv[:, 1]) & (iv[:, 1] > iv[:, 0])]


# --------------------------------------------------------------------------- landscape

def _envelope(iv):
    """Bars whose tent is not below another tent, sorted by birth.

    The tent of [b, d) is t -> max(0, min(t - b, d - t)). The tent of [b_i, d_i) lies below
    the tent of [b_j, d_j) if and only if [b_i, d_i] is contained in [b_j, d_j]. The bars
    left after removing contained ones have strictly increasing births, deaths and midpoints.
    """
    iv = finite_bars(iv)
    if len(iv) == 0:
        return iv
    iv = iv[np.lexsort((-iv[:, 1], iv[:, 0]))]  # birth ascending, death descending
    keep = iv[:, 1] > np.maximum.accumulate(np.r_[-np.inf, iv[:-1, 1]])
    return iv[keep]


def _knots(env):
    """Breakpoints of lambda(1, .): births, midpoints, deaths, and the crossing
    (d_i + b_{i+1}) / 2 of consecutive overlapping tents."""
    if len(env) == 0:
        return np.empty(0)
    b, d = env[:, 0], env[:, 1]
    cross = (d[:-1] + b[1:]) / 2
    return np.concatenate([b, (b + d) / 2, d, cross[b[1:] < d[:-1]]])


def _eval(env, t):
    """lambda(1, t) at the points t. With increasing midpoints m_i, min(t - b_i, d_i - t)
    is maximal at i = searchsorted(m, t) or at the index before it."""
    t = np.asarray(t, dtype=float)
    if len(env) == 0:
        return np.zeros_like(t)
    b, d = env[:, 0], env[:, 1]
    i = np.searchsorted((b + d) / 2, t)
    out = np.zeros_like(t)
    for j in (np.clip(i - 1, 0, len(env) - 1), np.clip(i, 0, len(env) - 1)):
        out = np.maximum(out, np.minimum(t - b[j], d[j] - t))
    return out


def landscape_sup(diagrams, weights, ref):
    envs = [_envelope(D) for D in diagrams]
    env_ref = _envelope(ref)
    t = np.unique(np.concatenate([_knots(e) for e in envs + [env_ref]]))
    if len(t) == 0:
        return 0.0
    f = sum(w * _eval(e, t) for w, e in zip(weights, envs))
    return float(np.max(np.abs(f - _eval(env_ref, t))))


# ----------------------------------------------------------------------------------- OT

def ot_dist(diagrams, weights, ref, p):
    xs = [finite_bars(D) for D in diagrams]
    a = np.concatenate([np.full(len(x), w, dtype=float) for x, w in zip(xs, weights)])
    x = np.concatenate(xs) if xs else np.empty((0, 2))
    y = finite_bars(ref)
    c = np.ones(len(y))
    if len(x) == 0 and len(y) == 0:
        return 0.0
    cost = np.zeros((len(x) + 1, len(y) + 1))
    cost[:-1, :-1] = np.max(np.abs(x[:, None, :] - y[None, :, :]), axis=2) ** p
    cost[:-1, -1] = ((x[:, 1] - x[:, 0]) / 2) ** p
    cost[-1, :-1] = ((y[:, 1] - y[:, 0]) / 2) ** p
    # Total mass M = |x|_a + |y|. The optimal cost is linear in the mass, so the problem is
    # solved with masses normalized to 1 (what POT expects) and multiplied back by M. The
    # reservoir masses are set so that the two sums coincide exactly.
    M = a.sum() + c.sum()
    src = np.r_[a, c.sum()] / M
    dst = np.r_[c / M, 0.0]
    dst[-1] = src.sum() - dst[:-1].sum()
    scale = cost.max()
    if scale == 0:
        return 0.0
    val, log = ot.emd2(src, dst, cost / scale, numItermax=10_000_000, log=True)
    if log.get("warning") is not None:
        # never write a value from a solver that did not reach the optimum
        raise RuntimeError(f"ot.emd2 did not reach the optimum: {log['warning']}")
    return float((val * scale * M) ** (1 / p))


def bottleneck(D, ref):
    return float(gudhi.bottleneck_distance(finite_bars(D), finite_bars(ref)))
