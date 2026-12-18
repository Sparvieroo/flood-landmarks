"""Shapes, sampling and persistence helpers shared by the experiment scripts.

The four sets M: unit circle and ellipse with semi-axes 1 and 0.5 in R^2, unit
sphere and torus with radii R = 1, r = 0.5 in R^3. Each has beta_{D-1}(M) = 1.
Reach: 1 for circle and sphere, b^2/a = 0.25 for the ellipse (smallest radius of
curvature), min(r, R - r) = 0.5 for the torus. X is a uniform sample of M (with
respect to length or area), drawn from numpy.random.default_rng(seed).
"""

import gudhi
import numpy as np
import torch
from flooder import flood_complex
from scipy.spatial import KDTree

POINTS_PER_EDGE = 30
A_ELL, B_ELL = 1.0, 0.5
R_TOR, r_TOR = 1.0, 0.5

NU = 1e-9  # radius of the perturbation of the circle and sphere samples (general position)


def _perturb(rng, X):
    """Move each point by less than NU, uniformly in the open ball of radius NU."""
    u = rng.standard_normal(X.shape)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    rad = NU * rng.random(len(X)) ** (1 / X.shape[1])
    return X + rad[:, None] * u


def _circle(rng, N):
    t = 2 * np.pi * rng.random(N)
    return _perturb(rng, np.stack([np.cos(t), np.sin(t)], axis=1))


def _sphere(rng, N):
    x = rng.standard_normal((N, 3))
    return _perturb(rng, x / np.linalg.norm(x, axis=1, keepdims=True))


def _ellipse_points(t):
    return np.stack([A_ELL * np.cos(t), B_ELL * np.sin(t)], axis=1)


def _ellipse(rng, N):
    out = []
    while sum(len(o) for o in out) < N:
        t = 2 * np.pi * rng.random(N)
        speed = np.sqrt((A_ELL * np.sin(t)) ** 2 + (B_ELL * np.cos(t)) ** 2)
        out.append(t[rng.random(N) * max(A_ELL, B_ELL) <= speed])
    return _ellipse_points(np.concatenate(out)[:N])


def _torus_points(u, v):
    w = R_TOR + r_TOR * np.cos(v)
    return np.stack([w * np.cos(u), w * np.sin(u), r_TOR * np.sin(v)], axis=1)


def _torus(rng, N):
    us, vs = [], []
    while sum(len(u) for u in us) < N:
        u, v = 2 * np.pi * rng.random(N), 2 * np.pi * rng.random(N)
        keep = rng.random(N) * (R_TOR + r_TOR) <= R_TOR + r_TOR * np.cos(v)
        us.append(u[keep])
        vs.append(v[keep])
    return _torus_points(np.concatenate(us)[:N], np.concatenate(vs)[:N])


def _circle_ref():
    t = 2 * np.pi * np.arange(1_000_000) / 1_000_000
    return np.stack([np.cos(t), np.sin(t)], axis=1)


def _sphere_ref():
    m = 2_000_000
    i = np.arange(m) + 0.5
    z = 1 - 2 * i / m
    phi = np.pi * (1 + np.sqrt(5)) * i
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def _ellipse_ref():
    return _ellipse_points(2 * np.pi * np.arange(2_000_000) / 2_000_000)


def _torus_ref():
    u, v = np.meshgrid(2 * np.pi * np.arange(3000) / 3000, 2 * np.pi * np.arange(1500) / 1500)
    return _torus_points(u.ravel(), v.ravel())


SHAPES = {
    "circle": {"D": 2, "tau": 1.0, "sample": _circle, "reference": _circle_ref, "nu": NU},
    "ellipse": {"D": 2, "tau": B_ELL**2 / A_ELL, "sample": _ellipse, "reference": _ellipse_ref, "nu": 0.0},
    "sphere": {"D": 3, "tau": 1.0, "sample": _sphere, "reference": _sphere_ref, "nu": NU},
    "torus": {"D": 3, "tau": min(r_TOR, R_TOR - r_TOR), "sample": _torus, "reference": _torus_ref, "nu": 0.0},
}


def sample_X(shape, N, seed):
    return SHAPES[shape]["sample"](np.random.default_rng(seed), N)


def eps_X(shape, X):
    """max_{p in M} d(p, X), estimated on a dense deterministic sample of M."""
    return KDTree(X).query(SHAPES[shape]["reference"]())[0].max()


def flood_intervals(X_t, L, deg):
    """Flood persistence in degree deg; on a GPU if one is available (Triton kernels),
    otherwise on the CPU."""
    if torch.cuda.is_available():
        X_t = X_t.to("cuda")
    L_t = torch.as_tensor(L, dtype=torch.float64, device=X_t.device)
    st = flood_complex(X_t, L_t, points_per_edge=POINTS_PER_EDGE,
                       use_triton=X_t.is_cuda, return_simplex_tree=True)
    st.compute_persistence()
    return np.asarray(st.persistence_intervals_in_dimension(deg), dtype=float).reshape(-1, 2)


def alpha_intervals(P, deg):
    """Alpha persistence of the point set P, as radii (gudhi returns squared radii)."""
    st = gudhi.AlphaComplex(points=P).create_simplex_tree()
    st.compute_persistence()
    iv = np.asarray(st.persistence_intervals_in_dimension(deg), dtype=float).reshape(-1, 2)
    return np.sqrt(iv)


def longest(iv):
    """Index of the longest bar, or None if there is no bar."""
    return None if len(iv) == 0 else int(np.argmax(iv[:, 1] - iv[:, 0]))


def s_star(delta_L, eX, tau, nu=0.0):
    """eps_X + nu + tau - sqrt(tau^2 - (eps_X + delta_L + nu)^2), nan if eps_X + delta_L + nu >= tau."""
    t = eX + delta_L + nu
    return eX + nu + tau - np.sqrt(tau**2 - t**2) if t < tau else np.nan


def excess(iv, k, s, tau, nu=0.0):
    """max over the bars other than the k-th, born before tau - nu, of min(d, tau - nu) - max(b, s)."""
    if k is None or not np.isfinite(s):
        return np.nan
    top = tau - nu
    other = np.delete(iv, k, axis=0)
    other = other[other[:, 0] < top]
    if len(other) == 0:
        return np.nan
    return float(np.max(np.minimum(other[:, 1], top) - np.maximum(other[:, 0], s)))
