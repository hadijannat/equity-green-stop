from __future__ import annotations

import numpy as np


def gini(values: np.ndarray) -> float:
    """Compute Gini coefficient for non-negative values."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 0.0
    if np.all(v == 0):
        return 0.0
    v = np.clip(v, 0.0, None)
    v_sorted = np.sort(v)
    n = v_sorted.size
    cum = np.cumsum(v_sorted)
    g = (n + 1 - 2 * np.sum(cum) / cum[-1]) / n
    return float(g)


def hypervolume_2d(F: np.ndarray, ref: tuple[float, float]) -> float:
    """Hypervolume for 2D minimization with a given reference point."""
    if F.size == 0:
        return 0.0
    # Keep only non-dominated points for numerical stability
    F_nd = nondominated(F)
    # Sort by f1 ascending
    F_nd = F_nd[np.argsort(F_nd[:, 0])]
    hv = 0.0
    prev_f2 = ref[1]
    for f1, f2 in F_nd:
        width = max(0.0, ref[0] - f1)
        height = max(0.0, prev_f2 - f2)
        hv += width * height
        prev_f2 = min(prev_f2, f2)
    return float(hv)


def nondominated(F: np.ndarray) -> np.ndarray:
    """Return non-dominated subset (minimization)."""
    n = F.shape[0]
    if n == 0:
        return F
    less_equal = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    less = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dominates = less_equal & less
    mask = ~dominates.any(axis=0)
    return F[mask]


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """Crowding distance for minimization; larger is better."""
    n, m = F.shape
    if n == 0:
        return np.array([])
    dist = np.zeros(n, dtype=float)
    for k in range(m):
        idx = np.argsort(F[:, k])
        dist[idx[0]] = np.inf
        dist[idx[-1]] = np.inf
        fmin = F[idx[0], k]
        fmax = F[idx[-1], k]
        if fmax - fmin == 0:
            continue
        for i in range(1, n - 1):
            dist[idx[i]] += (F[idx[i + 1], k] - F[idx[i - 1], k]) / (fmax - fmin)
    return dist


def fast_non_dominated_sort(F: np.ndarray) -> list[np.ndarray]:
    """Simple non-dominated sorting, returns list of fronts (indices)."""
    n = F.shape[0]
    if n == 0:
        return []
    less_equal = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    less = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dominates = less_equal & less

    n_dom = dominates.sum(axis=0).astype(int)
    fronts: list[np.ndarray] = []
    current = np.where(n_dom == 0)[0]

    while current.size > 0:
        fronts.append(current)
        # Reduce domination count for points dominated by current front
        n_dom = n_dom - dominates[current].sum(axis=0)
        n_dom[current] = -1
        current = np.where(n_dom == 0)[0]

    return fronts
