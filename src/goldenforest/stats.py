"""
Inference for event trades (PLAN section 5.1).

clusters(T_ms, gap_ms=300_000): cluster id per event; events of any symbol whose decision times are within gap_ms of
    the previous one (single linkage in time) share a cluster.
stationary_bootstrap_ci(daily, stat=np.mean, mean_block=5): percentile interval of a statistic of daily returns by
    the stationary bootstrap (Politis-Romano), resampling days in blocks of geometric length.
sign_permutation_p(pnl, cluster): one-sided p-value that the mean of `pnl` is no larger than under random signs,
    flipping the sign of whole clusters (the direction choice has no skill). pnl is the signed trade result.
"""

from __future__ import annotations

import numpy as np


def clusters(t_ms: np.ndarray, gap_ms: int = 300_000) -> np.ndarray:
    order = np.argsort(t_ms, kind="stable")
    t = np.asarray(t_ms)[order]
    cid = np.concatenate([[0], np.cumsum(np.diff(t) > gap_ms)])
    out = np.empty_like(cid)
    out[order] = cid
    return out


def stationary_bootstrap_ci(daily: np.ndarray, stat=np.mean, mean_block: float = 5.0, n_boot: int = 5000,
                            alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(daily, float)
    n = len(x)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, np.int64)
        idx[0] = rng.integers(n)
        new = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for i in range(1, n):
            idx[i] = starts[i] if new[i] else (idx[i - 1] + 1) % n
        stats[b] = stat(x[idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def sign_permutation_p(pnl: np.ndarray, cluster: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    pnl = np.asarray(pnl, float)
    _, inv = np.unique(cluster, return_inverse=True)
    sums = np.bincount(inv, weights=pnl)
    obs = sums.sum()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(sums)))
    null = signs @ sums
    return float((1 + np.sum(null >= obs)) / (n_perm + 1))
