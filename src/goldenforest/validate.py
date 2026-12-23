"""
Shared validation tools for every Dev experiment (roadmap step 2). Day-level blocks everywhere: rows of one day stay together.

p_right(obs, null)                 one-sided Monte Carlo p-value, (1 + #null >= obs) / (1 + n)
shift_labels(y, day, rng)          labels moved by a random number of whole days (circular): no link to the features, while the
                                   cross-section and the overlap of the labels survive
fake_events(idx, month, offs, rng) event days moved by one random offset per month, the same for all event types
plant(y, signal, ic)               labels with a known correlation `ic` to `signal`, same mean and variance
paired_sharpe(a, b)                Sharpe(a) - Sharpe(b), both series resampled on the same day blocks
seed_groups(preds, score, k)       score of the full seed mean and of each disjoint group of k seeds
log_dev(...)                       one line in research/dev_ledger.jsonl per Dev experiment, with the number of configurations scored
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from goldenforest.trials import _git

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "research" / "dev_ledger.jsonl"


def p_right(obs: float, null: np.ndarray) -> float:
    null = np.asarray(null, float)
    if not np.isfinite(obs) or not np.isfinite(null).all():
        raise ValueError("non-finite statistic")
    return float((1 + np.sum(null >= obs)) / (1 + len(null)))


def shift_labels(y: np.ndarray, day: np.ndarray, rng: np.random.Generator, min_shift: int = 120) -> np.ndarray:
    """y: rows sorted by day; every day must hold the same number of rows (a balanced panel, NaN allowed)."""
    y = np.asarray(y, float)
    d, n = np.unique(day, return_counts=True)
    if len(set(n)) != 1 or (np.diff(day.astype("int64")) < 0).any():
        raise ValueError("needs a balanced panel sorted by day")
    if len(d) <= 2 * min_shift:
        raise ValueError("too few days for this min_shift")
    k = int(rng.integers(min_shift, len(d) - min_shift + 1))
    return np.roll(y.reshape(len(d), n[0], *y.shape[1:]), k, axis=0).reshape(y.shape)


def fake_events(idx: dict[str, np.ndarray], month: np.ndarray, offs: list[int], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """idx: event -> positions on the day grid; month: month code of every grid day. Use offsets of 5 days to keep the weekday."""
    u, inv = np.unique(month, return_inverse=True)
    o = rng.choice(offs, len(u))
    out = {}
    for e, i in idx.items():
        q = i + o[inv[i]]
        out[e] = np.unique(q[(q >= 0) & (q < len(month))])
    return out


def plant(y: np.ndarray, signal: np.ndarray, ic: float) -> np.ndarray:
    y, s = np.asarray(y, float), np.asarray(signal, float)
    s = s - s.mean()
    r = y - y.mean()
    s = s - r * (r @ s) / (r @ r)  # orthogonal to y, so the planted correlation is exact
    return y.mean() + r.std() * (np.sqrt(1 - ic**2) * r / r.std() + ic * s / s.std())


def _sharpe(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return v.mean(axis) / v.std(axis, ddof=1) * np.sqrt(252)


def paired_sharpe(a: np.ndarray, b: np.ndarray, block: int = 21, n_boot: int = 5000, level: float = 0.90, seed: int = 0) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("series must be aligned and finite")
    rng = np.random.default_rng(seed)
    n = len(a)
    d = np.empty(n_boot)
    for i in range(n_boot):
        ix = ((rng.integers(0, n, n // block + 1)[:, None] + np.arange(block)) % n).ravel()[:n]
        d[i] = _sharpe(a[ix]) - _sharpe(b[ix])
    lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2])
    return {"diff": float(_sharpe(a) - _sharpe(b)), "lo": float(lo), "hi": float(hi), "level": level}


def seed_groups(preds: np.ndarray, score: Callable[[np.ndarray], float], k: int = 5) -> dict:
    """preds: seeds x rows."""
    g = [float(score(preds[i:i + k].mean(0))) for i in range(0, len(preds) - k + 1, k)]
    return {"all": float(score(preds.mean(0))), "groups": g, "min": min(g), "max": max(g)}


def log_dev(family: str, script: str, n_configs: int, window: str, result: str, log: Path = LEDGER) -> None:
    """n_configs counts every configuration whose Dev score was looked at, including the ones that lost."""
    row = {"date": datetime.date.today().isoformat(), "commit": _git("rev-parse", "HEAD"), "family": family, "script": script,
           "n_configs": int(n_configs), "window": window, "result": result}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
