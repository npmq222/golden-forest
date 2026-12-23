"""
Next-day volatility from 5-minute realised variance (roadmap step 4).

realized_var(sym, dec_ms, cutoff_ms)   sum of squared 5-minute log returns between consecutive decision times, dated at the later one
har_forecast(rv, r, extra)             walk-forward log-HAR (1, 5, 22 days) plus columns known at the decision; daily sigma for the next interval

Everything at row i uses data up to decision i: the fit sees targets that ended by i, and the level is set so that past squared returns
divided by past forecasts average one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from goldenforest.continuous_sim import _load_symbol_m1_raw

ROOT = Path(__file__).resolve().parents[2]


def realized_var(sym: str, dec_ms: np.ndarray, months: list[str], cutoff_ms: int, root: Path = ROOT) -> np.ndarray:
    b = _load_symbol_m1_raw(sym, months, cutoff_ms, root)
    c = b["close_ms"].to_numpy()
    p = np.log(0.5 * (b["bid_close"].to_numpy() + b["ask_close"].to_numpy()))
    g = (c - 1) // 300_000
    last = np.r_[g[1:] != g[:-1], True]
    c, p = c[last], p[last]
    cs = np.r_[0.0, 0.0, np.cumsum(np.diff(p) ** 2)]  # cs[k]: variance of the first k prices
    j = np.searchsorted(c, dec_ms, "right")
    out = np.full(len(dec_ms), np.nan)
    v = cs[j[1:]] - cs[j[:-1]]
    ok = (j[:-1] > 0) & (j[1:] - j[:-1] >= 12) & (v > 0)  # at least an hour of prices
    out[1:][ok] = v[ok]
    return out


def har_forecast(rv: np.ndarray, r: np.ndarray, extra: np.ndarray | None = None, usable: np.ndarray | None = None, min_train: int = 250,
                 refit: int = 21) -> np.ndarray:
    """
    rv[i], r[i]: variance and return of the interval ending at decision i. extra[i]: columns known at decision i about the next interval.
    usable[i] = False keeps the interval ending at i out of the fit and the averages (long holiday gaps).
    """
    n = len(rv)
    use = np.isfinite(rv) & (rv > 0) if usable is None else np.isfinite(rv) & (rv > 0) & usable
    x = np.where(use, np.log(np.where(use, rv, 1.0)), np.nan)

    def avg(k: int) -> np.ndarray:
        ok = np.isfinite(x)
        s, m = np.r_[0.0, np.cumsum(np.where(ok, x, 0.0))], np.r_[0, np.cumsum(ok)]
        lo = np.maximum(np.arange(n) - k + 1, 0)
        c = m[1:] - m[lo]
        return np.where(c > 0, (s[1:] - s[lo]) / np.maximum(c, 1), np.nan)

    w5 = avg(5)
    d1 = np.where(np.isfinite(x), x, w5)
    X = np.column_stack([np.ones(n), d1, w5, avg(22)] + ([extra] if extra is not None else []))
    good = np.isfinite(X).all(1)
    f = np.full(n, np.nan)  # log variance for the interval i -> i+1
    beta = None
    for i in range(n):
        tr = np.flatnonzero(good[:i] & np.isfinite(x[1:i + 1])) if beta is None or i % refit == 0 else None
        if tr is not None and len(tr) >= min_train:
            beta = np.linalg.lstsq(X[tr], x[tr + 1], rcond=None)[0]
        if beta is not None and good[i]:
            f[i] = X[i] @ beta
    # level: past squared returns against the forecasts made for them
    ratio = np.full(n, np.nan)
    ratio[1:] = r[1:] ** 2 / np.exp(f[:-1])
    ok = np.isfinite(ratio) & use
    c, m = np.cumsum(np.where(ok, ratio, 0.0)), np.cumsum(ok)
    level = np.where(m >= 60, c / np.maximum(m, 1), np.nan)
    return np.sqrt(np.exp(f) * level)
