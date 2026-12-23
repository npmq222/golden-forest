"""Gold hunter finalists, ranked. build(P, daily) -> {name: (rows, symbols, values, holding time)}; v > 0 means the price should rise. Trailing data only."""
import csv
from pathlib import Path

import numpy as np
import polars as pl

DAILY = "D:/canopy_work/golden-forest/hunt/panel_2016/daily"


def _ffill(x, lim=6):
    r = np.arange(len(x))
    j = np.maximum.accumulate(np.where(np.isfinite(x), r, -1))
    return np.where((j >= 0) & (r - j <= lim), x[np.maximum(j, 0)], np.nan)


def _lag(x, k):
    y = np.full(len(x), np.nan)
    y[k:] = x[:-k]
    return y


def _days(x):  # rows -> days x 288; the grid starts at Sunday 17:00
    d = -(-len(x) // 288)
    y = np.full(d * 288, np.nan)
    y[: len(x)] = x
    return y.reshape(d, 288)


def _trail(M, w, least):  # mean of the previous w days at the same clock, today excluded
    F = np.isfinite(M)
    c, q = (np.vstack([np.zeros((1, 288)), np.cumsum(a, 0)]) for a in (np.where(F, M, 0.0), F.astype(float)))
    hi = np.arange(len(M))
    lo = np.maximum(hi - w, 0)
    n = q[hi] - q[lo]
    return np.where(n >= least, (c[hi] - c[lo]) / np.maximum(n, 1), np.nan)


def _rsum(x, w):
    c = np.r_[0, np.cumsum(np.where(np.isfinite(x), x, 0.0))]
    hi = np.arange(1, len(x) + 1)
    return c[hi] - c[np.maximum(hi - w, 0)]


def _beta(y, x, step, w, least):  # y on x, no intercept, last w non-overlapping samples, the newest one left out
    r = np.arange(step - 1, len(y), step)
    ok = np.isfinite(y[r]) & np.isfinite(x[r])
    a, b = np.where(ok, y[r], 0.0), np.where(ok, x[r], 0.0)
    xx, xy, k = np.r_[0, np.cumsum(b * b)], np.r_[0, np.cumsum(a * b)], np.r_[0, np.cumsum(ok)]
    m = np.maximum((np.arange(len(y)) + 1) // step - 1, 0)
    lo = np.maximum(m - w, 0)
    return np.where(k[m] - k[lo] >= least, (xy[m] - xy[lo]) / np.maximum(xx[m] - xx[lo], 1e-18), np.nan)


def build(P, daily=DAILY):
    n, g, a = len(P.t), P.s("XAUUSD"), P.s("XAGUSD")
    G, S = np.log(_ffill(P.mid("XAUUSD"))), np.log(_ffill(P.mid("XAGUSD")))
    sig = np.asarray(P.sig[:, g], float)
    weekday = (P.date.astype("datetime64[D]").astype(np.int64) + 3) % 7  # Monday 0
    out = {}

    def add(name, i, sym, v, h):
        i, v = np.asarray(i, np.int64), np.asarray(v, float)
        k = np.isfinite(v)
        out[name] = (i[k], np.full(k.sum(), sym), v[k], h)

    # 1 Friday 10:00 New York: hedges bought and shorts closed before the weekend, more when VIX (last published close) is high
    vx = pl.read_parquet(Path(daily) / "vix.parquet").sort("available_ms")
    va, vc = vx["available_ms"].to_numpy(), vx["close"].to_numpy().astype(float)
    i = np.flatnonzero((P.minute == 600) & (weekday == 4))
    j = np.searchsorted(va, P.t[i], "right") - 1
    add("gold_friday_haven_vix", i, g, np.where(j >= 0, vc[np.maximum(j, 0)], np.nan), "close")

    # 2 silver's last-hour move that gold does not explain is taken back
    rs, rg = S - _lag(S, 12), G - _lag(G, 12)
    sv = _trail(_days(np.asarray(P.rv[:, a], float)), 20, 10).ravel()[:n]
    sd = np.sqrt(_rsum(sv, 12)) * np.where(np.isfinite(sv), 1, np.nan)
    i = np.flatnonzero((P.minute % 60 == 0) & ~((P.minute >= 960) & (P.minute <= 1080)))
    add("silver_residual_revert_60m", i, a, (-(rs - _beta(rs, rg, 12, 480, 240) * rg) / sd)[i], 60)

    # 3 the day's move from 17:00 is beyond its usual size at this clock, on a day with above-normal realised variance: it goes on
    M = _days(G)
    F = np.isfinite(M[:, :36])
    M = M - np.where(F.any(1), M[np.arange(len(M)), F.argmax(1)], np.nan)[:, None]
    band = np.sign(M) * np.maximum(np.abs(M) / _trail(np.abs(M), 20, 10) - 1, 0)
    rv = np.nancumsum(_days(np.asarray(P.rv[:, g], float)), 1)
    v = (band * (rv > _trail(rv, 20, 10))).ravel()[:n]
    i = np.flatnonzero((P.minute % 60 == 0) & (P.minute >= 180) & (P.minute <= 840))
    add("gold_noise_band_active", i, g, v[i], "close")

    # 4 the reaction to a scheduled FOMC statement, from 5 minutes before to 105 minutes after, goes on until the next day
    with open(Path(daily) / "events.csv", encoding="utf-8") as f:
        ev = np.array(sorted({int(r["ts_ms"]) for r in csv.DictReader(f) if r["event"] == "fomc" and r["scheduled"].lower() == "true"}), np.int64)
    i = np.searchsorted(P.t, ev + 105 * 60000)
    i = i[(i < n) & (i > 30)]
    add("gold_fomc_reaction_drift", i, g, ((G - _lag(G, 22)) / sig)[i], "1d")
    return out
