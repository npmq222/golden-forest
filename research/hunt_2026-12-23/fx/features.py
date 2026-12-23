"""Hunter fx: finalists, ranked. build(P, daily) -> {name: (i, s, v, h)}. Only trailing data; v > 0 = price of the symbol should rise."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

FX = ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY"]
DAILY = "D:/canopy_work/golden-forest/hunt/panel_2016/daily"
MINOR = {"eia_crude", "jobless_claims"}
BIG = 3.0  # move in units of its own clock-time volatility


def _ffill(x):
    k = np.where(np.isfinite(x), np.arange(len(x)), 0)
    return x[np.maximum.accumulate(k)]


def _ewm(x, hl):
    """Row-wise EWMA with half-life hl rows, NaN skipped; row k includes row k."""
    a = 1 - 0.5 ** (1 / hl)
    n, d, o = np.zeros(x.shape[1:]), np.zeros(x.shape[1:]), np.empty(x.shape)
    for k in range(len(x)):
        g = np.isfinite(x[k])
        n, d = np.where(g, n * (1 - a) + a * np.where(g, x[k], 0), n), np.where(g, d * (1 - a) + a, d)
        o[k] = n / np.where(d > 0, d, np.nan)
    return o


def _stack(P, rows, syms, V):
    s, i, v = np.tile([P.s(x) for x in syms], len(rows)), np.repeat(rows, len(syms)), np.asarray(V, float).ravel()
    g = np.isfinite(v)
    return i[g], s[g], v[g]


def _half_hour_z(P, m, sg, rows):
    """30-minute return over its volatility at the same clock time on earlier days (EWMA, 40 days, at least 40 days of history)."""
    x = (m[rows] - m[np.maximum(rows - 6, 0)]) / sg[rows]
    x[rows < 6] = np.nan
    key, sd = P.minute[rows], np.full(x.shape, np.nan)
    for c in np.unique(key):
        z = np.flatnonzero(key == c)
        e = np.sqrt(_ewm(x[z] ** 2, 40))
        e[:40] = np.nan
        sd[z[1:]] = e[:-1]
    return x / sd


def build(P, daily=DAILY):
    m = np.column_stack([np.log(_ffill(P.mid(x))) for x in FX])
    sg = np.column_stack([P.sig[:, P.s(x)] for x in FX]).astype(np.float32)
    out = {}

    # 4. A move above 3 sigma in a half hour that contains a scheduled release goes on for a day
    with open(Path(daily) / "events.csv", encoding="utf-8") as f:
        ev = np.array(sorted(int(r["ts_ms"]) for r in csv.DictReader(f) if r["scheduled"].lower() == "true" and r["event"] not in MINOR))
    rows = np.flatnonzero((P.minute % 30 == 0) & ((P.minute <= 15 * 60) | (P.minute >= 19 * 60)))
    Z = _half_hour_z(P, m, sg, rows)
    j = np.searchsorted(ev, P.t[rows], "right") - 1
    news = (j >= 0) & (P.t[rows] - ev[np.maximum(j, 0)] <= 30 * 60000)
    out["news_shock_follow"] = (*_stack(P, rows, FX, np.where((np.abs(Z) > BIG) & news[:, None], Z, np.nan)), "1d")

    # 3. Large weekend gap (Friday 16:00 to Sunday 19:00) reverts by Monday 19:00
    w0, r = int(P.week[0]), np.full((int(P.week[-1]) - int(P.week[0]) + 1, 1440), -1, np.int64)
    r[P.week - w0, P.slot] = np.arange(len(P.t))
    wk = np.flatnonzero((P.slot == 23) & (P.week > w0))
    fr = r[P.week[wk] - w0 - 1, 1440 - 13]
    wk, fr = wk[fr >= 0], fr[fr >= 0]
    gap = (m[wk] - m[fr]) / sg[wk]
    e, ref = _ewm(np.abs(gap), 26), np.full(gap.shape, np.nan)
    ref[1:] = e[:-1]
    ref[:15] = np.nan
    out["weekend_gap_fade"] = (*_stack(P, wk, FX, np.where(np.abs(gap) > ref, -gap, np.nan)), "1d")

    # 1. Dollar demand ends at the Tokyo fix: short USDJPY 10:00-15:00 Tokyo
    q = np.flatnonzero(P.t % 86400000 == 3600000)
    out["tokyo_postfix_usdjpy"] = (*_stack(P, q, ["USDJPY"], -np.ones((len(q), 1))), 300)

    # 2. Dollar demand ends at the London fix: long EURUSD 11:00-15:55 New York
    q = np.flatnonzero(P.minute == 11 * 60)
    out["london_postfix_eurusd"] = (*_stack(P, q, ["EURUSD"], np.ones((len(q), 1))), "close")

    # 5. Small half-hour moves revert in the next hour (liquidity provision); below cost, model input only
    q = np.flatnonzero((P.minute % 60 == 0) & ((P.minute <= 14 * 60) | (P.minute >= 20 * 60)))
    out["halfhour_reversal"] = (*_stack(P, q, FX, -np.clip(_half_hour_z(P, m, sg, q), -2, 2)), 60)
    rank = ["tokyo_postfix_usdjpy", "london_postfix_eurusd", "weekend_gap_fade", "news_shock_follow", "halfhour_reversal"]
    return {k: out[k] for k in rank}
