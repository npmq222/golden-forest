"""
Turn an event table into trades with the fill engine (PLAN sections 3 and 4).

    trades = run(symbol, events, side, d_min=5, h_min=60, k=1.0, tick=..., commission_per_m=...)

events: polars frame with T (ms, the time the event is known) and the columns `side` refers to. `side` is a column
name of +1/-1/0 (0 = no trade) or a callable on the frame returning such an array: the rule under test or a baseline.
For each event: decision at T + d; sigma = standard deviation of 1-minute mid log returns over the `sigma_min`
minutes before T (data before the decision only); barrier R = k x sigma x sqrt(H) as a return; market entry, take
profit and stop at entry x (1 +/- R) (stop on the losing side); time exit at T + d + H cut at the next 15:59 NY
(fill.flat_by: never through the 16:00-18:00 NY rollover or a weekend); no decision inside the rollover. Skipped: days goldenforest.calendar.skip_day skips, symbol-days listed as bad data (is_bad_day), events whose barrier is below
min_r_cost x the round-trip cost, events while the previous trade of the symbol is still open (one position per
symbol). Returns one row per event with the outcome (reason no_trade / skip_* when not traded).
"""

from __future__ import annotations

import datetime
from typing import Callable

import numpy as np
import polars as pl

from goldenforest.calendar import NY, is_bad_day, skip_day
from goldenforest.fill import Costs, Order, flat_by, in_rollover, simulate
from goldenforest.ticks import load


def _sigma(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray, t: int, minutes: int) -> float:
    a, b = np.searchsorted(ts, t - minutes * 60_000), np.searchsorted(ts, t)
    if b - a < 10:
        return float("nan")
    tt, mid = ts[a:b], (bid[a:b] + ask[a:b]) / 2
    last = np.searchsorted(tt // 60_000, np.unique(tt // 60_000), "right") - 1
    r = np.diff(np.log(mid[last]))
    return float(r.std()) if len(r) >= minutes // 2 else float("nan")


def run(symbol: str, events: pl.DataFrame, side: str | Callable[[pl.DataFrame], np.ndarray], *, d_min: int = 5,
        h_min: int = 60, k: float = 1.0, tick: float, commission_per_m: float, sigma_min: int = 60,
        min_r_cost: float = 5.0, market: str = "index", latency_ms: int = 1000,
        loader=load) -> pl.DataFrame:
    sides = events[side].to_numpy() if isinstance(side, str) else np.asarray(side(events))
    costs = Costs(tick=tick, commission_per_m=commission_per_m, latency_ms=latency_ms, stop_latency_ms=latency_ms)
    rows, busy_until = [], -1
    ev = events.with_columns(pl.Series("_side", sides)).sort("T")
    by_day: dict[datetime.date, list] = {}
    for r in ev.iter_rows(named=True):
        by_day.setdefault(datetime.datetime.fromtimestamp(r["T"] / 1000, NY).date(), []).append(r)
    for day, evs in sorted(by_day.items()):
        if skip_day(day, market):
            rows += [dict(T=r["T"], side=int(r["_side"]), reason="skip_day") for r in evs]
            continue
        if is_bad_day(symbol, day):
            rows += [dict(T=r["T"], side=int(r["_side"]), reason="skip_bad_data") for r in evs]
            continue
        lo = min(r["T"] for r in evs) - (sigma_min + 5) * 60_000
        hi = max(r["T"] for r in evs) + (d_min + h_min + 5) * 60_000
        ts, bid, ask = loader(symbol, lo, hi)
        for r in evs:
            s, t = int(r["_side"]), int(r["T"])
            if s == 0:
                rows.append(dict(T=t, side=0, reason="no_trade"))
                continue
            dec = t + d_min * 60_000
            if in_rollover(dec):
                rows.append(dict(T=t, side=s, reason="skip_rollover"))
                continue
            if dec < busy_until:
                rows.append(dict(T=t, side=s, reason="skip_busy"))
                continue
            sig = _sigma(ts, bid, ask, t, sigma_min)
            R = k * sig * np.sqrt(h_min)
            # Anchor TP/SL and entry cost at decision time `dec` (NOT `t`), otherwise a move during [t, dec]
            # places TP closer than SL (or even behind the entry fill!).
            i = np.searchsorted(ts, dec, "right") - 1
            cost = (ask[i] - bid[i]) / ((ask[i] + bid[i]) / 2) + 2 * commission_per_m / 1e6 if i >= 0 else np.nan
            if not np.isfinite(R) or not np.isfinite(cost) or R < min_r_cost * cost:
                rows.append(dict(T=t, side=s, reason="skip_small", R=R, cost=cost))
                continue
            ref = (ask[i] + bid[i]) / 2
            o = Order(side=s, decision_ms=dec, exit_ms=flat_by(dec, h_min),
                      tp=ref * (1 + s * R), sl=ref * (1 - s * R))
            f = simulate(ts, bid, ask, o, costs)
            if f.filled:
                busy_until = f.exit_ms
            rows.append(dict(T=t, side=s, reason=f.reason, R=R, cost=cost, entry_ms=f.entry_ms, entry_px=f.entry_px,
                             exit_ms=f.exit_ms, exit_px=f.exit_px, gross=f.gross, net=f.net,
                             net_R=f.net / R if f.filled else None))
    return pl.DataFrame(rows, infer_schema_length=None)
