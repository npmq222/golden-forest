"""Finalists of hunter "index". build(P, daily) -> {name: (i, s, v, h)}. Causal: every scale is a trailing window."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

DAILY = "D:/canopy_work/golden-forest/hunt/panel_2016/daily"
US = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
EU = ["DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR"]
JP = ["JPNIDXJPY"]
CLOSE, MORNING = 955, 595  # 15:55 and 09:55 New York


def ffill(x, n):
    return pl.Series(x).fill_nan(None).forward_fill(n).to_numpy().astype(float)


def lag(x, n=1):
    return np.concatenate([np.full(n, np.nan), x[:-n]])


def roll(x, n, f, mn):
    """Trailing window that includes the current row."""
    s = pl.Series(np.asarray(x, float)).fill_nan(None)
    return getattr(s, f"rolling_{f}")(n, min_samples=mn).to_numpy().astype(float)


def us_holidays(y0, y1):
    out = set()

    def wd(a):
        return int((a.astype(int) + 3) % 7)  # 0 = Monday

    def nth(y, m, w, n):
        a = np.datetime64(f"{y}-{m:02d}-01")
        return a + np.timedelta64((w - wd(a)) % 7 + 7 * (n - 1), "D")

    for y in range(y0, y1 + 1):
        for md in ("01-01", "07-04", "12-25"):
            a = np.datetime64(f"{y}-{md}")
            if wd(a) == 5:
                if md == "01-01":
                    continue
                a -= 1
            elif wd(a) == 6:
                a += 1
            out.add(a)
        a, b, c = y % 19, y // 100, y % 100
        d, e, g = b // 4, b % 4, (8 * b + 13) // 25
        h = (19 * a + b - d - g + 15) % 30
        q = (32 + 2 * e + 2 * (c // 4) - h - c % 4) % 7
        m = (a + 11 * h + 22 * q) // 451
        k = h + q - 7 * m + 114
        out.add(np.datetime64(f"{y}-{k // 31:02d}-{k % 31 + 1:02d}") - 2)  # Good Friday
        last = np.datetime64(f"{y}-05-31")
        out.add(last - np.timedelta64(wd(last), "D"))
        out |= {nth(y, 1, 0, 3), nth(y, 2, 0, 3), nth(y, 9, 0, 1), nth(y, 11, 3, 4)}
    return np.array(sorted(out))


def build(P, daily=DAILY):
    weekday = (P.date.astype(int) + 3) % 7
    days = np.unique(P.date[weekday < 5])
    wd = (days.astype(int) + 3) % 7

    def clock(m):
        o = np.full(len(days), -1)
        i = np.flatnonzero((P.minute == m) & (weekday < 5))
        o[np.searchsorted(days, P.date[i])] = i
        return o

    rows = {m: clock(m) for m in (CLOSE, MORNING)}

    def at(x, m):
        return np.where(rows[m] >= 0, x[np.maximum(rows[m], 0)], np.nan).astype(float)

    def known(name, col, m, fn):
        x = pl.read_parquet(Path(daily) / f"{name}.parquet").sort("available_ms")
        v, a = fn(x[col].to_numpy().astype(float)), x["available_ms"].to_numpy()
        t = np.where(rows[m] >= 0, np.asarray(P.t)[np.maximum(rows[m], 0)], 0)
        p = np.searchsorted(a, t, "right") - 1
        ok = (rows[m] >= 0) & (p >= 0)
        p = np.maximum(p, 0)
        return np.where(ok & (t - a[p] < 8 * 86400000), v[p], np.nan)

    def pack(parts, m, h):
        i, s, v = [], [], []
        for sym, x in parts:
            k = (rows[m] >= 0) & np.isfinite(x) & (x != 0)
            i.append(rows[m][k]), s.append(np.full(k.sum(), P.s(sym))), v.append(x[k])
        i, s, v = map(np.concatenate, (i, s, v))
        o = np.lexsort((s, i))
        return i[o], s[o], v[o], h

    vix_level = known("vix", "close", CLOSE, lambda v: v / roll(v, 250, "median", 60))
    stretch = known("vix", "close", MORNING, lambda v: np.log(v / roll(v, 10, "mean", 8)))
    putcall = known("putcall", "pc_equity", MORNING, lambda v: (v - roll(v, 60, "mean", 30)) / roll(v, 60, "std", 30))
    putcall = np.where(np.abs(putcall) > 1, putcall, 0.0)

    def loss(sym, n):
        """Fall over n days to 15:55, in daily volatilities (0 after a rise)."""
        c = at(ffill(P.mid(sym), 3), CLOSE)
        return np.maximum(-np.log(c / lag(ffill(c, 4), n)) / at(P.f["sig"][:, P.s(sym)], CLOSE) / np.sqrt(n), 0)

    eve = np.isin(np.busday_offset(days, 2), us_holidays(2010, 2035)).astype(float)
    return {
        "fear_dip": pack([(s, loss(s, 3) * np.maximum(vix_level - 1, 0)) for s in US + EU], CLOSE, "5d"),
        "vix_stretch": pack([(s, np.maximum(stretch - 0.05, 0)) for s in US + EU + JP], MORNING, "5d"),
        "putcall_extreme": pack([(s, putcall) for s in US + EU + JP], MORNING, "5d"),
        "turnaround_tuesday": pack([(s, np.where(wd == 0, loss(s, 1), 0)) for s in [*US, "DEUIDXEUR"]], CLOSE, "1d"),
        "preholiday": pack([(s, eve) for s in US], CLOSE, "1d"),
    }
