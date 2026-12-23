#!/usr/bin/env python3
"""Follow-up of explore_auction_opex_2015_2019.py on years the first screen could not use. Descriptive, before costs, no 2020+.

1. 30Y / 10Y auctions: change of the Treasury's own 10Y par yield (bp) around the auction, 2011-2019. The TLT CFD starts in 2017.
2. Expiry week: 15:55-to-15:55 mid return of the US indices, 2011-09..2014 (no usable spread then) next to 2015-2019.
Null: random same-month offsets of the event dates, as in the screen.
"""
import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
rng = np.random.default_rng(0)
END = datetime.date(2019, 12, 31)


def test(x: np.ndarray, idx: np.ndarray, ym: np.ndarray, offs: list[int], sign: int) -> str:
    """x[i] = move of the window anchored at day i; sign = expected direction."""
    r = sign * x[idx]
    r = r[np.isfinite(r)]
    um = np.unique(ym)
    mi = np.searchsorted(um, ym)
    N = []
    for _ in range(4000):
        q = idx + rng.choice(offs, len(um))[mi[idx]]
        N.append(np.nanmean(sign * x[q[(q >= 0) & (q < len(x))]]))
    return f"n={len(r):3d} mean {r.mean():+7.2f} (random dates {np.mean(N):+6.2f}) t={r.mean() / r.std(ddof=1) * len(r) ** .5:+.2f} hit {np.mean(r > 0):.0%} p_date={(np.sum(np.array(N) >= r.mean()) + 1) / 4001:.3f}"


y = pl.read_parquet(ROOT / "data/daily/treasury.parquet").filter((pl.col("date") >= datetime.date(2011, 1, 1)) & (pl.col("date") <= END)).sort("date").drop_nulls("y10")
d, v = y["date"].to_list(), y["y10"].to_numpy() * 100
pos = {k: i for i, k in enumerate(d)}
ym = np.array([k.year * 12 + k.month for k in d])
yr = np.array([k.year for k in d])
a = pl.read_csv(ROOT / "research/calendar/treasury_auctions.csv", try_parse_dates=True).filter(
    (pl.col("inflation_index_security") == "No") & (pl.col("floating_rate") == "No") & (pl.col("announcemt_date") < pl.col("auction_date")) & (pl.col("auction_date") <= END))


def mv(a0: int, a1: int) -> np.ndarray:
    o = np.full(len(v), np.nan)
    for i in range(len(v)):
        if i + a0 >= 0 and i + a1 < len(v):
            o[i] = v[i + a1] - v[i + a0]
    return o


print("Yield check: + = expected (yield up before, down after), bp of yield")
for ten in ("30-Year", "10-Year"):
    ix = np.array([pos[k] for k in a.filter(pl.col("original_security_term") == ten)["auction_date"].to_list() if k in pos])
    for nm, (p, q, s) in {"A-3 -> A-1 (before)": (-3, -1, 1), "A-1 -> A  (auction day)": (-1, 0, 1), "A -> A+3 (after)": (0, 3, -1)}.items():
        for lb, m in (("2011-2016", yr[ix] <= 2016), ("2017-2019", yr[ix] >= 2017)):
            print(f"  {ten} {nm:24s} {lb}: {test(mv(p, q), ix[m], ym, [-8, -7, -6, -5, -4, 4, 5, 6, 7, 8], s)}")

print("Expiry week, mid return bp, long")
P = pl.read_parquet(ROOT / "data/derived/continuous_daily_panel_2011_2019.parquet")
for sym in ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"):
    p = P.filter(pl.col("symbol") == sym).sort("ny_date")
    d, c = p["ny_date"].to_list(), p["obs_close"].to_numpy()
    pos = {k: i for i, k in enumerate(d)}
    ym = np.array([k.year * 12 + k.month for k in d])
    x = np.full(len(c), np.nan)
    x[5:] = (c[5:] / c[:-5] - 1) * 1e4
    ix = []
    for y_ in range(2011, 2020):
        for m_ in range(1, 13):
            k = datetime.date(y_, m_, 1)
            k += datetime.timedelta(days=(4 - k.weekday()) % 7 + 14)
            k = k if k in pos else k - datetime.timedelta(days=1)
            if k in pos:
                ix.append(pos[k])
    ix = np.array(ix)
    yr = np.array([k.year for k in d])
    for lb, m in (("2011-2014", yr[ix] <= 2014), ("2015-2019", yr[ix] >= 2015)):
        print(f"  {sym:14s} {lb}: {test(x, ix[m], ym, [-10, -5, 5, 10], 1)}")

# 3. Is the expiry week only the pre-FOMC drift (already a sleeve) in disguise?
print("Expiry week split by a scheduled FOMC statement inside the week (mid, bp)")
fo = pl.read_csv(ROOT / "research/calendar/events.csv", try_parse_dates=True).filter((pl.col("event") == "fomc") & pl.col("scheduled") & (pl.col("date") <= END))["date"].to_list()
for sym in ("USA500IDXUSD", "USA30IDXUSD"):
    p = P.filter(pl.col("symbol") == sym).sort("ny_date")
    c = p["obs_close"].to_numpy()
    x = np.full(len(c), np.nan)
    x[5:] = (c[5:] / c[:-5] - 1) * 1e4
    fpos = {pos[k] for k in fo if k in pos}
    has = np.array([any(j in fpos for j in range(i - 4, i + 1)) for i in range(len(c))])
    anyw = np.arange(len(c))
    r1 = np.full(len(c), np.nan)
    r1[1:] = (c[1:] / c[:-1] - 1) * 1e4
    drop = x.copy()  # same week without the 24 h that end on the FOMC day
    for i in range(5, len(c)):
        drop[i] -= sum(r1[j] for j in range(i - 4, i + 1) if j in fpos)
    for lb, m in (("FOMC in week", has[ix]), ("no FOMC", ~has[ix])):
        r = x[ix[m]]
        r = r[np.isfinite(r)]
        print(f"  {sym:13s} {lb:13s} n={len(r):3d} mean {r.mean():+6.1f} t={r.mean() / r.std(ddof=1) * len(r) ** .5:+.2f}")
    q = np.isfinite(x) & ~np.isin(anyw, ix) & has & np.array([k.weekday() == 4 for k in d])
    print(f"  {sym:13s} other Fridays with FOMC in week n={q.sum()} mean {x[q].mean():+.1f} | expiry weeks, FOMC day removed: {test(drop, ix, ym, [-10, -5, 5, 10], 1)}")
