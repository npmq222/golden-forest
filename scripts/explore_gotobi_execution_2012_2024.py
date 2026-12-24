"""
Gotobi sleeve (short USDJPY 09:55 -> 15:00 Tokyo) on real ticks: how much does the entry delay cost, and is the calendar right?

    python scripts/explore_gotobi_execution_2012_2024.py [--log]

A. Delay of 0.2, 1, 2, 5, 15, 30, 60 seconds between 09:55:00 and the market entry (the sleeve uses 1 s). Description only, nothing is chosen.
   Added after the first run, also description only: orders sent early and filled 30, 10, 5, 2, 0 seconds before 09:55:00 (negative delays).
B. Calendar. The sleeve takes days 5, 10, ..., 30 and moves a weekend date to Friday, but ignores Japanese holidays. The payment convention moves a date that is
   not a Japanese bank day to the bank day before. New calendar: exactly that (Tokyo exchange sessions as bank days). Same days skipped as in the sleeve.
   Rule, committed before the run: the new calendar replaces the old one only if, on 2012-2019 AND on 2020-2024, its daily Sharpe is higher, and over 2012-2024 the added
   days earn more per trade than the dropped ones. The old sleeve is known to earn money in every period; the days that differ between the calendars were not looked at.
Results in bp after spread and commission (25 USD per million each side); Sharpe uses the trade divided by the daily volatility known at entry, zero on other weekdays.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as xc
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest import feature_lab as L  # noqa: E402
from goldenforest.calendar import is_bad_day, skip_day  # noqa: E402
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.validate import log_dev  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
DELAYS = (-30000, -10000, -5000, -2000, 0, 200, 1000, 2000, 5000, 15000, 30000, 60000)
FIRST, LAST = dt.date(2012, 1, 1), dt.date(2024, 12, 31)
FIVES = (5, 10, 15, 20, 25, 30)
PERIODS = (("2012-2019", 2012, 2019), ("2020-2024", 2020, 2024))


def old_calendar(d: dt.date) -> bool:
    return d.weekday() < 5 and (d.day in FIVES or (d.weekday() == 4 and any((d + dt.timedelta(k)).day in FIVES for k in (1, 2))))


def new_days() -> set[dt.date]:
    bank = {x.date() for x in xc.get_calendar("XTKS", start="2011-12-01", end="2025-01-31").sessions}
    out, d = set(), FIRST
    while d <= LAST:
        if d.day in FIVES:
            b = d
            while b not in bank:
                b -= dt.timedelta(1)
            out.add(b)
        d += dt.timedelta(1)
    return out


def _ms(d: dt.date, h: int, m: int) -> int:
    return int(dt.datetime(d.year, d.month, d.day, h, m, tzinfo=TOKYO).timestamp() * 1000)


def month(a: tuple[str, list[dt.date]]) -> list[dict]:
    ym, days = a
    hour = (pl.col("ts_ms") // 3_600_000) % 24  # 00:55 to 06:10 UTC
    t = pl.scan_parquet(ROOT / f"data/dukascopy/USDJPY/{ym}.parquet").select("ts_ms", "bid", "ask").filter(hour < 7).collect().sort("ts_ms", maintain_order=True)
    ts, bid, ask = (t[c].to_numpy() for c in ("ts_ms", "bid", "ask"))
    rows = []
    for d in days:
        dec, ex = _ms(d, 9, 55), _ms(d, 15, 0)
        i, j = np.searchsorted(ts, [dec - 60_000, ex + 600_000])
        r = {"date": d}
        for q in DELAYS:
            f = simulate(ts[i:j], bid[i:j], ask[i:j], Order(side=-1, decision_ms=dec, exit_ms=ex), Costs(tick=0.001, commission_per_m=25.0, latency_ms=q))
            assert not f.filled or rollovers(f.entry_ms, f.exit_ms) == 0
            r[f"d{q}"] = f.net * 1e4 if f.filled else None
        rows.append(r)
    return rows


def main(do_log: bool) -> None:
    new = new_days()
    days = [d for d in (FIRST + dt.timedelta(k) for k in range((LAST - FIRST).days + 1))
            if (old_calendar(d) or d in new) and not skip_day(d, "fx") and not is_bad_day("USDJPY", d)]
    by: dict[str, list[dt.date]] = {}
    for d in days:
        by.setdefault(f"{d:%Y-%m}", []).append(d)
    with ProcessPoolExecutor(3) as ex:
        rows = [r for x in ex.map(month, by.items(), chunksize=8) for r in x]
    t = pl.DataFrame(rows, schema={"date": pl.Date} | {f"d{q}": pl.Float64 for q in DELAYS})
    P = L.load(ROOT / "data/derived/feature_lab_2011_2024")
    assert P.date.max() <= np.datetime64(LAST)
    k = np.searchsorted(P.t, [_ms(d, 9, 55) for d in t["date"]], "right") - 1
    sig = 1e4 * P.sig[k, P.s("USDJPY")].astype(float)
    a, b = np.array([old_calendar(d) for d in t["date"]]), np.array([d in new for d in t["date"]])
    yr = np.array([d.year for d in t["date"]])
    grid = np.arange(np.datetime64(FIRST), np.datetime64(LAST) + np.timedelta64(1, "D"))
    grid = grid[np.is_busday(grid)]
    gy = grid.astype("datetime64[Y]").astype(int) + 1970
    pos = np.searchsorted(grid, t["date"].to_numpy().astype("datetime64[D]"))

    def sharpe(x: np.ndarray, use: np.ndarray, lo: int, hi: int) -> float:
        z = np.zeros(len(grid))
        g = use & np.isfinite(x) & np.isfinite(sig)
        z[pos[g]] = (x / sig)[g]
        z = z[(gy >= lo) & (gy <= hi)]
        return float(z.mean() / z.std(ddof=1) * np.sqrt(252))

    print("A. entry delay, old calendar: mean net bp (Sharpe)")
    for q in DELAYS:
        x = t[f"d{q}"].to_numpy().astype(float)
        print(f"  {q / 1000:5.1f} s  " + "  ".join(f"{n} {np.nanmean(x[a & (yr >= lo) & (yr <= hi)]):+.2f} ({sharpe(x, a, lo, hi):+.2f})" for n, lo, hi in PERIODS))
    x = t["d1000"].to_numpy().astype(float)
    print("B. calendars, 1 s delay")
    ok = True
    for n, lo, hi in PERIODS:
        w = (yr >= lo) & (yr <= hi)
        for nm, u in (("both", a & b), ("dropped", a & ~b), ("added", b & ~a)):
            y = x[u & w]
            y = y[np.isfinite(y)]
            print(f"  {n} {nm:8s} n {len(y):4d} mean {y.mean():+.2f} se {y.std(ddof=1) / len(y)**0.5:.2f} win {np.mean(y > 0):.0%}")
        s0, s1 = sharpe(x, a, lo, hi), sharpe(x, b, lo, hi)
        ok &= s1 > s0
        print(f"  {n} Sharpe old {s0:+.3f} new {s1:+.3f}")
    add, drop = np.nanmean(x[b & ~a]), np.nanmean(x[a & ~b])
    ok &= add > drop
    print(f"  2012-2024 added {add:+.2f} bp, dropped {drop:+.2f} bp -> {'NEW CALENDAR' if ok else 'KEEP OLD'}")
    if do_log:
        log_dev("GOTOBI_EXECUTION", "scripts/explore_gotobi_execution_2012_2024.py", 8, "2012-01..2024-12", f"new calendar {'accepted' if ok else 'rejected'}: added {add:+.2f} bp, dropped {drop:+.2f} bp")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", action="store_true")
    main(ap.parse_args().log)
