"""
Three sleeves on years nobody has looked at, 2003-2011. They were found on 2015-2019, confirmed on 2020-2024, and scored on 2012-2014 in T00031.

    python scripts/check_sleeves_2003_2011.py --events   CPI (FRED) and FOMC dates 2003-2007, with a check of the price jump, -> research/calendar/events_2003_2007.csv
    python scripts/check_sleeves_2003_2011.py --check    2015-2019 and 2020-2024 only, to compare with the known results
    python scripts/check_sleeves_2003_2011.py --run      2003-2011, once, one line in research/dev_ledger.jsonl

    GOTOBI        short USDJPY 09:55 -> 15:00 Tokyo on Gotobi days (days 5, 10, ..., 30, a weekend date moves to Friday)
    GOTOBI_EURJPY the same in EURJPY (the audit of 2015-2024 found it there too)
    PRE_CPI       long gold 15:55 New York on the session before CPI -> 5 minutes before CPI
    PRE_FOMC2     long gold and EURUSD, same clock, before scheduled FOMC statements (PF_CORE3 without the Dow, which has no quotes in these years)
Quotes one minute after each decision, from one-minute candles. Net: the spread quoted then, commission (FX 0.25, gold 0.375 bp a side) and, for the two overnight
sleeves, 1.5 bp for each night (5.4% a year: above the financing cost of these years, so on the careful side). Spreads of 2003-2007 were wider than today: gross is shown too.
p: share of 5000 draws of as many other weekdays of the period, same weekday mix, with a mean net return / daily volatility as high.
Reading, fixed before the run: a sleeve holds when mean net > 0 bp and p < 0.10. It fails when mean GROSS is not above that of the other days. Anything else is undecided.
FX2 is not here: its model needs years of training data before 2003.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from audit_gotobi_fixing_2015_2024 import _is_gotobi_jst  # noqa: E402

from goldenforest.continuous_sim import _load_symbol_m1_raw  # noqa: E402
from goldenforest.validate import log_dev  # noqa: E402

NY, TOKYO = ZoneInfo("America/New_York"), ZoneInfo("Asia/Tokyo")
CUT = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
EARLY = ROOT / "research" / "calendar" / "events_2003_2007.csv"
FEE = {"USDJPY": 0.25, "EURJPY": 0.25, "EURUSD": 0.25, "XAUUSD": 0.375}
# last day of every scheduled meeting; statement at 14:15 New York. The Fed's pages of 2003-2005 use an older layout that build_events.py does not read.
FOMC = {
    2003: ((1, 29), (3, 18), (5, 6), (6, 25), (8, 12), (9, 16), (10, 28), (12, 9)),
    2004: ((1, 28), (3, 16), (5, 4), (6, 30), (8, 10), (9, 21), (11, 10), (12, 14)),
    2005: ((2, 2), (3, 22), (5, 3), (6, 30), (8, 9), (9, 20), (11, 1), (12, 13)),
    2006: ((1, 31), (3, 28), (5, 10), (6, 29), (8, 8), (9, 20), (10, 25), (12, 12)),
    2007: ((1, 31), (3, 21), (5, 9), (6, 28), (8, 7), (9, 18), (10, 31), (12, 11)),
}


def build_events() -> None:
    import build_events as B
    B.FIRST, last = dt.date(2003, 1, 1), dt.date(2007, 12, 31)
    rows = [("cpi", d, 8, 30, True) for d in B.release_dates(10, B.api_key(), last) if B.FIRST <= d <= last and d.weekday() < 5]
    rows += [("fomc", dt.date(y, *x), 14, 15, True) for y, q in FOMC.items() for x in q]
    rows.sort(key=lambda r: (r[1], r[0]))
    with EARLY.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["event", "date", "time_ny", "ts_ms", "scheduled"])
        w.writerows([e, d, f"{h:02d}:{m:02d}", B.ny_ms(d, h, m), s] for e, d, h, m, s in rows)
    for e in ("cpi", "fomc"):
        print(e, {y: sum(r[0] == e and r[4] and r[1].year == y for r in rows) for y in range(2003, 2008)})
        q = quotes("EURUSD", 2003, 2007)  # size of the move over the release, against the same clock on other days; no direction
        on = {r[1] for r in rows if r[0] == e}
        days = [d for d in np.arange(np.datetime64("2003-06-01"), np.datetime64("2008-01-01")).astype(object) if d.weekday() < 5]
        t = np.array([_ms(d, *((8, 30) if e == "cpi" else (14, 15)), NY) for d in days])
        g = np.abs(q.trade(1, t - 120_000, t + 600_000, np.zeros(len(t)))[0])
        h = np.array([d in on for d in days])
        big = np.nanmedian(g[~h])
        print(f"  10-minute move {np.nanmedian(g[h]) / big:.1f}x other days; below the usual size: {[str(days[i]) for i in np.flatnonzero(h & (g < big))]}")


def events(name: str) -> dict[dt.date, int]:
    out = {}
    for p in (EARLY, ROOT / "research/calendar/events.csv"):
        with p.open(encoding="utf-8") as f:
            out |= {dt.date.fromisoformat(r["date"]): int(r["ts_ms"]) for r in csv.DictReader(f) if r["event"] == name and r["scheduled"] == "True"}
    return out


class Quotes:
    def __init__(self, sym: str, a: int, b: int) -> None:
        d = _load_symbol_m1_raw(sym, [f"{y}-{m:02d}" for y in range(a - 1, b + 1) for m in range(1, 13)], CUT, ROOT)
        self.c, self.bid, self.ask = (d[k].to_numpy() for k in ("close_ms", "bid_close", "ask_close"))
        days = np.arange(np.datetime64(f"{a - 1}-01-01"), np.datetime64(f"{b + 1}-01-01"))
        days = days[np.is_busday(days)].astype(object)
        self.end = np.array([_ms(x, 17, 0, NY) for x in days])
        k = np.searchsorted(self.c, self.end, "right") - 1
        ok = (k >= 0) & (self.c[np.maximum(k, 0)] > self.end - 6 * 3_600_000)
        px = np.where(ok, 0.5 * (self.bid + self.ask)[np.maximum(k, 0)], np.nan)
        v, m, prev, sig = np.nan, 0, np.nan, np.full(len(px), np.nan)
        for i, x in enumerate(px):  # as in build_feature_lab.py
            if np.isfinite(x):
                if np.isfinite(prev):
                    r2 = np.log(x / prev) ** 2
                    v, m = (r2 if m == 0 else v + (r2 - v) * 2 / 21), m + 1
                prev = x
            if m >= 20:
                sig[i] = np.sqrt(v)
        self.sig = sig

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = np.searchsorted(self.c, t + 60_000, "right") - 1
        ok = (k >= 0) & (self.c[np.maximum(k, 0)] > t - 120_000)
        return np.where(ok, self.bid[np.maximum(k, 0)], np.nan), np.where(ok, self.ask[np.maximum(k, 0)], np.nan)

    def trade(self, side: int, t0: np.ndarray, t1: np.ndarray, fee_bp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """gross bp (mid to mid), net bp, net / daily volatility known at entry"""
        (b0, a0), (b1, a1) = self.at(t0), self.at(t1)
        m0 = 0.5 * (a0 + b0)
        gross = 1e4 * side * (0.5 * (a1 + b1) / m0 - 1)
        net = 1e4 * ((b1 - a0) if side > 0 else (b0 - a1)) / m0 - fee_bp
        s = self.sig[np.maximum(np.searchsorted(self.end, t0, "right") - 1, 0)]
        return gross, net, net / (1e4 * s)


def _ms(d: dt.date, h: int, m: int, tz: ZoneInfo) -> int:
    return int(dt.datetime(d.year, d.month, d.day, h, m, tzinfo=tz).timestamp() * 1000)


@lru_cache(maxsize=8)
def quotes(sym: str, a: int, b: int) -> Quotes:
    return Quotes(sym, a, b)


def run(name: str, a: int, b: int) -> str:
    d64 = np.arange(np.datetime64(f"{a}-01-01"), np.datetime64(f"{b + 1}-01-01"))
    d64 = d64[np.is_busday(d64)]
    days = list(d64.astype(object))
    wd = np.array([d.weekday() for d in days])
    yr = np.array([d.year for d in days])
    if name.startswith("GOTOBI"):
        legs = ["EURJPY" if name.endswith("EURJPY") else "USDJPY"]
        side, nights = -1, 0.0
        on = np.array([_is_gotobi_jst(d) for d in days])
        t0, t1 = (np.array([_ms(d, h, m, TOKYO) for d in days]) for h, m in ((9, 55), (15, 0)))
    else:
        legs = ["XAUUSD"] if name == "PRE_CPI" else ["XAUUSD", "EURUSD"]
        ev = events("cpi" if name == "PRE_CPI" else "fomc")
        side = 1
        on = np.array([d in ev for d in days])
        prev = [d - dt.timedelta(3 if d.weekday() == 0 else 1) for d in days]
        nights = np.where(wd == 0, 3.0, 1.0)
        t0 = np.array([_ms(d, 15, 55, NY) for d in prev])
        if name == "PRE_CPI":
            t1 = np.array([_ms(d, 8, 25, NY) for d in days])
        else:  # the usual statement time of that year on the other days
            usual = (14, 15) if b < 2013 else (14, 0)
            t1 = np.array([ev.get(d, _ms(d, *usual, NY)) - 300_000 for d in days])
    x = [quotes(s, a, b).trade(side, t0, t1, 2 * FEE[s] + 1.5 * nights) for s in legs]
    gross, net, z = (np.mean([q[i] for q in x], 0) for i in range(3))
    f = np.isfinite(z)
    e, rng, null = on & f, np.random.default_rng(0), np.zeros(5000)
    for w in range(5):
        pool, c = z[~on & f & (wd == w)], int((e & (wd == w)).sum())
        if c:
            null += np.array([rng.choice(pool, c, replace=c > len(pool)).sum() for _ in range(5000)])
    p = (1 + np.sum(null >= z[e].sum())) / 5001
    o = ~on & f
    s = np.where(e, np.nan_to_num(z), 0)
    good, bad = net[e].mean() > 0 and p < 0.10, gross[e].mean() <= gross[o].mean()
    top = np.sort(net[e])
    line = (f"{name:14s} {a}-{b} n {e.sum():4d}/{on.sum():4d} gross {gross[e].mean():+6.2f} (other days {gross[o].mean():+5.2f}) net {net[e].mean():+6.2f} (se {net[e].std(ddof=1) / e.sum()**0.5:.2f}) p {p:.3f} "
            f"win {np.mean(net[e] > 0):.0%} median {np.median(net[e]):+.2f} without best 3 {top[:-3].mean():+.2f} Sharpe {s.mean() / s.std(ddof=1) * 252**0.5:+.2f} -> {'HOLDS' if good else 'FAILS' if bad else 'UNDECIDED'}")
    print(line, "\n    net by year", {int(y): (int((e & (yr == y)).sum()), round(float(net[e & (yr == y)].mean()), 1)) for y in np.unique(yr[e])}, flush=True)
    return line


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("events", "check", "run"):
        ap.add_argument(f"--{k}", action="store_true")
    a = ap.parse_args()
    ALL = ("GOTOBI", "GOTOBI_EURJPY", "PRE_CPI", "PRE_FOMC2")
    if a.events:
        build_events()
    if a.check:
        for n in ALL:
            run(n, 2015, 2019)
            run(n, 2020, 2024)
    if a.run:
        log_dev("SLEEVES_BEFORE_2012", "scripts/check_sleeves_2003_2011.py", len(ALL), "2003-2011", "; ".join(run(n, 2003, 2011) for n in ALL))
