"""
Nine rules not tested before in this project, one configuration each, sign fixed from the mechanism. Symbols and costs as in goldenforest.feature_lab.

    python scripts/explore_premium_batch_2012_2024.py [--record]

Premium for scheduled uncertainty (Hu, Pan, Wang, Zhu 2022, "Premium for heightened uncertainty"; the two sleeves pre-FOMC and pre-CPI are of this kind):
    minutes_core3     long Dow, gold, EURUSD for the 24 hours to 13:50 on the day of the FOMC minutes (three weeks after the decision)
    pce_gold          long gold for the 24 hours to 08:25 on the day of the PCE release (as pre-CPI)
    gdp_us            long S&P, Nasdaq, Dow for the 24 hours to 08:25 on the day of the GDP release
    ism_us            long the same for the 24 hours to 09:55 on ISM days (first and third US business day of the month)
Flows and liquidity:
    overnight_selloff long the same 18:05 -> 09:25 after a cash session that fell, size = the fall (Boyarchenko, Larsen, Whelan, "The overnight drift")
    buyback_window    long the same for five days, each Monday 15:55, when most firms may buy back shares (day 25 of the quarter to two weeks before its end)
    vix_curve_us      long the same for one day at 15:55 when VIX closed below VIX3M the day before
Gold, seen on 2012-2016 in the hunt but not sent to confirmation:
    opex_pin          on COMEX expiry day (four business days before the month end) 09:00, towards the nearest 25 USD strike, 240 minutes
    europe_leg        direction of 02:00-08:00, from 08:00 to 15:55

Rule, committed before the run. `p` is the lab's p-value against the same decisions in other weeks.
    1. 2012-2019: p < 0.10 and a positive net result per trade. The two gold rules also need ic > 0 on 2017-2019, which the hunt did not see.
    2. 2020-2024: p < 0.10, a positive net result, ic > 0 in at least three of the five years.
    Luck gives about 9 x 0.10 x 0.10 = 0.09 rules. Whatever passes both goes on to a daily sleeve with real financing; nothing else does, and no variant is tried.
Weak points known in advance: US index CFDs lack spreads in 2012 and the first cash minutes in 2013-2014, and have few overnight quotes before 2018.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest import feature_lab as L  # noqa: E402
from goldenforest.calendar import is_us_business_day  # noqa: E402
from goldenforest.trials import record  # noqa: E402

LAB = ROOT / "data" / "derived" / "feature_lab_2011_2024"
US = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")
CORE3 = ("USA30IDXUSD", "XAUUSD", "EURUSD")
GOLD = ("XAUUSD",)
DAY = 288
MINUTES_FIX = {"2012-12-12": "2013-01-03", "2020-11-05": "2020-11-25", "2023-11-01": "2023-11-21"}  # not 21 days after the decision


def _events(name: str) -> list[dt.date]:
    with (ROOT / "research/calendar/events.csv").open(encoding="utf-8") as f:
        return [dt.date.fromisoformat(r["date"]) for r in csv.DictReader(f) if r["event"] == name and r["scheduled"] == "True"]


def minutes_days() -> list[dt.date]:
    return [dt.date.fromisoformat(MINUTES_FIX.get(str(d), str(d + dt.timedelta(21)))) for d in _events("fomc")]


def ism_days() -> list[dt.date]:
    out = []
    for y in range(2011, 2025):
        for m in range(1, 13):
            b = [d for d in (dt.date(y, m, k) for k in range(1, 12)) if is_us_business_day(d)]
            out += [b[0], b[2]]
    return out


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    return np.r_[np.full(k, np.nan), x[:-k]]


def _logmid(P: L.Panel, sym: str) -> np.ndarray:
    """Log mid, carried over at most six empty bars."""
    x = P.mid(sym)
    j = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(len(x)), -1))
    return np.log(np.where((j >= 0) & (np.arange(len(x)) - j <= 6), x[np.maximum(j, 0)], np.nan))


def build(P: L.Panel) -> dict:
    n = len(P.t)
    clock = {m: np.flatnonzero(P.minute == m) for m in (480, 505, 540, 595, 830, 955, 1085)}
    wd = (P.date.astype("datetime64[D]").astype(int) + 3) % 7  # Monday 0
    out = {}

    def add(name, syms, i, v, h):
        i = np.asarray(i, np.int64)
        v = np.broadcast_to(np.asarray(v, float).T, (len(syms), len(i))) if np.ndim(v) != 2 else np.asarray(v, float)
        out[name] = (np.tile(i, len(syms)), np.repeat([P.s(s) for s in syms], len(i)), v.ravel(), h)

    def eve(days, m):
        """Row at minute m one weekday before each day."""
        r = clock[m]
        j = np.searchsorted(P.date[r], np.array(sorted(set(days)), "datetime64[D]") - 0)
        # the entry must exist without looking at the event day: search the last row of that clock strictly before the day
        return r[np.unique(j[j > 0] - 1)]

    last = P.date[-1]
    known = lambda days: [d for d in days if np.datetime64(d) <= last + np.timedelta64(3, "D")]  # noqa: E731
    add("minutes_core3", CORE3, eve(known(minutes_days()), 830), 1.0, "1d")
    add("pce_gold", GOLD, eve(known(_events("pce")), 505), 1.0, "1d")
    add("gdp_us", US, eve(known(_events("gdp")), 505), 1.0, "1d")
    add("ism_us", US, eve(known(ism_days()), 595), 1.0, "1d")

    # overnight after a falling cash session, 09:35 to 16:00 (rows k-101+... by the clock of the same trading day)
    i = clock[1085]  # 18:05, slot 12 of the next trading day; 16:00 is 25 bars earlier, 09:35 is 102 bars earlier; Sunday looks at Friday
    v = np.full((3, len(i)), np.nan)
    for a, s in enumerate(US):
        x = _logmid(P, s)
        ok = i >= 102
        v[a, ok] = np.maximum(-(x[i[ok] - 25] - x[i[ok] - 102]) / P.sig[i[ok], P.s(s)], 0)
    add("overnight_selloff", US, i, v, 920)

    d = P.date.astype("datetime64[D]")
    q0 = (d.astype("datetime64[M]").astype(int) // 3 * 3).astype("datetime64[M]")
    from_start = (d - q0.astype("datetime64[D]")).astype(int)
    to_end = ((q0 + 3).astype("datetime64[D]") - d).astype(int)
    r = clock[955]
    add("buyback_window", US, r[(wd[r] == 0) & (from_start[r] >= 24) & (to_end[r] > 14)], 1.0, "5d")

    vx = [pl.read_parquet(ROOT / f"data/daily/{k}.parquet").select("date", "available_ms", pl.col("close").alias(k)) for k in ("vix", "vix3m")]
    c = vx[0].join(vx[1].drop("available_ms"), on="date").sort("available_ms")
    j = np.searchsorted(c["available_ms"].to_numpy(), P.t[r], "right") - 1
    calm = np.where(j >= 0, (c["vix"] < c["vix3m"]).to_numpy()[np.maximum(j, 0)], False)
    add("vix_curve_us", US, r[calm], 1.0, "1d")

    g = P.s("XAUUSD")
    G, sig = _logmid(P, "XAUUSD"), P.sig[:, g].astype(float)
    left = np.busday_count(d, (d.astype("datetime64[M]") + 1).astype("datetime64[D]")) - 1
    r = clock[540]
    r = r[(left[r] == 4) & (wd[r] < 5)]
    p = np.exp(G[r])
    add("opex_pin", GOLD, r, (np.round(p / 25) * 25 - p) / p / sig[r], 240)

    rv = np.r_[P.rv[:, g].astype(float), np.full(-n % DAY, np.nan)].reshape(-1, DAY)
    r = clock[480]
    s = r[0] % DAY  # 08:00 is a fixed slot of the 17:00 day
    leg = np.nansum(rv[:, s - 71:s + 1], 1)
    k = r // DAY
    norm = np.array([leg[max(q - 20, 0):q].mean() if q >= 10 else np.nan for q in k])
    add("europe_leg", GOLD, r, (G - _lag(G, 72))[r] / np.sqrt(norm), "close")
    return out


def main(do_record: bool) -> None:
    P = L.load(LAB)
    assert P.t.max() < dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000
    # are the computed release days real? the bar after the release against the same clock on other days (size of the move only, no direction)
    x = P.f["rv"]
    for nm, days, m in (("minutes", minutes_days(), 845), ("ism", ism_days(), 605)):
        r = np.flatnonzero(P.minute == m)
        hit = np.isin(P.date[r], np.array(days, "datetime64[D]"))
        for s in ("EURUSD", "XAUUSD"):
            a = x[r, P.s(s)]
            base = np.nanmedian(a[~hit])
            print(f"check {nm} {s}: median variance of the release bar {np.nanmedian(a[hit]) / base:.1f}x other days; days below the usual level {np.nanmean(a[hit] < base):.0%}")
    F = build(P)
    L.check_causal(P, build)
    print("causal")
    rows = []
    for name, (i, s, v, h) in F.items():
        dev, late, oos = (L.evaluate(P, i, s, v, h, a, b) for a, b in (("2012-01-01", "2019-12-31"), ("2017-01-01", "2019-12-31"), ("2020-01-01", "2024-12-31")))
        one = dev.get("p", 1) < 0.10 and dev.get("net", -1) > 0 and (name not in ("opex_pin", "europe_leg") or late["ic"] > 0)
        two = oos.get("p", 1) < 0.10 and oos.get("net", -1) > 0 and sum(q > 0 for q in oos["years"].values()) >= 3
        rows.append({"name": name, "h": h, "dev": dev, "dev_2017_2019": late, "oos": oos, "pass1": bool(one), "pass2": bool(one and two)})
        print(f"{name:18s} h={h!s:5s} " + " | ".join(f"{k} n {o['n']:5d} ic {o['ic']:+.3f} p {o['p']:.3f} g/n {o['gross']:+.1f}/{o['net']:+.1f}" for k, o in (("12-19", dev), ("17-19", late), ("20-24", oos)))
              + f" | years 20-24 {list(oos['years'].values())} {'PASS1 ' if one else ''}{'PASS2' if one and two else ''}")
    if do_record:
        print("recorded", record("PREMIUM_BATCH", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": len(rows), "rules": [r["name"] for r in rows]}, {"rules": rows, "gate_pass": False},
                                 note="opex_pin and europe_leg were seen on 2012-2016 in the hunt."))
    print(json.dumps([r["name"] for r in rows if r["pass2"]]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true")
    main(ap.parse_args().record)
