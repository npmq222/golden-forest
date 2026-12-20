#!/usr/bin/env python3
"""
Descriptive study of what prices do after events, on 2015-2019 only (the training years of the first OOS fold): not
a trial, no OOS data is read (PLAN section 5.4, step 5).

    describe_events.py [--last 2019-12-31] > research/notes/describe_2015_2019.md

Families: A scheduled releases (research/calendar/events.csv, fixed-time events only), B price shocks
(goldenforest.events.shocks), C session opens (US cash 09:30 NY, London 03:00 NY, Tokyo 09:00 JST).
Direction: B the sign of the shock bar; A and C the sign of the mid move from T to T + d (so d >= 1).
For each event, entry at the mid at T + d, exit at T + d + H cut at 15:59 NY (no decision in 15:59-18:00 NY);
sigma = st.dev. of 1-minute mid log returns over the 60 minutes before T; cost = median relative spread at T over the
event set + 2 x commission. Reported per symbol x family x (d, H):
    n, days        events and distinct days
    cont_cost      mean signed return (continuation > 0, reversal < 0) in round-trip costs
    t_day          t-statistic of the daily mean of signed returns (events of a day averaged first)
    p_tp           share of events whose path reaches +R before -R, R = 1 x sigma x sqrt(H) (minute mids)
    move_cost      mean |return| in costs (how much room a direction rule has)
Skipped: skip_day, bad days, and days with gaps in the minute data around the event.
"""

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest.calendar import NY, is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.events import commission_per_m, minute_mid, shocks  # noqa: E402
from goldenforest.fill import flat_by, in_rollover  # noqa: E402

SYMBOLS = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "XAUUSD", "EURUSD", "USDJPY"]
INDEX = {"USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR"}
DS, HS = (0, 1, 5, 15), (15, 60, 240)
A_GROUPS = {"nfp": "A_nfp", "cpi": "A_cpi", "fomc": "A_fomc", "fomc_presser": "A_fomc", "ecb": "A_ecb",
            "ecb_presser": "A_ecb", "eia_crude": "A_eia", "jobless_claims": "A_claims"}


def months(a: datetime.date, b: datetime.date) -> list[str]:
    out, d = [], a.replace(day=1)
    while d <= b:
        out.append(f"{d.year}-{d.month:02d}")
        d = (d + datetime.timedelta(days=32)).replace(day=1)
    return out


def session_opens(first: datetime.date, last: datetime.date) -> list[tuple[str, int]]:
    out, d = [], first
    while d <= last:
        if d.weekday() < 5:
            out.append(("C_us_open", ny_ms(d, 9, 30)))
            out.append(("C_london", ny_ms(d, 3, 0)))
            out.append(("C_tokyo", int(datetime.datetime(d.year, d.month, d.day, 9, tzinfo=__import__("zoneinfo").ZoneInfo("Asia/Tokyo")).timestamp() * 1000)))
        d += datetime.timedelta(days=1)
    return out


def study(sym: str, first: datetime.date, last: datetime.date) -> pl.DataFrame:
    m = minute_mid(sym, months(first - datetime.timedelta(days=62), last))
    m = m.filter(pl.col("ts_ms") < ny_ms(last + datetime.timedelta(days=1), 0))
    ts, mid, spr = m["ts_ms"].to_numpy(), m["mid"].to_numpy(), m["spr"].to_numpy()
    comm = commission_per_m(sym)
    events: list[tuple[str, int, int]] = []          # (family, T, side or 0)
    sh = shocks(m, comm)
    events += [("B_shock", int(t), int(s)) for t, s in zip(sh["T"], sh["side"])]
    cal = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(pl.col("window_min") == 0)
    for e, t in zip(cal["event"], cal["ts_ms"]):
        events.append((A_GROUPS.get(e, "A_other"), int(t), 0))
    events += [(f, t, 0) for f, t in session_opens(first, last)]
    t0, t1 = ny_ms(first, 0), ny_ms(last + datetime.timedelta(days=1), 0)
    rows = []
    for fam, T, side in events:
        if not t0 <= T < t1:
            continue
        day = datetime.datetime.fromtimestamp(T / 1000, NY).date()
        if skip_day(day, "index" if sym in INDEX else "fx") or is_bad_day(sym, day):
            continue
        i = np.searchsorted(ts, T, "right") - 1       # last minute closing at or before T
        a = np.searchsorted(ts, T - 3_600_000)
        if i < 0 or i - a < 40 or T - ts[i] > 120_000:
            continue
        sig = np.diff(np.log(mid[a:i + 1])).std()
        if not sig > 0:
            continue
        cost = spr[a:i + 1].mean() + 2 * comm / 1e6
        for d in DS:
            if side == 0 and d == 0:
                continue
            dec = T + d * 60_000
            if in_rollover(dec):
                continue
            j = np.searchsorted(ts, dec, "right") - 1
            if j < 0 or dec - ts[j] > 120_000:
                continue
            s = side if side else int(np.sign(mid[j] - mid[i]))
            if s == 0:
                continue
            for h in HS:
                ex = flat_by(dec, h)
                k = np.searchsorted(ts, ex, "right") - 1
                if k <= j or ex - ts[k] > 300_000:
                    continue
                path = np.log(mid[j:k + 1] / mid[j]) * s
                R = sig * np.sqrt(h)
                up, dn = np.argmax(path >= R) if (path >= R).any() else 10**9, np.argmax(path <= -R) if (path <= -R).any() else 10**9
                rows.append((sym, fam, d, h, day, float(path[-1]), float(cost), float(sig), up < dn, up == dn == 10**9))
    return pl.DataFrame(rows, schema=["symbol", "family", "d", "h", "day", "ret", "cost", "sig", "tp_first", "neither"],
                        orient="row")


def summarize(r: pl.DataFrame) -> pl.DataFrame:
    daily = r.group_by("symbol", "family", "d", "h", "day").agg((pl.col("ret") / pl.col("cost")).mean().alias("x"))
    t = daily.group_by("symbol", "family", "d", "h").agg(
        (pl.col("x").mean() / pl.col("x").std() * pl.len().sqrt()).alias("t_day"), pl.len().alias("days"))
    s = r.group_by("symbol", "family", "d", "h").agg(
        pl.len().alias("n"), (pl.col("ret") / pl.col("cost")).mean().alias("cont_cost"),
        (pl.col("ret").abs() / pl.col("cost")).mean().alias("move_cost"),
        pl.col("tp_first").filter(~pl.col("neither")).mean().alias("p_tp"))
    return s.join(t, on=["symbol", "family", "d", "h"]).sort("symbol", "family", "d", "h")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--first", default="2015-01-01")
    ap.add_argument("--last", default="2019-12-31")
    ap.add_argument("--out", default=str(ROOT / "data" / "derived" / "describe_2015_2019.parquet"))
    args = ap.parse_args()
    first, last = datetime.date.fromisoformat(args.first), datetime.date.fromisoformat(args.last)
    if last >= datetime.date(2020, 1, 1):
        sys.exit("refused: descriptive study stays inside 2015-2019 (OOS starts 2020)")
    r = pl.concat([study(s, first, last) for s in args.symbols])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    r.write_parquet(args.out)
    out = summarize(r)
    out.write_parquet(args.out.replace(".parquet", "_summary.parquet"))
    print(f"{r.height} event-windows, summary {out.height} rows")


if __name__ == "__main__":
    main()
