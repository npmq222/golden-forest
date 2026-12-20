#!/usr/bin/env python3
"""
Check the release times of research/calendar/events.csv against price data (dev period only).

    check_events.py [--symbol USDJPY]

For each event: the absolute mid move over the 5 minutes after the release time, divided by the median absolute
5-minute move over the 60 minutes before it. Events with a window (BoJ) are skipped. A correct time shows a jump at t (ratio well above 1). Prints the share
of events with ratio > 2 by event, and the events below 1 (candidates for a wrong time or a non-event).
"""

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "data" / "derived" / "m1_ticks"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="USDJPY")
    ap.add_argument("--events", nargs="+", help="only these events")
    ap.add_argument("--show", type=int, default=0, help="print this many of the weakest events")
    args = ap.parse_args()
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(pl.col("window_min") == 0)
    if args.events:
        ev = ev.filter(pl.col("event").is_in(args.events))
    src = M1 / args.symbol
    if not src.exists():  # symbols without ticks: the bucket's minute candles, quoted minutes only
        src = ROOT / "data" / "dukascopy_m1" / args.symbol
    px = (pl.scan_parquet(str(src / "*.parquet")).filter(pl.col("bid_vol") > 0)
            .select("ts_ms", ((pl.col("bid_close") + pl.col("ask_close")) / 2).log().alias("lm")).collect().sort("ts_ms"))
    rows = []
    for e in ev.iter_rows(named=True):
        t = e["ts_ms"]
        w = px.filter((pl.col("ts_ms") >= t - 3_600_000) & (pl.col("ts_ms") < t + 300_000))
        before = w.filter(pl.col("ts_ms") < t)
        if before.height < 30 or w.filter(pl.col("ts_ms") >= t).height == 0:
            continue
        b5 = before.with_columns((pl.col("ts_ms") // 300_000).alias("k")).group_by("k").agg(pl.col("lm").last()).sort("k")
        base = b5["lm"].diff().abs().median()
        move = abs(w["lm"][-1] - before["lm"][-1])
        if base and base > 0:
            rows.append({**e, "ratio": move / base})
    r = pl.DataFrame(rows)
    print(r.group_by("event", "scheduled").agg(pl.len().alias("n"), (pl.col("ratio") > 2).mean().round(2).alias("share_gt2"),
                                  pl.col("ratio").median().round(1).alias("median")).sort("median", descending=True))
    if args.show:
        print(r.sort("ratio").head(args.show).select("event", "date", "time_ny", "scheduled", "ratio"))


if __name__ == "__main__":
    main()
