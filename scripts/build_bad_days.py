#!/usr/bin/env python3
"""
List symbol-days excluded from research for data defects (PLAN section 1, data checks), from
data/derived/quality/day_stats.parquet (scripts/check_data.py).

A day is bad when, in the symbol's core window, quotes stop for more than MAX_GAP_MIN minutes (feed outage), or there
are more than MAX_SPIKES isolated bad prints (flickering quotes, e.g. an ask jumping by 15 spreads and back).
Thresholds were set from the distribution of the statistics, before any trade was scored.

Output: research/calendar/bad_days.csv (symbol, day, reason), committed.
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
MAX_GAP_MIN, MAX_SPIKES = 15, 100

d = pl.read_parquet(ROOT / "data" / "derived" / "quality" / "day_stats.parquet")
bad = d.filter((pl.col("max_gap_min") > MAX_GAP_MIN) | (pl.col("spikes") > MAX_SPIKES)).with_columns(
    pl.when(pl.col("max_gap_min") > MAX_GAP_MIN).then(pl.format("gap {} min", "max_gap_min"))
      .otherwise(pl.format("{} bad prints", "spikes")).alias("reason")).select("symbol", "day", "reason").sort("symbol", "day")
out = ROOT / "research" / "calendar" / "bad_days.csv"
bad.write_csv(out)
print(dict(bad.group_by("symbol").len().iter_rows()), f"\n{bad.height} rows -> {out.relative_to(ROOT).as_posix()}")
