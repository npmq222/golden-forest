#!/usr/bin/env python3
"""
Per-day quality statistics of the Dukascopy tick data (dev period), for PLAN step 3.

    check_data.py [--symbols ...] [--from 2011-01 --to 2024-12]

For each symbol and New York calendar day (weekdays only):
    ticks            number of ticks
    crossed, locked  ticks with ask < bid, ask == bid
    spikes           ticks whose mid moves more than SPIKE_SIGMA robust sigmas (of that day's tick-to-tick mid
                     changes) and more than SPIKE_SPREADS median spreads, and comes back within 5 ticks: isolated
                     bad prints
    max_gap_min      longest run of minutes without a tick inside the core window (CORE below)
    core_minutes     minutes of the core window with at least one tick
    spread_med, spread_p99   relative spread (ask - bid) / mid
The core window is where the instrument should always be quoted: NYSE cash hours 09:30-16:00 NY for the US indices,
08:00-11:30 Frankfurt for DAX, 03:00-16:00 NY for gold and FX. Days that goldenforest.calendar.skip_day skips are
marked (`skip`), since thin data there is expected.

Output: data/derived/quality/day_stats.parquet (git-ignored); prints a summary per symbol and year.
"""

import argparse
import datetime
import importlib.util
import sys
from pathlib import Path

import polars as pl

_spec = importlib.util.spec_from_file_location("fetch_dukascopy", Path(__file__).with_name("fetch_dukascopy.py"))
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)
sys.path.insert(0, str(fd.ROOT / "src"))
from goldenforest.calendar import skip_day  # noqa: E402

OUT = fd.ROOT / "data" / "derived" / "quality" / "day_stats.parquet"
SYMBOLS = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "XAUUSD", "EURUSD", "USDJPY"]
# symbol -> (time zone, core start minute, core end minute, skip_day market)
CORE = {s: ("America/New_York", 9 * 60 + 30, 16 * 60, "index") for s in SYMBOLS[:3]}
CORE["DEUIDXEUR"] = ("Europe/Berlin", 8 * 60, 11 * 60 + 30, "index")
CORE.update({s: ("America/New_York", 3 * 60, 16 * 60, "fx") for s in ("XAUUSD", "EURUSD", "USDJPY")})
SPIKE_SIGMA = 25
SPIKE_SPREADS = 3  # and more than 3 median spreads: when most ticks leave the mid unchanged, sigma alone is tiny


def day_stats(t: pl.DataFrame, sym: str) -> pl.DataFrame:
    tz, c0, c1, _ = CORE[sym]
    t = t.sort("ts_ms").with_columns(
        pl.from_epoch("ts_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
        .dt.date().alias("day"),
        pl.from_epoch("ts_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone(tz).alias("lt"),
        ((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))
    t = t.with_columns((pl.col("mid").log().diff().over("day")).alias("r"),
                       ((pl.col("lt").dt.hour().cast(pl.Int32) * 60) + pl.col("lt").dt.minute().cast(pl.Int32)).alias("mod"))
    mad = t.group_by("day").agg((pl.col("r").abs().median() * 1.4826).alias("sig"),
                                ((pl.col("ask") - pl.col("bid")) / pl.col("mid")).median().alias("spr_day"))
    t = t.join(mad, on="day")
    # isolated print: a big move followed within 5 ticks by a big move back
    big = pl.col("r").abs() > pl.max_horizontal(SPIKE_SIGMA * pl.col("sig"), SPIKE_SPREADS * pl.col("spr_day"))
    big = big & (pl.max_horizontal(pl.col("sig"), pl.col("spr_day")) > 0)
    back = pl.any_horizontal([(pl.col("r").shift(-k).over("day") * pl.col("r") < 0)
                              & (pl.col("r").shift(-k).over("day").abs() > 0.5 * pl.col("r").abs()) for k in range(1, 6)])
    t = t.with_columns((big & back).alias("spike"))
    core = (t.filter((pl.col("mod") >= c0) & (pl.col("mod") < c1)).select("day", "mod").unique()
             .sort("day", "mod").with_columns(pl.col("mod").diff().over("day").fill_null(1).alias("g")))
    core_stats = core.group_by("day").agg(pl.len().alias("core_minutes"),
                                          (pl.max_horizontal(pl.col("g").max(), pl.col("mod").min() - c0 + 1,
                                                             c1 - pl.col("mod").max())).alias("max_gap_min"))
    rel = (pl.col("ask") - pl.col("bid")) / pl.col("mid")
    d = t.group_by("day").agg(pl.len().alias("ticks"), (pl.col("ask") < pl.col("bid")).sum().alias("crossed"),
                              (pl.col("ask") == pl.col("bid")).sum().alias("locked"), pl.col("spike").sum().alias("spikes"),
                              rel.median().alias("spread_med"), rel.quantile(0.99).alias("spread_p99"))
    d = d.join(core_stats, on="day", how="left").with_columns(
        pl.col("core_minutes").fill_null(0), pl.col("max_gap_min").fill_null(c1 - c0), pl.lit(sym).alias("symbol"))
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--from", dest="first", default="2011-01")
    ap.add_argument("--to", dest="last", default="2024-12")
    args = ap.parse_args()
    seal = fd.load_seal()
    todo = fd.months(args.first, args.last)
    if any(fd.is_holdout_month(m, seal) for m in todo):
        sys.exit("refused: the range overlaps the holdout")
    frames = []
    for sym in args.symbols:
        for mo in todo:
            f = fd.OUT / sym / f"{mo}.parquet"
            if f.exists():
                t = pl.read_parquet(f)
                if t.height:
                    frames.append(day_stats(t, sym))
        print(sym, "done", flush=True)
    d = pl.concat(frames, how="diagonal_relaxed")
    d = d.filter(pl.col("day").dt.weekday() <= 5)
    d = d.group_by("symbol", "day").agg(pl.all().sum() if False else [  # a NY day can span two month files
        pl.col("ticks").sum(), pl.col("crossed").sum(), pl.col("locked").sum(), pl.col("spikes").sum(),
        pl.col("spread_med").first(), pl.col("spread_p99").max(), pl.col("core_minutes").max(),
        pl.col("max_gap_min").min()])
    d = d.with_columns(pl.struct("symbol", "day").map_elements(
        lambda x: skip_day(x["day"], CORE[x["symbol"]][3]), return_dtype=pl.Boolean).alias("skip"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.sort("symbol", "day").write_parquet(OUT)
    print(f"{d.height} symbol-days -> {OUT.relative_to(fd.ROOT).as_posix()}")


if __name__ == "__main__":
    main()
