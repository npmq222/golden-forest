#!/usr/bin/env python3
"""
Minute bid/ask candles built from Dukascopy tick Parquet, in the schema of fetch_dukascopy_m1.py, for months the
bucket has ticks but no minute candles (DEUIDXEUR before 2013-09) and for the traded symbols.

    build_m1_from_ticks.py --symbols DEUIDXEUR --from 2011-09 --to 2013-08

A minute holds the ticks with ts_ms in [minute, minute + 60 s): {bid,ask}_{open,high,low,close} of that side's
prices, {bid,ask}_vol the sum of the tick volumes, `ticks` the count. Unlike the bucket's candles, minutes without a
tick are absent (no filler candles). Months that overlap a holdout are refused.

Output: data/derived/m1_ticks/SYMBOL/YYYY-MM.parquet (git-ignored).
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import polars as pl

_spec = importlib.util.spec_from_file_location("fetch_dukascopy", Path(__file__).with_name("fetch_dukascopy.py"))
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)

OUT = fd.ROOT / "data" / "derived" / "m1_ticks"


def minute_bars(ticks: pl.DataFrame) -> pl.DataFrame:
    aggs = [pl.len().alias("ticks")]
    for side in ("bid", "ask"):
        aggs += [pl.col(side).first().alias(f"{side}_open"), pl.col(side).max().alias(f"{side}_high"),
                 pl.col(side).min().alias(f"{side}_low"), pl.col(side).last().alias(f"{side}_close"),
                 pl.col(f"{side}_vol").sum().alias(f"{side}_vol")]
    return (ticks.sort("ts_ms").with_columns(((pl.col("ts_ms") // 60_000) * 60_000).alias("minute"))
                 .group_by("minute", maintain_order=True).agg(aggs).rename({"minute": "ts_ms"}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--from", dest="first", required=True)
    ap.add_argument("--to", dest="last", required=True)
    args = ap.parse_args()
    seal = fd.load_seal()
    todo = fd.months(args.first, args.last)
    if any(fd.is_holdout_month(m, seal) for m in todo):
        sys.exit("refused: the range overlaps the holdout")
    for sym in args.symbols:
        for mo in todo:
            src = fd.OUT / sym / f"{mo}.parquet"
            if not src.exists():
                continue
            t = pl.read_parquet(src)
            if t.height == 0:
                continue
            dst = OUT / sym / f"{mo}.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            minute_bars(t).write_parquet(dst, compression="zstd")
        print(sym, "done", flush=True)


if __name__ == "__main__":
    main()
