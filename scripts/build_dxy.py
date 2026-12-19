#!/usr/bin/env python3
"""
Synthetic US dollar index (ICE DXY formula) from Dukascopy minute mid closes, for the years before DOLLARIDXUSD.

    build_dxy.py --from 2011-01 --to 2024-12 [--check]

DXY = 50.14348112 x EURUSD^-0.576 x USDJPY^0.136 x GBPUSD^-0.119 x USDCAD^0.091 x USDSEK^0.042 x USDCHF^0.036,
on the minutes where all six pairs have a quote in the minute (bid_vol > 0 and ask_vol > 0); each pair's mid close is
its last quote in the minute, so the components can be up to a minute apart. --check compares with DOLLARIDXUSD
(Dukascopy's own index CFD) on the minutes both exist: level ratio and the correlation of 5-minute log returns.

Output: data/derived/dxy_m1/YYYY-MM.parquet (ts_ms, dxy), git-ignored.
"""

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import polars as pl

_spec = importlib.util.spec_from_file_location("fetch_dukascopy", Path(__file__).with_name("fetch_dukascopy.py"))
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)

M1 = fd.ROOT / "data" / "dukascopy_m1"
OUT = fd.ROOT / "data" / "derived" / "dxy_m1"
WEIGHTS = {"EURUSD": -0.576, "USDJPY": 0.136, "GBPUSD": -0.119, "USDCAD": 0.091, "USDSEK": 0.042, "USDCHF": 0.036}
CONST = 50.14348112


def mid(sym: str, month: str) -> pl.DataFrame | None:
    f = M1 / sym / f"{month}.parquet"
    if not f.exists():
        return None
    d = pl.read_parquet(f).filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
    return d.select("ts_ms", ((pl.col("bid_close") + pl.col("ask_close")) / 2).alias(sym))


def dxy_month(month: str) -> pl.DataFrame | None:
    frames = [mid(s, month) for s in WEIGHTS]
    if any(f is None or f.height == 0 for f in frames):
        return None
    d = frames[0]
    for f in frames[1:]:
        d = d.join(f, on="ts_ms", how="inner")
    log = math.log(CONST) + sum(w * pl.col(s).log() for s, w in WEIGHTS.items())
    return d.select("ts_ms", log.exp().alias("dxy")).sort("ts_ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="first", required=True)
    ap.add_argument("--to", dest="last", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    seal = fd.load_seal()
    todo = fd.months(args.first, args.last)
    if any(fd.is_holdout_month(m, seal) for m in todo):
        sys.exit("refused: the range overlaps the holdout")
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []
    for mo in todo:
        d = dxy_month(mo)
        if d is None:
            continue
        d.write_parquet(OUT / f"{mo}.parquet", compression="zstd")
        ref = mid("DOLLARIDXUSD", mo)
        if args.check and ref is not None and ref.height:
            j = d.join(ref, on="ts_ms")
            b = (j.with_columns((pl.col("ts_ms") // 300_000).alias("b")).group_by("b").agg(pl.all().last()).sort("b")
                  .with_columns(pl.col("dxy").log().diff().alias("r1"), pl.col("DOLLARIDXUSD").log().diff().alias("r2"),
                                pl.col("b").diff().alias("gap")).filter(pl.col("gap") == 1))
            checks.append({"month": mo, "minutes": j.height, "ratio": (j["dxy"] / j["DOLLARIDXUSD"]).median(),
                           "corr5m": b.select(pl.corr("r1", "r2")).item()})
    print(f"built {len(list(OUT.glob('*.parquet')))} months")
    if checks:
        c = pl.DataFrame(checks)
        print(c.select(pl.len().alias("months"), pl.col("ratio").min().alias("ratio_min"),
                       pl.col("ratio").max().alias("ratio_max"), pl.col("corr5m").min().alias("corr_min"),
                       pl.col("corr5m").median().alias("corr_median")))


if __name__ == "__main__":
    main()
