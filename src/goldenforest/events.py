"""
Event tables for the event families of PLAN section 3. Every quantity uses only data before the decision time.

Family B, price shocks (`shocks`): 5-minute bars of the minute mid close. A bar is a shock when
    |r5| >= k x the median |r5| of the same New York 5-minute slot over its previous `lookback` occurrences, and
    |r5| >= min_cost_mult x the round-trip cost (median relative spread of those same previous bars + 2 x commission),
and it ends at least `min_sep_min` minutes after the previous shock of the symbol. Bars whose previous bar is
missing (a gap) are not candidates. T is the bar's close (ms); a decision may be taken from T on.

`minute_mid` reads, month by month, minute bars built from ticks when they exist (data/derived/m1_ticks), else the
bucket's minute candles (quoted minutes only), and refuses months that reach the holdout.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]
FX = {"EURUSD", "USDJPY", "AUDUSD", "GBPUSD", "USDCAD", "USDCHF", "USDSEK"}


def commission_per_m(symbol: str) -> float:
    """Dukascopy, >= $25k tier, USD per million per side."""
    return 25.0 if symbol in FX else 37.5


def minute_mid(symbol: str, months: list[str]) -> pl.DataFrame:
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    ticks = ROOT / "data" / "derived" / "m1_ticks" / symbol
    bucket = ROOT / "data" / "dukascopy_m1" / symbol
    mid = (pl.col("bid_close") + pl.col("ask_close")) / 2
    cols = [pl.col("ts_ms").cast(pl.Int64), mid.alias("mid"), ((pl.col("ask_close") - pl.col("bid_close")) / mid).alias("spr")]
    parts = []
    for mo in months:  # per month: bars built from ticks when present, else the bucket's quoted candles
        if (ticks / f"{mo}.parquet").exists():
            parts.append(pl.scan_parquet(ticks / f"{mo}.parquet").select(cols))
        elif (bucket / f"{mo}.parquet").exists():
            parts.append(pl.scan_parquet(bucket / f"{mo}.parquet")
                         .filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0)).select(cols))
    if not parts:
        return pl.DataFrame(schema={"ts_ms": pl.Int64, "mid": pl.Float64, "spr": pl.Float64})
    d = pl.concat(parts)
    return d.filter(pl.col("ts_ms") < exploration_end_ms()).collect().sort("ts_ms")


def five_minute_bars(m: pl.DataFrame) -> pl.DataFrame:
    """5-minute bars (b = index of the bar, T = close ms) with r5 (log return vs the previous bar) and the slot."""
    b = (m.with_columns((pl.col("ts_ms") // 300_000).alias("b")).group_by("b")
          .agg(pl.col("mid").last(), pl.col("spr").median()).sort("b")
          .with_columns(pl.col("mid").log().diff().alias("r5"), pl.col("b").diff().alias("gap"),
                        ((pl.col("b") + 1) * 300_000).alias("T")))
    t = pl.from_epoch("T", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return b.with_columns((t.dt.hour().cast(pl.Int32) * 12 + t.dt.minute().cast(pl.Int32) // 5).alias("slot"))


def shocks(m: pl.DataFrame, commission: float, k: float = 6.0, min_cost_mult: float = 5.0, lookback: int = 20,
           min_sep_min: int = 60) -> pl.DataFrame:
    """Shock events (T, r5, base, cost, side = sign of r5) from minute mids `m` (ts_ms, mid, spr)."""
    b = five_minute_bars(m).filter(pl.col("gap") == 1)
    prev = dict(window_size=lookback, min_samples=max(lookback * 3 // 4, 1))
    b = b.sort("b").with_columns(
        pl.col("r5").abs().rolling_median(**prev).shift(1).over("slot").alias("base"),
        pl.col("spr").rolling_median(**prev).shift(1).over("slot").alias("spr_base"))
    b = b.with_columns((pl.col("spr_base") + 2 * commission / 1e6).alias("cost"))
    cand = b.filter(pl.col("base").is_not_null() & (pl.col("base") > 0) & (pl.col("r5").abs() >= k * pl.col("base"))
                    & (pl.col("r5").abs() >= min_cost_mult * pl.col("cost"))).sort("b")
    keep, last = [], None
    for bb in cand["b"].to_list():
        if last is None or (bb - last) * 5 >= min_sep_min:
            keep.append(bb)
            last = bb
    return (cand.filter(pl.col("b").is_in(keep))
                .select("T", "r5", "base", "cost", pl.col("r5").sign().cast(pl.Int8).alias("side")))
