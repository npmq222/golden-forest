"""
Causal feature engineering for golden-forest (PLAN section 3, research/notes/features_proposal.md).

Timestamp contract:
- Every minute bar in `data/derived/m1_ticks` and `data/dukascopy_m1` has `ts_ms` equal to the minute OPEN
  (covering ticks in [ts_ms, ts_ms + 60_000)), so it CLOSES at `close_ms = ts_ms + 60_000`.
- A bar is usable at time `t` if and only if `close_ms <= t`.
- Every 5-minute bar `b = ts_ms // 300_000` closes at `close_ms = (b + 1) * 300_000`.
- Daily series (`vix`, `vxn`, `treasury`, `cot`) are joined strictly backward on `available_ms <= dec`.
- Put/call is intentionally excluded (ends 2019-10-04, does not cover OOS 2020-2024).
- All loaders refuse months or ranges reaching `goldenforest.seal.exploration_end_ms()`.

Feature groups (prefixes):
- `ev_`   : Group 1 & 11 — event context, reaction path in (T, dec], NY clock & session progress
- `st_`   : Group 2, 10, 14 — pre-event price state (canopy features.py), session ranges, regime (autocorr, ER, VWAP)
- `ib_`   : Group 2 — canopy inter-bar cycle indicators on 5-minute mid close (via tradebars.interbar)
- `ms_`   : Group 3 & 11 — microstructure from m1_ticks (spread, tick count, tick-rule flow, vol imbalance, Kyle λ)
- `xm_`   : Group 4, 8, 9, 11 — inter-market returns, spreads, shock count, corr/beta vs S&P & DXY, macro agreement
- `dy_`   : Group 5 — daily macro (VIX, VXN, Treasury yields & slopes, COT speculator net z-score)
- `cal_`  : Group 6 & 13 — deterministic calendar (events today/in horizon, FOMC week/days, OpEx, quad witch, EOM/EOQ)
- `hist_` : Group 7 — prior shocks/events today, mean outcome of last 5 closed same-family events (exit_ms <= T)

All price/return features are dimensionless (scaled by volatility `sigma` or baseline), never raw price levels.
Targets are kept in a separate helper `attach_targets` so feature generation never touches future prices.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from goldenforest.calendar import (
    NY,
    is_bad_day,
    is_us_business_day,
    ny_ms,
    skip_day,
    trading_day,
)
from goldenforest.events import commission_per_m, shocks
from goldenforest.fill import flat_by, in_rollover
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]
TOKYO = ZoneInfo("Asia/Tokyo")
LONDON = ZoneInfo("Europe/London")

TRADED_SYMBOLS = [
    "USA500IDXUSD",
    "USATECHIDXUSD",
    "USA30IDXUSD",
    "DEUIDXEUR",
    "XAUUSD",
    "EURUSD",
    "USDJPY",
]
INDEX_SYMBOLS = {"USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR"}

# Always-available peers (2015+; DEUIDXEUR m1 starts 2013-09, all others 2011)
CORE_PEERS = [
    "USA500IDXUSD",
    "USATECHIDXUSD",
    "USA30IDXUSD",
    "DEUIDXEUR",
    "GBRIDXGBP",
    "EUSIDXEUR",
    "JPNIDXJPY",
    "HKGIDXHKD",
    "XAUUSD",
    "LIGHTCMDUSD",
    "EURUSD",
    "USDJPY",
    "AUDUSD",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
    "USDSEK",
    "DXY",
]

# Partial-coverage peers (start 2017-01 .. 2018-08)
PARTIAL_PEERS = [
    "SPYUSUSD",
    "QQQUSUSD",
    "IWMUSUSD",
    "TLTUSUSD",
    "BTCUSD",
    "USTBONDTRUSD",
    "USSC2000IDXUSD",
]

PEER_SHORT = {
    "USA500IDXUSD": "sp",
    "USATECHIDXUSD": "nq",
    "USA30IDXUSD": "dow",
    "DEUIDXEUR": "dax",
    "GBRIDXGBP": "ftse",
    "EUSIDXEUR": "stoxx",
    "JPNIDXJPY": "n225",
    "HKGIDXHKD": "hsi",
    "XAUUSD": "xau",
    "LIGHTCMDUSD": "wti",
    "EURUSD": "eur",
    "USDJPY": "jpy",
    "AUDUSD": "aud",
    "GBPUSD": "gbp",
    "USDCAD": "cad",
    "USDCHF": "chf",
    "USDSEK": "sek",
    "DXY": "dxy",
    "SPYUSUSD": "spy",
    "QQQUSUSD": "qqq",
    "IWMUSUSD": "iwm",
    "TLTUSUSD": "tlt",
    "BTCUSD": "btc",
    "USTBONDTRUSD": "ust",
    "USSC2000IDXUSD": "rut",
}

CORE_TRADED_SHOCK_PEERS = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "XAUUSD", "EURUSD", "USDJPY"]

COT_MAP = {
    "USA500IDXUSD": "es",
    "USATECHIDXUSD": "nq",
    "USA30IDXUSD": "ym",
    "XAUUSD": "gold",
    "EURUSD": "eur",
    "USDJPY": "jpy",
}

A_GROUPS = {
    "nfp": "A_nfp",
    "cpi": "A_cpi",
    "fomc": "A_fomc",
    "fomc_presser": "A_fomc",
    "ecb": "A_ecb",
    "ecb_presser": "A_ecb",
    "eia_crude": "A_eia",
    "jobless_claims": "A_claims",
}

SESSIONS = {
    "asia": (TOKYO, (9, 0), (18, 0)),
    "europe": (LONDON, (8, 0), (16, 30)),
    "us": (NY, (9, 30), (16, 0)),
}

META_COLS = {
    "symbol", "family", "event_name", "day", "year", "T", "dec_ms", "d_min", "h_min", "side_init", "side_dir",
    "ev_sig60", "mid_T", "mid_dec", "cost_T", "cost_spr_d", "cost_entry", "is_scheduled",
    "slot_vol_20", "slot_abs_d_20", "slot_spr_d_20", "slot_ticks_d_20",
}

INTERBAR_LENGTHS = (8, 16, 32, 64, 128)


@dataclass(frozen=True)
class FeatureConfig:
    d_min: int = 5
    h_min: int = 60
    sigma_span: int = 50       # 5m bars in EWMA sigma (~4h)
    ema_span: int = 100        # 5m bars in reference EMA (~8h)
    baseline_span: int = 288   # 5m bars (1 day)
    min_samples: int = 50
    slot_lookback: int = 20
    interbar_lengths: tuple[float, ...] = INTERBAR_LENGTHS
    include_interbar: bool = True
    include_partial_peers: bool = True


def months_between(first: datetime.date, last: datetime.date) -> list[str]:
    out, d = [], first.replace(day=1)
    while d <= last:
        out.append(f"{d.year}-{d.month:02d}")
        d = (d + datetime.timedelta(days=32)).replace(day=1)
    return out


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.is_not_null() & num.is_not_null() & (den > 0)).then(num / den)


def _ewm(expr: str | pl.Expr, span: int, min_samples: int) -> pl.Expr:
    e = pl.col(expr) if isinstance(expr, str) else expr
    return e.ewm_mean(span=span, adjust=False, min_samples=min_samples, ignore_nulls=True)


def _lagged_series(df: pl.DataFrame, col: str, offset_ms: int, key: str = "close_ms") -> pl.Series:
    left = df.select((pl.col(key) - offset_ms).alias("_t"))
    right = df.select(pl.col(key).alias("_t"), pl.col(col).alias("_v"))
    return left.join_asof(right, on="_t", strategy="backward")["_v"]


# ---------------------------------------------------------------- loading


def load_minute_bars(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    """
    Minute bars with `ts_ms` (open ms), `close_ms` (= ts_ms + 60_000), `mid`, `spr`, `ticks`, `bid_vol`, `ask_vol`,
    `bid_range`, `ask_range`. Prefers `data/derived/m1_ticks` per month, falls back to `data/dukascopy_m1` (quoted
    minutes only), or `data/derived/dxy_m1` for `symbol == "DXY"`. Refuses holdout months.
    """
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    schema = {
        "ts_ms": pl.Int64,
        "close_ms": pl.Int64,
        "mid": pl.Float64,
        "spr": pl.Float64,
        "ticks": pl.Float64,
        "bid_vol": pl.Float64,
        "ask_vol": pl.Float64,
        "bid_range": pl.Float64,
        "ask_range": pl.Float64,
    }
    parts = []
    if symbol == "DXY":
        dxy_dir = root / "data" / "derived" / "dxy_m1"
        for mo in months:
            f = dxy_dir / f"{mo}.parquet"
            if f.exists():
                parts.append(
                    pl.scan_parquet(f).select(
                        pl.col("ts_ms").cast(pl.Int64),
                        (pl.col("ts_ms").cast(pl.Int64) + 60_000).alias("close_ms"),
                        pl.col("dxy").cast(pl.Float64).alias("mid"),
                        pl.lit(None, dtype=pl.Float64).alias("spr"),
                        pl.lit(None, dtype=pl.Float64).alias("ticks"),
                        pl.lit(None, dtype=pl.Float64).alias("bid_vol"),
                        pl.lit(None, dtype=pl.Float64).alias("ask_vol"),
                        pl.lit(None, dtype=pl.Float64).alias("bid_range"),
                        pl.lit(None, dtype=pl.Float64).alias("ask_range"),
                    )
                )
    else:
        ticks_dir = root / "data" / "derived" / "m1_ticks" / symbol
        bucket_dir = root / "data" / "dukascopy_m1" / symbol
        mid_expr = (pl.col("bid_close") + pl.col("ask_close")) / 2.0
        spr_expr = (pl.col("ask_close") - pl.col("bid_close")) / mid_expr
        for mo in months:
            ft = ticks_dir / f"{mo}.parquet"
            fb = bucket_dir / f"{mo}.parquet"
            if ft.exists():
                parts.append(
                    pl.scan_parquet(ft).select(
                        pl.col("ts_ms").cast(pl.Int64),
                        (pl.col("ts_ms").cast(pl.Int64) + 60_000).alias("close_ms"),
                        mid_expr.cast(pl.Float64).alias("mid"),
                        spr_expr.cast(pl.Float64).alias("spr"),
                        pl.col("ticks").cast(pl.Float64).alias("ticks"),
                        pl.col("bid_vol").cast(pl.Float64).alias("bid_vol"),
                        pl.col("ask_vol").cast(pl.Float64).alias("ask_vol"),
                        (pl.col("bid_high") - pl.col("bid_low")).cast(pl.Float64).alias("bid_range"),
                        (pl.col("ask_high") - pl.col("ask_low")).cast(pl.Float64).alias("ask_range"),
                    )
                )
            elif fb.exists():
                parts.append(
                    pl.scan_parquet(fb)
                    .filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
                    .select(
                        pl.col("ts_ms").cast(pl.Int64),
                        (pl.col("ts_ms").cast(pl.Int64) + 60_000).alias("close_ms"),
                        mid_expr.cast(pl.Float64).alias("mid"),
                        spr_expr.cast(pl.Float64).alias("spr"),
                        pl.lit(None, dtype=pl.Float64).alias("ticks"),
                        pl.col("bid_vol").cast(pl.Float64).alias("bid_vol"),
                        pl.col("ask_vol").cast(pl.Float64).alias("ask_vol"),
                        (pl.col("bid_high") - pl.col("bid_low")).cast(pl.Float64).alias("bid_range"),
                        (pl.col("ask_high") - pl.col("ask_low")).cast(pl.Float64).alias("ask_range"),
                    )
                )
    if not parts:
        return pl.DataFrame(schema=schema)
    out = (
        pl.concat(parts)
        .filter((pl.col("close_ms") <= exploration_end_ms()) & (pl.col("mid") > 0) & pl.col("mid").is_finite())
        .collect()
        .sort("ts_ms")
    )
    return out


# ---------------------------------------------------------------- 5-minute continuous features


def five_min_bars(m: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate minute bars (`ts_ms` open, `close_ms` close) into 5-minute bars indexed by `b = ts_ms // 300_000`,
    closing at `close_ms = (b + 1) * 300_000`. Computes causal tick-rule signed flow from consecutive 1m mids.
    """
    ms = m.sort("ts_ms").with_columns(
        pl.when(pl.col("ts_ms").diff() == 60_000)
        .then(pl.col("mid").log().diff().sign())
        .otherwise(0.0)
        .fill_null(0.0)
        .alias("_sgn"),
        (pl.col("ts_ms") // 300_000).alias("b"),
    )
    ms = ms.with_columns(
        pl.when(pl.col("ticks").is_not_null()).then(pl.col("_sgn") * pl.col("ticks")).otherwise(None).alias("_signed_tick"),
    )
    b = (
        ms.group_by("b")
        .agg(
            pl.col("mid").first().alias("open"),
            pl.col("mid").max().alias("high"),
            pl.col("mid").min().alias("low"),
            pl.col("mid").last().alias("close"),
            pl.col("spr").median().alias("spr"),
            pl.col("ticks").sum().alias("_ticks_sum"),
            pl.col("ticks").is_not_null().any().alias("_has_ticks"),
            pl.col("_signed_tick").sum().alias("_signed_tick_sum"),
            pl.col("bid_vol").sum().alias("_bvol_sum"),
            pl.col("ask_vol").sum().alias("_avol_sum"),
            pl.col("bid_vol").is_not_null().any().alias("_has_vol"),
            pl.col("bid_range").max().alias("bid_range"),
            pl.col("ask_range").max().alias("ask_range"),
        )
        .sort("b")
        .with_columns(
            pl.when(pl.col("_has_ticks")).then(pl.col("_ticks_sum")).otherwise(None).alias("ticks"),
            pl.when(pl.col("_has_ticks")).then(pl.col("_signed_tick_sum")).otherwise(None).alias("signed_tick"),
            pl.when(pl.col("_has_vol")).then(pl.col("_bvol_sum")).otherwise(None).alias("bid_vol"),
            pl.when(pl.col("_has_vol")).then(pl.col("_avol_sum")).otherwise(None).alias("ask_vol"),
            ((pl.col("b") + 1) * 300_000).alias("close_ms"),
            pl.col("close").log().diff().alias("r5"),
            pl.col("b").diff().alias("gap"),
        )
        .drop("_ticks_sum", "_has_ticks", "_signed_tick_sum", "_bvol_sum", "_avol_sum", "_has_vol")
    )
    t = pl.from_epoch("close_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return b.with_columns((t.dt.hour().cast(pl.Int32) * 12 + t.dt.minute().cast(pl.Int32) // 5).alias("slot"))


def _rolling_autocorr1(r: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling lag-1 autocorrelation of 1D array r over `window` elements."""
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window + 2:
        return out
    x = np.where(np.isfinite(r[:-1]), r[:-1], np.nan)
    y = np.where(np.isfinite(r[1:]), r[1:], np.nan)
    valid = (np.isfinite(x) & np.isfinite(y)).astype(np.float64)
    x0 = np.where(valid > 0, x, 0.0)
    y0 = np.where(valid > 0, y, 0.0)
    cs_v = np.concatenate([[0.0], np.cumsum(valid)])
    cs_x = np.concatenate([[0.0], np.cumsum(x0)])
    cs_y = np.concatenate([[0.0], np.cumsum(y0)])
    cs_xx = np.concatenate([[0.0], np.cumsum(x0 * x0)])
    cs_yy = np.concatenate([[0.0], np.cumsum(y0 * y0)])
    cs_xy = np.concatenate([[0.0], np.cumsum(x0 * y0)])
    w = window
    cnt = cs_v[w:] - cs_v[:-w]
    sx = cs_x[w:] - cs_x[:-w]
    sy = cs_y[w:] - cs_y[:-w]
    sxx = cs_xx[w:] - cs_xx[:-w]
    syy = cs_yy[w:] - cs_yy[:-w]
    sxy = cs_xy[w:] - cs_xy[:-w]
    min_cnt = max(int(w * 0.6), 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / cnt
        vx = sxx - sx * sx / cnt
        vy = syy - sy * sy / cnt
        corr = cov / np.sqrt(vx * vy)
    corr[(cnt < min_cnt) | ~(vx > 0) | ~(vy > 0)] = np.nan
    out[w:] = corr
    return out


def _efficiency_ratio(close: np.ndarray, window: int) -> np.ndarray:
    """Kaufman efficiency ratio |log(close_t/close_{t-w})| / sum_{i=t-w+1}^t |r_i|, causal."""
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out
    lr = np.diff(np.log(close))
    alr = np.abs(lr)
    cs = np.concatenate([[0.0], np.cumsum(alr)])
    den = cs[window:] - cs[:-window]
    num = np.abs(np.log(close[window:] / close[:-window]))
    with np.errstate(invalid="ignore", divide="ignore"):
        er = num / den
    er[~(den > 0)] = np.nan
    out[window:] = er
    return out


def build_symbol_state(m: pl.DataFrame, cfg: FeatureConfig = FeatureConfig()) -> pl.DataFrame:
    """
    Build continuous causal 5-minute feature frame for a symbol from minute bars `m`.
    Every row at `close_ms` uses only bars closing at or before `close_ms`.
    """
    bar_ms = 300_000
    df = five_min_bars(m)
    if df.height == 0:
        return pl.DataFrame(schema={"close_ms": pl.Int64})

    # Canopy interbar indicators on 5m mid close (strictly causal)
    ib_cols: list[str] = []
    if cfg.include_interbar:
        from tradebars.interbar import build_interbar_features

        ib = (
            build_interbar_features(
                df.select("close_ms", "close").lazy(),
                lengths=cfg.interbar_lengths,
                normalize=False,
                input_col="close",
                reset_on=None,
                order_by=("close_ms",),
            )
            .collect()
            .sort("close_ms")
        )
        ib_cols = [c for c in ib.columns if c not in ("close_ms", "close")]
        df = df.join(ib.select("close_ms", *ib_cols), on="close_ms", how="left").sort("close_ms")

    # Variance per 5m bar accounting for gaps (as in canopy tradebars/features.py)
    bars_spanned = (pl.col("close_ms") - pl.col("close_ms").shift(1)) / bar_ms
    var_per_bar = (pl.col("close") / pl.col("close").shift(1)).log() ** 2 / bars_spanned
    sigma = _ewm(var_per_bar, cfg.sigma_span, cfg.min_samples).sqrt()
    df = df.with_columns(
        sigma.alias("_sigma"),
        var_per_bar.alias("_var_per_bar"),
        _ewm("close", cfg.ema_span, cfg.min_samples).alias("_ema"),
        _ewm("ticks", cfg.baseline_span, cfg.min_samples).alias("_base_ticks"),
    )

    # Slot-based rolling medians strictly excluding current bar (for shock z, spread rel, ticks rel)
    prev_slot = dict(window_size=cfg.slot_lookback, min_samples=max(cfg.slot_lookback * 3 // 4, 1))
    df = df.with_columns(
        pl.when(pl.col("gap") == 1).then(pl.col("r5").abs()).otherwise(None)
        .rolling_median(**prev_slot).shift(1).over("slot").alias("_slot_r5_base"),
        pl.col("spr").rolling_median(**prev_slot).shift(1).over("slot").alias("_slot_spr_base"),
        pl.col("ticks").rolling_median(**prev_slot).shift(1).over("slot").alias("_slot_ticks_base"),
    )

    mom_bars = (3, 12, 48, 144, 288, 1440)
    lag_cols = [
        _lagged_series(df, "close", n * bar_ms).alias(f"_lag{n}_close") for n in mom_bars
    ] + [
        _lagged_series(df, "_sigma", 48 * bar_ms).alias("_lag48_sigma"),
    ]
    df = df.with_columns(*lag_cols)

    # Pure numpy rolling regime features (strictly causal)
    r_np = np.where(df["gap"].to_numpy() == 1, df["r5"].to_numpy(), np.nan)
    close_np = df["close"].to_numpy()
    df = df.with_columns(
        pl.Series("st_ac1_288", _rolling_autocorr1(r_np, 288)),
        pl.Series("st_ac1_1440", _rolling_autocorr1(r_np, 1440)),
        pl.Series("st_er_12", _efficiency_ratio(close_np, 12)),
        pl.Series("st_er_288", _efficiency_ratio(close_np, 288)),
        pl.Series("st_er_1440", _efficiency_ratio(close_np, 1440)),
    )

    first = pl.col("close_ms").first()

    def full(n: int) -> pl.Expr:
        return (pl.col("close_ms") - first) >= (n - 1) * bar_ms

    def roll(expr: pl.Expr, n: int, how: str) -> pl.Expr:
        return getattr(expr, f"rolling_{how}_by")("close_ms", window_size=f"{n * bar_ms}i")

    prev_close = pl.col("close").shift(1)
    prev_sigma = pl.col("_sigma").shift(1)
    ref = pl.col("_ema").shift(1)
    price_unit = ref * prev_sigma
    log_ret = pl.when(pl.col("gap") == 1).then(pl.col("r5")).otherwise(None)
    up_var = pl.when(log_ret > 0).then(log_ret ** 2).otherwise(pl.when(log_ret.is_not_null()).then(0.0))

    exprs: list[pl.Expr] = [
        pl.col("close_ms"),
        pl.col("close").alias("_state_close"),
        pl.col("_sigma").alias("_state_sigma"),
        pl.col("_slot_r5_base"),
        pl.col("_slot_spr_base"),
        pl.col("_slot_ticks_base"),
        pl.when(pl.col("gap") == 1).then(pl.col("r5")).otherwise(None).alias("_state_r5"),
        # Price state (canopy features.py)
        _ratio((pl.col("close") / prev_close).log(), prev_sigma).alias("st_ret_close"),
        _ratio((pl.col("high") / prev_close).log(), prev_sigma).alias("st_ret_high"),
        _ratio((pl.col("low") / prev_close).log(), prev_sigma).alias("st_ret_low"),
        _ratio(pl.col("high") - pl.col("low"), prev_close * prev_sigma).alias("st_range_sigma"),
        _ratio(pl.col("close") - ref, price_unit).alias("st_lvl_close"),
        _ratio(pl.col("_sigma"), _ewm("_sigma", cfg.baseline_span, cfg.min_samples).shift(1)).alias("st_sigma_ratio"),
        _ratio(pl.col("_sigma"), pl.col("_lag48_sigma")).log().alias("st_sigma_chg_48"),
        pl.when(full(12)).then(_ratio(roll(pl.col("_var_per_bar"), 12, "mean").sqrt(), prev_sigma)).alias("st_vol_short_12"),
        pl.when(full(48)).then(_ratio(roll(up_var, 48, "sum"), roll(log_ret ** 2, 48, "sum"))).alias("st_up_var_share_48"),
        # Realized vol (annualized from 5m bars: 288*252 bars/year) for VIX-RV and vol ratios
        pl.when(full(288)).then(roll(pl.col("_var_per_bar"), 288, "mean").sqrt() * math.sqrt(288 * 252)).alias("_rv_1d_ann"),
        pl.when(full(1440)).then(roll(pl.col("_var_per_bar"), 1440, "mean").sqrt() * math.sqrt(288 * 252)).alias("_rv_5d_ann"),
        pl.when(full(1440)).then(
            _ratio(roll(pl.col("_var_per_bar"), 12, "mean").sqrt(), roll(pl.col("_var_per_bar"), 1440, "mean").sqrt())
        ).alias("st_sig_ratio_1h_5d"),
        # Regime
        pl.col("st_ac1_288"),
        pl.col("st_ac1_1440"),
        pl.col("st_er_12"),
        pl.col("st_er_288"),
        pl.col("st_er_1440"),
    ]
    for n in mom_bars:
        exprs.append(_ratio((pl.col("close") / pl.col(f"_lag{n}_close")).log(), prev_sigma * math.sqrt(n)).alias(f"st_mom_{n}"))
    for n in (48, 288):
        hi, lo = roll(pl.col("high"), n, "max"), roll(pl.col("low"), n, "min")
        unit = prev_sigma * math.sqrt(n)
        exprs += [
            pl.when(full(n)).then(_ratio((pl.col("close") / hi).log(), unit)).alias(f"st_dd_high_{n}"),
            pl.when(full(n)).then(_ratio((pl.col("close") / lo).log(), unit)).alias(f"st_up_low_{n}"),
            pl.when(full(n)).then(_ratio(pl.col("close") - lo, hi - lo)).alias(f"st_range_pos_{n}"),
        ]

    # Microstructure on 5m bars (Group 3)
    exprs += [
        _ratio(pl.col("spr"), pl.col("_slot_spr_base")).alias("ms_spr_rel_slot"),
        _ratio(pl.col("ticks"), pl.col("_slot_ticks_base")).alias("ms_ticks_5m_rel_slot"),
        _ratio(pl.col("signed_tick"), pl.col("ticks")).alias("ms_tick_imbal_5m"),
        pl.when(full(12)).then(_ratio(roll(pl.col("signed_tick"), 12, "sum"), roll(pl.col("ticks"), 12, "sum"))).alias("ms_tick_imbal_1h"),
        _ratio(pl.col("bid_vol") - pl.col("ask_vol"), pl.col("bid_vol") + pl.col("ask_vol")).alias("ms_vol_imbal_5m"),
        pl.when(full(12)).then(
            _ratio(
                roll(pl.col("bid_vol") - pl.col("ask_vol"), 12, "sum"),
                roll(pl.col("bid_vol") + pl.col("ask_vol"), 12, "sum"),
            )
        ).alias("ms_vol_imbal_1h"),
        _ratio(pl.col("ask_range") - pl.col("bid_range"), pl.col("close") * pl.col("spr")).alias("ms_ask_bid_range_asym_5m"),
    ]
    # Kyle's lambda proxy: 5m return (in prev_sigma) vs signed tick flow (in baseline ticks)
    # Use a shared validity mask so covariance and variances average over the exact same bars (|corr| <= 1).
    x_raw = _ratio(pl.col("signed_tick"), pl.col("_base_ticks").shift(1))
    y_raw = _ratio(log_ret, prev_sigma)
    xy_ok = x_raw.is_not_null() & y_raw.is_not_null() & x_raw.is_finite() & y_raw.is_finite()
    x = pl.when(xy_ok).then(x_raw).otherwise(None)
    y = pl.when(xy_ok).then(y_raw).otherwise(None)
    m48 = lambda e: roll(e, 48, "mean")  # noqa: E731
    cov = m48(x * y) - m48(x) * m48(y)
    vx, vy = m48(x * x) - m48(x) ** 2, m48(y * y) - m48(y) ** 2
    exprs += [
        pl.when(full(48) & (vx > 0)).then(_ratio(cov, vx)).alias("ms_impact_48"),
        pl.when(full(48) & (vx > 0) & (vy > 0)).then((cov / (vx * vy).sqrt()).clip(-1.0, 1.0)).alias("ms_impact_corr_48"),
    ]

    # Inter-bar features (normalized by prev_ema * prev_sigma, matching canopy)
    if ib_cols:
        levels = [c for c in ib_cols if c.startswith(("super_smoother_", "decycler_")) and not c.startswith("decycler_osc_")]
        waves = [c for c in ib_cols if c.startswith(("decycler_osc_", "roofing_filter_"))]
        ss_cols = sorted([c for c in levels if c.startswith("super_smoother_")], key=lambda c: float(c.removeprefix("super_smoother_")))
        for c in levels:
            exprs.append(_ratio(pl.col(c) - ref, price_unit).alias(f"ib_lvl_{c}"))
        if len(ss_cols) >= 2:
            fast = ss_cols[0]
            for slow in ss_cols[1:]:
                exprs.append(_ratio(pl.col(fast) - pl.col(slow), price_unit).alias(f"ib_trend_{slow}"))
        for c in waves:
            exprs.append(_ratio(pl.col(c), price_unit).alias(f"ib_wave_{c}"))
        for c in ("dominant_cycle_period", "even_better_sine_wave", "adaptive_bandpass", "adaptive_bandpass_lead", "hurst_coefficient"):
            if c in ib_cols:
                exprs.append(pl.col(c).alias(f"ib_{c}"))

    out = df.select(exprs).with_columns(pl.col(pl.Float64).fill_nan(None))
    # Replace infinities with null
    float_cols = [c for c, t in out.schema.items() if t == pl.Float64]
    out = out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in float_cols])
    return out


# ---------------------------------------------------------------- event generation


def session_opens(first: datetime.date, last: datetime.date) -> list[tuple[str, str, int]]:
    out = []
    d = first
    while d <= last:
        if d.weekday() < 5:
            out.append(("C_us_open", "us_open", ny_ms(d, 9, 30)))
            london_t = int(datetime.datetime(d.year, d.month, d.day, 8, 0, tzinfo=LONDON).timestamp() * 1000)
            out.append(("C_london", "london_open", london_t))
            tokyo_t = int(datetime.datetime(d.year, d.month, d.day, 9, 0, tzinfo=TOKYO).timestamp() * 1000)
            out.append(("C_tokyo", "tokyo_open", tokyo_t))
        d += datetime.timedelta(days=1)
    return out


def build_symbol_events(
    symbol: str,
    m: pl.DataFrame,
    first: datetime.date,
    last: datetime.date,
    cal_events: pl.DataFrame,
    d_min: int = 5,
) -> pl.DataFrame:
    """
    Build clean event table for one symbol in [first, last] NY dates:
    Family B (price shocks from `goldenforest.events.shocks`), Family A (fixed-time scheduled releases from
    `events.csv`), Family C (US cash, London, Tokyo session opens).
    Skips `calendar.skip_day`, `is_bad_day`, and decisions in rollover.
    """
    comm = commission_per_m(symbol)
    raw: list[tuple[str, str, int, int, int]] = []  # (family, event_name, T, side_init, is_scheduled)

    sh_in = m.select("ts_ms", "mid", pl.col("spr").fill_null(0.0).alias("spr"))
    sh = shocks(sh_in, comm)
    for t, s in zip(sh["T"].to_list(), sh["side"].to_list()):
        raw.append(("B_shock", "shock", int(t), int(s), 0))

    a_df = cal_events.filter(pl.col("window_min") == 0)
    for ev, t, sched in zip(a_df["event"].to_list(), a_df["ts_ms"].to_list(), a_df["scheduled"].to_list()):
        raw.append((A_GROUPS.get(ev, "A_other"), ev, int(t), 0, int(bool(sched))))

    for fam, ev, t in session_opens(first, last):
        raw.append((fam, ev, t, 0, 1))

    market = "index" if symbol in INDEX_SYMBOLS else "fx"
    rows = []
    for fam, ev, T, side_init, is_sched in raw:
        if T >= exploration_end_ms():
            continue
        # Use FX trading_day (>= 17:00 NY rolls to next day) so Sunday-night NY / Monday-morning JST Tokyo opens are kept.
        day = trading_day(T)
        if not (first <= day <= last):
            continue
        if skip_day(day, market) or is_bad_day(symbol, day):
            continue
        dec = T + d_min * 60_000
        if dec >= exploration_end_ms() or in_rollover(dec):
            continue
        rows.append((symbol, fam, ev, day, T, dec, d_min, side_init, is_sched))
    if not rows:
        return pl.DataFrame(
            schema={
                "symbol": pl.String, "family": pl.String, "event_name": pl.String, "day": pl.Date,
                "T": pl.Int64, "dec_ms": pl.Int64, "d_min": pl.Int32, "side_init": pl.Int8, "is_scheduled": pl.Int8,
            }
        )
    return pl.DataFrame(
        rows,
        schema=["symbol", "family", "event_name", "day", "T", "dec_ms", "d_min", "side_init", "is_scheduled"],
        orient="row",
    ).sort("T", "family", "event_name")


# ---------------------------------------------------------------- per-event 1m path & session features


def _event_1m_features(symbol: str, ev: pl.DataFrame, m: pl.DataFrame, cfg: FeatureConfig) -> pl.DataFrame:
    """
    Causal minute-level features for each event row:
    - Pre-event window: bars with `T - 60m < close_ms <= T` (so `mid` at `T` is strictly closed!)
    - Reaction window: bars with `T < close_ms <= dec_ms`
    - Prior session/NY-day levels: strictly `close_ms <= T`
    """
    ms = m.sort("close_ms")
    close_ms = ms["close_ms"].to_numpy()
    mid = ms["mid"].to_numpy()
    spr = ms["spr"].to_numpy()
    ticks = ms["ticks"].to_numpy()
    log_mid = np.log(mid)
    comm = commission_per_m(symbol)
    has_ticks = np.isfinite(ticks).any()

    # Precompute NY trading-day index, Asia/Europe session tags, and NY date for fast slicing
    dt_ny = pl.from_epoch(pl.Series("c", close_ms), time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    ny_hour = dt_ny.dt.hour().to_numpy().astype(np.int32)
    ny_min = dt_ny.dt.minute().to_numpy().astype(np.int32)
    ny_date_ord = dt_ny.dt.date().to_physical().to_numpy().astype(np.int32)
    ny_tday_ord = ny_date_ord + (ny_hour >= 17).astype(np.int32)
    ny_tod_min = ny_hour * 60 + ny_min

    # Precompute NY 16:00 close and daily RTH OHLC indexed by exact `close_ms` of the 16:00 NY bar
    # (so evening events >= 17:00 NY see the US close from ~3 hours earlier, not 27 hours earlier!)
    us_close_ts_list, us_close_val_list = [], []
    us_high_list, us_low_list, us_rng_list = [], [], []
    is_rth = (ny_tod_min >= 9 * 60 + 30) & (ny_tod_min <= 16 * 60)
    rth_idx = np.flatnonzero(is_rth)
    if len(rth_idx):
        rth_d = ny_date_ord[rth_idx]
        splits = np.flatnonzero(np.diff(rth_d) != 0) + 1
        starts_d = np.concatenate([[0], splits])
        ends_d = np.concatenate([splits - 1, [len(rth_idx) - 1]])
        for s_i, e_i in zip(starts_d, ends_d):
            sl = rth_idx[s_i : e_i + 1]
            c_ms_day = int(close_ms[sl[-1]])
            hi_d = float(mid[sl].max())
            lo_d = float(mid[sl].min())
            cl_d = float(mid[sl[-1]])
            us_close_ts_list.append(c_ms_day)
            us_close_val_list.append(cl_d)
            us_high_list.append(hi_d)
            us_low_list.append(lo_d)
            us_rng_list.append(math.log(hi_d / lo_d) if lo_d > 0 else np.nan)
    us_close_ts = np.array(us_close_ts_list, dtype=np.int64)
    us_close_val = np.array(us_close_val_list, dtype=np.float64)
    us_high_arr = np.array(us_high_list, dtype=np.float64)
    us_low_arr = np.array(us_low_list, dtype=np.float64)
    us_rng_arr = np.array(us_rng_list, dtype=np.float64)

    # Precompute Asia time (JST) and London time (DST-aware!) for session stats
    dt_tk = pl.from_epoch(pl.Series("c", close_ms), time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("Asia/Tokyo")
    tk_hour = dt_tk.dt.hour().to_numpy().astype(np.int32)
    tk_date_ord = dt_tk.dt.date().to_physical().to_numpy().astype(np.int32)
    dt_ldn = pl.from_epoch(pl.Series("c", close_ms), time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/London")
    ldn_hour = dt_ldn.dt.hour().to_numpy().astype(np.int32)
    ldn_date_ord = dt_ldn.dt.date().to_physical().to_numpy().astype(np.int32)

    # Precompute cumulative tick-weighted VWAP per NY trading day (strictly causal)
    if has_ticks:
        tk_safe = np.where(np.isfinite(ticks) & (ticks > 0), ticks, 0.0)
        day_change = np.empty(len(close_ms), dtype=bool)
        day_change[0] = True
        day_change[1:] = ny_tday_ord[1:] != ny_tday_ord[:-1]
        starts = np.flatnonzero(day_change)
        cum_pv = np.cumsum(mid * tk_safe)
        cum_v = np.cumsum(tk_safe)
        seg_id = np.cumsum(day_change) - 1
        base_pv = np.where(starts[seg_id] > 0, cum_pv[np.maximum(starts[seg_id] - 1, 0)], 0.0)
        base_v = np.where(starts[seg_id] > 0, cum_v[np.maximum(starts[seg_id] - 1, 0)], 0.0)
        vwap = np.where((cum_v - base_v) > 0, (cum_pv - base_pv) / (cum_v - base_v), np.nan)
    else:
        vwap = np.full(len(close_ms), np.nan)

    d_min = cfg.d_min
    T_arr = ev["T"].to_numpy()
    dec_arr = ev["dec_ms"].to_numpy()
    sinit_arr = ev["side_init"].to_numpy()

    n = len(T_arr)
    out: dict[str, np.ndarray] = {
        k: np.full(n, np.nan, dtype=np.float64)
        for k in (
            "ev_sig60", "mid_T", "mid_dec", "cost_T", "cost_spr_d", "cost_entry", "st_cost_sig60", "st_sig_ratio_5m_60m",
            "ms_ticks_1m_last", "ms_spr_d_med", "ms_ticks_d_sum", "ms_tick_imbal_d",
            "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
            "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
            "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_gap_fill_frac",
            "st_dist_day_high", "st_dist_day_low", "st_day_range_pos", "st_dist_prev_us_close",
            "st_overnight_gap", "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20",
            "st_dd_high_20d", "st_up_low_20d", "st_range_pos_20d", "st_vr_5_60m",
            "st_asia_ret", "st_asia_range", "st_eur_ret", "st_eur_range",
            "st_us_open30_range", "st_vwap_dist_sig", "st_vwap_crossings",
            "ev_ny_hour", "ev_ny_sin", "ev_ny_cos", "ev_weekday", "ev_min_since_us_open",
            "ev_session_asia", "ev_session_europe", "ev_session_us",
        )
    }
    side_dir = np.zeros(n, dtype=np.int8)
    valid_mask = np.zeros(n, dtype=bool)

    for idx in range(n):
        T = int(T_arr[idx])
        dec = int(dec_arr[idx])
        sinit = int(sinit_arr[idx])

        # Strictly closed minute bar at or before T: close_ms <= T
        i = int(np.searchsorted(close_ms, T, "right")) - 1
        a = int(np.searchsorted(close_ms, T - 3_600_000, "right"))  # close_ms > T - 60m
        if i < 0 or (i - a) < 39 or (T - close_ms[i]) > 120_000:
            continue
        # Gap-adjusted 1-minute return std over [T-60m, T] (avoid inflating sig60 across missing minutes)
        dt_m = np.diff(close_ms[a : i + 1]) / 60_000.0
        r1_raw = np.diff(log_mid[a : i + 1])
        r1 = r1_raw / np.sqrt(np.maximum(dt_m, 1.0))
        sig60 = float(r1.std())
        if not (sig60 > 0 and np.isfinite(sig60)):
            continue

        j = int(np.searchsorted(close_ms, dec, "right")) - 1
        if j < 0 or (dec - close_ms[j]) > 120_000:
            continue
        valid_mask[idx] = True

        mT = float(mid[i])
        mD = float(mid[j])
        spr_win = spr[a : i + 1]
        spr_mean = float(np.nanmean(spr_win)) if np.isfinite(spr_win).any() else np.nan
        cost_T = (spr_mean if np.isfinite(spr_mean) else 0.0) + 2.0 * comm / 1e6
        spr_d_arr = spr[i + 1 : j + 1]
        if len(spr_d_arr) and np.isfinite(spr_d_arr).any():
            cost_spr_d = float(np.nanmedian(spr_d_arr))
        elif np.isfinite(spr[j]):
            cost_spr_d = float(spr[j])
        else:
            cost_spr_d = spr_mean if np.isfinite(spr_mean) else 0.0
        out["ev_sig60"][idx] = sig60
        out["mid_T"][idx] = mT
        out["mid_dec"][idx] = mD
        out["cost_T"][idx] = cost_T
        out["cost_spr_d"][idx] = cost_spr_d
        out["cost_entry"][idx] = cost_spr_d + 2.0 * comm / 1e6
        out["st_cost_sig60"][idx] = cost_T / sig60
        if len(r1) >= 5:
            out["st_sig_ratio_5m_60m"][idx] = float(r1[-5:].std()) / sig60
        # 1m -> 5m variance ratio over prior 60 minutes (gap-free bars)
        if len(r1_raw) >= 30 and (dt_m == 1.0).mean() > 0.9:
            v1 = float(np.var(r1_raw[dt_m == 1.0]))
            lm_w = log_mid[a : i + 1]
            cm_w = close_ms[a : i + 1]
            r5_w = []
            for p0 in range(len(lm_w) - 5):
                if cm_w[p0 + 5] - cm_w[p0] == 300_000:
                    r5_w.append(lm_w[p0 + 5] - lm_w[p0])
            if len(r5_w) >= 15 and v1 > 0:
                out["st_vr_5_60m"][idx] = float(np.var(r5_w)) / (5.0 * v1)
        if has_ticks and np.isfinite(ticks[i]):
            out["ms_ticks_1m_last"][idx] = float(ticks[i])

        # Direction known at decision time
        s = sinit if sinit != 0 else int(np.sign(mD - mT))
        side_dir[idx] = s

        # Reaction window (T, dec]
        d_scale = sig60 * math.sqrt(max(d_min, 1))
        d_ret = math.log(mD / mT)
        out["ev_d_ret_sig"][idx] = d_ret / d_scale
        out["ev_d_abs_sig"][idx] = abs(d_ret) / d_scale
        if d_min > 0 and j > i:
            path = log_mid[i : j + 1] - math.log(mT)
            p_rng = float(path.max() - path.min())
            max_abs = float(np.max(np.abs(path)))
            out["ev_d_range_sig"][idx] = p_rng / d_scale
            out["ev_d_max_ext_sig"][idx] = max_abs / d_scale
            if max_abs > 0:
                out["ev_d_retrace"][idx] = 1.0 - abs(d_ret) / max_abs
            r_d = np.diff(path)
            dt_d = np.diff(close_ms[i : j + 1])
            sum_abs_r = float(np.sum(np.abs(r_d)))
            if sum_abs_r > 0:
                out["ev_d_eff"][idx] = abs(d_ret) / sum_abs_r
            if len(r_d) >= 2:
                sgn_d = np.sign(r_d)
                nz = sgn_d[sgn_d != 0]
                if len(nz) >= 2:
                    # Divide by observed non-zero steps - 1 (not constant d_min - 1)
                    out["ev_d_flips"][idx] = float(np.sum(nz[1:] != nz[:-1])) / float(len(nz) - 1)
            if max_abs > 0 and len(r_d) >= 1:
                out["ev_d_first1_share"][idx] = abs(float(r_d[0])) / max_abs
            if abs(d_ret) > 1e-12 and len(r_d) >= 1 and s != 0:
                out["ev_d_last1_share"][idx] = (s * float(r_d[-1])) / abs(d_ret)
            if s != 0:
                adv = float(np.max(np.maximum(-s * path, 0.0)))
                out["ev_d_adverse_ext_sig"][idx] = adv / d_scale
                if abs(d_ret) > 1e-12:
                    out["ev_d_adv_frac"][idx] = adv / abs(d_ret)
                sp = s * path
                out["ev_d_peak_time"][idx] = float(np.argmax(sp)) / float(max(len(path) - 1, 1))
            spr_d = spr[i + 1 : j + 1]
            if np.isfinite(spr_d).any():
                out["ms_spr_d_med"][idx] = float(np.nanmedian(spr_d))
            if has_ticks:
                tk_d = ticks[i + 1 : j + 1]
                if np.isfinite(tk_d).any():
                    tk_sum = float(np.nansum(tk_d))
                    out["ms_ticks_d_sum"][idx] = tk_sum
                    # Only weight consecutive 1-min returns (mask gaps to 0 sign so gap move isn't dumped onto last minute)
                    if tk_sum > 0 and len(r_d) == len(tk_d):
                        sgn_ok = np.where(dt_d == 60_000, np.sign(r_d), 0.0)
                        out["ms_tick_imbal_d"][idx] = float(np.nansum(sgn_ok * tk_d)) / tk_sum

        # NY-day levels strictly <= T
        unit1h = sig60 * math.sqrt(60.0)
        td = ny_tday_ord[i]
        d_lo = int(np.searchsorted(ny_tday_ord[: i + 1], td, "left"))
        if i - d_lo >= 5:
            day_m = mid[d_lo : i + 1]
            dhi, dlo_v = float(day_m.max()), float(day_m.min())
            out["st_dist_day_high"][idx] = math.log(mT / dhi) / unit1h
            out["st_dist_day_low"][idx] = math.log(mT / dlo_v) / unit1h
            if dhi > dlo_v:
                out["st_day_range_pos"][idx] = (mT - dlo_v) / (dhi - dlo_v)
            if has_ticks and np.isfinite(vwap[i]):
                out["st_vwap_dist_sig"][idx] = math.log(mT / float(vwap[i])) / unit1h
                diff_v = day_m - vwap[d_lo : i + 1]
                ok = np.isfinite(diff_v)
                if ok.sum() >= 5:
                    sdv = np.sign(diff_v[ok])
                    sdv = sdv[sdv != 0]
                    if len(sdv) >= 2:
                        out["st_vwap_crossings"][idx] = float(np.sum(sdv[1:] != sdv[:-1]))

        # Latest completed US cash 16:00 NY close with close_ms <= T (fixes evening/Tokyo stale 27h close bug!)
        cur_ny_date = int(ny_date_ord[i])
        pos = int(np.searchsorted(us_close_ts, T, "right")) - 1
        if pos >= 0:
            prev_c = float(us_close_val[pos])
            out["st_dist_prev_us_close"][idx] = math.log(mT / prev_c) / unit1h
            # Prior-day CLV and 20-day daily ATR / high / low (strictly completed days <= T)
            p_hi, p_lo, p_rng = float(us_high_arr[pos]), float(us_low_arr[pos]), float(us_rng_arr[pos])
            if p_hi > p_lo:
                out["st_prev_clv"][idx] = (prev_c - p_lo) / (p_hi - p_lo)
            w_lo = max(0, pos - 19)
            atr20 = float(np.nanmean(us_rng_arr[w_lo : pos + 1])) if (pos - w_lo + 1) >= 5 else np.nan
            if np.isfinite(atr20) and atr20 > 0:
                if np.isfinite(p_rng):
                    out["st_prev_range_atr20"][idx] = p_rng / atr20
                hi20 = float(max(np.max(us_high_arr[w_lo : pos + 1]), mT))
                lo20 = float(min(np.min(us_low_arr[w_lo : pos + 1]), mT))
                out["st_dd_high_20d"][idx] = math.log(mT / hi20) / atr20
                out["st_up_low_20d"][idx] = math.log(mT / lo20) / atr20
                if hi20 > lo20:
                    out["st_range_pos_20d"][idx] = (mT - lo20) / (hi20 - lo20)
            # Overnight gap: ONLY set once T >= 09:30 NY today (otherwise null, avoiding duplicating st_dist_prev_us_close)
            us_open_ms = ny_ms(datetime.date.fromordinal(cur_ny_date + 719163), 9, 30)
            if T >= us_open_ms and int(us_close_ts[pos]) < us_open_ms:
                io = int(np.searchsorted(close_ms[: i + 1], us_open_ms, "right")) - 1
                if io >= 0 and abs(close_ms[io] - us_open_ms) <= 600_000:
                    gap_lr = math.log(float(mid[io]) / prev_c)
                    out["st_overnight_gap"][idx] = gap_lr / unit1h
                    if np.isfinite(atr20) and atr20 > 0:
                        out["st_gap_atr20"][idx] = gap_lr / atr20
            # Gap-fill fraction during (T, dec] relative to prev US close (meaningful when |gap| >= 0.05%)
            gap_T = math.log(prev_c / mT)
            if abs(gap_T) >= 5e-4:
                out["ev_d_gap_fill_frac"][idx] = float(np.clip(d_ret / gap_T, -1.0, 2.0))

        # Asia session (09:00-18:00 JST, strictly <= T; fallback to prior JST day when < 30 bars!)
        tk_d = tk_date_ord[i]
        a_lo = max(0, i - 1800)
        tk_sl = tk_date_ord[a_lo : i + 1]
        tk_hr = tk_hour[a_lo : i + 1]
        asia_mask = (tk_sl == tk_d) & (tk_hr >= 9) & (tk_hr < 18)
        if asia_mask.sum() < 30:
            asia_mask = (tk_sl == tk_d - 1) & (tk_hr >= 9) & (tk_hr < 18)
        if asia_mask.sum() >= 30:
            am = mid[a_lo : i + 1][asia_mask]
            out["st_asia_ret"][idx] = math.log(float(am[-1]) / float(am[0])) / unit1h
            out["st_asia_range"][idx] = math.log(float(am.max()) / float(am.min())) / unit1h

        # Europe session (08:00 Europe/London DST-aware .. 09:30 NY, strictly <= T)
        tod_sl = ny_tod_min[d_lo : i + 1]
        nd_sl = ny_date_ord[d_lo : i + 1]
        ldn_h_sl = ldn_hour[d_lo : i + 1]
        ldn_d_sl = ldn_date_ord[d_lo : i + 1]
        cur_ldn_d = int(ldn_date_ord[i])
        eur_mask = (ldn_d_sl == cur_ldn_d) & (ldn_h_sl >= 8) & (
            (nd_sl < cur_ny_date) | ((nd_sl == cur_ny_date) & (tod_sl < 9 * 60 + 30))
        )
        if eur_mask.sum() >= 30:
            em = mid[d_lo : i + 1][eur_mask]
            out["st_eur_ret"][idx] = math.log(float(em[-1]) / float(em[0])) / unit1h
            out["st_eur_range"][idx] = math.log(float(em.max()) / float(em.min())) / unit1h

        # First 30m US cash (09:30-10:00 NY today, only once T >= 10:00 NY)
        us10_ms = ny_ms(datetime.date.fromordinal(cur_ny_date + 719163), 10, 0)
        if T >= us10_ms:
            o30_mask = (nd_sl == cur_ny_date) & (tod_sl >= 9 * 60 + 30) & (tod_sl <= 10 * 60)
            if o30_mask.sum() >= 15:
                om = mid[d_lo : i + 1][o30_mask]
                out["st_us_open30_range"][idx] = math.log(float(om.max()) / float(om.min())) / unit1h

        # Clock & session progress at decision time `dec`
        d_utc = datetime.datetime.fromtimestamp(dec / 1000, datetime.timezone.utc)
        d_ny = d_utc.astimezone(NY)
        hr_f = d_ny.hour + d_ny.minute / 60.0
        out["ev_ny_hour"][idx] = hr_f
        out["ev_ny_sin"][idx] = math.sin(2.0 * math.pi * hr_f / 24.0)
        out["ev_ny_cos"][idx] = math.cos(2.0 * math.pi * hr_f / 24.0)
        out["ev_weekday"][idx] = float(d_ny.isoweekday())
        out["ev_min_since_us_open"][idx] = float((d_ny.hour * 60 + d_ny.minute) - (9 * 60 + 30))
        for sname, (tz, (oh, om), (ch, cm)) in SESSIONS.items():
            loc = d_utc.astimezone(tz)
            lm = loc.hour * 60 + loc.minute
            lo_m, hi_m = oh * 60 + om, ch * 60 + cm
            if loc.isoweekday() <= 5 and lo_m <= lm < hi_m:
                out[f"ev_session_{sname}"][idx] = (lm - lo_m) / (hi_m - lo_m)

    cols = {"_valid": valid_mask, "side_dir": side_dir}
    cols.update(out)
    return pl.concat([ev, pl.DataFrame(cols)], how="horizontal").filter(pl.col("_valid")).drop("_valid").with_columns(
        pl.col(pl.Float64).fill_nan(None)
    )


# ---------------------------------------------------------------- inter-market features (Groups 4, 8, 9, 11)


def _peer_series_table(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    """Compact causal minute mid + 5m sigma table for one peer symbol."""
    m = load_minute_bars(symbol, months, root=root)
    if m.height == 0:
        return pl.DataFrame(schema={"close_ms": pl.Int64, "mid": pl.Float64, "sig5": pl.Float64})
    b5 = five_min_bars(m)
    bars_spanned = (pl.col("close_ms") - pl.col("close_ms").shift(1)) / 300_000
    vpb = (pl.col("close") / pl.col("close").shift(1)).log() ** 2 / bars_spanned
    sig5 = _ewm(vpb, 50, 50).sqrt()
    b5s = b5.select("close_ms", sig5.alias("sig5"), pl.col("close").alias("c5"), pl.col("r5"), pl.col("gap"))
    # Attach causal 5m sigma to every minute bar (strictly close_ms_5m <= close_ms_1m)
    m1 = m.select("close_ms", "mid").sort("close_ms")
    return m1.join_asof(b5s.select("close_ms", "sig5").sort("close_ms"), on="close_ms", strategy="backward"), b5s


def _rolling_corr_beta(x: np.ndarray, y: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling Pearson corr(x, y) and beta (cov(x,y)/var(y)) over `window` bars."""
    n = len(x)
    corr = np.full(n, np.nan, dtype=np.float64)
    beta = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return corr, beta
    valid = (np.isfinite(x) & np.isfinite(y)).astype(np.float64)
    x0 = np.where(valid > 0, x, 0.0)
    y0 = np.where(valid > 0, y, 0.0)
    cs_v = np.concatenate([[0.0], np.cumsum(valid)])
    cs_x = np.concatenate([[0.0], np.cumsum(x0)])
    cs_y = np.concatenate([[0.0], np.cumsum(y0)])
    cs_xx = np.concatenate([[0.0], np.cumsum(x0 * x0)])
    cs_yy = np.concatenate([[0.0], np.cumsum(y0 * y0)])
    cs_xy = np.concatenate([[0.0], np.cumsum(x0 * y0)])
    w = window
    cnt = cs_v[w:] - cs_v[:-w]
    sx, sy = cs_x[w:] - cs_x[:-w], cs_y[w:] - cs_y[:-w]
    sxx, syy, sxy = cs_xx[w:] - cs_xx[:-w], cs_yy[w:] - cs_yy[:-w], cs_xy[w:] - cs_xy[:-w]
    min_cnt = max(int(w * 0.5), 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / cnt
        vx = sxx - sx * sx / cnt
        vy = syy - sy * sy / cnt
        c = cov / np.sqrt(vx * vy)
        b = cov / vy
    bad = (cnt < min_cnt) | ~(vx > 0) | ~(vy > 0)
    c[bad] = np.nan
    b[bad] = np.nan
    corr[w - 1 :] = c
    beta[w - 1 :] = b
    return corr, beta


def attach_intermarket(
    ev: pl.DataFrame,
    symbol: str,
    peer_cache: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    cfg: FeatureConfig = FeatureConfig(),
) -> pl.DataFrame:
    """
    Attach causal inter-market features (`xm_*`): peer returns (5m, 60m, 1d at T, and reaction T->dec),
    shock counts across core traded peers, relative spreads, rolling corr/beta vs S&P and DXY, and macro alignment.
    """
    if ev.height == 0:
        return ev
    T_arr = ev["T"].to_numpy()
    dec_arr = ev["dec_ms"].to_numpy()
    n = len(T_arr)
    d_min = max(cfg.d_min, 1)
    peers = CORE_PEERS + (PARTIAL_PEERS if cfg.include_partial_peers else [])
    new_cols: dict[str, np.ndarray] = {}

    peer_r5: dict[str, np.ndarray] = {}
    peer_r60: dict[str, np.ndarray] = {}
    peer_rd: dict[str, np.ndarray] = {}

    for p in peers:
        if p not in peer_cache:
            continue
        m1, b5s = peer_cache[p]
        if m1.height == 0:
            continue
        short = PEER_SHORT[p]
        cms = m1["close_ms"].to_numpy()
        mid = m1["mid"].to_numpy()
        sig5 = m1["sig5"].to_numpy()
        lmid = np.log(mid)

        def at(ts_query: np.ndarray, max_lag_ms: int = 300_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            idx = np.searchsorted(cms, ts_query, "right") - 1
            ok = (idx >= 0) & ((ts_query - cms[np.maximum(idx, 0)]) <= max_lag_ms)
            safe = np.maximum(idx, 0)
            lv = np.where(ok, lmid[safe], np.nan)
            sg = np.where(ok, sig5[safe], np.nan)
            return lv, sg, ok

        lT, sgT, _ = at(T_arr, 300_000)
        l5, _, _ = at(T_arr - 5 * 60_000, 300_000)
        l60, _, _ = at(T_arr - 60 * 60_000, 300_000)
        l1d, _, _ = at(T_arr - 24 * 3600_000, 3 * 3600_000)
        lD, _, _ = at(dec_arr, 300_000)

        with np.errstate(invalid="ignore", divide="ignore"):
            r5 = (lT - l5) / sgT
            r60 = (lT - l60) / (sgT * math.sqrt(12.0))
            r1d = (lT - l1d) / (sgT * math.sqrt(288.0))
            rd = (lD - lT) / (sgT * math.sqrt(d_min / 5.0))

        for k, arr in ((f"xm_{short}_r5", r5), (f"xm_{short}_r60", r60), (f"xm_{short}_rd", rd)):
            arr = np.where(np.isfinite(arr), arr, np.nan)
            new_cols[k] = arr
        if p in CORE_PEERS:
            r1d = np.where(np.isfinite(r1d), r1d, np.nan)
            new_cols[f"xm_{short}_r1d"] = r1d
        peer_r5[p] = new_cols[f"xm_{short}_r5"]
        peer_r60[p] = new_cols[f"xm_{short}_r60"]
        peer_rd[p] = new_cols[f"xm_{short}_rd"]

    # Cluster shock count among core traded peers (excluding self) using |r5| >= 3.0 sigma
    shock_cnt = np.zeros(n, dtype=np.float64)
    shock_avail = np.zeros(n, dtype=np.float64)
    for p in CORE_TRADED_SHOCK_PEERS:
        if p == symbol or p not in peer_r5:
            continue
        r = peer_r5[p]
        ok = np.isfinite(r)
        shock_avail += ok
        shock_cnt += (ok & (np.abs(r) >= 3.0))
    new_cols["xm_n_peers_shock_5m"] = np.where(shock_avail > 0, shock_cnt, np.nan)

    # Relative spreads (sigma-normalized differences)
    for name, a, b, sign_b in (
        ("nq_minus_sp", "USATECHIDXUSD", "USA500IDXUSD", -1.0),
        ("dow_minus_sp", "USA30IDXUSD", "USA500IDXUSD", -1.0),
        ("eu_minus_us", "EUSIDXEUR", "USA500IDXUSD", -1.0),
        ("gold_plus_dxy", "XAUUSD", "DXY", +1.0),
        ("jpy_minus_dxy", "USDJPY", "DXY", -1.0),
    ):
        if a in peer_r5 and b in peer_r5:
            new_cols[f"xm_{name}_r5"] = peer_r5[a] + sign_b * peer_r5[b]
            new_cols[f"xm_{name}_r60"] = peer_r60[a] + sign_b * peer_r60[b]
            new_cols[f"xm_{name}_rd"] = peer_rd[a] + sign_b * peer_rd[b]

    # Macro alignment during reaction window (T, dec] (exclude self-comparison USA500IDXUSD from risk_basket)
    risk_basket = [
        ("USATECHIDXUSD", 1.0), ("USA30IDXUSD", 1.0), ("DEUIDXEUR", 1.0),
        ("EUSIDXEUR", 1.0), ("GBRIDXGBP", 1.0), ("AUDUSD", 1.0), ("USDJPY", 1.0),
    ]
    if "USA500IDXUSD" in peer_rd:
        ref = np.sign(peer_rd["USA500IDXUSD"])
        agree = np.zeros(n)
        cnt = np.zeros(n)
        for p, sgn in risk_basket:
            if p not in peer_rd:
                continue
            v = peer_rd[p] * sgn
            ok = np.isfinite(v) & np.isfinite(ref) & (ref != 0) & (v != 0)
            agree += (ok & (np.sign(v) == ref))
            cnt += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            new_cols["xm_macro_risk_agree_d"] = np.where(cnt >= 3, agree / cnt, np.nan)

    usd_basket = [
        ("EURUSD", -1.0), ("GBPUSD", -1.0), ("AUDUSD", -1.0), ("XAUUSD", -1.0),
        ("USDJPY", 1.0), ("USDCAD", 1.0), ("USDCHF", 1.0), ("USDSEK", 1.0),
    ]
    if "DXY" in peer_rd:
        ref = np.sign(peer_rd["DXY"])
        agree = np.zeros(n)
        cnt = np.zeros(n)
        for p, sgn in usd_basket:
            if p not in peer_rd:
                continue
            v = peer_rd[p] * sgn
            ok = np.isfinite(v) & np.isfinite(ref) & (ref != 0) & (v != 0)
            agree += (ok & (np.sign(v) == ref))
            cnt += ok
        with np.errstate(invalid="ignore", divide="ignore"):
            new_cols["xm_macro_usd_agree_d"] = np.where(cnt >= 3, agree / cnt, np.nan)

    # Rolling 1d (288) & 5d (1440) correlation and beta on 5m bars vs S&P 500 and DXY (strictly <= T)
    if symbol in peer_cache:
        _, b_sym = peer_cache[symbol]
        s_bars = b_sym.filter(pl.col("gap") == 1).select("close_ms", pl.col("r5").alias("rs")).sort("close_ms")
        for ref_sym, tag in (("USA500IDXUSD", "sp"), ("DXY", "dxy")):
            if ref_sym == symbol or ref_sym not in peer_cache:
                continue
            _, b_ref = peer_cache[ref_sym]
            r_bars = b_ref.filter(pl.col("gap") == 1).select("close_ms", pl.col("r5").alias("rr")).sort("close_ms")
            j = s_bars.join(r_bars, on="close_ms", how="inner").sort("close_ms")
            if j.height < 300:
                continue
            jc = j["close_ms"].to_numpy()
            xs, yr = j["rs"].to_numpy(), j["rr"].to_numpy()
            c1, _ = _rolling_corr_beta(xs, yr, 288)
            c5, b5 = _rolling_corr_beta(xs, yr, 1440)
            idx = np.searchsorted(jc, T_arr, "right") - 1
            ok = (idx >= 0) & ((T_arr - jc[np.maximum(idx, 0)]) <= 3600_000)
            safe = np.maximum(idx, 0)
            c1_e = np.where(ok, c1[safe], np.nan)
            c5_e = np.where(ok, c5[safe], np.nan)
            b5_e = np.where(ok, b5[safe], np.nan)
            new_cols[f"xm_corr_{tag}_1d"] = c1_e
            new_cols[f"xm_corr_{tag}_5d"] = c5_e
            new_cols[f"xm_corr_{tag}_chg"] = c1_e - c5_e
            if tag == "sp":
                new_cols["xm_beta_sp_5d"] = b5_e
                if symbol in peer_r60 and "USA500IDXUSD" in peer_r60:
                    # Idiosyncratic sigma-standardized 60m return residual vs S&P uses dimensionless correlation (not raw beta)
                    new_cols["xm_resid_sp_r60"] = peer_r60[symbol] - c5_e * peer_r60["USA500IDXUSD"]

    return pl.concat([ev, pl.DataFrame(new_cols)], how="horizontal").with_columns(pl.col(pl.Float64).fill_nan(None))


# ---------------------------------------------------------------- daily macro (Group 5)


def load_daily_features(root: Path = ROOT) -> dict[str, pl.DataFrame]:
    """Load VIX, VXN, Treasury, and COT daily/weekly tables with causal `available_ms`."""
    d = root / "data" / "daily"
    out: dict[str, pl.DataFrame] = {}

    vix = (
        pl.read_parquet(d / "vix.parquet")
        .filter(pl.col("available_ms").is_not_null() & (pl.col("available_ms") < exploration_end_ms()))
        .sort("available_ms")
        .with_columns(
            pl.col("close").alias("dy_vix_lvl"),
            pl.col("close").rolling_map(lambda s: float((s <= s[-1]).mean()), window_size=252, min_samples=120).alias("dy_vix_pct1y"),
            (pl.col("close") - pl.col("close").shift(5)).alias("dy_vix_chg5d"),
        )
        .select("available_ms", "dy_vix_lvl", "dy_vix_pct1y", "dy_vix_chg5d")
    )
    out["vix"] = vix

    vxn = (
        pl.read_parquet(d / "vxn.parquet")
        .filter(pl.col("available_ms").is_not_null() & (pl.col("available_ms") < exploration_end_ms()))
        .sort("available_ms")
        .with_columns(
            pl.col("close").alias("dy_vxn_lvl"),
            pl.col("close").rolling_map(lambda s: float((s <= s[-1]).mean()), window_size=252, min_samples=120).alias("dy_vxn_pct1y"),
            (pl.col("close") - pl.col("close").shift(5)).alias("dy_vxn_chg5d"),
        )
        .select("available_ms", "dy_vxn_lvl", "dy_vxn_pct1y", "dy_vxn_chg5d")
    )
    out["vxn"] = vxn

    tr = (
        pl.read_parquet(d / "treasury.parquet")
        .filter(pl.col("available_ms").is_not_null() & (pl.col("available_ms") < exploration_end_ms()))
        .sort("available_ms")
        .with_columns(
            pl.col("y3m").alias("dy_y3m"),
            pl.col("y2").alias("dy_y2"),
            pl.col("y10").alias("dy_y10"),
            (pl.col("y10") - pl.col("y2")).alias("dy_slope_10_2"),
            (pl.col("y10") - pl.col("y3m")).alias("dy_slope_10_3m"),
            (pl.col("y10") - pl.col("y10").shift(5)).alias("dy_y10_chg5d"),
            (pl.col("y2") - pl.col("y2").shift(5)).alias("dy_y2_chg5d"),
            ((pl.col("y10") - pl.col("y2")) - (pl.col("y10").shift(5) - pl.col("y2").shift(5))).alias("dy_slope_10_2_chg5d"),
        )
        .select(
            "available_ms", "dy_y3m", "dy_y2", "dy_y10", "dy_slope_10_2", "dy_slope_10_3m",
            "dy_y10_chg5d", "dy_y2_chg5d", "dy_slope_10_2_chg5d",
        )
    )
    out["treasury"] = tr

    cot_raw = (
        pl.read_parquet(d / "cot.parquet")
        .filter(pl.col("available_ms").is_not_null() & (pl.col("available_ms") < exploration_end_ms()) & (pl.col("oi") > 0))
        .sort("market", "available_ms")
        .with_columns(((pl.col("nc_long") - pl.col("nc_short")).cast(pl.Float64) / pl.col("oi").cast(pl.Float64)).alias("_net"))
        .with_columns(
            (
                (pl.col("_net") - pl.col("_net").rolling_mean(156, min_samples=52).over("market"))
                / pl.col("_net").rolling_std(156, min_samples=52).over("market")
            ).alias("_z3y"),
            (pl.col("_net") - pl.col("_net").shift(4).over("market")).alias("_chg4w"),
        )
    )
    out["cot"] = cot_raw.select("market", "available_ms", "_z3y", "_chg4w")
    return out


def attach_daily(ev: pl.DataFrame, symbol: str, daily: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Join VIX, VXN, Treasury, and COT strictly backward on `available_ms <= dec_ms`."""
    if ev.height == 0:
        return ev
    df = ev.sort("dec_ms")
    for key in ("vix", "vxn", "treasury"):
        df = df.join_asof(daily[key], left_on="dec_ms", right_on="available_ms", strategy="backward").drop("available_ms")
    df = df.with_columns(
        (pl.col("dy_vxn_lvl") - pl.col("dy_vix_lvl")).alias("dy_vxn_minus_vix"),
        (pl.col("dy_vix_lvl") / 100.0 - pl.col("_rv_5d_ann")).alias("dy_vix_minus_rv5d"),
    )
    cot = daily["cot"]
    sym_mkt = COT_MAP.get(symbol)
    if sym_mkt:
        cs = cot.filter(pl.col("market") == sym_mkt).sort("available_ms").select(
            "available_ms", pl.col("_z3y").alias("dy_cot_sym_z3y"), pl.col("_chg4w").alias("dy_cot_sym_chg4w")
        )
        df = df.join_asof(cs, left_on="dec_ms", right_on="available_ms", strategy="backward").drop("available_ms")
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("dy_cot_sym_z3y"),
            pl.lit(None, dtype=pl.Float64).alias("dy_cot_sym_chg4w"),
        )
    for mkt in ("es", "dxy", "ty10"):
        cm = cot.filter(pl.col("market") == mkt).sort("available_ms").select(
            "available_ms", pl.col("_z3y").alias(f"dy_cot_{mkt}_z3y")
        )
        df = df.join_asof(cm, left_on="dec_ms", right_on="available_ms", strategy="backward").drop("available_ms")
    return df.with_columns(pl.col(pl.Float64).fill_nan(None))


# ---------------------------------------------------------------- calendar & event history (Groups 6, 7, 13)


def _is_last_n_bdays(d: datetime.date, n: int, quarter: bool = False) -> bool:
    if not is_us_business_day(d):
        return False
    cnt = 0
    cur = d + datetime.timedelta(days=1)
    while (cur.month == d.month) if not quarter else (((cur.month - 1) // 3 == (d.month - 1) // 3) and cur.year == d.year):
        if is_us_business_day(cur):
            cnt += 1
            if cnt >= n:
                return False
        cur += datetime.timedelta(days=1)
    return True


def attach_calendar_and_history(
    ev: pl.DataFrame,
    cal_events: pl.DataFrame,
    m: pl.DataFrame,
    cfg: FeatureConfig = FeatureConfig(),
) -> pl.DataFrame:
    """
    Deterministic calendar features (`cal_*`) from scheduled releases and US calendar, plus strictly causal
    event history (`hist_*`): prior shocks/events today and mean return of last 5 closed same-family events
    whose `exit_ms <= T`.
    """
    if ev.height == 0:
        return ev
    df = ev.sort("T", "family", "event_name")
    n = df.height

    # Precompute scheduled release timestamps and dates (filter scheduled == True so unscheduled future FOMC cuts never leak!)
    sched = cal_events.filter((pl.col("window_min") == 0) & (pl.col("scheduled") == True)).sort("ts_ms")  # noqa: E712
    s_ts = sched["ts_ms"].to_numpy()
    s_days = np.array([datetime.datetime.fromtimestamp(int(t) / 1000, NY).date() for t in s_ts])
    s_tod = np.array([
        datetime.datetime.fromtimestamp(int(t) / 1000, NY).hour * 60 + datetime.datetime.fromtimestamp(int(t) / 1000, NY).minute
        for t in s_ts
    ])
    day_counts: dict[datetime.date, int] = {}
    days_with_0830: set[datetime.date] = set()
    for d, tod in zip(s_days, s_tod):
        day_counts[d] = day_counts.get(d, 0) + 1
        if 8 * 60 + 30 <= tod < 9 * 60 + 30:
            days_with_0830.add(d)

    fomc_dates = sorted(
        {
            datetime.datetime.fromtimestamp(int(t) / 1000, NY).date()
            for t in cal_events.filter(
                (pl.col("event") == "fomc") & (pl.col("window_min") == 0) & (pl.col("scheduled") == True)  # noqa: E712
            )["ts_ms"].to_list()
        }
    )
    fomc_weeks = {(d.isocalendar().year, d.isocalendar().week) for d in fomc_dates}

    T_arr = df["T"].to_numpy()
    dec_arr = df["dec_ms"].to_numpy()
    day_list = df["day"].to_list()
    fam_list = df["family"].to_list()
    sdir_arr = df["side_dir"].to_numpy()
    mid_dec_arr = df["mid_dec"].to_numpy()
    sig60_arr = df["ev_sig60"].to_numpy()

    cal_n_day = np.zeros(n, dtype=np.float64)
    cal_in_hor = np.zeros(n, dtype=np.float64)
    cal_min_next = np.full(n, 1440.0, dtype=np.float64)
    cal_fomc_wk = np.zeros(n, dtype=np.float64)
    cal_days_fomc = np.full(n, 60.0, dtype=np.float64)
    cal_opex = np.zeros(n, dtype=np.float64)
    cal_quad = np.zeros(n, dtype=np.float64)
    cal_eom = np.zeros(n, dtype=np.float64)
    cal_eoq = np.zeros(n, dtype=np.float64)
    cal_has_0830 = np.zeros(n, dtype=np.float64)
    cal_dst_mismatch = np.zeros(n, dtype=np.float64)
    cal_min_wmr = np.zeros(n, dtype=np.float64)
    cal_min_ny_cut = np.zeros(n, dtype=np.float64)
    cal_is_gotobi = np.zeros(n, dtype=np.float64)
    cal_min_nakane = np.zeros(n, dtype=np.float64)
    cal_tom = np.zeros(n, dtype=np.float64)
    cal_fomc_pre24h = np.zeros(n, dtype=np.float64)
    hist_prior_ev_today = np.zeros(n, dtype=np.float64)
    hist_prior_shocks_today = np.zeros(n, dtype=np.float64)
    hist_prev5_ret = np.full(n, np.nan, dtype=np.float64)

    ms_cms = m["close_ms"].to_numpy()
    ms_mid = m["mid"].to_numpy()
    h_ms = cfg.h_min * 60_000

    # Track closed same-family outcomes strictly as (exit_ms, signed_ret_in_R)
    closed_by_fam: dict[str, list[tuple[int, float]]] = {}
    shocks_by_day: dict[datetime.date, list[int]] = {}
    fomc_arr = np.array([d.toordinal() for d in fomc_dates], dtype=np.int64)
    fomc_ts_arr = np.array([ny_ms(d, 14, 0) for d in fomc_dates], dtype=np.int64)

    # Helper: Gotobi dates in Japan (5, 10, 15, 20, 25, last day of month; moved back to Friday if weekend)
    def _is_gotobi(dt_d: datetime.date) -> bool:
        nxt = (dt_d.replace(day=28) + datetime.timedelta(days=4)).replace(day=1)
        eom_d = nxt - datetime.timedelta(days=1)
        targets = {5, 10, 15, 20, 25, eom_d.day}
        if dt_d.weekday() >= 5:
            return False
        if dt_d.day in targets:
            return True
        if dt_d.weekday() == 4:
            return ((dt_d.day + 1) in targets) or ((dt_d.day + 2) in targets)
        return False

    def _is_tom(dt_d: datetime.date) -> bool:
        if _is_last_n_bdays(dt_d, 2, quarter=False):
            return True
        if not is_us_business_day(dt_d):
            return False
        bd = 0
        c = dt_d.replace(day=1)
        while c <= dt_d:
            if is_us_business_day(c):
                bd += 1
            c += datetime.timedelta(days=1)
        return bd <= 4

    for idx in range(n):
        T = int(T_arr[idx])
        dec = int(dec_arr[idx])
        d = day_list[idx]
        fam = fam_list[idx]
        cal_n_day[idx] = float(day_counts.get(d, 0))
        cal_has_0830[idx] = 1.0 if d in days_with_0830 else 0.0

        # Clock distances to key institutional fixes at decision time `dec`
        d_utc = datetime.datetime.fromtimestamp(dec / 1000, datetime.timezone.utc)
        d_ny = d_utc.astimezone(NY)
        d_ldn = d_utc.astimezone(LONDON)
        d_tk = d_utc.astimezone(TOKYO)
        # Normal NY - London offset is 5 hours; mismatch weeks are 4 hours (spring/fall DST gap)
        ny_off = d_ny.utcoffset().total_seconds()
        ldn_off = d_ldn.utcoffset().total_seconds()
        cal_dst_mismatch[idx] = 1.0 if abs((ldn_off - ny_off) / 3600.0 - 5.0) > 0.1 else 0.0
        cal_min_wmr[idx] = float(np.clip((16 * 60) - (d_ldn.hour * 60 + d_ldn.minute), -360, 360))
        cal_min_ny_cut[idx] = float(np.clip((10 * 60) - (d_ny.hour * 60 + d_ny.minute), -360, 360))
        cal_is_gotobi[idx] = 1.0 if _is_gotobi(d_tk.date()) else 0.0
        cal_min_nakane[idx] = float(np.clip((9 * 60 + 55) - (d_tk.hour * 60 + d_tk.minute), -360, 360))
        cal_tom[idx] = 1.0 if _is_tom(d) else 0.0

        # Next scheduled event strictly after dec (exclude exact same T)
        p_after = int(np.searchsorted(s_ts, dec, "right"))
        if p_after < len(s_ts):
            dt_min = (int(s_ts[p_after]) - dec) / 60_000.0
            cal_min_next[idx] = min(dt_min, 1440.0)
            if int(s_ts[p_after]) <= dec + h_ms:
                cal_in_hor[idx] = 1.0

        # Prior scheduled events on same NY day strictly before T
        p_before = int(np.searchsorted(s_ts, T, "left"))
        cnt_p = 0
        q = p_before - 1
        while q >= 0 and s_days[q] == d:
            cnt_p += 1
            q -= 1
        hist_prior_ev_today[idx] = float(cnt_p)

        iso = d.isocalendar()
        cal_fomc_wk[idx] = 1.0 if (iso.year, iso.week) in fomc_weeks else 0.0
        # Next scheduled FOMC strictly after dec (so after 14:00 NY on FOMC day, points to next meeting)
        pf_ts = int(np.searchsorted(fomc_ts_arr, dec, "right"))
        if pf_ts < len(fomc_ts_arr):
            dt_h = (int(fomc_ts_arr[pf_ts]) - dec) / 3_600_000.0
            cal_days_fomc[idx] = float(min(dt_h / 24.0, 60.0))
            if 0.0 < dt_h <= 24.0:
                cal_fomc_pre24h[idx] = 1.0

        is_opex = d.weekday() == 4 and 15 <= d.day <= 21
        cal_opex[idx] = 1.0 if is_opex else 0.0
        cal_quad[idx] = 1.0 if (is_opex and d.month in (3, 6, 9, 12)) else 0.0
        cal_eom[idx] = 1.0 if _is_last_n_bdays(d, 2, quarter=False) else 0.0
        cal_eoq[idx] = 1.0 if _is_last_n_bdays(d, 2, quarter=True) else 0.0

        # Prior shocks today strictly before T
        prev_sh = shocks_by_day.get(d, [])
        hist_prior_shocks_today[idx] = float(sum(1 for t0 in prev_sh if t0 < T))
        if fam == "B_shock":
            shocks_by_day.setdefault(d, []).append(T)

        # Last 5 closed outcomes of the same family whose exit_ms <= T
        hist_list = closed_by_fam.get(fam, [])
        closed_vals = [val for ex_t, val in hist_list if ex_t <= T]
        if closed_vals:
            hist_prev5_ret[idx] = float(np.mean(closed_vals[-5:]))

        # Record this event's outcome into closed_by_fam (only ever read by later events with T_next >= exit_ms!)
        s = int(sdir_arr[idx])
        mD = float(mid_dec_arr[idx])
        sig = float(sig60_arr[idx])
        if s != 0 and mD > 0 and sig > 0:
            ex_ms = flat_by(dec, cfg.h_min)
            k = int(np.searchsorted(ms_cms, ex_ms, "right")) - 1
            if k >= 0 and (ex_ms - int(ms_cms[k])) <= 300_000:
                ret_r = s * math.log(float(ms_mid[k]) / mD) / (sig * math.sqrt(cfg.h_min))
                closed_by_fam.setdefault(fam, []).append((ex_ms, ret_r))

    return df.with_columns(
        pl.Series("cal_n_events_day", cal_n_day),
        pl.Series("cal_has_event_in_horizon", cal_in_hor),
        pl.Series("cal_min_to_next_event", cal_min_next),
        pl.Series("cal_fomc_week", cal_fomc_wk),
        pl.Series("cal_days_to_fomc", cal_days_fomc),
        pl.Series("cal_opex", cal_opex),
        pl.Series("cal_quad_witch", cal_quad),
        pl.Series("cal_month_end", cal_eom),
        pl.Series("cal_quarter_end", cal_eoq),
        pl.Series("cal_has_0830_news_today", cal_has_0830),
        pl.Series("cal_dst_mismatch_us_eu", cal_dst_mismatch),
        pl.Series("cal_min_to_wmr", cal_min_wmr),
        pl.Series("cal_min_to_ny_cut", cal_min_ny_cut),
        pl.Series("cal_is_gotobi", cal_is_gotobi),
        pl.Series("cal_min_to_nakane", cal_min_nakane),
        pl.Series("cal_tom", cal_tom),
        pl.Series("cal_fomc_pre24h", cal_fomc_pre24h),
        pl.Series("hist_prior_events_today", hist_prior_ev_today),
        pl.Series("hist_prior_shocks_today", hist_prior_shocks_today),
        pl.Series("hist_prev5_same_fam_ret", hist_prev5_ret),
    ).with_columns(pl.col(pl.Float64).fill_nan(None))


# ---------------------------------------------------------------- public pipeline


def build_features_dataset(
    symbols: list[str],
    first: datetime.date,
    last: datetime.date,
    cfg: FeatureConfig = FeatureConfig(),
    root: Path = ROOT,
    warmup_days: int = 70,
) -> pl.DataFrame:
    """
    Build the full causal feature matrix across `symbols` for NY dates in [first, last].
    Refuses any `last` reaching the holdout. Uses `warmup_days` of prior minute data for EWMA/slot baselines.
    """
    if last >= datetime.date(2025, 1, 1):
        raise PermissionError("refused: last date reaches the holdout")
    mos = months_between(first - datetime.timedelta(days=warmup_days), last)
    cal_events = pl.read_csv(root / "research" / "calendar" / "events.csv")
    daily = load_daily_features(root=root)

    # Load all needed peers once
    needed_peers = set(symbols) | set(CORE_PEERS)
    if cfg.include_partial_peers:
        needed_peers |= set(PARTIAL_PEERS)
    peer_cache: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for p in sorted(needed_peers):
        peer_cache[p] = _peer_series_table(p, mos, root=root)

    parts = []
    for sym in symbols:
        m = load_minute_bars(sym, mos, root=root)
        if m.height == 0:
            continue
        ev = build_symbol_events(sym, m, first, last, cal_events, d_min=cfg.d_min)
        if ev.height == 0:
            continue
        ev = _event_1m_features(sym, ev, m, cfg)
        if ev.height == 0:
            continue
        state = build_symbol_state(m, cfg)
        ev = ev.sort("T").join_asof(state, left_on="T", right_on="close_ms", strategy="backward", tolerance=900_000)

        # Strictly causal slot20 baselines on 5m bars:
        # - At dec slot: prior 20 occurrences of [T, dec] bar's |r_d|, median spread, ticks sum (shift(1) excludes today!)
        # - For horizon H: rolling median of |log(close_{end}/close_{start})| keyed by orig_slot, available strictly at end_ms <= T
        b5_slot = five_min_bars(m).sort("close_ms")
        d_bars = max(cfg.d_min // 5, 1)
        h_bars = max(cfg.h_min // 5, 1)
        dec_abs_expr = (pl.col("close") / pl.col("close").shift(d_bars)).log().abs()
        fwd_abs_expr = (pl.col("close") / pl.col("close").shift(h_bars)).log().abs()
        b5_slot = b5_slot.with_columns(
            pl.when(pl.col("b").diff(d_bars) == d_bars).then(dec_abs_expr).otherwise(None).alias("_d_abs"),
            pl.when(pl.col("b").diff(h_bars) == h_bars).then(fwd_abs_expr).otherwise(None).alias("_h_abs"),
            ((pl.col("slot") - h_bars) % 288).alias("_orig_slot"),
        ).with_columns(
            pl.col("_d_abs").rolling_median(window_size=20, min_samples=10).shift(1).over("slot").alias("slot_abs_d_20"),
            pl.col("spr").rolling_median(window_size=20, min_samples=10).shift(1).over("slot").alias("slot_spr_d_20"),
            pl.col("ticks").rolling_median(window_size=20, min_samples=10).shift(1).over("slot").alias("slot_ticks_d_20"),
            pl.col("_h_abs").rolling_median(window_size=20, min_samples=10).over("_orig_slot").alias("_h_med_at_end"),
        )
        ev_dec_slots = b5_slot.select(
            pl.col("close_ms").alias("_dec_key"), "slot_abs_d_20", "slot_spr_d_20", "slot_ticks_d_20"
        ).sort("_dec_key")
        ev = ev.sort("dec_ms").join_asof(
            ev_dec_slots, left_on="dec_ms", right_on="_dec_key", strategy="backward", tolerance=300_000
        )
        # Map each event's dec slot -> strictly latest closed H-window of that same orig_slot with end_ms <= T
        t_dec = pl.from_epoch("dec_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
        ev = ev.with_columns(((t_dec.dt.hour().cast(pl.Int32) * 12 + t_dec.dt.minute().cast(pl.Int32) // 5)).alias("_dec_slot"))
        h_lookup = (
            b5_slot.filter(pl.col("_h_med_at_end").is_not_null())
            .select(pl.col("_orig_slot").alias("_dec_slot"), pl.col("close_ms").alias("_h_end_ms"), pl.col("_h_med_at_end").alias("slot_vol_20"))
            .sort("_h_end_ms")
        )
        ev = ev.sort("T").join_asof(
            h_lookup, left_on="T", right_on="_h_end_ms", by="_dec_slot", strategy="backward"
        )

        # Derived ratios combining 1m event features, pre-event slot baselines, and dec-slot baselines
        ev = ev.with_columns(
            _ratio(pl.col("ms_ticks_1m_last"), pl.col("_slot_ticks_base") / 5.0).alias("ms_ticks_1m_rel_slot"),
            _ratio(pl.col("ms_spr_d_med"), pl.col("slot_spr_d_20")).alias("ms_spr_rel_d"),
            _ratio(pl.col("ms_ticks_d_sum"), pl.col("slot_ticks_d_20") * (max(cfg.d_min, 1) / 5.0)).alias("ms_ticks_d_rel_slot"),
            _ratio(pl.col("_state_r5").abs(), pl.col("_slot_r5_base")).alias("ev_pre_r5_z"),
            _ratio((pl.col("mid_dec") / pl.col("mid_T")).log().abs(), pl.col("slot_abs_d_20")).alias("ev_d_z"),
            _ratio((pl.col("mid_dec") / pl.col("mid_T")).log(), pl.col("slot_abs_d_20")).alias("ev_d_ret_slot"),
            _ratio(pl.col("ev_d_adverse_ext_sig") * pl.col("ev_sig60") * math.sqrt(max(cfg.d_min, 1)), pl.col("slot_abs_d_20")).alias("ev_d_adv_slot"),
            _ratio(pl.col("cost_entry"), pl.col("slot_vol_20")).alias("st_cost_slot"),
            pl.lit(cfg.h_min, dtype=pl.Int32).alias("h_min"),
        )
        ev = attach_intermarket(ev, sym, peer_cache, cfg)
        ev = attach_daily(ev, sym, daily)
        ev = attach_calendar_and_history(ev, cal_events, m, cfg)
        drop_tmp = [
            c for c in ev.columns
            if c.startswith("_") or c in ("ms_ticks_1m_last", "ms_spr_d_med", "ms_ticks_d_sum", "close_ms")
        ]
        parts.append(ev.drop(drop_tmp))

    if not parts:
        return pl.DataFrame()
    out = pl.concat(parts, how="diagonal_relaxed").sort("T", "symbol", "family")
    # Clean any non-finite floats to null
    float_cols = [c for c, t in out.schema.items() if t == pl.Float64]
    out = out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in float_cols])
    return out


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and not c.startswith(("y_", "_"))]


def feature_group(name: str) -> str:
    for prefix in ("ev_", "st_", "ib_", "ms_", "tk_", "xm_", "xm2_", "dy_", "cal_", "hist_"):
        if name.startswith(prefix):
            return prefix[:-1]
    return "other"


# ---------------------------------------------------------------- separate target attachment (never mixed into features)


def attach_targets(df: pl.DataFrame, h_min: int = 60, root: Path = ROOT) -> pl.DataFrame:
    """
    Attach forward mid-return targets (`y_raw`, `y_cont`, `y_tp_first`, `y_exit_ms`) strictly using bars closing
    at or before `flat_by(dec_ms, h_min)`. Refuses holdout dates. Kept separate from feature builders so causality
    tests on features never touch future prices.
    """
    if df.height == 0:
        return df
    out_parts = []
    for sym in df["symbol"].unique().sort().to_list():
        sub = df.filter(pl.col("symbol") == sym).sort("dec_ms")
        dmin = sub["day"].min()
        dmax = sub["day"].max() + datetime.timedelta(days=5)
        mos = [m for m in months_between(dmin, dmax) if not is_holdout_month(m)]
        m = load_minute_bars(sym, mos, root=root)
        cms = m["close_ms"].to_numpy()
        mid = m["mid"].to_numpy()
        dec_arr = sub["dec_ms"].to_numpy()
        sdir_arr = sub["side_dir"].to_numpy()
        sig_arr = sub["ev_sig60"].to_numpy()
        svol_arr = sub["slot_vol_20"].to_numpy() if "slot_vol_20" in sub.columns else np.full(len(dec_arr), np.nan)
        n = len(dec_arr)
        y_raw = np.full(n, np.nan)
        y_cont = np.full(n, np.nan)
        y_raw_slot = np.full(n, np.nan)
        y_cont_slot = np.full(n, np.nan)
        y_tp = np.full(n, np.nan)
        y_ex = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            dec = int(dec_arr[i])
            ex_ms = flat_by(dec, h_min)
            if ex_ms > exploration_end_ms():
                continue
            j = int(np.searchsorted(cms, dec, "right")) - 1
            k = int(np.searchsorted(cms, ex_ms, "right")) - 1
            if j < 0 or k <= j or (dec - cms[j]) > 120_000 or (ex_ms - cms[k]) > 300_000:
                continue
            sig = float(sig_arr[i])
            if not (sig > 0 and np.isfinite(sig)):
                continue
            R = sig * math.sqrt(h_min)
            lr = math.log(float(mid[k]) / float(mid[j]))
            y_raw[i] = lr / R
            sv = float(svol_arr[i])
            if sv > 0 and np.isfinite(sv):
                y_raw_slot[i] = lr / sv
            y_ex[i] = ex_ms
            s = int(sdir_arr[i])
            if s != 0:
                y_cont[i] = s * y_raw[i]
                if np.isfinite(y_raw_slot[i]):
                    y_cont_slot[i] = s * y_raw_slot[i]
                path = np.log(mid[j : k + 1] / mid[j]) * s
                up = int(np.argmax(path >= R)) if (path >= R).any() else 10**9
                dn = int(np.argmax(path <= -R)) if (path <= -R).any() else 10**9
                if up < dn:
                    y_tp[i] = 1.0
                elif dn < up:
                    y_tp[i] = 0.0
        out_parts.append(
            sub.with_columns(
                pl.Series("y_raw", y_raw),
                pl.Series("y_cont", y_cont),
                pl.Series("y_raw_slot", y_raw_slot),
                pl.Series("y_cont_slot", y_cont_slot),
                pl.Series("y_tp_first", y_tp),
                pl.Series("y_exit_ms", y_ex),
            )
        )
    return pl.concat(out_parts).sort("T", "symbol", "family").with_columns(pl.col(pl.Float64).fill_nan(None))
