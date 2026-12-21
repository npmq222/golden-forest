"""
Causal 1-minute continuous feature pipeline for H in {30, 45, 60} min (PLAN sections 3-4).

Timestamp contract:
- Every minute bar in `data/derived/m1_ticks`, `data/dukascopy_m1`, and `data/derived/dxy_m1` has `ts_ms` equal to
  the minute OPEN covering [ts_ms, ts_ms + 60_000), so it CLOSES at `close_ms = ts_ms + 60_000`.
- A bar is usable at decision time `dec_ms` if and only if `close_ms <= dec_ms`.
- All time lags and cross-asset peer joins use `join_asof(..., strategy="backward", tolerance="180000i")` (never
  row shifts across missing minutes!).
- Daily macro tables (`vix`, `treasury`, `epu`) are joined strictly backward on `available_ms <= close_ms`.
- All loaders refuse holdout months (`is_holdout_month`) and cut rows at `close_ms <= exploration_end_ms()`.
- Volume-based imbalance (`ms1_vol_imbal_*`) is computed ONLY for FX/gold (`EURUSD`, `USDJPY`, `XAUUSD`); left
  null for US equity indices whose Dukascopy quote volumes are symbolic.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from goldenforest.calendar import NY
from goldenforest.events import commission_per_m
from goldenforest.factors import load_fred_group12
from goldenforest.features import _ewm, _ratio, load_daily_features
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]
LONDON = ZoneInfo("Europe/London")
REAL_VOL_SYMS = {"EURUSD", "USDJPY", "XAUUSD"}
INTERBAR_LENGTHS_1M = (8, 16, 32, 64, 128)
MOM_MINS_1M = (1, 3, 5, 15, 30, 60, 240)
RANGE_MINS_1M = (15, 60, 240)

PEERS_1M = [
    "USA500IDXUSD",
    "USATECHIDXUSD",
    "USA30IDXUSD",
    "DEUIDXEUR",
    "EURUSD",
    "USDJPY",
    "DXY",
    "XAUUSD",
    "AUDJPY",
    "COPPERCMDUSD",
    "LIGHTCMDUSD",
]
PEER_SHORT_1M = {
    "USA500IDXUSD": "sp",
    "USATECHIDXUSD": "nq",
    "USA30IDXUSD": "dow",
    "DEUIDXEUR": "dax",
    "EURUSD": "eur",
    "USDJPY": "jpy",
    "DXY": "dxy",
    "XAUUSD": "xau",
    "AUDJPY": "audjpy",
    "COPPERCMDUSD": "cu",
    "LIGHTCMDUSD": "wti",
}
META_COLS_1M = {"close_ms", "close", "spr", "_sigma_1m", "cost_1m"}


def _clean_float_cols(df: pl.DataFrame, *, cast_f32: bool = False, keep_f64: set[str] = META_COLS_1M) -> pl.DataFrame:
    float_cols = [c for c, t in df.schema.items() if t in (pl.Float64, pl.Float32)]
    if not float_cols:
        return df
    exprs = []
    for c in float_cols:
        e = pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None)
        if cast_f32 and c not in keep_f64:
            e = e.cast(pl.Float32)
        exprs.append(e.alias(c))
    return df.with_columns(exprs)


def load_m1_ohlc(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    """
    Load causal 1-minute mid OHLC + spread + microstructure stats.
    Prefers `data/derived/m1_ticks`, falls back to `data/dukascopy_m1` (quoted minutes only),
    or `data/derived/dxy_m1` for `symbol == "DXY"`. Refuses holdout months.
    """
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    schema = {
        "ts_ms": pl.Int64,
        "close_ms": pl.Int64,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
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
                        pl.col("dxy").cast(pl.Float64).alias("open"),
                        pl.col("dxy").cast(pl.Float64).alias("high"),
                        pl.col("dxy").cast(pl.Float64).alias("low"),
                        pl.col("dxy").cast(pl.Float64).alias("close"),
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
        mo_expr = (pl.col("bid_open") + pl.col("ask_open")) / 2.0
        mh_expr = (pl.col("bid_high") + pl.col("ask_high")) / 2.0
        ml_expr = (pl.col("bid_low") + pl.col("ask_low")) / 2.0
        mc_expr = (pl.col("bid_close") + pl.col("ask_close")) / 2.0
        spr_expr = (pl.col("ask_close") - pl.col("bid_close")) / mc_expr
        for mo in months:
            ft = ticks_dir / f"{mo}.parquet"
            fb = bucket_dir / f"{mo}.parquet"
            if ft.exists():
                parts.append(
                    pl.scan_parquet(ft).select(
                        pl.col("ts_ms").cast(pl.Int64),
                        (pl.col("ts_ms").cast(pl.Int64) + 60_000).alias("close_ms"),
                        mo_expr.cast(pl.Float64).alias("open"),
                        mh_expr.cast(pl.Float64).alias("high"),
                        ml_expr.cast(pl.Float64).alias("low"),
                        mc_expr.cast(pl.Float64).alias("close"),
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
                        mo_expr.cast(pl.Float64).alias("open"),
                        mh_expr.cast(pl.Float64).alias("high"),
                        ml_expr.cast(pl.Float64).alias("low"),
                        mc_expr.cast(pl.Float64).alias("close"),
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
    return (
        pl.concat(parts)
        .filter((pl.col("close_ms") <= exploration_end_ms()) & (pl.col("close") > 0) & pl.col("close").is_finite())
        .collect()
        .sort("ts_ms")
        .unique(subset=["ts_ms"], keep="last", maintain_order=True)
    )


def _lagged_asof(df: pl.DataFrame, col: str, offset_ms: int, tolerance_ms: int = 180_000) -> pl.Series:
    left = df.select((pl.col("close_ms") - offset_ms).alias("_t"))
    right = df.select(pl.col("close_ms").alias("_t"), pl.col(col).alias("_v"))
    return left.join_asof(right, on="_t", strategy="backward", tolerance=tolerance_ms)["_v"]


def _rolling_ac1_cumsum(r: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling lag-1 autocorrelation over `window` adjacent bars (NaN-safe, O(N))."""
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window + 2:
        return out
    x = r[:-1]
    y = r[1:]
    valid = (np.isfinite(x) & np.isfinite(y)).astype(np.float64)
    x0 = np.where(valid > 0, x, 0.0)
    y0 = np.where(valid > 0, y, 0.0)
    cv = np.concatenate([[0.0], np.cumsum(valid)])
    cx = np.concatenate([[0.0], np.cumsum(x0)])
    cy = np.concatenate([[0.0], np.cumsum(y0)])
    cxx = np.concatenate([[0.0], np.cumsum(x0 * x0)])
    cyy = np.concatenate([[0.0], np.cumsum(y0 * y0)])
    cxy = np.concatenate([[0.0], np.cumsum(x0 * y0)])
    w = window
    cnt = cv[w:] - cv[:-w]
    sx = cx[w:] - cx[:-w]
    sy = cy[w:] - cy[:-w]
    sxx = cxx[w:] - cxx[:-w]
    syy = cyy[w:] - cyy[:-w]
    sxy = cxy[w:] - cxy[:-w]
    min_cnt = max(int(w * 0.6), 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - sx * sy / cnt
        vx = sxx - sx * sx / cnt
        vy = syy - sy * sy / cnt
        corr = cov / np.sqrt(vx * vy)
    corr[(cnt < min_cnt) | ~(vx > 0) | ~(vy > 0)] = np.nan
    out[w:] = corr
    return out


def _er_cumsum(close_ms: np.ndarray, log_close: np.ndarray, window: int) -> np.ndarray:
    """Causal Kaufman efficiency ratio over `window` 1m bars (null when span has big gaps)."""
    n = len(log_close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out
    dt = np.diff(close_ms)
    lr = np.diff(log_close)
    alr = np.where(dt == 60_000, np.abs(lr), 0.0)
    ok = (dt == 60_000).astype(np.int32)
    cs_a = np.concatenate([[0.0], np.cumsum(alr)])
    cs_ok = np.concatenate([[0], np.cumsum(ok)])
    den = cs_a[window:] - cs_a[:-window]
    cnt = cs_ok[window:] - cs_ok[:-window]
    num = np.abs(log_close[window:] - log_close[:-window])
    good = (cnt >= int(window * 0.8)) & (den > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        er = np.where(good, num / den, np.nan)
    out[window:] = er
    return out


def _vr_5_60_cumsum(close_ms: np.ndarray, log_close: np.ndarray, window: int = 60) -> np.ndarray:
    """Strictly causal 1m->5m variance ratio over trailing `window` bars (O(N) cumsum)."""
    n = len(log_close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window + 5:
        return out
    dt1 = np.empty(n, dtype=np.int64); dt1[0] = 0; dt1[1:] = np.diff(close_ms)
    r1 = np.empty(n, dtype=np.float64); r1[0] = np.nan; r1[1:] = np.diff(log_close)
    ok1 = (dt1 == 60_000) & np.isfinite(r1)
    r1z = np.where(ok1, r1, 0.0)
    cv1 = np.concatenate([[0.0], np.cumsum(ok1.astype(np.float64))])
    cs1 = np.concatenate([[0.0], np.cumsum(r1z)])
    css1 = np.concatenate([[0.0], np.cumsum(r1z * r1z)])

    dt5 = np.empty(n, dtype=np.int64); dt5[:5] = 0; dt5[5:] = close_ms[5:] - close_ms[:-5]
    r5 = np.empty(n, dtype=np.float64); r5[:5] = np.nan; r5[5:] = log_close[5:] - log_close[:-5]
    ok5 = (dt5 == 300_000) & np.isfinite(r5)
    r5z = np.where(ok5, r5, 0.0)
    cv5 = np.concatenate([[0.0], np.cumsum(ok5.astype(np.float64))])
    cs5 = np.concatenate([[0.0], np.cumsum(r5z)])
    css5 = np.concatenate([[0.0], np.cumsum(r5z * r5z)])

    w = window
    n1 = cv1[w:] - cv1[:-w]
    n5 = cv5[w:] - cv5[:-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        v1 = (css1[w:] - css1[:-w]) / n1 - ((cs1[w:] - cs1[:-w]) / n1) ** 2
        v5 = (css5[w:] - css5[:-w]) / n5 - ((cs5[w:] - cs5[:-w]) / n5) ** 2
        vr = v5 / (5.0 * v1)
    bad = (n1 < 40) | (n5 < 30) | ~(v1 > 0) | ~(v5 >= 0)
    vr[bad] = np.nan
    out[w - 1 :] = vr
    return out


def build_1m_symbol_features(symbol: str, m: pl.DataFrame, *, include_interbar: bool = True) -> pl.DataFrame:
    """
    Build strictly causal continuous 1-minute features (`st1_*`, `ib1_*`, `ms1_*`) keyed by `close_ms`.
    Every feature at `close_ms` uses ONLY bars closing at or before `close_ms`.
    """
    if m.height == 0:
        return pl.DataFrame(schema={"close_ms": pl.Int64, "close": pl.Float64, "spr": pl.Float64, "_sigma_1m": pl.Float64, "cost_1m": pl.Float64})

    bar_ms = 60_000
    df = m.sort("close_ms").with_columns(
        pl.col("close").log().alias("_lc"),
        (pl.col("close_ms") - pl.col("close_ms").shift(1)).alias("_dt"),
    )
    comm = commission_per_m(symbol)
    has_real_vol = symbol in REAL_VOL_SYMS

    # Canopy interbar indicators on 1m mid close (strictly causal)
    ib_cols: list[str] = []
    if include_interbar:
        from tradebars.interbar import build_interbar_features

        ib = (
            build_interbar_features(
                df.select("close_ms", "close").lazy(),
                lengths=INTERBAR_LENGTHS_1M,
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

    # Gap-adjusted 60m EWMA sigma & reference EMA
    bars_spanned = pl.col("_dt") / bar_ms
    r1_raw = pl.col("_lc") - pl.col("_lc").shift(1)
    vpb = pl.when((bars_spanned > 0) & r1_raw.is_finite()).then((r1_raw ** 2) / bars_spanned).otherwise(None)
    sigma = _ewm(vpb, 60, 60).sqrt()
    t_ny = pl.from_epoch("close_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    slot5 = t_ny.dt.hour().cast(pl.Int32) * 12 + t_ny.dt.minute().cast(pl.Int32) // 5
    df = df.with_columns(
        sigma.alias("_sigma"),
        vpb.alias("_vpb"),
        r1_raw.alias("_r1_raw"),
        _ewm("close", 120, 60).alias("_ema"),
        _ewm("ticks", 390, 60).alias("_base_ticks"),
        slot5.alias("_slot5"),
    ).with_columns(
        pl.col("spr").rolling_median(window_size=20, min_samples=10).shift(1).over("_slot5").alias("_slot_spr_base"),
    )

    # Time-lagged close & sigma via backward join_asof (safe across weekends/gaps!)
    lag_exprs = [_lagged_asof(df, "close", n * bar_ms).alias(f"_lag{n}_close") for n in MOM_MINS_1M]
    lag_exprs.append(_lagged_asof(df, "_sigma", 60 * bar_ms).alias("_lag60_sigma"))
    df = df.with_columns(*lag_exprs)

    # Pure-NumPy O(N) regime features (strictly causal)
    cms_np = df["close_ms"].to_numpy().astype(np.int64)
    lc_np = df["_lc"].to_numpy().astype(np.float64)
    dt_np = df["_dt"].fill_null(0).to_numpy().astype(np.int64)
    r1_ok_np = np.where(dt_np == bar_ms, df["_r1_raw"].to_numpy().astype(np.float64), np.nan)
    df = df.with_columns(
        pl.Series("st1_ac1_60", _rolling_ac1_cumsum(r1_ok_np, 60)),
        pl.Series("st1_er_15", _er_cumsum(cms_np, lc_np, 15)),
        pl.Series("st1_er_60", _er_cumsum(cms_np, lc_np, 60)),
        pl.Series("st1_vr_5_60", _vr_5_60_cumsum(cms_np, lc_np, 60)),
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
    r1_gf = pl.when(pl.col("_dt") == bar_ms).then(pl.col("_r1_raw")).otherwise(None)
    sgn_gf = pl.when(r1_gf.is_not_null()).then(r1_gf.sign()).otherwise(0.0)
    signed_tk = pl.when(pl.col("ticks").is_not_null()).then(sgn_gf * pl.col("ticks")).otherwise(None)
    up_var = pl.when(r1_gf > 0).then(r1_gf ** 2).otherwise(pl.when(r1_gf.is_not_null()).then(0.0))
    tot_var = pl.when(r1_gf.is_not_null()).then(r1_gf ** 2).otherwise(None)
    cost_1m = pl.col("spr") + 2.0 * comm / 1e6
    hl_rng = pl.col("high") - pl.col("low")

    exprs: list[pl.Expr] = [
        pl.col("close_ms"),
        pl.col("close"),
        pl.col("spr"),
        pl.col("_sigma").alias("_sigma_1m"),
        cost_1m.alias("cost_1m"),
        # st1_* price state
        _ratio((pl.col("close") / prev_close).log(), prev_sigma).alias("st1_ret_close"),
        _ratio((pl.col("high") / prev_close).log(), prev_sigma).alias("st1_ret_high"),
        _ratio((pl.col("low") / prev_close).log(), prev_sigma).alias("st1_ret_low"),
        _ratio(hl_rng, prev_close * prev_sigma).alias("st1_range_sigma"),
        _ratio(pl.col("close") - pl.col("open"), hl_rng).alias("st1_body_ratio"),
        _ratio(pl.col("close") - pl.col("low"), hl_rng).alias("st1_close_pos"),
        _ratio(pl.col("close") - ref, price_unit).alias("st1_lvl_close"),
        _ratio(pl.col("_sigma"), _ewm("_sigma", 390, 60).shift(1)).alias("st1_sigma_ratio"),
        _ratio(pl.col("_sigma"), pl.col("_lag60_sigma")).log().alias("st1_sigma_chg_60"),
        pl.when(full(15)).then(_ratio(roll(pl.col("_vpb"), 15, "mean").sqrt(), prev_sigma)).alias("st1_vol_short_15"),
        pl.when(full(60)).then(_ratio(roll(up_var, 60, "sum"), roll(tot_var, 60, "sum"))).alias("st1_up_var_share_60"),
        # Regime
        pl.col("st1_ac1_60"),
        pl.col("st1_er_15"),
        pl.col("st1_er_60"),
        pl.col("st1_vr_5_60"),
    ]
    for n in MOM_MINS_1M:
        exprs.append(_ratio((pl.col("close") / pl.col(f"_lag{n}_close")).log(), prev_sigma * math.sqrt(n)).alias(f"st1_mom_{n}"))
    for n in RANGE_MINS_1M:
        hi, lo = roll(pl.col("high"), n, "max"), roll(pl.col("low"), n, "min")
        unit = prev_sigma * math.sqrt(n)
        exprs += [
            pl.when(full(n)).then(_ratio((pl.col("close") / hi).log(), unit)).alias(f"st1_dd_high_{n}"),
            pl.when(full(n)).then(_ratio((pl.col("close") / lo).log(), unit)).alias(f"st1_up_low_{n}"),
            pl.when(full(n)).then(_ratio(pl.col("close") - lo, hi - lo)).alias(f"st1_range_pos_{n}"),
        ]

    # ms1_* microstructure
    ab_raw = _ratio(pl.col("ask_range") - pl.col("bid_range"), pl.col("close") * pl.col("spr"))
    tk_base = pl.col("_base_ticks").shift(1)
    exprs += [
        _ratio(pl.col("spr"), pl.col("_slot_spr_base")).alias("ms1_spr_rel_slot"),
        _ratio(cost_1m, prev_sigma).alias("ms1_cost_sig"),
        _ratio(pl.col("ticks"), tk_base).alias("ms1_ticks_rel_1m"),
        pl.when(full(15)).then(_ratio(roll(pl.col("ticks"), 15, "mean"), tk_base)).alias("ms1_ticks_rel_15m"),
        pl.when(full(5)).then(_ratio(roll(signed_tk, 5, "sum"), roll(pl.col("ticks"), 5, "sum"))).alias("ms1_tick_imbal_5m"),
        pl.when(full(15)).then(_ratio(roll(signed_tk, 15, "sum"), roll(pl.col("ticks"), 15, "sum"))).alias("ms1_tick_imbal_15m"),
        pl.when(full(60)).then(_ratio(roll(signed_tk, 60, "sum"), roll(pl.col("ticks"), 60, "sum"))).alias("ms1_tick_imbal_60m"),
        ab_raw.alias("ms1_ab_asym_1m"),
        pl.when(full(15)).then(roll(ab_raw, 15, "mean")).alias("ms1_ab_asym_15m"),
    ]
    if has_real_vol:
        bv, av = pl.col("bid_vol"), pl.col("ask_vol")
        exprs += [
            _ratio(bv - av, bv + av).alias("ms1_vol_imbal_1m"),
            pl.when(full(15)).then(_ratio(roll(bv - av, 15, "sum"), roll(bv + av, 15, "sum"))).alias("ms1_vol_imbal_15m"),
        ]
    else:
        exprs += [
            pl.lit(None, dtype=pl.Float64).alias("ms1_vol_imbal_1m"),
            pl.lit(None, dtype=pl.Float64).alias("ms1_vol_imbal_15m"),
        ]

    # Kyle's lambda over 60m with shared validity mask (|corr| <= 1)
    x_raw = _ratio(signed_tk, tk_base)
    y_raw = _ratio(r1_gf, prev_sigma)
    xy_ok = x_raw.is_not_null() & y_raw.is_not_null() & x_raw.is_finite() & y_raw.is_finite()
    x = pl.when(xy_ok).then(x_raw).otherwise(None)
    y = pl.when(xy_ok).then(y_raw).otherwise(None)
    m60 = lambda e: roll(e, 60, "mean")  # noqa: E731
    cov = m60(x * y) - m60(x) * m60(y)
    vx, vy = m60(x * x) - m60(x) ** 2, m60(y * y) - m60(y) ** 2
    exprs += [
        pl.when(full(60) & (vx > 0)).then(_ratio(cov, vx)).alias("ms1_impact_60"),
        pl.when(full(60) & (vx > 0) & (vy > 0)).then((cov / (vx * vy).sqrt()).clip(-1.0, 1.0)).alias("ms1_impact_corr_60"),
    ]

    # Canopy interbar features on 1m close
    if ib_cols:
        levels = [c for c in ib_cols if c.startswith(("super_smoother_", "decycler_")) and not c.startswith("decycler_osc_")]
        waves = [c for c in ib_cols if c.startswith(("decycler_osc_", "roofing_filter_"))]
        ss_cols = sorted([c for c in levels if c.startswith("super_smoother_")], key=lambda c: float(c.removeprefix("super_smoother_")))
        for c in levels:
            exprs.append(_ratio(pl.col(c) - ref, price_unit).alias(f"ib1_lvl_{c}"))
        if len(ss_cols) >= 2:
            fast = ss_cols[0]
            for slow in ss_cols[1:]:
                exprs.append(_ratio(pl.col(fast) - pl.col(slow), price_unit).alias(f"ib1_trend_{slow}"))
        for c in waves:
            exprs.append(_ratio(pl.col(c), price_unit).alias(f"ib1_wave_{c}"))
        for c in ("dominant_cycle_period", "even_better_sine_wave", "adaptive_bandpass", "adaptive_bandpass_lead", "hurst_coefficient"):
            if c in ib_cols:
                exprs.append(pl.col(c).alias(f"ib1_{c}"))

    return _clean_float_cols(df.select(exprs), cast_f32=True)


def _peer_1m_returns(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    """Compute causal clipped standardized 1m returns (r1, r5, r15, r60) for one peer."""
    m = load_m1_ohlc(symbol, months, root=root)
    if m.height == 0:
        return pl.DataFrame(schema={"close_ms": pl.Int64})
    d = m.select("close_ms", "close").sort("close_ms").with_columns(
        pl.col("close").log().alias("_lc"),
        (pl.col("close_ms") - pl.col("close_ms").shift(1)).alias("_dt"),
    )
    bars_sp = pl.col("_dt") / 60_000.0
    vpb = pl.when(bars_sp > 0).then(((pl.col("_lc") - pl.col("_lc").shift(1)) ** 2) / bars_sp).otherwise(None)
    d = d.with_columns(_ewm(vpb, 60, 60).sqrt().shift(1).alias("_sg"))
    lags = [_lagged_asof(d, "_lc", w * 60_000).alias(f"_l{w}") for w in (1, 5, 15, 60)]
    d = d.with_columns(*lags)
    short = PEER_SHORT_1M[symbol]
    exprs = [pl.col("close_ms")]
    for w in (1, 5, 15, 60):
        exprs.append(
            _ratio(pl.col("_lc") - pl.col(f"_l{w}"), pl.col("_sg") * math.sqrt(w)).clip(-5.0, 5.0).cast(pl.Float32).alias(f"_p_{short}_r{w}")
        )
    return _clean_float_cols(d.select(exprs), cast_f32=True)


def build_1m_peer_table(months: list[str], root: Path = ROOT, peers: list[str] = PEERS_1M) -> pl.DataFrame:
    """
    Build compact 1m cross-asset lead-lag table keyed by `close_ms` (strictly backward-aligned).
    """
    caches: dict[str, pl.DataFrame] = {}
    for p in peers:
        t = _peer_1m_returns(p, months, root=root)
        if t.height > 0:
            caches[p] = t
    if not caches:
        return pl.DataFrame(schema={"close_ms": pl.Int64})

    # Union timeline from core continuous peers (S&P and EURUSD cover nearly all active minutes)
    grid_parts = [caches[p].select("close_ms") for p in ("USA500IDXUSD", "EURUSD") if p in caches]
    if not grid_parts:
        grid_parts = [next(iter(caches.values())).select("close_ms")]
    base = pl.concat(grid_parts).unique().sort("close_ms")
    for p, tbl in caches.items():
        base = base.join_asof(tbl.sort("close_ms"), on="close_ms", strategy="backward", tolerance=180_000)

    have = set(base.columns)

    def g(name: str) -> pl.Expr:
        return pl.col(name) if name in have else pl.lit(None, dtype=pl.Float32)

    exprs = [
        pl.col("close_ms"),
        g("_p_sp_r1").alias("xm1_sp_r1"),
        g("_p_sp_r5").alias("xm1_sp_r5"),
        g("_p_sp_r15").alias("xm1_sp_r15"),
        g("_p_sp_r60").alias("xm1_sp_r60"),
        (g("_p_nq_r1") - g("_p_sp_r1")).alias("xm1_nq_minus_sp_r1"),
        (g("_p_nq_r5") - g("_p_sp_r5")).alias("xm1_nq_minus_sp_r5"),
        (g("_p_nq_r15") - g("_p_sp_r15")).alias("xm1_nq_minus_sp_r15"),
        (g("_p_dow_r5") - g("_p_sp_r5")).alias("xm1_dow_minus_sp_r5"),
        (g("_p_dow_r15") - g("_p_sp_r15")).alias("xm1_dow_minus_sp_r15"),
        (g("_p_dax_r5") - g("_p_sp_r5")).alias("xm1_dax_minus_sp_r5"),
        (g("_p_dax_r15") - g("_p_sp_r15")).alias("xm1_dax_minus_sp_r15"),
        g("_p_dxy_r1").alias("xm1_dxy_r1"),
        g("_p_dxy_r5").alias("xm1_dxy_r5"),
        g("_p_dxy_r15").alias("xm1_dxy_r15"),
        g("_p_dxy_r60").alias("xm1_dxy_r60"),
        (g("_p_eur_r5") - g("_p_dxy_r5")).alias("xm1_eur_minus_dxy_r5"),
        (g("_p_eur_r15") - g("_p_dxy_r15")).alias("xm1_eur_minus_dxy_r15"),
        (g("_p_jpy_r5") - g("_p_dxy_r5")).alias("xm1_jpy_minus_dxy_r5"),
        (g("_p_jpy_r15") - g("_p_dxy_r15")).alias("xm1_jpy_minus_dxy_r15"),
        g("_p_audjpy_r5").alias("xm1_audjpy_r5"),
        g("_p_audjpy_r15").alias("xm1_audjpy_r15"),
        g("_p_xau_r5").alias("xm1_xau_r5"),
        g("_p_xau_r15").alias("xm1_xau_r15"),
        (g("_p_cu_r60") - g("_p_xau_r60")).alias("xm1_cu_au_r60"),
        g("_p_wti_r15").alias("xm1_wti_r15"),
    ]
    return _clean_float_cols(base.select(exprs), cast_f32=True)


def load_daily_context_1m(root: Path = ROOT) -> dict[str, pl.DataFrame]:
    """Load conservative daily macro tables (`vix`, `real`, `epu`) for 1m backward joins."""
    d_base = load_daily_features(root=root)
    f12 = load_fred_group12(root=root)
    return {
        "vix": d_base["vix"].select("available_ms", "dy_vix_lvl", "dy_vix_chg5d").sort("available_ms"),
        "real": f12["real"].rename({"avail_ms": "available_ms"}).select("available_ms", "dy_real_y10_chg5d").sort("available_ms"),
        "epu": f12["epu"].rename({"avail_ms": "available_ms"}).select("available_ms", "dy_epu_z").sort("available_ms"),
    }


def attach_1m_context(
    df_sym: pl.DataFrame,
    symbol: str,
    peer_table: pl.DataFrame,
    cal_events: pl.DataFrame,
    daily_tables: dict[str, pl.DataFrame],
) -> pl.DataFrame:
    """Attach cross-asset 1m context, self-residuals, NY/London clocks, news proximity, and daily macro."""
    if df_sym.height == 0:
        return df_sym
    out = df_sym.sort("close_ms")
    if peer_table.height > 0:
        out = out.join_asof(peer_table.sort("close_ms"), on="close_ms", strategy="backward", tolerance=180_000)

    # Self-residual vs benchmark (strictly causal: uses st1_mom_{w} and peer xm1_* at <= close_ms)
    res_exprs = []
    for w in (1, 5, 15):
        m_self = pl.col(f"st1_mom_{w}")
        if symbol in ("USATECHIDXUSD", "USA30IDXUSD") and f"xm1_sp_r{w}" in out.columns:
            res_exprs.append((m_self - pl.col(f"xm1_sp_r{w}")).alias(f"xm1_resid_bench_r{w}"))
        elif symbol == "USA500IDXUSD" and f"xm1_nq_minus_sp_r{w}" in out.columns:
            if w in (5, 15) and f"xm1_dow_minus_sp_r{w}" in out.columns:
                res_exprs.append((-0.5 * (pl.col(f"xm1_nq_minus_sp_r{w}") + pl.col(f"xm1_dow_minus_sp_r{w}"))).alias(f"xm1_resid_bench_r{w}"))
            else:
                res_exprs.append((-pl.col(f"xm1_nq_minus_sp_r{w}")).alias(f"xm1_resid_bench_r{w}"))
        elif symbol == "EURUSD" and f"xm1_dxy_r{w}" in out.columns:
            res_exprs.append((m_self + pl.col(f"xm1_dxy_r{w}")).alias(f"xm1_resid_bench_r{w}"))
        elif symbol == "USDJPY" and f"xm1_dxy_r{w}" in out.columns:
            res_exprs.append((m_self - pl.col(f"xm1_dxy_r{w}")).alias(f"xm1_resid_bench_r{w}"))
        else:
            res_exprs.append(pl.lit(None, dtype=pl.Float32).alias(f"xm1_resid_bench_r{w}"))
    out = out.with_columns(*res_exprs)

    # Deterministic NY / London clocks
    cms = out["close_ms"].to_numpy().astype(np.int64)
    t_ny = pl.from_epoch(out["close_ms"], time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    hr = t_ny.dt.hour().to_numpy().astype(np.float64)
    mn = t_ny.dt.minute().to_numpy().astype(np.float64)
    hr_f = hr + mn / 60.0
    tod = hr * 60.0 + mn
    wd = t_ny.dt.weekday().to_numpy().astype(np.float64)
    t_ldn = pl.from_epoch(out["close_ms"], time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/London")
    ldn_tod = t_ldn.dt.hour().to_numpy().astype(np.float64) * 60.0 + t_ldn.dt.minute().to_numpy().astype(np.float64)

    # Scheduled macro news proximity (strictly scheduled == True, window_min == 0)
    sched = cal_events.filter((pl.col("window_min") == 0) & (pl.col("scheduled") == True)).sort("ts_ms")  # noqa: E712
    s_ts = np.unique(sched["ts_ms"].to_numpy().astype(np.int64))
    min_since = np.full(len(cms), np.nan, dtype=np.float64)
    min_to = np.full(len(cms), np.nan, dtype=np.float64)
    decay30 = np.zeros(len(cms), dtype=np.float64)
    if len(s_ts) > 0:
        ip = np.searchsorted(s_ts, cms, "right") - 1
        okp = ip >= 0
        ms_v = (cms[okp] - s_ts[ip[okp]]) / 60_000.0
        ms_c = np.clip(ms_v, 0.0, 240.0)
        min_since[okp] = ms_c
        decay30[okp] = np.where(ms_v <= 240.0, np.exp(-ms_v / 30.0), 0.0)

        inext = np.searchsorted(s_ts, cms, "left")
        okn = inext < len(s_ts)
        min_to[okn] = np.clip((s_ts[inext[okn]] - cms[okn]) / 60_000.0, 0.0, 240.0)

    out = out.with_columns(
        pl.Series("cal1_ny_sin", np.sin(2.0 * math.pi * hr_f / 24.0)),
        pl.Series("cal1_ny_cos", np.cos(2.0 * math.pi * hr_f / 24.0)),
        pl.Series("cal1_min_since_us_open", tod - 570.0),
        pl.Series("cal1_min_to_wmr", 960.0 - ldn_tod),
        pl.Series("cal1_min_to_ny_cut", 600.0 - tod),
        pl.Series("cal1_weekday", wd),
        pl.Series("cal1_is_us_open30", ((tod >= 570.0) & (tod < 600.0)).astype(np.float32)),
        pl.Series("cal1_is_ldn_ny_overlap", ((tod >= 480.0) & (tod < 690.0)).astype(np.float32)),
        pl.Series("cal1_min_since_news", min_since),
        pl.Series("cal1_min_to_news", min_to),
        pl.Series("cal1_news_decay_30m", decay30),
    )

    # Conservative daily macro backward joins (`available_ms <= close_ms`)
    for tbl in daily_tables.values():
        if tbl.height > 0:
            out = out.join_asof(tbl.sort("available_ms"), left_on="close_ms", right_on="available_ms", strategy="backward").drop("available_ms")

    return _clean_float_cols(out, cast_f32=True)


def feature_columns_1m(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS_1M and c.startswith(("st1_", "ib1_", "ms1_", "xm1_", "cal1_", "dy_"))]
