"""
Causal Multi-Day (`OV`, `H1d`, `H2d`, `H5d`) & Pure Major Macro (`Họ A`) dataset builder
for 2015-2019 exploration, with Canopy-style sequence tensors (`SEQ_LEN=20`, `11` channels)
and exact Dukascopy real-tick fills (`swap=0` futures-style AND `swap=CFD` conservative).

Holdout seal: refuses holdout months (`is_holdout_month`) and cuts rows at `exploration_end_ms()`.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.calendar import is_bad_day, ny_ms, skip_day
from goldenforest.events import commission_per_m
from goldenforest.event_window import _rolling_ac1, _rolling_er, _rolling_pct_rank
from goldenforest.factors import load_fred_group12
from goldenforest.features import months_between
from goldenforest.features_1m import load_m1_ohlc
from goldenforest.fill import Costs, Order, rollovers, simulate
from goldenforest.rates import foreign_rate_pct
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]

FX_G10: tuple[str, ...] = (
    "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY", "AUDJPY",
)
EQ_GLOBAL: tuple[str, ...] = (
    "USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR", "JPNIDXJPY", "AUSIDXAUD",
)
CMD_5: tuple[str, ...] = ("XAUUSD", "XAGUSD", "LIGHTCMDUSD", "BRENTCMDUSD", "COPPERCMDUSD")

DAILY_GROUPS: dict[str, tuple[str, ...]] = {
    "US_IDX": ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"),
    "FX": ("EURUSD", "USDJPY"),
    "XAUUSD": ("XAUUSD",),
    "FX_G10": FX_G10,
    "EQ_GLOBAL": EQ_GLOBAL,
    "CMD_5": CMD_5,
}
COT_MARKET_MAP: dict[str, str] = {
    "USA500IDXUSD": "es",
    "USATECHIDXUSD": "nq",
    "USA30IDXUSD": "ym",
    "DEUIDXEUR": "es",
    "GBRIDXGBP": "es",
    "EUSIDXEUR": "es",
    "JPNIDXJPY": "es",
    "AUSIDXAUD": "es",
    "EURUSD": "eur",
    "USDJPY": "jpy",
    "GBPUSD": "dxy",
    "AUDUSD": "dxy",
    "USDCAD": "dxy",
    "USDCHF": "dxy",
    "NZDUSD": "dxy",
    "EURJPY": "eur",
    "GBPJPY": "jpy",
    "AUDJPY": "jpy",
    "XAUUSD": "gold",
    "XAGUSD": "gold",
    "LIGHTCMDUSD": "wti",
    "BRENTCMDUSD": "wti",
    "COPPERCMDUSD": "wti",
}
TICK_SIZE: dict[str, float] = {
    "USA500IDXUSD": 0.001,
    "USATECHIDXUSD": 0.001,
    "USA30IDXUSD": 0.001,
    "EURUSD": 0.00001,
    "USDJPY": 0.001,
    "XAUUSD": 0.001,
}
XM_PEERS: tuple[str, ...] = (
    "USA500IDXUSD",
    "USATECHIDXUSD",
    "USA30IDXUSD",
    "DEUIDXEUR",
    "COPPERCMDUSD",
    "XAUUSD",
    "XAGUSD",
    "DXY",
    "LIGHTCMDUSD",
)
MAJOR_MACRO_EVENTS: frozenset[str] = frozenset({
    "fomc", "ecb", "ecb_presser", "nfp", "cpi", "pce", "gdp", "retail_sales", "ppi",
})
HORIZONS: tuple[str, ...] = ("OV", "H1d", "H2d", "H5d")
MACRO_HORIZONS: tuple[str, ...] = ("H1d", "H2d", "H5d")
SEQ_LEN = 20
CLIP_Z = 5.0

SEQ_CHANNELS: list[str] = [
    "seq_ret_1d",
    "seq_ov_ret",
    "seq_rth_ret",
    "seq_clv",
    "seq_range_sig",
    "seq_rv_ratio",
    "seq_up_var_share",
    "seq_tick_imbal",
    "seq_ticks_rel",
    "seq_sp_ret_1d",
    "seq_dxy_ret_1d",
]
DY_ST_COLS: list[str] = [
    "dy_st_mom_1d",
    "dy_st_mom_2d",
    "dy_st_mom_5d",
    "dy_st_mom_10d",
    "dy_st_mom_20d",
    "dy_st_mom_60d",
    "dy_st_range_pos_20d",
    "dy_st_range_pos_60d",
    "dy_st_dd_high_20d",
    "dy_st_up_low_20d",
    "dy_st_vol_ratio_5_20d",
    "dy_st_vol_ratio_20_60d",
    "dy_st_er_10d",
    "dy_st_ac1_20d",
]
REG_D_COLS: list[str] = [
    "reg_corr20d_sp_y10",
    "reg_vrp_vix_rv20",
    "reg_vxn_vix_ratio",
    "reg_vix_pct252",
    "reg_vix_chg5d",
    "reg_cot_net_z52w",
    "reg_cot_net_chg4w",
    "reg_y10_y2_slope_z252",
    "reg_epu_z",
    "reg_real_y10_chg5d",
    "reg_finstress_chg4w",
]
XM_D_COLS: list[str] = [
    "xm_d_nq_minus_dow_5d",
    "xm_d_dax_minus_sp_5d",
    "xm_d_cu_au_5d",
    "xm_d_au_ag_5d",
    "xm_d_dxy_5d",
    "xm_d_wti_5d",
]
CAL_D_COLS: list[str] = [
    "cal_d_dow_sin",
    "cal_d_dow_cos",
    "cal_d_is_friday",
    "cal_d_tom",
    "cal_d_had_major_macro_today",
    "cal_d_has_major_macro_next1d",
]
DAILY_TAB_COLS: list[str] = DY_ST_COLS + REG_D_COLS + XM_D_COLS + CAL_D_COLS
MACRO_EV_COLS: list[str] = ["ev_ret_5m_z", "ev_abs_5m_z", "ev_retrace_5m"]
MACRO_TYPE_NAMES: tuple[str, ...] = ("fomc", "ecb", "ecb_presser", "nfp", "cpi", "pce", "gdp", "retail_sales", "ppi")
MACRO_TYPE_COLS: list[str] = [f"ev_is_{e}" for e in MACRO_TYPE_NAMES]


def is_fx_pair(symbol: str) -> bool:
    """Currency pairs only: metals (XAU, XAG) and crypto also have six letters but pay the index/metal rates."""
    return len(symbol) == 6 and symbol.isalpha() and not symbol.startswith(("XAU", "XAG", "BTC", "ETH"))


def _comm_per_m(symbol: str) -> float:
    return 25.0 if is_fx_pair(symbol) else 37.5


def _market_kind(symbol: str) -> str:
    if symbol in EQ_GLOBAL or symbol in DAILY_GROUPS["US_IDX"]:
        return "index"
    return "fx"


def _next_valid_day(d: datetime.date, mkt: str) -> datetime.date:
    x = d + datetime.timedelta(days=1)
    while skip_day(x, mkt):
        x += datetime.timedelta(days=1)
    return x


def _next_month_str(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"


def _clean_finite(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    exprs = []
    for c in cols:
        if c in df.columns:
            exprs.append(pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None).alias(c))
    return df.with_columns(exprs) if exprs else df


def _load_major_macro_events(root: Path = ROOT) -> pl.DataFrame:
    p = root / "research" / "calendar" / "events.csv"
    if not p.exists():
        return pl.DataFrame(schema={"event": pl.String, "ts_ms": pl.Int64, "ny_date": pl.Date})
    lim = exploration_end_ms()
    ev = pl.read_csv(p).filter(
        (pl.col("scheduled") == True)  # noqa: E712
        & (pl.col("window_min") == 0)
        & (pl.col("event").is_in(list(MAJOR_MACRO_EVENTS)))
        & (pl.col("ts_ms") < lim)
    )
    t_ny = pl.from_epoch("ts_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return ev.select(
        pl.col("event").cast(pl.String),
        pl.col("ts_ms").cast(pl.Int64),
        t_ny.dt.date().alias("ny_date"),
    ).sort("ts_ms")


def build_daily_bars_from_m1(symbol: str, m1: pl.DataFrame) -> pl.DataFrame:
    """
    Aggregate 1m mid OHLC into strictly causal NY trading-day bars ending at `15:55 NY`.
    Every bar with `close_ms` in `(prev_day 15:55 NY, day 15:55 NY]` belongs to `day`
    so `dec_ms = ny_ms(day, 15, 55)` sees ZERO bars after `15:55 NY`.
    """
    if m1.height == 0:
        return pl.DataFrame()
    mkt = _market_kind(symbol)
    lim = exploration_end_ms()
    d = m1.filter(pl.col("close_ms") <= lim).sort("close_ms")
    if d.height == 0:
        return pl.DataFrame()

    t_ny = pl.from_epoch("close_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    d = d.with_columns(
        t_ny.dt.date().alias("_ny_d"),
        (t_ny.dt.hour().cast(pl.Int32) * 60 + t_ny.dt.minute().cast(pl.Int32)).alias("_ny_min"),
        (pl.col("close_ms") // 300_000).alias("_b5"),
    )

    # Map each unique (_ny_d, is_after_1555) to its causal trade_date
    u_dates = sorted(set(d["_ny_d"].to_list()))
    td_cur: dict[datetime.date, datetime.date] = {}
    td_nxt: dict[datetime.date, datetime.date] = {}
    for dt in u_dates:
        td_cur[dt] = dt if not skip_day(dt, mkt) else _next_valid_day(dt, mkt)
        td_nxt[dt] = _next_valid_day(dt, mkt)

    ny_d_list = d["_ny_d"].to_list()
    ny_min_arr = d["_ny_min"].to_numpy()
    trade_dates = [
        td_nxt[ny_d_list[i]] if ny_min_arr[i] > 955 else td_cur[ny_d_list[i]]
        for i in range(len(ny_d_list))
    ]
    d = d.with_columns(
        pl.Series("ny_date", trade_dates, dtype=pl.Date),
        (pl.col("close") / pl.col("open")).log().alias("_r1"),
        (pl.col("close") - pl.col("open")).sign().fill_null(0.0).alias("_sgn1"),
        pl.col("ticks").fill_null(0.0).alias("_tk1"),
    ).with_columns(
        pl.when(pl.col("_r1").is_finite()).then(pl.col("_r1") ** 2).otherwise(0.0).alias("_r1_sq"),
        pl.when(pl.col("_r1").is_finite() & (pl.col("_r1") > 0)).then(pl.col("_r1") ** 2).otherwise(0.0).alias("_r1_sq_pos"),
        (pl.col("_sgn1") * pl.col("_tk1")).alias("_imbal_num"),
    )

    # 5m intraday realized vol strictly within each trade_date
    b5_rv = (
        d.group_by(["ny_date", "_b5"])
        .agg(pl.col("close").last().alias("c5"))
        .sort(["ny_date", "_b5"])
        .with_columns(
            (pl.col("c5").log() - pl.col("c5").log().shift(1)).over("ny_date").alias("r5")
        )
        .group_by("ny_date")
        .agg(
            pl.col("r5").pow(2).sum().sqrt().alias("rv_5m"),
        )
    )

    # RTH 09:30 open on ny_date itself
    rth_op = (
        d.filter((pl.col("_ny_d") == pl.col("ny_date")) & (pl.col("_ny_min") >= 570) & (pl.col("_ny_min") <= 955))
        .sort("close_ms")
        .group_by("ny_date")
        .agg(pl.col("open").first().alias("open_0930"))
    )

    # Spread near 15:00..15:55 NY
    spr_late = (
        d.filter((pl.col("_ny_d") == pl.col("ny_date")) & (pl.col("_ny_min") >= 900) & (pl.col("_ny_min") <= 955))
        .group_by("ny_date")
        .agg(pl.col("spr").median().alias("_spr_late"))
    )

    daily = (
        d.sort("close_ms")
        .group_by("ny_date")
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("spr").last().alias("_spr_last"),
            pl.col("_tk1").sum().alias("ticks"),
            pl.col("_imbal_num").sum().alias("_imbal_num"),
            pl.col("_r1_sq").sum().alias("_r1_sq"),
            pl.col("_r1_sq_pos").sum().alias("_r1_sq_pos"),
        )
        .join(b5_rv, on="ny_date", how="left")
        .join(rth_op, on="ny_date", how="left")
        .join(spr_late, on="ny_date", how="left")
        .sort("ny_date")
    )

    # Keep only valid non-skip, non-bad trading days
    valid_mask = [
        (not skip_day(x, mkt)) and (not is_bad_day(symbol, x))
        for x in daily["ny_date"].to_list()
    ]
    daily = daily.filter(pl.Series(valid_mask)).sort("ny_date")
    if daily.height == 0:
        return daily

    dec_ms_list = [ny_ms(x, 15, 55) for x in daily["ny_date"].to_list()]
    daily = daily.with_columns(
        pl.Series("dec_ms", dec_ms_list, dtype=pl.Int64),
        pl.col("ny_date").dt.year().cast(pl.Int32).alias("year"),
        pl.coalesce("_spr_late", "_spr_last").alias("spr"),
        pl.coalesce("open_0930", "open").alias("_o0930"),
        pl.col("close").shift(1).alias("_prev_c"),
    ).with_columns(
        (pl.col("close") / pl.col("_prev_c")).log().alias("r_1d"),
        (pl.col("_o0930") / pl.col("_prev_c")).log().alias("ov_ret"),
        (pl.col("close") / pl.col("_o0930")).log().alias("rth_ret"),
        pl.when(pl.col("_r1_sq") > 0).then(pl.col("_r1_sq_pos") / pl.col("_r1_sq")).otherwise(None).alias("seq_up_var_share"),
        pl.when(pl.col("ticks") > 0).then(pl.col("_imbal_num") / pl.col("ticks")).otherwise(None).alias("seq_tick_imbal"),
        pl.when((pl.col("high") - pl.col("low")) > 0)
        .then((2.0 * pl.col("close") - pl.col("high") - pl.col("low")) / (pl.col("high") - pl.col("low")))
        .otherwise(0.0)
        .alias("seq_clv"),
    ).with_columns(
        (pl.col("r_1d") ** 2).ewm_mean(span=20, adjust=False, min_samples=15).sqrt().alias("sigma_1d"),
        (pl.col("ov_ret") ** 2).ewm_mean(span=20, adjust=False, min_samples=15).sqrt().alias("_sig_ov_raw"),
        (pl.col("r_1d") ** 2).ewm_mean(span=5, adjust=False, min_samples=4).sqrt().alias("_sig_5d"),
        (pl.col("r_1d") ** 2).ewm_mean(span=60, adjust=False, min_samples=30).sqrt().alias("_sig_60d"),
        pl.col("ticks").ewm_mean(span=20, adjust=False, min_samples=10).alias("_base_ticks_20d"),
    ).with_columns(
        pl.coalesce("_sig_ov_raw", pl.col("sigma_1d") * 0.65).alias("sigma_ov"),
        pl.when(pl.col("sigma_1d") > 0).then((pl.col("r_1d") / pl.col("sigma_1d")).clip(-CLIP_Z, CLIP_Z)).otherwise(None).alias("seq_ret_1d"),
        pl.when(pl.col("sigma_1d") > 0).then((pl.col("ov_ret") / pl.col("sigma_1d")).clip(-CLIP_Z, CLIP_Z)).otherwise(None).alias("seq_ov_ret"),
        pl.when(pl.col("sigma_1d") > 0).then((pl.col("rth_ret") / pl.col("sigma_1d")).clip(-CLIP_Z, CLIP_Z)).otherwise(None).alias("seq_rth_ret"),
        pl.when((pl.col("sigma_1d") > 0) & (pl.col("low") > 0))
        .then(((pl.col("high") / pl.col("low")).log() / pl.col("sigma_1d")).clip(0.0, 8.0))
        .otherwise(None)
        .alias("seq_range_sig"),
        pl.when((pl.col("sigma_1d") > 0) & (pl.col("rv_5m") > 0))
        .then((pl.col("rv_5m") / pl.col("sigma_1d")).log().clip(-CLIP_Z, CLIP_Z))
        .otherwise(None)
        .alias("seq_rv_ratio"),
        pl.when((pl.col("ticks") > 0) & (pl.col("_base_ticks_20d") > 0))
        .then((pl.col("ticks") / pl.col("_base_ticks_20d")).log().clip(-CLIP_Z, CLIP_Z))
        .otherwise(None)
        .alias("seq_ticks_rel"),
    )

    # Compact dy_st_* tabular state (14 cols)
    cl = daily["close"].to_numpy().astype(np.float64)
    lc = np.where(cl > 0, np.log(cl), np.nan)
    r1 = daily["r_1d"].to_numpy().astype(np.float64)
    er10 = _rolling_er(lc, 10)
    ac20 = _rolling_ac1(r1, 20)
    daily = daily.with_columns(
        pl.Series("dy_st_er_10d", er10),
        pl.Series("dy_st_ac1_20d", ac20),
        pl.col("high").rolling_max(20, min_samples=10).alias("_hi20"),
        pl.col("low").rolling_min(20, min_samples=10).alias("_lo20"),
        pl.col("high").rolling_max(60, min_samples=25).alias("_hi60"),
        pl.col("low").rolling_min(60, min_samples=25).alias("_lo60"),
    ).with_columns(
        *[
            pl.when((pl.col("sigma_1d") > 0) & (pl.col("close").shift(k) > 0))
            .then(((pl.col("close") / pl.col("close").shift(k)).log() / (pl.col("sigma_1d") * math.sqrt(k))).clip(-CLIP_Z, CLIP_Z))
            .otherwise(None)
            .alias(f"dy_st_mom_{k}d")
            for k in (1, 2, 5, 10, 20, 60)
        ],
        pl.when((pl.col("_hi20") - pl.col("_lo20")) > 0)
        .then((pl.col("close") - pl.col("_lo20")) / (pl.col("_hi20") - pl.col("_lo20")))
        .otherwise(None)
        .alias("dy_st_range_pos_20d"),
        pl.when((pl.col("_hi60") - pl.col("_lo60")) > 0)
        .then((pl.col("close") - pl.col("_lo60")) / (pl.col("_hi60") - pl.col("_lo60")))
        .otherwise(None)
        .alias("dy_st_range_pos_60d"),
        pl.when((pl.col("sigma_1d") > 0) & (pl.col("_hi20") > 0))
        .then(((pl.col("_hi20") / pl.col("close")).log() / (pl.col("sigma_1d") * math.sqrt(20.0))).clip(0.0, CLIP_Z))
        .otherwise(None)
        .alias("dy_st_dd_high_20d"),
        pl.when((pl.col("sigma_1d") > 0) & (pl.col("_lo20") > 0))
        .then(((pl.col("close") / pl.col("_lo20")).log() / (pl.col("sigma_1d") * math.sqrt(20.0))).clip(0.0, CLIP_Z))
        .otherwise(None)
        .alias("dy_st_up_low_20d"),
        pl.when(pl.col("sigma_1d") > 0)
        .then((pl.col("_sig_5d") / pl.col("sigma_1d")).log().clip(-CLIP_Z, CLIP_Z))
        .otherwise(None)
        .alias("dy_st_vol_ratio_5_20d"),
        pl.when(pl.col("_sig_60d") > 0)
        .then((pl.col("sigma_1d") / pl.col("_sig_60d")).log().clip(-CLIP_Z, CLIP_Z))
        .otherwise(None)
        .alias("dy_st_vol_ratio_20_60d"),
    )

    drop_tmp = [
        "_spr_late", "_spr_last", "_o0930", "_prev_c", "_imbal_num", "_r1_sq", "_r1_sq_pos",
        "_sig_ov_raw", "_sig_5d", "_sig_60d", "_base_ticks_20d", "_hi20", "_lo20", "_hi60", "_lo60",
    ]
    return daily.drop([c for c in drop_tmp if c in daily.columns]).filter(pl.col("dec_ms") <= lim)


def build_daily_bars(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    m1 = load_m1_ohlc(symbol, months, root=root)
    return build_daily_bars_from_m1(symbol, m1)


def build_daily_regime_tables(
    symbol: str,
    sp_daily: pl.DataFrame,
    vix_df: pl.DataFrame,
    vxn_df: pl.DataFrame,
    tr_df: pl.DataFrame,
    cot_df: pl.DataFrame,
    fred_dict: dict[str, pl.DataFrame],
) -> dict[str, pl.DataFrame]:
    """Strictly causal daily/weekly regime tables stamped with `avail_ms` (0 raw macro levels)."""
    lim = exploration_end_ms()
    sp = (
        sp_daily.sort("ny_date")
        .select("ny_date", pl.col("close").alias("sp_close"), "r_1d")
        .with_columns(
            pl.col("ny_date").map_elements(lambda x: ny_ms(x, 16, 0), return_dtype=pl.Int64).alias("sp_day_close_ms"),
            (pl.col("r_1d").rolling_std(20, min_samples=15) * math.sqrt(252.0)).alias("sp_rv20_ann"),
        )
    )

    tr = tr_df.sort("date").with_columns(
        (pl.col("y10") - pl.col("y10").shift(1)).alias("dy10"),
        (pl.col("y10") - pl.col("y2")).alias("_slope"),
    ).with_columns(
        ((pl.col("_slope") - pl.col("_slope").rolling_mean(252, min_samples=120)) / pl.col("_slope").rolling_std(252, min_samples=120))
        .clip(-CLIP_Z, CLIP_Z)
        .alias("reg_y10_y2_slope_z252"),
        pl.col("available_ms").cast(pl.Int64).alias("avail_ms"),
    )
    t_slope = tr.filter(pl.col("avail_ms") < lim).select("avail_ms", "reg_y10_y2_slope_z252").sort("avail_ms")

    sp_tr = sp.join(tr.select(pl.col("date").alias("ny_date"), "dy10", pl.col("avail_ms").alias("y10_avail_ms")), on="ny_date", how="inner").sort("ny_date")
    sr = sp_tr["r_1d"].to_numpy().astype(np.float64)
    dy = sp_tr["dy10"].to_numpy().astype(np.float64)
    corr = np.full(len(sr), np.nan, dtype=np.float64)
    for i in range(19, len(sr)):
        xs, ys = sr[i - 19 : i + 1], dy[i - 19 : i + 1]
        ok = np.isfinite(xs) & np.isfinite(ys)
        if ok.sum() >= 15:
            x, y = xs[ok], ys[ok]
            sdx, sdy = x.std(), y.std()
            if sdx > 0 and sdy > 0:
                corr[i] = float(np.corrcoef(x, y)[0, 1])
    t_corr = (
        sp_tr.with_columns(
            pl.max_horizontal("sp_day_close_ms", "y10_avail_ms").alias("avail_ms"),
            pl.Series("reg_corr20d_sp_y10", corr),
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_corr20d_sp_y10")
        .sort("avail_ms")
    )

    vx = vix_df.sort("date").select(
        pl.col("date").alias("ny_date"),
        pl.col("close").cast(pl.Float64).alias("vix_c"),
        pl.col("available_ms").cast(pl.Int64).alias("vix_avail_ms"),
    ).with_columns(
        pl.when((pl.col("vix_c") > 0) & (pl.col("vix_c").shift(5) > 0))
        .then((pl.col("vix_c") / pl.col("vix_c").shift(5)).log().clip(-2.0, 2.0))
        .otherwise(None)
        .alias("reg_vix_chg5d"),
    )
    vx_pct = _rolling_pct_rank(vx["vix_c"].to_numpy().astype(np.float64), window=252, min_samples=120)
    t_vix = (
        vx.with_columns(pl.col("vix_avail_ms").alias("avail_ms"), pl.Series("reg_vix_pct252", vx_pct))
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_vix_pct252", "reg_vix_chg5d")
        .sort("avail_ms")
    )
    t_vrp = (
        sp.join(vx.select("ny_date", "vix_c", "vix_avail_ms"), on="ny_date", how="inner")
        .sort("ny_date")
        .with_columns(
            pl.max_horizontal("sp_day_close_ms", "vix_avail_ms").alias("avail_ms"),
            pl.when((pl.col("vix_c") > 0) & (pl.col("sp_rv20_ann") > 0))
            .then((pl.col("vix_c") / (pl.col("sp_rv20_ann") * 100.0)).log().clip(-2.5, 2.5))
            .otherwise(None)
            .alias("reg_vrp_vix_rv20"),
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_vrp_vix_rv20")
        .sort("avail_ms")
    )
    vxn = vxn_df.sort("date").select(
        pl.col("date").alias("ny_date"),
        pl.col("close").cast(pl.Float64).alias("vxn_c"),
        pl.col("available_ms").cast(pl.Int64).alias("vxn_avail_ms"),
    )
    t_vxn = (
        vx.select("ny_date", "vix_c", "vix_avail_ms")
        .join(vxn, on="ny_date", how="inner")
        .sort("ny_date")
        .with_columns(
            pl.max_horizontal("vix_avail_ms", "vxn_avail_ms").alias("avail_ms"),
            pl.when((pl.col("vxn_c") > 0) & (pl.col("vix_c") > 0))
            .then((pl.col("vxn_c") / pl.col("vix_c")).log().clip(-1.0, 1.5))
            .otherwise(None)
            .alias("reg_vxn_vix_ratio"),
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_vxn_vix_ratio")
        .sort("avail_ms")
    )

    mkt = COT_MARKET_MAP.get(symbol, "es")
    t_cot = (
        cot_df.filter(pl.col("market") == mkt)
        .sort("date")
        .with_columns(
            pl.when(pl.col("oi") > 0)
            .then((pl.col("nc_long") - pl.col("nc_short")).cast(pl.Float64) / pl.col("oi").cast(pl.Float64))
            .otherwise(None)
            .alias("_net"),
            pl.col("available_ms").cast(pl.Int64).alias("avail_ms"),
        )
        .with_columns(
            pl.col("_net").rolling_mean(52, min_samples=26).alias("_mu"),
            pl.col("_net").rolling_std(52, min_samples=26).alias("_sd"),
            (pl.col("_net") - pl.col("_net").shift(4)).alias("_d4"),
        )
        .with_columns(
            pl.when(pl.col("_sd") > 0).then(((pl.col("_net") - pl.col("_mu")) / pl.col("_sd")).clip(-CLIP_Z, CLIP_Z)).otherwise(None).alias("reg_cot_net_z52w"),
            pl.when(pl.col("_sd") > 0).then((pl.col("_d4") / pl.col("_sd")).clip(-CLIP_Z, CLIP_Z)).otherwise(None).alias("reg_cot_net_chg4w"),
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_cot_net_z52w", "reg_cot_net_chg4w")
        .sort("avail_ms")
    )

    t_epu = fred_dict["epu"].rename({"dy_epu_z": "reg_epu_z"}).filter(pl.col("avail_ms") < lim).sort("avail_ms")
    t_real = fred_dict["real"].rename({"dy_real_y10_chg5d": "reg_real_y10_chg5d"}).filter(pl.col("avail_ms") < lim).sort("avail_ms")
    nf = fred_dict["nfci"].select("avail_ms", "_nfci_c").sort("avail_ms")
    st = fred_dict["stlf"].select("avail_ms", "_stlf_c").sort("avail_ms")
    t_fin = (
        pl.concat([nf.select("avail_ms"), st.select("avail_ms")])
        .unique()
        .sort("avail_ms")
        .join_asof(nf, on="avail_ms", strategy="backward")
        .join_asof(st, on="avail_ms", strategy="backward")
        .with_columns(pl.mean_horizontal("_nfci_c", "_stlf_c").alias("reg_finstress_chg4w"))
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_finstress_chg4w")
        .sort("avail_ms")
    )
    return {"corr": t_corr, "vix": t_vix, "vrp": t_vrp, "vxn": t_vxn, "slope": t_slope, "cot": t_cot, "epu": t_epu, "real": t_real, "fin": t_fin}


def attach_daily_regime_and_xm(
    daily: pl.DataFrame,
    reg_tables: dict[str, pl.DataFrame],
    peer_daily: dict[str, pl.DataFrame],
    macro_events: pl.DataFrame,
    mkt: str,
) -> pl.DataFrame:
    out = daily.sort("dec_ms")
    for tbl in reg_tables.values():
        if tbl.height > 0:
            out = out.join_asof(tbl, left_on="dec_ms", right_on="avail_ms", strategy="backward").drop("avail_ms")
        else:
            for c in tbl.columns:
                if c != "avail_ms":
                    out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))

    # Cross-market z5d + seq_sp_ret_1d / seq_dxy_ret_1d strictly backward on dec_ms
    short = {
        "USA500IDXUSD": "sp",
        "USATECHIDXUSD": "nq",
        "USA30IDXUSD": "dow",
        "DEUIDXEUR": "dax",
        "COPPERCMDUSD": "cu",
        "XAUUSD": "au",
        "XAGUSD": "ag",
        "DXY": "dxy",
        "LIGHTCMDUSD": "wti",
    }
    for sym, pref in short.items():
        pt = peer_daily.get(sym)
        if pt is not None and pt.height > 0:
            zt = (
                pt.sort("dec_ms")
                .with_columns(
                    pl.when((pl.col("sigma_1d") > 0) & (pl.col("close").shift(5) > 0))
                    .then(((pl.col("close") / pl.col("close").shift(5)).log() / (pl.col("sigma_1d") * math.sqrt(5.0))).clip(-CLIP_Z, CLIP_Z))
                    .otherwise(None)
                    .alias(f"_{pref}_z5"),
                    pl.when(pl.col("sigma_1d") > 0)
                    .then((pl.col("r_1d") / pl.col("sigma_1d")).clip(-CLIP_Z, CLIP_Z))
                    .otherwise(None)
                    .alias(f"_{pref}_z1"),
                )
                .select("dec_ms", f"_{pref}_z5", f"_{pref}_z1")
                .sort("dec_ms")
            )
            out = out.join_asof(zt, on="dec_ms", strategy="backward", tolerance=5 * 86_400_000)
        else:
            out = out.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(f"_{pref}_z5"),
                pl.lit(None, dtype=pl.Float64).alias(f"_{pref}_z1"),
            )

    out = out.with_columns(
        (pl.col("_nq_z5") - pl.col("_dow_z5")).clip(-CLIP_Z, CLIP_Z).alias("xm_d_nq_minus_dow_5d"),
        (pl.col("_dax_z5") - pl.col("_sp_z5")).clip(-CLIP_Z, CLIP_Z).alias("xm_d_dax_minus_sp_5d"),
        (pl.col("_cu_z5") - pl.col("_au_z5")).clip(-CLIP_Z, CLIP_Z).alias("xm_d_cu_au_5d"),
        (pl.col("_au_z5") - pl.col("_ag_z5")).clip(-CLIP_Z, CLIP_Z).alias("xm_d_au_ag_5d"),
        pl.col("_dxy_z5").alias("xm_d_dxy_5d"),
        pl.col("_wti_z5").alias("xm_d_wti_5d"),
        pl.col("_sp_z1").alias("seq_sp_ret_1d"),
        pl.col("_dxy_z1").alias("seq_dxy_ret_1d"),
    ).drop([f"_{p}_{k}" for p in short.values() for k in ("z5", "z1")])

    # Deterministic calendar cols
    macro_dates = set(macro_events["ny_date"].to_list()) if macro_events.height > 0 else set()
    ny_dates = out["ny_date"].to_list()
    dow_sin = np.zeros(len(ny_dates), dtype=np.float64)
    dow_cos = np.zeros(len(ny_dates), dtype=np.float64)
    is_fri = np.zeros(len(ny_dates), dtype=np.float64)
    tom = np.zeros(len(ny_dates), dtype=np.float64)
    had_mac = np.zeros(len(ny_dates), dtype=np.float64)
    nxt_mac = np.zeros(len(ny_dates), dtype=np.float64)
    for i, d in enumerate(ny_dates):
        wd = d.weekday()
        ang = 2.0 * math.pi * wd / 5.0
        dow_sin[i] = math.sin(ang)
        dow_cos[i] = math.cos(ang)
        is_fri[i] = 1.0 if wd == 4 else 0.0
        tom[i] = 1.0 if (d.day <= 3 or d.day >= 28) else 0.0
        had_mac[i] = 1.0 if d in macro_dates else 0.0
        nd = _next_valid_day(d, mkt)
        nxt_mac[i] = 1.0 if nd in macro_dates else 0.0

    return out.with_columns(
        pl.Series("cal_d_dow_sin", dow_sin),
        pl.Series("cal_d_dow_cos", dow_cos),
        pl.Series("cal_d_is_friday", is_fri),
        pl.Series("cal_d_tom", tom),
        pl.Series("cal_d_had_major_macro_today", had_mac),
        pl.Series("cal_d_has_major_macro_next1d", nxt_mac),
    )


def build_sequence_tensor(
    df: pl.DataFrame,
    seq_cols: list[str] = SEQ_CHANNELS,
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build strictly causal `(N, seq_len, C)` sequence tensor and `(N, seq_len, 1)` missing_mask
    aligned to the exact row order of `df`, NEVER mixing symbols or peeking past a row's own `dec_ms`.
    """
    n = df.height
    c = len(seq_cols)
    X_seq = np.full((n, seq_len, c), np.nan, dtype=np.float32)
    miss = np.ones((n, seq_len, 1), dtype=np.float32)
    if n == 0:
        return X_seq, miss
    work = df.with_row_index("_orig_idx").select("_orig_idx", "symbol", "dec_ms", *seq_cols)
    for _, grp in work.group_by("symbol", maintain_order=False):
        g = grp.sort("dec_ms")
        oi = g["_orig_idx"].to_numpy()
        vals = g.select(seq_cols).to_numpy().astype(np.float32)
        m = len(oi)
        for k in range(m):
            lo = max(0, k - seq_len + 1)
            seg = vals[lo : k + 1]
            L = seg.shape[0]
            r = int(oi[k])
            X_seq[r, seq_len - L :, :] = seg
            miss[r, seq_len - L :, 0] = 0.0
    return X_seq, miss


def _swap_cost_frac(symbol: str, side: int, n_nights: int, y3m_pct: float, swap_mult: float = 1.0, r_foreign_pct: float = 0.0) -> float:
    """
    Conservative overnight CFD swap fraction of notional (positive = cost paid, negative = carry received).
    USD pairs earn or pay the rate differential less a 1.5%/yr markup. Pass `r_foreign_pct` (goldenforest.rates.foreign_rate_pct);
    the 0.0 default is only right when the foreign rate is about zero.
    """
    if n_nights <= 0 or swap_mult == 0.0:
        return 0.0
    rf = max(y3m_pct, 0.0) / 100.0
    df = rf - r_foreign_pct / 100.0  # USD minus foreign
    if symbol in EQ_GLOBAL or symbol in DAILY_GROUPS["US_IDX"]:
        base = (n_nights * (rf + 0.025) / 360.0) if side > 0 else (n_nights * max(0.025 - rf, 0.0) / 360.0)
    elif symbol in CMD_5:
        base = n_nights * ((rf + 0.025) if side > 0 else 0.020) / 360.0
    elif symbol in ("EURUSD", "GBPUSD", "AUDUSD", "NZDUSD"):
        base = (n_nights * (df + 0.015) / 360.0) if side > 0 else (-n_nights * (df - 0.015) / 360.0)
    elif symbol in ("USDJPY", "USDCAD", "USDCHF"):
        base = (-n_nights * (df - 0.015) / 360.0) if side > 0 else (n_nights * (df + 0.015) / 360.0)
    elif symbol in ("EURJPY", "GBPJPY", "AUDJPY"):
        base = n_nights * 0.015 / 360.0
    else:
        base = n_nights * 0.025 / 360.0
    return float(swap_mult * base)


def attach_m1_bidask_labels(
    df: pl.DataFrame,
    horizons: tuple[str, ...] = ("H1d", "H2d", "H5d"),
    root: Path = ROOT,
    is_macro: bool = False,
) -> pl.DataFrame:
    """
    Strictly causal M1 bid/ask market fill labeler for expanded symbols without full tick parquet.
    Prefers `data/derived/m1_ticks/{sym}/{ym}.parquet` else `data/dukascopy_m1/{sym}/{ym}.parquet`
    (`bid_vol > 0 & ask_vol > 0`), with 14-day next-month spill-over.
    Entry: first 1m bar with `ts_ms >= dec_ms` (`<= dec_ms + 300_000`), Long@ask_open, Short@bid_open.
    Exit:  first 1m bar with `ts_ms >= ex_ms`  (`<= ex_ms + 3_600_000`), Long@bid_open, Short@ask_open.
    Computes `noswap` (0x), `cfd` (1x), and `cfd2` (2x) net returns in R units.
    """
    if df.height == 0:
        return df
    lim = exploration_end_ms()
    if int(df["dec_ms"].max()) > lim:
        raise PermissionError("refused: df reaches the holdout")

    tr_path = root / "data" / "daily" / "treasury.parquet"
    if tr_path.exists():
        tr = pl.read_parquet(tr_path).sort("available_ms").select(
            pl.col("available_ms").cast(pl.Int64).alias("_tav"),
            pl.col("y3m").cast(pl.Float64).alias("_y3m"),
        ).filter(pl.col("_tav") <= lim)
        work = df.with_row_index("_rid").sort("dec_ms").join_asof(tr, left_on="dec_ms", right_on="_tav", strategy="backward").drop("_tav")
    else:
        work = df.with_row_index("_rid").with_columns(pl.lit(1.0).alias("_y3m"))

    work = work.with_columns(pl.from_epoch("dec_ms", time_unit="ms").dt.strftime("%Y-%m").alias("_ym"))
    n = work.height
    out_cols: dict[str, np.ndarray] = {}
    for H in horizons:
        for tag in ("noswap", "cfd", "cfd2"):
            out_cols[f"r_long_{tag}_{H}"] = np.full(n, np.nan, dtype=np.float64)
            out_cols[f"r_short_{tag}_{H}"] = np.full(n, np.nan, dtype=np.float64)
            if is_macro:
                out_cols[f"r_al_{tag}_{H}"] = np.full(n, np.nan, dtype=np.float64)
                out_cols[f"r_fade_{tag}_{H}"] = np.full(n, np.nan, dtype=np.float64)
        out_cols[f"exit_ms_{H}"] = np.full(n, -1, dtype=np.int64)
        out_cols[f"n_nights_{H}"] = np.zeros(n, dtype=np.int16)
        out_cols[f"crosses_wknd_{H}"] = np.zeros(n, dtype=np.int8)
        out_cols[f"no_data_{H}"] = np.zeros(n, dtype=np.int8)

    def _adv(d: datetime.date, k: int, mkt: str) -> datetime.date:
        cur = d
        for _ in range(k):
            cur = _next_valid_day(cur, mkt)
        return cur

    def _load_m1_raw(sym: str, ym: str) -> pl.DataFrame | None:
        ft = root / "data" / "derived" / "m1_ticks" / sym / f"{ym}.parquet"
        fb = root / "data" / "dukascopy_m1" / sym / f"{ym}.parquet"
        cols = ["ts_ms", "bid_open", "ask_open"]
        if ft.exists():
            return pl.read_parquet(ft, columns=cols).with_columns(
                pl.col("ts_ms").cast(pl.Int64),
                pl.col("bid_open").cast(pl.Float64),
                pl.col("ask_open").cast(pl.Float64),
            )
        if fb.exists():
            return (
                pl.read_parquet(fb, columns=[*cols, "bid_vol", "ask_vol"])
                .filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
                .select(
                    pl.col("ts_ms").cast(pl.Int64),
                    pl.col("bid_open").cast(pl.Float64),
                    pl.col("ask_open").cast(pl.Float64),
                )
            )
        return None

    for (sym, ym), grp in work.group_by(["symbol", "_ym"], maintain_order=False):
        if is_holdout_month(ym):
            raise PermissionError(f"refused: month {ym} is in holdout")
        m_cur = _load_m1_raw(sym, ym)
        if m_cur is None or m_cur.height == 0:
            rids = grp["_rid"].to_numpy()
            for H in horizons:
                out_cols[f"no_data_{H}"][rids] = 1
            continue
        dfs = [m_cur]
        nxt = _next_month_str(ym)
        if not is_holdout_month(nxt):
            m_nxt = _load_m1_raw(sym, nxt)
            if m_nxt is not None and m_nxt.height > 0:
                end_nxt = int(datetime.datetime(int(nxt[:4]), int(nxt[5:7]), 14, tzinfo=datetime.timezone.utc).timestamp() * 1000)
                dfs.append(m_nxt.filter(pl.col("ts_ms") <= end_nxt))
        mk = pl.concat(dfs).filter((pl.col("ts_ms") <= lim) & (pl.col("bid_open") > 0) & (pl.col("ask_open") > 0)).sort("ts_ms")
        ts = mk["ts_ms"].to_numpy().astype(np.int64)
        bo = mk["bid_open"].to_numpy().astype(np.float64)
        ao = mk["ask_open"].to_numpy().astype(np.float64)
        mkt = _market_kind(sym)
        comm_rt = 2.0 * _comm_per_m(sym) / 1e6

        rids = grp["_rid"].to_numpy()
        decs = grp["dec_ms"].to_numpy().astype(np.int64)
        dates = grp["ny_date"].to_list()
        s1d = grp["sigma_1d"].to_numpy().astype(np.float64)
        sov = grp["sigma_ov"].to_numpy().astype(np.float64) if "sigma_ov" in grp.columns else s1d * 0.65
        y3ms = grp["_y3m"].fill_null(1.0).to_numpy().astype(np.float64)
        sides = grp["side_trig"].to_numpy().astype(np.int8) if is_macro else None

        for k in range(len(rids)):
            rid = int(rids[k])
            dec = int(decs[k])
            d0 = dates[k]
            sig1 = float(s1d[k])
            sigo = float(sov[k])
            y3m = float(y3ms[k])
            if not (np.isfinite(sig1) and sig1 > 0):
                for H in horizons:
                    out_cols[f"no_data_{H}"][rid] = 1
                continue
            i_in = int(np.searchsorted(ts, dec, side="left"))
            if i_in >= len(ts) or (int(ts[i_in]) - dec) > 300_000:
                for H in horizons:
                    out_cols[f"no_data_{H}"][rid] = 1
                continue
            e_ms = int(ts[i_in])
            e_ask, e_bid = float(ao[i_in]), float(bo[i_in])

            for H in horizons:
                if H == "OV":
                    d_ex = _adv(d0, 1, mkt); ex_ms = ny_ms(d_ex, 9, 30)
                    R = sigo if (np.isfinite(sigo) and sigo > 0) else sig1 * 0.65
                elif H == "H1d":
                    d_ex = _adv(d0, 1, mkt); ex_ms = ny_ms(d_ex, 15, 55); R = sig1
                elif H == "H2d":
                    d_ex = _adv(d0, 2, mkt); ex_ms = ny_ms(d_ex, 15, 55); R = sig1 * math.sqrt(2.0)
                elif H == "H5d":
                    d_ex = _adv(d0, 5, mkt); ex_ms = ny_ms(d_ex, 15, 55); R = sig1 * math.sqrt(5.0)
                else:
                    raise ValueError(H)
                if ex_ms > lim:
                    out_cols[f"no_data_{H}"][rid] = 1
                    continue
                i_ex = int(np.searchsorted(ts, ex_ms, side="left"))
                if i_ex >= len(ts) or (int(ts[i_ex]) - ex_ms) > 3_600_000 or int(ts[i_ex]) <= e_ms:
                    out_cols[f"no_data_{H}"][rid] = 1
                    continue
                x_ms = int(ts[i_ex])
                x_bid, x_ask = float(bo[i_ex]), float(ao[i_ex])
                gl = (x_bid - e_ask) / e_ask - comm_rt
                gs = -(x_ask - e_bid) / e_bid - comm_rt
                n_ng = rollovers(e_ms, x_ms)
                rfx = foreign_rate_pct(sym, d0)
                sw1_l = _swap_cost_frac(sym, 1, n_ng, y3m, 1.0, rfx)
                sw1_s = _swap_cost_frac(sym, -1, n_ng, y3m, 1.0, rfx)
                vals = {
                    "noswap": (gl / R, gs / R),
                    "cfd": ((gl - sw1_l) / R, (gs - sw1_s) / R),
                    "cfd2": ((gl - 2.0 * sw1_l) / R, (gs - 2.0 * sw1_s) / R),
                }
                for tag, (rlv, rsv) in vals.items():
                    out_cols[f"r_long_{tag}_{H}"][rid] = rlv
                    out_cols[f"r_short_{tag}_{H}"][rid] = rsv
                    if is_macro and sides is not None:
                        st = int(sides[k])
                        out_cols[f"r_al_{tag}_{H}"][rid] = rlv if st > 0 else rsv
                        out_cols[f"r_fade_{tag}_{H}"][rid] = rsv if st > 0 else rlv
                out_cols[f"exit_ms_{H}"][rid] = x_ms
                out_cols[f"n_nights_{H}"][rid] = int(n_ng)
                out_cols[f"crosses_wknd_{H}"][rid] = 1 if any((d0 + datetime.timedelta(days=j)).weekday() >= 5 for j in range(1, (d_ex - d0).days)) else 0

    return work.with_columns([pl.Series(k, v) for k, v in out_cols.items()]).sort("_rid").drop("_rid", "_ym", "_y3m")


def attach_multiday_real_tick_labels(
    df: pl.DataFrame,
    horizons: tuple[str, ...] = HORIZONS,
    root: Path = ROOT,
    is_macro: bool = False,
) -> pl.DataFrame:
    """
    Simulate exact Dukascopy real-tick fills for multi-day horizons (`OV`, `H1d`, `H2d`, `H5d`)
    under BOTH `swap=0` (futures-style) and conservative `swap=CFD` (`treasury.y3m` + markup).
    """
    if df.height == 0:
        return df
    lim = exploration_end_ms()
    if int(df["dec_ms"].max()) > lim:
        raise PermissionError("refused: df reaches the holdout")

    tr_path = root / "data" / "daily" / "treasury.parquet"
    if tr_path.exists():
        tr = pl.read_parquet(tr_path).sort("available_ms").select(
            pl.col("available_ms").cast(pl.Int64).alias("_tav"),
            pl.col("y3m").cast(pl.Float64).alias("_y3m"),
        ).filter(pl.col("_tav") <= lim)
        work = df.with_row_index("_rid").sort("dec_ms").join_asof(tr, left_on="dec_ms", right_on="_tav", strategy="backward").drop("_tav")
    else:
        work = df.with_row_index("_rid").with_columns(pl.lit(1.0).alias("_y3m"))

    work = work.with_columns(pl.from_epoch("dec_ms", time_unit="ms").dt.strftime("%Y-%m").alias("_ym"))
    n = work.height
    out_cols: dict[str, np.ndarray] = {}
    for H in horizons:
        out_cols[f"r_long_noswap_{H}"] = np.full(n, np.nan, dtype=np.float64)
        out_cols[f"r_short_noswap_{H}"] = np.full(n, np.nan, dtype=np.float64)
        out_cols[f"r_long_cfd_{H}"] = np.full(n, np.nan, dtype=np.float64)
        out_cols[f"r_short_cfd_{H}"] = np.full(n, np.nan, dtype=np.float64)
        out_cols[f"exit_ms_{H}"] = np.full(n, -1, dtype=np.int64)
        out_cols[f"n_nights_{H}"] = np.zeros(n, dtype=np.int16)
        out_cols[f"crosses_wknd_{H}"] = np.zeros(n, dtype=np.int8)
        out_cols[f"no_data_{H}"] = np.zeros(n, dtype=np.int8)
        if is_macro:
            out_cols[f"r_al_noswap_{H}"] = np.full(n, np.nan, dtype=np.float64)
            out_cols[f"r_fade_noswap_{H}"] = np.full(n, np.nan, dtype=np.float64)
            out_cols[f"r_al_cfd_{H}"] = np.full(n, np.nan, dtype=np.float64)
            out_cols[f"r_fade_cfd_{H}"] = np.full(n, np.nan, dtype=np.float64)

    # Precompute valid exit dates strictly forward from each ny_date
    def _advance_trading_days(d: datetime.date, k: int, mkt: str) -> datetime.date:
        cur = d
        for _ in range(k):
            cur = _next_valid_day(cur, mkt)
        return cur

    for (sym, ym), grp in work.group_by(["symbol", "_ym"], maintain_order=False):
        if is_holdout_month(ym):
            raise PermissionError(f"refused: month {ym} is in holdout")
        p_cur = root / "data" / "dukascopy" / sym / f"{ym}.parquet"
        if not p_cur.exists():
            rids = grp["_rid"].to_numpy()
            for H in horizons:
                out_cols[f"no_data_{H}"][rids] = 1
            continue
        dfs_tk = [pl.read_parquet(p_cur, columns=["ts_ms", "bid", "ask"])]
        nxt = _next_month_str(ym)
        if not is_holdout_month(nxt):
            p_nxt = root / "data" / "dukascopy" / sym / f"{nxt}.parquet"
            if p_nxt.exists():
                end_nxt = int(
                    datetime.datetime(int(nxt[:4]), int(nxt[5:7]), 14, tzinfo=datetime.timezone.utc).timestamp() * 1000
                )
                tn = pl.read_parquet(p_nxt, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= end_nxt)
                if tn.height > 0:
                    dfs_tk.append(tn)
        tk = pl.concat(dfs_tk).filter(pl.col("ts_ms") <= lim).sort("ts_ms")
        ts = tk["ts_ms"].to_numpy().astype(np.int64)
        bid = tk["bid"].to_numpy().astype(np.float64)
        ask = tk["ask"].to_numpy().astype(np.float64)
        mkt = _market_kind(sym)
        costs = Costs(tick=TICK_SIZE[sym], commission_per_m=commission_per_m(sym), latency_ms=1000, stop_latency_ms=1000)

        rids = grp["_rid"].to_numpy()
        decs = grp["dec_ms"].to_numpy().astype(np.int64)
        dates = grp["ny_date"].to_list()
        s1d = grp["sigma_1d"].to_numpy().astype(np.float64)
        sov = grp["sigma_ov"].to_numpy().astype(np.float64) if "sigma_ov" in grp.columns else s1d * 0.65
        y3ms = grp["_y3m"].fill_null(1.0).to_numpy().astype(np.float64)
        sides = grp["side_trig"].to_numpy().astype(np.int8) if is_macro else None

        for k in range(len(rids)):
            rid = int(rids[k])
            dec = int(decs[k])
            d0 = dates[k]
            sig1 = float(s1d[k])
            sigo = float(sov[k])
            y3m = float(y3ms[k])
            if not (np.isfinite(sig1) and sig1 > 0):
                for H in horizons:
                    out_cols[f"no_data_{H}"][rid] = 1
                continue
            for H in horizons:
                if H == "OV":
                    d_ex = _advance_trading_days(d0, 1, mkt)
                    ex_ms = ny_ms(d_ex, 9, 30)
                    R = sigo if (np.isfinite(sigo) and sigo > 0) else sig1 * 0.65
                elif H == "H1d":
                    d_ex = _advance_trading_days(d0, 1, mkt)
                    ex_ms = ny_ms(d_ex, 15, 55)
                    R = sig1
                elif H == "H2d":
                    d_ex = _advance_trading_days(d0, 2, mkt)
                    ex_ms = ny_ms(d_ex, 15, 55)
                    R = sig1 * math.sqrt(2.0)
                elif H == "H5d":
                    d_ex = _advance_trading_days(d0, 5, mkt)
                    ex_ms = ny_ms(d_ex, 15, 55)
                    R = sig1 * math.sqrt(5.0)
                else:
                    raise ValueError(H)

                if ex_ms > lim:
                    out_cols[f"no_data_{H}"][rid] = 1
                    continue
                i0 = int(np.searchsorted(ts, dec, "left"))
                i1 = int(np.searchsorted(ts, ex_ms + 3_600_000, "right"))
                ts_s, bid_s, ask_s = ts[i0:i1], bid[i0:i1], ask[i0:i1]
                fl = simulate(ts_s, bid_s, ask_s, Order(side=1, decision_ms=dec, exit_ms=ex_ms), costs)
                fs = simulate(ts_s, bid_s, ask_s, Order(side=-1, decision_ms=dec, exit_ms=ex_ms), costs)
                if not fl.filled or not fs.filled:
                    out_cols[f"no_data_{H}"][rid] = 1
                    continue
                n_ng = rollovers(fl.entry_ms, fl.exit_ms)
                rfx = foreign_rate_pct(sym, d0)
                sw_l = _swap_cost_frac(sym, 1, n_ng, y3m, 1.0, rfx)
                sw_s = _swap_cost_frac(sym, -1, n_ng, y3m, 1.0, rfx)
                rl0, rs0 = fl.net / R, fs.net / R
                rlc, rsc = (fl.net - sw_l) / R, (fs.net - sw_s) / R
                out_cols[f"r_long_noswap_{H}"][rid] = rl0
                out_cols[f"r_short_noswap_{H}"][rid] = rs0
                out_cols[f"r_long_cfd_{H}"][rid] = rlc
                out_cols[f"r_short_cfd_{H}"][rid] = rsc
                out_cols[f"exit_ms_{H}"][rid] = int(max(fl.exit_ms, fs.exit_ms))
                out_cols[f"n_nights_{H}"][rid] = int(n_ng)
                out_cols[f"crosses_wknd_{H}"][rid] = 1 if (d_ex - d0).days >= 3 and d0.weekday() >= 4 else (1 if any((d0 + datetime.timedelta(days=j)).weekday() >= 5 for j in range(1, (d_ex - d0).days)) else 0)
                if is_macro and sides is not None:
                    st = int(sides[k])
                    out_cols[f"r_al_noswap_{H}"][rid] = rl0 if st > 0 else rs0
                    out_cols[f"r_fade_noswap_{H}"][rid] = rs0 if st > 0 else rl0
                    out_cols[f"r_al_cfd_{H}"][rid] = rlc if st > 0 else rsc
                    out_cols[f"r_fade_cfd_{H}"][rid] = rsc if st > 0 else rlc

    # Preserve original row order of df
    res = work.with_columns([pl.Series(k, v) for k, v in out_cols.items()]).sort("_rid").drop("_rid", "_ym", "_y3m")
    return res


def build_daily_panel(
    asset_group: str,
    start: datetime.date,
    end: datetime.date,
    *,
    warmup_months: int = 12,
    root: Path = ROOT,
    peer_cache: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    if asset_group not in DAILY_GROUPS:
        raise ValueError(f"Unknown asset_group={asset_group}")
    w_year, w_month = start.year, start.month - warmup_months
    while w_month <= 0:
        w_month += 12
        w_year -= 1
    months = months_between(datetime.date(w_year, w_month, 1), end)
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")

    p_cache = peer_cache if peer_cache is not None else {}
    for sym in XM_PEERS:
        if sym not in p_cache:
            p_cache[sym] = build_daily_bars(sym, months, root=root)

    macro_events = _load_major_macro_events(root=root)
    d_dir = root / "data" / "daily"
    vix_df = pl.read_parquet(d_dir / "vix.parquet")
    vxn_df = pl.read_parquet(d_dir / "vxn.parquet")
    tr_df = pl.read_parquet(d_dir / "treasury.parquet")
    cot_df = pl.read_parquet(d_dir / "cot.parquet")
    fred_dict = load_fred_group12(root=root)

    f_start_ms = ny_ms(start, 0, 0)
    f_end_ms = min(ny_ms(end, 23, 59) + 59_999, exploration_end_ms())

    parts = []
    for sym in DAILY_GROUPS[asset_group]:
        if sym not in p_cache:
            p_cache[sym] = build_daily_bars(sym, months, root=root)
        reg = build_daily_regime_tables(sym, p_cache["USA500IDXUSD"], vix_df, vxn_df, tr_df, cot_df, fred_dict)
        sub = attach_daily_regime_and_xm(p_cache[sym], reg, p_cache, macro_events, _market_kind(sym))
        sub = _clean_finite(sub, DAILY_TAB_COLS + SEQ_CHANNELS)
        sub = sub.filter((pl.col("dec_ms") >= f_start_ms) & (pl.col("dec_ms") <= f_end_ms))
        keep_meta = ["ny_date", "dec_ms", "year", "close", "spr", "sigma_1d", "sigma_ov", "r_1d", "ov_ret", "rth_ret"]
        parts.append(sub.select(pl.lit(sym).alias("symbol"), *keep_meta, *DAILY_TAB_COLS, *SEQ_CHANNELS))
    return pl.concat(parts).sort("dec_ms", "symbol")


def build_macro_multiday_dataset(
    asset_group: str,
    daily_panel: pl.DataFrame,
    start: datetime.date,
    end: datetime.date,
    *,
    root: Path = ROOT,
) -> pl.DataFrame:
    """
    Build Tier-1 scheduled macro release dataset (`Họ A`) at `dec_ms = T + 5m`,
    joining strictly prior completed daily bar (`daily.dec_ms < T`) for all `37` tabular
    features + causal `daily_dec_ms` reference for sequence tensors.
    """
    months = months_between(start, end)
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    lim = exploration_end_ms()
    macro = _load_major_macro_events(root=root).filter(
        (pl.col("ny_date") >= start) & (pl.col("ny_date") <= end)
    )
    if macro.height == 0:
        return pl.DataFrame()

    # Deduplicate same timestamp macro releases with priority fomc > nfp > cpi > ecb > ecb_presser > pce > gdp > retail_sales > ppi
    prio_map = {"fomc": 0, "nfp": 1, "cpi": 2, "ecb": 3, "ecb_presser": 4, "pce": 5, "gdp": 6, "retail_sales": 7, "ppi": 8}
    macro = macro.with_columns(
        pl.col("event").replace_strict(prio_map, default=9).alias("_pr")
    ).sort("ts_ms", "_pr").unique(subset=["ts_ms"], keep="first", maintain_order=True).drop("_pr").sort("ts_ms")

    parts = []
    for sym in DAILY_GROUPS[asset_group]:
        m1 = load_m1_ohlc(sym, months, root=root).filter(pl.col("close_ms") <= lim).sort("close_ms")
        if m1.height == 0:
            continue
        cms = m1["close_ms"].to_numpy().astype(np.int64)
        op = m1["open"].to_numpy().astype(np.float64)
        hi = m1["high"].to_numpy().astype(np.float64)
        lo = m1["low"].to_numpy().astype(np.float64)
        cl = m1["close"].to_numpy().astype(np.float64)

        dp_sym = daily_panel.filter(pl.col("symbol") == sym).sort("dec_ms")
        d_ms = dp_sym["dec_ms"].to_numpy().astype(np.int64)
        d_s1 = dp_sym["sigma_1d"].to_numpy().astype(np.float64)

        ev_rows = []
        for row in macro.iter_rows(named=True):
            T = int(row["ts_ms"])
            dec = T + 300_000
            if dec > lim:
                continue
            j_dp = int(np.searchsorted(d_ms, T, side="left")) - 1
            if j_dp < 0 or not (np.isfinite(d_s1[j_dp]) and d_s1[j_dp] > 0):
                continue
            i0 = int(np.searchsorted(cms, T, side="left"))
            i1 = int(np.searchsorted(cms, dec, side="right")) - 1
            if i0 >= len(cms) or i1 < i0 or cms[i0] > dec or (dec - cms[i1]) > 120_000:
                continue
            p0 = float(op[i0])
            p1 = float(cl[i1])
            if not (p0 > 0 and p1 > 0):
                continue
            r5 = math.log(p1 / p0)
            if r5 == 0.0:
                continue
            # Scale 5m shock by daily sigma * sqrt(5/1440)
            sig5_est = float(d_s1[j_dp]) * math.sqrt(5.0 / 390.0)
            z5 = float(np.clip(r5 / max(sig5_est, 1e-8), -10.0, 10.0))
            hi5 = float(np.max(hi[i0 : i1 + 1]))
            lo5 = float(np.min(lo[i0 : i1 + 1]))
            max_ext = max(abs(math.log(hi5 / p0)), abs(math.log(lo5 / p0)))
            retrace = (1.0 - abs(r5) / max_ext) if max_ext > 0 else 0.0
            ev_name_str = str(row["event"])
            rec = {
                "symbol": sym,
                "event": ev_name_str,
                "T_ms": T,
                "dec_ms": dec,
                "daily_dec_ms": int(d_ms[j_dp]),
                "ny_date": row["ny_date"],
                "year": row["ny_date"].year,
                "side_trig": 1 if r5 > 0 else -1,
                "ev_ret_5m_z": z5,
                "ev_abs_5m_z": abs(z5),
                "ev_retrace_5m": float(np.clip(retrace, 0.0, 1.0)),
            }
            for en in MACRO_TYPE_NAMES:
                rec[f"ev_is_{en}"] = 1.0 if ev_name_str == en else 0.0
            ev_rows.append(rec)
        if not ev_rows:
            continue
        edf = pl.DataFrame(ev_rows).join(
            dp_sym.select(pl.col("dec_ms").alias("daily_dec_ms"), "sigma_1d", "sigma_ov", *DAILY_TAB_COLS),
            on="daily_dec_ms",
            how="left",
        )
        parts.append(edf)
    if not parts:
        return pl.DataFrame()
    return pl.concat(parts).sort("dec_ms", "symbol")
