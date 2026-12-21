"""
Causal 5-minute Event-Window dataset builder for Phase B (2015-2019 exploration).

Design rules:
- Emits decision rows every 5m bar inside active hot windows triggered by:
    (Họ B) |r_5m| >= shock_mult * med_abs_r5_slot20 and |r_5m| >= 4 * cost_5m
    (Họ A) scheduled macro release in (close_ms - 5m, close_ms] and |r_5m| >= 2 * med_abs_r5_slot20
  Active window lasts up to 240 minutes (4h, re-triggers reset T_trig and side_trig).
- Emits strictly stationary, dimensionless features (~52-58 cols):
    evw_*  (9)  : event-window path dynamics aligned with side_trig
    reg_*  (8)  : daily macro/regime rolling z-scores/percentiles/correlations (0 raw levels!)
    swp_*  (9)  : completed Asia/London session H-L sweeps & cross-market dispersion
    bar5_* (27) : compact 5m price/vol/micro/calendar state
    ib5_*  (5)  : canopy tradebars.interbar cycle indicators on 5m mid close
    tk5_*  (3)  : FX-only 5m-aggregated raw-tick microstructure (from tick_micro_1m cache)
- Strict holdout seal: refuses holdout months (`is_holdout_month`) and cuts rows at `exploration_end_ms()`.
- Real Dukascopy tick labeler (`attach_real_tick_labels`) uses `goldenforest.fill.simulate`
  with next-month rollover spill-over so month-end H=240m trades are never truncated.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.calendar import NY, is_bad_day, ny_ms, skip_day
from goldenforest.events import commission_per_m
from goldenforest.factors import load_fred_group12
from goldenforest.features import _ewm, months_between
from goldenforest.features_1m import load_m1_ohlc
from goldenforest.fill import Costs, Order, flat_by, simulate
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]

ASSET_GROUPS: dict[str, tuple[str, ...]] = {
    "US_IDX": ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"),
    "FX": ("EURUSD", "USDJPY"),
}
COT_MARKET_MAP: dict[str, str] = {
    "USA500IDXUSD": "es",
    "USATECHIDXUSD": "nq",
    "USA30IDXUSD": "ym",
    "EURUSD": "eur",
    "USDJPY": "jpy",
}
TICK_SIZE: dict[str, float] = {
    "USA500IDXUSD": 0.001,
    "USATECHIDXUSD": 0.001,
    "USA30IDXUSD": 0.001,
    "EURUSD": 0.00001,
    "USDJPY": 0.001,
}
BAR_MS = 300_000
MAX_WIN_MIN = 240
MIN_WIN_MIN = 5
CLIP_Z = 5.0
CLIP_SIG = 8.0
SWP_PEERS = ("USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "USA500IDXUSD", "COPPERCMDUSD", "XAUUSD")

EVW_COLS = [
    "evw_mins_since_trig",
    "evw_trig_z",
    "evw_ret_since_trig_al",
    "evw_dd_trig_hi_al",
    "evw_adv_trig_lo_al",
    "evw_vol_decay",
    "evw_retest_flag",
    "evw_is_macro_trig",
    "evw_n_retriggers_day",
]
REG_COLS = [
    "reg_corr20d_sp_y10",
    "reg_vrp_vix_rv20",
    "reg_vxn_vix_ratio",
    "reg_vix_pct252",
    "reg_cot_net_z52w",
    "reg_epu_z",
    "reg_real_y10_chg5d",
    "reg_finstress_chg4w",
]
SWP_COLS = [
    "swp_dist_asia_hi",
    "swp_dist_asia_lo",
    "swp_dist_ldn_hi",
    "swp_dist_ldn_lo",
    "swp_swept_hi_reclaim",
    "swp_swept_lo_reclaim",
    "swp_nq_minus_dow_r15",
    "swp_dax_minus_sp_r15",
    "swp_cu_au_r1d",
]
BAR5_COLS = [
    "bar5_ret_5m",
    "bar5_mom_15",
    "bar5_mom_60",
    "bar5_mom_240",
    "bar5_mom_15_al",
    "bar5_mom_60_al",
    "bar5_range_pos_60",
    "bar5_range_pos_240",
    "bar5_dd_high_60",
    "bar5_up_low_60",
    "bar5_sigma_ratio",
    "bar5_vol_short_15",
    "bar5_up_var_share_60",
    "bar5_er_60",
    "bar5_ac1_60",
    "bar5_spr_rel_slot",
    "bar5_cost_sig",
    "bar5_ticks_rel",
    "bar5_tick_imbal_15",
    "bar5_tick_imbal_60",
    "bar5_impact_60",
    "bar5_ny_sin",
    "bar5_ny_cos",
    "bar5_min_since_us_open",
    "bar5_min_to_wmr",
    "bar5_cal_tom",
    "bar5_cal_has_0830_news_today",
]
IB5_COLS = [
    "ib5_dominant_cycle_period",
    "ib5_hurst_coefficient",
    "ib5_adaptive_bandpass",
    "ib5_trend_super_smoother_32",
    "ib5_wave_roofing_filter_16",
]
TK5_COLS = [
    "tk5_ofi_l1_5m",
    "tk5_burst250_15m",
    "tk5_ofi_impact_60m",
]


def feature_groups(include_tk5: bool = False, include_asia_swp: bool = True) -> dict[str, list[str]]:
    swp_cols = list(SWP_COLS)
    if not include_asia_swp:
        swp_cols = [c for c in swp_cols if c not in ("swp_dist_asia_hi", "swp_dist_asia_lo")]
    groups = {
        "EVW": list(EVW_COLS),
        "REG": list(REG_COLS),
        "SWP": swp_cols,
        "CORE": list(BAR5_COLS) + list(IB5_COLS),
    }
    if include_tk5:
        groups["CORE"] = groups["CORE"] + list(TK5_COLS)
    return groups


def _next_month_str(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"


def _clean_finite(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    exprs = []
    for c in cols:
        if c in df.columns:
            exprs.append(pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None).alias(c))
    return df.with_columns(exprs) if exprs else df


def _lagged_asof(df: pl.DataFrame, col: str, offset_ms: int, tolerance_ms: int = BAR_MS) -> pl.Series:
    left = df.select((pl.col("close_ms") - offset_ms).alias("_t"))
    right = df.select(pl.col("close_ms").alias("_t"), pl.col(col).alias("_v"))
    return left.join_asof(right, on="_t", strategy="backward", tolerance=tolerance_ms)["_v"]


def _rolling_er(log_close: np.ndarray, window: int) -> np.ndarray:
    n = len(log_close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= window:
        return out
    ad = np.abs(np.diff(log_close))
    ad_z = np.where(np.isfinite(ad), ad, 0.0)
    ok = np.isfinite(ad).astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(ad_z)])
    ck = np.concatenate([[0.0], np.cumsum(ok)])
    den = cs[window:] - cs[:-window]
    cnt = ck[window:] - ck[:-window]
    num = np.abs(log_close[window:] - log_close[:-window])
    good = (cnt >= max(window // 2, 2)) & (den > 0) & np.isfinite(num)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[window:] = np.where(good, num / den, np.nan)
    return out


def _rolling_ac1(r: np.ndarray, window: int) -> np.ndarray:
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window + 2:
        return out
    x = r[:-1]
    y = r[1:]
    ok = np.isfinite(x) & np.isfinite(y)
    xz = np.where(ok, x, 0.0)
    yz = np.where(ok, y, 0.0)
    c_n = np.concatenate([[0.0], np.cumsum(ok.astype(np.float64))])
    c_x = np.concatenate([[0.0], np.cumsum(xz)])
    c_y = np.concatenate([[0.0], np.cumsum(yz)])
    c_xx = np.concatenate([[0.0], np.cumsum(xz * xz)])
    c_yy = np.concatenate([[0.0], np.cumsum(yz * yz)])
    c_xy = np.concatenate([[0.0], np.cumsum(xz * yz)])
    w = window
    nn = c_n[w:] - c_n[:-w]
    sx = c_x[w:] - c_x[:-w]
    sy = c_y[w:] - c_y[:-w]
    sxx = c_xx[w:] - c_xx[:-w]
    syy = c_yy[w:] - c_yy[:-w]
    sxy = c_xy[w:] - c_xy[:-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        num = sxy - sx * sy / nn
        vx = sxx - sx * sx / nn
        vy = syy - sy * sy / nn
        den = np.sqrt(np.maximum(vx, 0.0) * np.maximum(vy, 0.0))
        ac = np.where((nn >= max(window // 2, 4)) & (den > 0), num / den, np.nan)
    out[w:] = np.clip(ac, -1.0, 1.0)
    return out


def _rolling_pct_rank(vals: np.ndarray, window: int, min_samples: int) -> np.ndarray:
    """Strictly causal rolling percentile rank in [0, 1] including current observation."""
    n = len(vals)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if not np.isfinite(vals[i]):
            continue
        lo = max(0, i - window + 1)
        seg = vals[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) < min_samples:
            continue
        out[i] = float(np.mean(seg <= vals[i]))
    return out


def _add_ny_cols(df: pl.DataFrame) -> pl.DataFrame:
    t_ny = pl.from_epoch("close_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return df.with_columns(
        t_ny.dt.date().alias("ny_date"),
        t_ny.dt.date().to_physical().cast(pl.Int32).alias("_ny_d_ord"),
        (t_ny.dt.hour().cast(pl.Int32) * 60 + t_ny.dt.minute().cast(pl.Int32)).alias("ny_min"),
        (t_ny.dt.hour().cast(pl.Int32) * 12 + t_ny.dt.minute().cast(pl.Int32) // 5).alias("_slot5"),
        t_ny.dt.day().cast(pl.Int32).alias("_ny_dom"),
        t_ny.dt.month().cast(pl.Int32).alias("_ny_month"),
        t_ny.dt.year().cast(pl.Int32).alias("year"),
    )


def load_scheduled_macro_events(root: Path = ROOT) -> pl.DataFrame:
    p = root / "research" / "calendar" / "events.csv"
    if not p.exists():
        return pl.DataFrame(schema={"ts_ms": pl.Int64, "ny_date": pl.Date, "ny_hm": pl.String})
    lim = exploration_end_ms()
    ev = pl.read_csv(p).filter(
        (pl.col("scheduled") == True) & (pl.col("window_min") == 0) & (pl.col("ts_ms") < lim)  # noqa: E712
    )
    t_ny = pl.from_epoch("ts_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return ev.select(
        pl.col("ts_ms").cast(pl.Int64),
        t_ny.dt.date().alias("ny_date"),
        pl.col("time_ny").cast(pl.String).alias("ny_hm"),
    )


def build_5m_bars_from_m1(symbol: str, m1: pl.DataFrame) -> pl.DataFrame:
    """Aggregate 1m mid OHLC dataframe (`ts_ms`, `close_ms`, `open`, `high`, `low`, `close`, `spr`, `ticks`, ...) into 5m bars."""
    if m1.height == 0:
        return pl.DataFrame()
    d = m1.sort("ts_ms").with_columns(
        (pl.col("ts_ms") // BAR_MS).alias("_b5"),
        (pl.col("close") / pl.col("open")).log().alias("_r1"),
        (pl.col("close") - pl.col("open")).sign().alias("_sgn1"),
        pl.col("ticks").fill_null(0.0).alias("_tk1"),
    ).with_columns(
        pl.when(pl.col("_r1").is_finite()).then(pl.col("_r1") ** 2).otherwise(0.0).alias("_r1_sq"),
        pl.when(pl.col("_r1").is_finite() & (pl.col("_r1") > 0)).then(pl.col("_r1") ** 2).otherwise(0.0).alias("_r1_sq_pos"),
        (pl.col("_sgn1").fill_null(0.0) * pl.col("_tk1")).alias("_imbal_num1"),
    )
    b5 = (
        d.group_by("_b5")
        .agg(
            pl.col("open").first().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").last().alias("close"),
            pl.col("spr").last().alias("spr"),
            pl.col("_tk1").sum().alias("ticks"),
            pl.col("_imbal_num1").sum().alias("_imbal_num"),
            pl.col("_r1_sq").sum().alias("_r1_sq"),
            pl.col("_r1_sq_pos").sum().alias("_r1_sq_pos"),
        )
        .sort("_b5")
        .with_columns(
            ((pl.col("_b5") + 1) * BAR_MS).alias("close_ms"),
            pl.when(pl.col("ticks") > 0).then(pl.col("_imbal_num") / pl.col("ticks")).otherwise(None).alias("_tick_imbal_5m"),
        )
        .drop("_b5", "_imbal_num")
    )
    comm = commission_per_m(symbol)
    b5 = _add_ny_cols(b5).sort("close_ms")
    dt = pl.col("close_ms") - pl.col("close_ms").shift(1)
    r5 = pl.col("close").log() - pl.col("close").log().shift(1)
    bars_sp = dt / float(BAR_MS)
    vpb = pl.when((bars_sp > 0) & r5.is_finite()).then((r5 ** 2) / bars_sp).otherwise(None)
    sig5 = _ewm(vpb, 50, 20).sqrt()
    sig5_long = _ewm(vpb, 288, 60).sqrt()
    b5 = b5.with_columns(
        r5.alias("_r5"),
        pl.when(dt == BAR_MS).then(r5).otherwise(None).alias("_r5_adj"),
        sig5.alias("sigma_5m"),
        sig5_long.alias("_sig5_long"),
        (pl.col("spr").fill_null(0.0) + 2.0 * comm / 1e6).alias("cost_5m"),
        _ewm("ticks", 288, 60).alias("_base_ticks"),
    ).with_columns(
        pl.col("_r5_adj").abs().rolling_median(window_size=20, min_samples=10).shift(1).over("_slot5").alias("_med_abs_r5_slot20"),
        pl.col("spr").rolling_median(window_size=20, min_samples=10).shift(1).over("_slot5").alias("_med_spr_slot20"),
    )
    return b5


def build_5m_bars(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    m1 = load_m1_ohlc(symbol, months, root=root)
    return build_5m_bars_from_m1(symbol, m1)


def compute_event_window_features(
    b5: pl.DataFrame,
    macro_events: pl.DataFrame,
    *,
    shock_mult: float = 4.5,
    macro_mult: float = 2.0,
    trig_start_min: int = 120,   # 02:00 NY
    trig_end_min: int = 895,     # 14:55 NY
) -> pl.DataFrame:
    """Strictly forward NumPy event-window trigger & state tracker (zero lookahead)."""
    cms = b5["close_ms"].to_numpy().astype(np.int64)
    ny_ord = b5["_ny_d_ord"].to_numpy().astype(np.int32)
    ny_min = b5["ny_min"].to_numpy().astype(np.int32)
    op = b5["open"].to_numpy().astype(np.float64)
    hi = b5["high"].to_numpy().astype(np.float64)
    lo = b5["low"].to_numpy().astype(np.float64)
    cl = b5["close"].to_numpy().astype(np.float64)
    r5 = b5["_r5_adj"].to_numpy().astype(np.float64)
    med = b5["_med_abs_r5_slot20"].to_numpy().astype(np.float64)
    sig5 = b5["sigma_5m"].to_numpy().astype(np.float64)
    cost = b5["cost_5m"].to_numpy().astype(np.float64)

    n = len(cms)
    has_macro = np.zeros(n, dtype=bool)
    if macro_events.height > 0:
        ev_b5 = ((macro_events["ts_ms"].to_numpy().astype(np.int64) - 1) // BAR_MS + 1) * BAR_MS
        ev_b5_set = set(ev_b5.tolist())
        for i in range(n):
            if int(cms[i]) in ev_b5_set:
                has_macro[i] = True

    side_trig = np.zeros(n, dtype=np.int8)
    mins_since = np.full(n, np.nan, dtype=np.float64)
    trig_z = np.full(n, np.nan, dtype=np.float64)
    ret_al = np.full(n, np.nan, dtype=np.float64)
    dd_hi = np.full(n, np.nan, dtype=np.float64)
    adv_lo = np.full(n, np.nan, dtype=np.float64)
    vol_decay = np.full(n, np.nan, dtype=np.float64)
    retest = np.full(n, np.nan, dtype=np.float64)
    is_mac_out = np.full(n, np.nan, dtype=np.float64)
    n_retrig_out = np.full(n, np.nan, dtype=np.float64)
    trig_id_arr = np.full(n, -1, dtype=np.int64)

    cur_day = -1
    t_trig = -1
    cur_side = 0
    cl_trig = 0.0
    op_trig = 0.0
    sig_trig = math.nan
    cur_tz = math.nan
    cur_mac = 0.0
    n_retrig = 0
    hi_since = -math.inf
    lo_since = math.inf
    retest_seen = 0.0

    for i in range(n):
        d = int(ny_ord[i])
        if d != cur_day:
            cur_day = d
            t_trig = -1
            cur_side = 0
            n_retrig = 0
            hi_since = -math.inf
            lo_since = math.inf
            retest_seen = 0.0

        # Emit state at bar i using ONLY info up to bar i; check trigger AFTER updating active window
        # so the trigger bar itself has mins_since == 0 (excluded from MIN_WIN_MIN=5..240) and
        # subsequent bars j > i see T_trig = cms[i].
        if cur_side != 0 and t_trig > 0:
            ms_elapsed = int(cms[i]) - t_trig
            m_elapsed = ms_elapsed // 60_000
            if MIN_WIN_MIN <= m_elapsed <= MAX_WIN_MIN:
                if hi[i] > hi_since:
                    hi_since = hi[i]
                if lo[i] < lo_since:
                    lo_since = lo[i]
                if (cur_side > 0 and lo[i] <= op_trig) or (cur_side < 0 and hi[i] >= op_trig):
                    retest_seen = 1.0
                bars_s = max(m_elapsed / 5.0, 1.0)
                denom = sig_trig * math.sqrt(bars_s) if (np.isfinite(sig_trig) and sig_trig > 0) else math.nan
                side_trig[i] = cur_side
                mins_since[i] = float(m_elapsed)
                trig_z[i] = cur_tz
                is_mac_out[i] = cur_mac
                n_retrig_out[i] = float(n_retrig)
                retest[i] = retest_seen
                trig_id_arr[i] = t_trig
                if np.isfinite(denom) and denom > 0 and cl_trig > 0 and cl[i] > 0:
                    ret_al[i] = float(np.clip(cur_side * math.log(cl[i] / cl_trig) / denom, -CLIP_SIG, CLIP_SIG))
                    if cur_side > 0:
                        dd = math.log(max(hi_since, cl[i]) / cl[i])
                        adv = max(0.0, math.log(cl_trig / min(lo_since, cl_trig)))
                    else:
                        dd = math.log(cl[i] / min(lo_since, cl[i]))
                        adv = max(0.0, math.log(max(hi_since, cl_trig) / cl_trig))
                    dd_hi[i] = float(np.clip(dd / denom, 0.0, CLIP_SIG))
                    adv_lo[i] = float(np.clip(adv / denom, 0.0, CLIP_SIG))
                if np.isfinite(sig5[i]) and np.isfinite(sig_trig) and sig_trig > 0:
                    vol_decay[i] = float(np.clip(sig5[i] / sig_trig, 0.0, 10.0))

        # Now check if bar i itself triggers (or re-triggers) a hot window for bars > i
        nm = int(ny_min[i])
        if trig_start_min <= nm <= trig_end_min and np.isfinite(r5[i]) and r5[i] != 0.0 and np.isfinite(med[i]) and med[i] > 0:
            ar = abs(r5[i])
            is_shock = (ar >= shock_mult * med[i]) and (ar >= 4.0 * cost[i])
            is_macro = bool(has_macro[i]) and (ar >= macro_mult * med[i])
            if is_shock or is_macro:
                t_trig = int(cms[i])
                cur_side = 1 if r5[i] > 0 else -1
                cl_trig = float(cl[i])
                op_trig = float(op[i])
                sig_trig = float(sig5[i]) if np.isfinite(sig5[i]) and sig5[i] > 0 else math.nan
                cur_tz = float(min(ar / med[i], 15.0))
                cur_mac = 1.0 if is_macro else 0.0
                n_retrig += 1
                hi_since = float(hi[i])
                lo_since = float(lo[i])
                retest_seen = 0.0

    return b5.with_columns(
        pl.Series("side_trig", side_trig),
        pl.Series("trig_ms", trig_id_arr),
        pl.Series("evw_mins_since_trig", mins_since),
        pl.Series("evw_trig_z", trig_z),
        pl.Series("evw_ret_since_trig_al", ret_al),
        pl.Series("evw_dd_trig_hi_al", dd_hi),
        pl.Series("evw_adv_trig_lo_al", adv_lo),
        pl.Series("evw_vol_decay", vol_decay),
        pl.Series("evw_retest_flag", retest),
        pl.Series("evw_is_macro_trig", is_mac_out),
        pl.Series("evw_n_retriggers_day", n_retrig_out),
    )


def build_core_bar5_and_ib5(
    b5: pl.DataFrame,
    macro_events: pl.DataFrame,
    *,
    include_interbar: bool = True,
) -> pl.DataFrame:
    """Compute compact stationary bar5_* (27 cols) + ib5_* (5 cols) strictly causally."""
    df = b5.sort("close_ms")
    lc = df["close"].to_numpy().astype(np.float64)
    log_c = np.where(lc > 0, np.log(lc), np.nan)
    r5 = df["_r5_adj"].to_numpy().astype(np.float64)
    sig5 = df["sigma_5m"].to_numpy().astype(np.float64)
    n = len(lc)

    # Causal rolling high/low, upside variance share, tick imbalance, impact
    def _lag_c(mins: int, tol: int = BAR_MS) -> np.ndarray:
        return _lagged_asof(df, "close", mins * 60_000, tolerance_ms=tol).to_numpy().astype(np.float64)

    c15 = _lag_c(15, tol=BAR_MS)
    c60 = _lag_c(60, tol=2 * BAR_MS)
    c240 = _lag_c(240, tol=6 * BAR_MS)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret_5m = np.clip(r5 / sig5, -CLIP_SIG, CLIP_SIG)
        mom_15 = np.clip(np.log(lc / c15) / (sig5 * math.sqrt(3.0)), -CLIP_SIG, CLIP_SIG)
        mom_60 = np.clip(np.log(lc / c60) / (sig5 * math.sqrt(12.0)), -CLIP_SIG, CLIP_SIG)
        mom_240 = np.clip(np.log(lc / c240) / (sig5 * math.sqrt(48.0)), -CLIP_SIG, CLIP_SIG)

    er_60 = _rolling_er(log_c, 12)
    ac1_60 = _rolling_ac1(r5, 12)

    df = df.with_columns(
        pl.Series("bar5_ret_5m", ret_5m),
        pl.Series("bar5_mom_15", mom_15),
        pl.Series("bar5_mom_60", mom_60),
        pl.Series("bar5_mom_240", mom_240),
        pl.Series("bar5_er_60", er_60),
        pl.Series("bar5_ac1_60", ac1_60),
        pl.col("high").rolling_max(12, min_samples=6).alias("_hi12"),
        pl.col("low").rolling_min(12, min_samples=6).alias("_lo12"),
        pl.col("high").rolling_max(48, min_samples=16).alias("_hi48"),
        pl.col("low").rolling_min(48, min_samples=16).alias("_lo48"),
        pl.col("_r5_adj").rolling_std(3, min_samples=2).alias("_vs3"),
        pl.col("_r1_sq_pos").rolling_sum(12, min_samples=6).alias("_rsq_pos12"),
        pl.col("_r1_sq").rolling_sum(12, min_samples=6).alias("_rsq_tot12"),
        pl.col("_tick_imbal_5m").rolling_mean(3, min_samples=2).alias("bar5_tick_imbal_15"),
        pl.col("_tick_imbal_5m").rolling_mean(12, min_samples=6).alias("bar5_tick_imbal_60"),
        pl.col("_tick_imbal_5m").rolling_sum(12, min_samples=6).alias("_ti_sum12"),
        pl.col("ticks").rolling_mean(12, min_samples=6).alias("_tk12"),
    )

    # Impact_60: mom_60 scaled by sqrt(relative tick activity over 60m)
    df = df.with_columns(
        pl.when((pl.col("_hi12") - pl.col("_lo12")) > 0)
        .then((pl.col("close") - pl.col("_lo12")) / (pl.col("_hi12") - pl.col("_lo12")))
        .otherwise(None)
        .alias("bar5_range_pos_60"),
        pl.when((pl.col("_hi48") - pl.col("_lo48")) > 0)
        .then((pl.col("close") - pl.col("_lo48")) / (pl.col("_hi48") - pl.col("_lo48")))
        .otherwise(None)
        .alias("bar5_range_pos_240"),
        pl.when((pl.col("sigma_5m") > 0) & (pl.col("_hi12") > 0))
        .then((pl.col("_hi12") / pl.col("close")).log() / (pl.col("sigma_5m") * math.sqrt(12.0)))
        .otherwise(None)
        .clip(0.0, CLIP_SIG)
        .alias("bar5_dd_high_60"),
        pl.when((pl.col("sigma_5m") > 0) & (pl.col("_lo12") > 0))
        .then((pl.col("close") / pl.col("_lo12")).log() / (pl.col("sigma_5m") * math.sqrt(12.0)))
        .otherwise(None)
        .clip(0.0, CLIP_SIG)
        .alias("bar5_up_low_60"),
        pl.when(pl.col("_sig5_long") > 0)
        .then((pl.col("sigma_5m") / pl.col("_sig5_long")).log())
        .otherwise(None)
        .clip(-CLIP_Z, CLIP_Z)
        .alias("bar5_sigma_ratio"),
        pl.when(pl.col("sigma_5m") > 0)
        .then(pl.col("_vs3") / pl.col("sigma_5m"))
        .otherwise(None)
        .clip(0.0, CLIP_SIG)
        .alias("bar5_vol_short_15"),
        pl.when(pl.col("_rsq_tot12") > 0)
        .then(pl.col("_rsq_pos12") / pl.col("_rsq_tot12"))
        .otherwise(None)
        .alias("bar5_up_var_share_60"),
        pl.when(pl.col("_med_spr_slot20") > 0)
        .then((pl.col("spr") / pl.col("_med_spr_slot20")).clip(0.1, 10.0).log())
        .otherwise(None)
        .alias("bar5_spr_rel_slot"),
        pl.when(pl.col("sigma_5m") > 0)
        .then(pl.col("cost_5m") / (pl.col("sigma_5m") * math.sqrt(12.0)))
        .otherwise(None)
        .clip(0.0, 5.0)
        .alias("bar5_cost_sig"),
        pl.when(pl.col("_base_ticks") > 0)
        .then((pl.col("ticks") / pl.col("_base_ticks")).clip(0.01, 50.0).log())
        .otherwise(None)
        .alias("bar5_ticks_rel"),
        pl.when((pl.col("_tk12") > 0) & (pl.col("_base_ticks") > 0))
        .then(pl.col("bar5_mom_60") / (pl.col("_tk12") / pl.col("_base_ticks")).clip(0.1, 25.0).sqrt())
        .otherwise(None)
        .clip(-CLIP_SIG, CLIP_SIG)
        .alias("bar5_impact_60"),
        pl.when(pl.col("side_trig") != 0).then(pl.col("bar5_mom_15") * pl.col("side_trig").cast(pl.Float64)).otherwise(None).alias("bar5_mom_15_al"),
        pl.when(pl.col("side_trig") != 0).then(pl.col("bar5_mom_60") * pl.col("side_trig").cast(pl.Float64)).otherwise(None).alias("bar5_mom_60_al"),
        (pl.col("ny_min").cast(pl.Float64) * (2.0 * math.pi / 1440.0)).sin().alias("bar5_ny_sin"),
        (pl.col("ny_min").cast(pl.Float64) * (2.0 * math.pi / 1440.0)).cos().alias("bar5_ny_cos"),
        ((pl.col("ny_min").cast(pl.Float64) - 570.0) / 60.0).alias("bar5_min_since_us_open"),
        ((660.0 - pl.col("ny_min").cast(pl.Float64)) / 60.0).alias("bar5_min_to_wmr"),
    )

    # Deterministic calendar flags: bar5_cal_tom (first 3 or last 2 dom business proxies) & bar5_cal_has_0830_news_today
    ny_dates = df["ny_date"].to_list()
    dom = df["_ny_dom"].to_numpy()
    cal_tom = np.zeros(n, dtype=np.float64)
    days_0830: set[datetime.date] = set()
    if macro_events.height > 0:
        d08 = macro_events.filter(pl.col("ny_hm") == "08:30")["ny_date"].to_list()
        days_0830 = set(d08)
    has_0830 = np.zeros(n, dtype=np.float64)
    for i in range(n):
        d = ny_dates[i]
        if dom[i] <= 3 or dom[i] >= 28:
            cal_tom[i] = 1.0
        if d in days_0830:
            has_0830[i] = 1.0
    df = df.with_columns(
        pl.Series("bar5_cal_tom", cal_tom),
        pl.Series("bar5_cal_has_0830_news_today", has_0830),
    )

    if include_interbar:
        from tradebars.interbar import build_interbar_features

        ib = (
            build_interbar_features(
                df.select("close_ms", "close").lazy(),
                lengths=(8, 16, 32),
                normalize=False,
                input_col="close",
                reset_on=None,
                order_by=("close_ms",),
            )
            .collect()
            .sort("close_ms")
        )
        df = df.join(
            ib.select(
                "close_ms",
                pl.col("dominant_cycle_period").cast(pl.Float64).alias("ib5_dominant_cycle_period"),
                pl.col("hurst_coefficient").cast(pl.Float64).alias("ib5_hurst_coefficient"),
                pl.col("adaptive_bandpass").cast(pl.Float64).alias("_ib_bp"),
                pl.col("super_smoother_32").cast(pl.Float64).alias("_ib_ss32"),
                pl.col("roofing_filter_16").cast(pl.Float64).alias("_ib_rf16"),
            ),
            on="close_ms",
            how="left",
        ).with_columns(
            pl.when((pl.col("close") > 0) & (pl.col("sigma_5m") > 0))
            .then((pl.col("_ib_bp") / (pl.col("close") * pl.col("sigma_5m"))).clip(-CLIP_SIG, CLIP_SIG))
            .otherwise(None)
            .alias("ib5_adaptive_bandpass"),
            pl.when((pl.col("close") > 0) & (pl.col("sigma_5m") > 0))
            .then(((pl.col("close") - pl.col("_ib_ss32")) / (pl.col("close") * pl.col("sigma_5m"))).clip(-CLIP_SIG, CLIP_SIG))
            .otherwise(None)
            .alias("ib5_trend_super_smoother_32"),
            pl.when((pl.col("close") > 0) & (pl.col("sigma_5m") > 0))
            .then((pl.col("_ib_rf16") / (pl.col("close") * pl.col("sigma_5m"))).clip(-CLIP_SIG, CLIP_SIG))
            .otherwise(None)
            .alias("ib5_wave_roofing_filter_16"),
        ).drop("_ib_bp", "_ib_ss32", "_ib_rf16")
    else:
        for c in IB5_COLS:
            df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))

    drop_tmp = [
        "_hi12", "_lo12", "_hi48", "_lo48", "_vs3", "_rsq_pos12", "_rsq_tot12",
        "_ti_sum12", "_tk12",
    ]
    return df.drop([c for c in drop_tmp if c in df.columns])


def build_regime_table(
    symbol: str,
    sp_daily_close: pl.DataFrame,
    vix_df: pl.DataFrame,
    vxn_df: pl.DataFrame,
    treasury_df: pl.DataFrame,
    cot_df: pl.DataFrame,
    fred_dict: dict[str, pl.DataFrame],
) -> dict[str, pl.DataFrame]:
    """
    Build strictly causal daily/weekly regime tables (all stamped with `avail_ms`, 0 raw levels!).
    `sp_daily_close` must have columns: `ny_date` (Date), `sp_close` (Float64), `sp_day_close_ms` (Int64 <= 16:00 NY).
    """
    lim = exploration_end_ms()

    # 1. SP500 daily log return & 20d realized vol
    sp = (
        sp_daily_close.sort("ny_date")
        .with_columns((pl.col("sp_close").log() - pl.col("sp_close").log().shift(1)).alias("sp_ret"))
        .with_columns(
            (pl.col("sp_ret").rolling_std(20, min_samples=15) * math.sqrt(252.0)).alias("sp_rv20_ann")
        )
    )

    # 2. reg_corr20d_sp_y10 (stamp avail_ms = max(sp_day_close_ms, y10_avail_ms))
    tr = (
        treasury_df.sort("date")
        .with_columns((pl.col("y10") - pl.col("y10").shift(1)).alias("dy10"))
        .select(pl.col("date").alias("ny_date"), "dy10", pl.col("available_ms").cast(pl.Int64).alias("y10_avail_ms"))
    )
    sp_tr = sp.join(tr, on="ny_date", how="inner").sort("ny_date")
    sr = sp_tr["sp_ret"].to_numpy().astype(np.float64)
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

    # 3. VIX pct252 & VRP (stamp avail_ms = max(vix_avail_ms, sp_day_close_ms))
    vx = vix_df.sort("date").select(
        pl.col("date").alias("ny_date"),
        pl.col("close").cast(pl.Float64).alias("vix_c"),
        pl.col("available_ms").cast(pl.Int64).alias("vix_avail_ms"),
    )
    vx_arr = vx["vix_c"].to_numpy().astype(np.float64)
    vix_pct = _rolling_pct_rank(vx_arr, window=252, min_samples=120)
    t_vix_pct = (
        vx.with_columns(pl.col("vix_avail_ms").alias("avail_ms"), pl.Series("reg_vix_pct252", vix_pct))
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_vix_pct252")
        .sort("avail_ms")
    )
    t_vrp = (
        sp.join(vx, on="ny_date", how="inner")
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

    # 4. VXN/VIX log ratio
    vxn = vxn_df.sort("date").select(
        pl.col("date").alias("ny_date"),
        pl.col("close").cast(pl.Float64).alias("vxn_c"),
        pl.col("available_ms").cast(pl.Int64).alias("vxn_avail_ms"),
    )
    t_vxn = (
        vx.join(vxn, on="ny_date", how="inner")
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

    # 5. COT net z52w
    mkt = COT_MARKET_MAP.get(symbol, "es")
    cot_m = (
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
        )
        .with_columns(
            pl.when(pl.col("_sd") > 0)
            .then(((pl.col("_net") - pl.col("_mu")) / pl.col("_sd")).clip(-CLIP_Z, CLIP_Z))
            .otherwise(None)
            .alias("reg_cot_net_z52w")
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_cot_net_z52w")
        .sort("avail_ms")
    )

    # 6. FRED group-12 stationary factors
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
        .with_columns(
            pl.mean_horizontal("_nfci_c", "_stlf_c").alias("reg_finstress_chg4w")
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "reg_finstress_chg4w")
        .sort("avail_ms")
    )

    return {
        "corr": t_corr,
        "vix_pct": t_vix_pct,
        "vrp": t_vrp,
        "vxn": t_vxn,
        "cot": cot_m,
        "epu": t_epu,
        "real": t_real,
        "fin": t_fin,
    }


def attach_regime_features(df: pl.DataFrame, reg_tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    out = df.sort("close_ms")
    for tbl in reg_tables.values():
        if tbl.height > 0:
            out = out.join_asof(tbl, left_on="close_ms", right_on="avail_ms", strategy="backward").drop("avail_ms")
        else:
            for c in tbl.columns:
                if c != "avail_ms":
                    out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return out


def compute_session_sweep_features(b5: pl.DataFrame) -> pl.DataFrame:
    """
    Strictly causal completed Asia [19:00 prev NY, 02:00 curr NY) and London [03:00 curr NY, 08:00 curr NY)
    high/low distances and 30m (6-bar) sweep-and-reclaim flags.
    """
    df = b5.sort("close_ms")
    cms = df["close_ms"].to_numpy().astype(np.int64)
    ny_dates = df["ny_date"].to_list()
    ny_min = df["ny_min"].to_numpy().astype(np.int32)
    hi = df["high"].to_numpy().astype(np.float64)
    lo = df["low"].to_numpy().astype(np.float64)
    cl = df["close"].to_numpy().astype(np.float64)
    sig5 = df["sigma_5m"].to_numpy().astype(np.float64)
    n = len(cms)

    # Accumulate session H/L strictly per target NY date (Asia starts 19:00 prev NY date)
    asia_hi_map: dict[datetime.date, float] = {}
    asia_lo_map: dict[datetime.date, float] = {}
    ldn_hi_map: dict[datetime.date, float] = {}
    ldn_lo_map: dict[datetime.date, float] = {}

    d_asia_hi = np.full(n, np.nan, dtype=np.float64)
    d_asia_lo = np.full(n, np.nan, dtype=np.float64)
    d_ldn_hi = np.full(n, np.nan, dtype=np.float64)
    d_ldn_lo = np.full(n, np.nan, dtype=np.float64)
    sw_hi_rec = np.zeros(n, dtype=np.float64)
    sw_lo_rec = np.zeros(n, dtype=np.float64)

    # Trailing 6-bar max high / min low (bars i-5..i)
    hi6 = np.full(n, np.nan, dtype=np.float64)
    lo6 = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        j0 = max(0, i - 5)
        hi6[i] = float(np.nanmax(hi[j0 : i + 1]))
        lo6[i] = float(np.nanmin(lo[j0 : i + 1]))

    for i in range(n):
        d = ny_dates[i]
        nm = int(ny_min[i])
        # Note: bar `close_ms` covers (close_ms - 5m, close_ms], so bar close at 02:00 (nm=120) ends the Asia session.
        # Record completed bars INTO session map BEFORE reading completed session levels (only exposed at/after end!).
        if nm >= 1145:  # 19:05..23:55 NY belongs to NEXT calendar date's Asia session
            td = d + datetime.timedelta(days=1)
            asia_hi_map[td] = max(asia_hi_map.get(td, -math.inf), hi[i])
            asia_lo_map[td] = min(asia_lo_map.get(td, math.inf), lo[i])
        elif 0 <= nm <= 120:  # 00:00..02:00 NY belongs to TODAY's Asia session
            asia_hi_map[d] = max(asia_hi_map.get(d, -math.inf), hi[i])
            asia_lo_map[d] = min(asia_lo_map.get(d, math.inf), lo[i])

        if 185 <= nm <= 480:  # 03:05..08:00 NY belongs to TODAY's London session
            ldn_hi_map[d] = max(ldn_hi_map.get(d, -math.inf), hi[i])
            ldn_lo_map[d] = min(ldn_lo_map.get(d, math.inf), lo[i])

        # Expose Asia strictly at/after 02:00 NY (nm >= 120) and London strictly at/after 08:00 NY (nm >= 480)
        denom = sig5[i] * math.sqrt(12.0) if (np.isfinite(sig5[i]) and sig5[i] > 0) else math.nan
        ah = asia_hi_map.get(d, math.nan) if nm >= 120 else math.nan
        al = asia_lo_map.get(d, math.nan) if nm >= 120 else math.nan
        lh = ldn_hi_map.get(d, math.nan) if nm >= 480 else math.nan
        ll = ldn_lo_map.get(d, math.nan) if nm >= 480 else math.nan

        if np.isfinite(denom) and denom > 0 and cl[i] > 0:
            if np.isfinite(ah) and ah > 0:
                d_asia_hi[i] = float(np.clip(math.log(cl[i] / ah) / denom, -CLIP_Z, CLIP_Z))
            if np.isfinite(al) and al > 0:
                d_asia_lo[i] = float(np.clip(math.log(cl[i] / al) / denom, -CLIP_Z, CLIP_Z))
            if np.isfinite(lh) and lh > 0:
                d_ldn_hi[i] = float(np.clip(math.log(cl[i] / lh) / denom, -CLIP_Z, CLIP_Z))
            if np.isfinite(ll) and ll > 0:
                d_ldn_lo[i] = float(np.clip(math.log(cl[i] / ll) / denom, -CLIP_Z, CLIP_Z))

        swept_h = (
            (np.isfinite(ah) and hi6[i] > ah and cl[i] < ah)
            or (np.isfinite(lh) and hi6[i] > lh and cl[i] < lh)
        )
        swept_l = (
            (np.isfinite(al) and lo6[i] < al and cl[i] > al)
            or (np.isfinite(ll) and lo6[i] < ll and cl[i] > ll)
        )
        sw_hi_rec[i] = 1.0 if swept_h else 0.0
        sw_lo_rec[i] = 1.0 if swept_l else 0.0

    return df.with_columns(
        pl.Series("swp_dist_asia_hi", d_asia_hi),
        pl.Series("swp_dist_asia_lo", d_asia_lo),
        pl.Series("swp_dist_ldn_hi", d_ldn_hi),
        pl.Series("swp_dist_ldn_lo", d_ldn_lo),
        pl.Series("swp_swept_hi_reclaim", sw_hi_rec),
        pl.Series("swp_swept_lo_reclaim", sw_lo_rec),
    )


def _peer_z_table(peer_b5: pl.DataFrame, prefix: str) -> pl.DataFrame:
    p = peer_b5.sort("close_ms")
    c = p["close"].to_numpy().astype(np.float64)
    s = p["sigma_5m"].to_numpy().astype(np.float64)
    c15 = _lagged_asof(p, "close", 15 * 60_000, tolerance_ms=BAR_MS).to_numpy().astype(np.float64)
    # 24h lag with 3-day tolerance so Monday reads Friday
    c1d = _lagged_asof(p, "close", 86_400_000, tolerance_ms=3 * 86_400_000).to_numpy().astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        z15 = np.clip(np.log(c / c15) / (s * math.sqrt(3.0)), -CLIP_Z, CLIP_Z)
        z1d = np.clip(np.log(c / c1d) / (s * math.sqrt(288.0)), -CLIP_Z, CLIP_Z)
    return p.select(
        "close_ms",
        pl.Series(f"_{prefix}_z15", z15),
        pl.Series(f"_{prefix}_z1d", z1d),
    ).sort("close_ms")


def attach_cross_market_5m(df: pl.DataFrame, peer_tables: dict[str, pl.DataFrame]) -> pl.DataFrame:
    out = df.sort("close_ms")
    short = {
        "USATECHIDXUSD": "nq",
        "USA30IDXUSD": "dow",
        "DEUIDXEUR": "dax",
        "USA500IDXUSD": "sp",
        "COPPERCMDUSD": "cu",
        "XAUUSD": "au",
    }
    for sym, pref in short.items():
        tbl = peer_tables.get(sym)
        if tbl is not None and tbl.height > 0:
            zt = _peer_z_table(tbl, pref)
            out = out.join_asof(zt, on="close_ms", strategy="backward", tolerance=BAR_MS)
        else:
            out = out.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(f"_{pref}_z15"),
                pl.lit(None, dtype=pl.Float64).alias(f"_{pref}_z1d"),
            )
    out = out.with_columns(
        (pl.col("_nq_z15") - pl.col("_dow_z15")).clip(-CLIP_Z, CLIP_Z).alias("swp_nq_minus_dow_r15"),
        (pl.col("_dax_z15") - pl.col("_sp_z15")).clip(-CLIP_Z, CLIP_Z).alias("swp_dax_minus_sp_r15"),
        (pl.col("_cu_z1d") - pl.col("_au_z1d")).clip(-CLIP_Z, CLIP_Z).alias("swp_cu_au_r1d"),
    )
    drop_p = [f"_{p}_{k}" for p in short.values() for k in ("z15", "z1d")]
    return out.drop([c for c in drop_p if c in out.columns])


def attach_fx_tick_micro_5m(df: pl.DataFrame, symbol: str, root: Path = ROOT) -> pl.DataFrame:
    """Aggregate cached 1m raw-tick FX microstructure (`tick_micro_1m`) strictly causally onto 5m bars."""
    p = root / "data" / "derived" / "tick_micro_1m" / f"{symbol}_2014-12_2019-12.parquet"
    if symbol not in ASSET_GROUPS["FX"] or not p.exists():
        return df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in TK5_COLS])
    lim = exploration_end_ms()
    tk = (
        pl.read_parquet(p)
        .filter(pl.col("close_ms") <= lim)
        .with_columns((((pl.col("close_ms") - 60_000) // BAR_MS + 1) * BAR_MS).alias("close_ms_5m"))
        .group_by("close_ms_5m")
        .agg(
            pl.col("_ofi_sum").sum().alias("_ofi"),
            pl.col("_vtot_sum").sum().alias("_vtot"),
            pl.col("_n_burst250").sum().alias("_burst"),
            pl.col("_n_ticks").sum().alias("_ntk"),
        )
        .sort("close_ms_5m")
        .rename({"close_ms_5m": "close_ms"})
        .with_columns(
            pl.when(pl.col("_vtot") > 0).then(pl.col("_ofi") / pl.col("_vtot")).otherwise(None).alias("tk5_ofi_l1_5m"),
            pl.when(pl.col("_ntk") > 0).then(pl.col("_burst").cast(pl.Float64) / pl.col("_ntk").cast(pl.Float64)).otherwise(None).alias("_burst_5m"),
        )
        .with_columns(
            pl.col("_burst_5m").rolling_mean(3, min_samples=2).alias("tk5_burst250_15m"),
        )
        .select("close_ms", "tk5_ofi_l1_5m", "tk5_burst250_15m")
        .sort("close_ms")
    )
    out = df.sort("close_ms").join_asof(tk, on="close_ms", strategy="backward", tolerance=BAR_MS)
    # tk5_ofi_impact_60m: bar5_mom_60 / (mean abs ofi_5m over 12 bars + eps), clipped
    out = out.with_columns(
        pl.col("tk5_ofi_l1_5m").abs().rolling_mean(12, min_samples=6).alias("_ofi_abs12")
    ).with_columns(
        pl.when(pl.col("_ofi_abs12") > 1e-4)
        .then((pl.col("bar5_mom_60") / (pl.col("_ofi_abs12") * 10.0)).clip(-CLIP_SIG, CLIP_SIG))
        .otherwise(None)
        .alias("tk5_ofi_impact_60m")
    ).drop("_ofi_abs12")
    return out


def build_sp_daily_close(sp_b5: pl.DataFrame) -> pl.DataFrame:
    """Build completed NY daily SP500 close table (bars closing <= 16:00 NY, stamped at 16:00 NY)."""
    d = (
        sp_b5.filter(pl.col("ny_min") <= 960)
        .sort("close_ms")
        .group_by("ny_date")
        .agg(pl.col("close").last().alias("sp_close"))
        .sort("ny_date")
    )
    sd_ms = [ny_ms(x, 16, 0) for x in d["ny_date"].to_list()]
    return d.with_columns(pl.Series("sp_day_close_ms", sd_ms, dtype=pl.Int64))


def _filter_active_rows(df: pl.DataFrame, symbol: str) -> pl.DataFrame:
    mkt = "index" if symbol in ASSET_GROUPS["US_IDX"] else "fx"
    # Active hot window 5..240m, NY hours 08:00..14:55 (480..895)
    sub = df.filter(
        (pl.col("side_trig") != 0)
        & (pl.col("evw_mins_since_trig") >= MIN_WIN_MIN)
        & (pl.col("evw_mins_since_trig") <= MAX_WIN_MIN)
        & (pl.col("ny_min") >= 480)
        & (pl.col("ny_min") <= 895)
        & (pl.col("sigma_5m").is_finite())
        & (pl.col("sigma_5m") > 0)
        & ((pl.col("sigma_5m") * math.sqrt(12.0)) >= 5.0 * pl.col("cost_5m"))
    )
    if sub.height == 0:
        return sub
    cms = sub["close_ms"].to_numpy().astype(np.int64)
    ny_dates = sub["ny_date"].to_list()
    keep = np.zeros(len(cms), dtype=bool)
    day_ok_cache: dict[datetime.date, bool] = {}
    for i in range(len(cms)):
        d = ny_dates[i]
        ok_d = day_ok_cache.get(d)
        if ok_d is None:
            ok_d = (not skip_day(d, mkt)) and (not is_bad_day(symbol, d))
            day_ok_cache[d] = ok_d
        if ok_d and flat_by(int(cms[i]), 60) > int(cms[i]) + 15 * 60_000:
            keep[i] = True
    return sub.filter(pl.Series(keep))


def build_symbol_event_window_df(
    symbol: str,
    b5: pl.DataFrame,
    macro_events: pl.DataFrame,
    reg_tables: dict[str, pl.DataFrame],
    peer_tables: dict[str, pl.DataFrame],
    *,
    shock_mult: float = 4.5,
    macro_mult: float = 2.0,
    include_interbar: bool = True,
    root: Path = ROOT,
    filter_start_ms: int | None = None,
    filter_end_ms: int | None = None,
) -> pl.DataFrame:
    df = compute_event_window_features(b5, macro_events, shock_mult=shock_mult, macro_mult=macro_mult)
    df = build_core_bar5_and_ib5(df, macro_events, include_interbar=include_interbar)
    df = attach_regime_features(df, reg_tables)
    df = compute_session_sweep_features(df)
    df = attach_cross_market_5m(df, peer_tables)
    df = attach_fx_tick_micro_5m(df, symbol, root=root)
    df = _filter_active_rows(df, symbol)
    if filter_start_ms is not None:
        df = df.filter(pl.col("close_ms") >= filter_start_ms)
    if filter_end_ms is not None:
        df = df.filter(pl.col("close_ms") <= filter_end_ms)
    lim = exploration_end_ms()
    df = df.filter(pl.col("close_ms") <= lim)

    all_f = EVW_COLS + REG_COLS + SWP_COLS + BAR5_COLS + IB5_COLS + TK5_COLS
    df = _clean_finite(df, all_f)
    keep_meta = [
        "close_ms", "ny_date", "year", "ny_min", "close", "spr", "sigma_5m", "cost_5m",
        "side_trig", "trig_ms",
    ]
    return df.select(
        pl.lit(symbol).alias("symbol"),
        *[c for c in keep_meta if c in df.columns],
        *[c for c in all_f if c in df.columns],
    )


def build_event_window_dataset(
    asset_group: str,
    start: datetime.date,
    end: datetime.date,
    *,
    warmup_months: int = 1,
    shock_mult: float = 4.5,
    macro_mult: float = 2.0,
    root: Path = ROOT,
    peer_cache: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    if asset_group not in ASSET_GROUPS:
        raise ValueError(f"Unknown asset_group={asset_group}; expected one of {list(ASSET_GROUPS)}")
    symbols = ASSET_GROUPS[asset_group]
    # Include warmup months before start
    w_year = start.year
    w_month = start.month - warmup_months
    while w_month <= 0:
        w_month += 12
        w_year -= 1
    w_start = datetime.date(w_year, w_month, 1)
    months = months_between(w_start, end)
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")

    macro_events = load_scheduled_macro_events(root=root)

    # Load peers once (reuse peer_cache across groups if provided)
    p_cache = peer_cache if peer_cache is not None else {}
    for sym in SWP_PEERS:
        if sym not in p_cache:
            p_cache[sym] = build_5m_bars(sym, months, root=root)

    sp_daily = build_sp_daily_close(p_cache["USA500IDXUSD"])
    d_dir = root / "data" / "daily"
    vix_df = pl.read_parquet(d_dir / "vix.parquet")
    vxn_df = pl.read_parquet(d_dir / "vxn.parquet")
    tr_df = pl.read_parquet(d_dir / "treasury.parquet")
    cot_df = pl.read_parquet(d_dir / "cot.parquet")
    fred_dict = load_fred_group12(root=root)

    f_start_ms = ny_ms(start, 0, 0)
    f_end_ms = min(ny_ms(end, 23, 59) + 59_999, exploration_end_ms())

    parts = []
    for sym in symbols:
        if sym in p_cache:
            b5 = p_cache[sym]
        else:
            b5 = build_5m_bars(sym, months, root=root)
            p_cache[sym] = b5
        reg_tables = build_regime_table(sym, sp_daily, vix_df, vxn_df, tr_df, cot_df, fred_dict)
        sub = build_symbol_event_window_df(
            sym, b5, macro_events, reg_tables, p_cache,
            shock_mult=shock_mult, macro_mult=macro_mult,
            include_interbar=True, root=root,
            filter_start_ms=f_start_ms, filter_end_ms=f_end_ms,
        )
        parts.append(sub)
    return pl.concat(parts).sort("close_ms", "symbol")


def attach_real_tick_labels(
    df: pl.DataFrame,
    horizons: tuple[int, ...] = (60, 240),
    root: Path = ROOT,
) -> pl.DataFrame:
    """
    Simulate exact Dukascopy real-tick fills (`goldenforest.fill.simulate`) month by month
    (with next-month spill-over so month-end trades never truncate).
    Refuses any holdout month.
    """
    if df.height == 0:
        return df
    lim = exploration_end_ms()
    if int(df["close_ms"].max()) > lim:
        raise PermissionError("refused: df reaches the holdout")

    work = df.with_row_index("_rid").with_columns(
        pl.from_epoch("close_ms", time_unit="ms").dt.strftime("%Y-%m").alias("_ym")
    )
    n = work.height
    cols_out: dict[str, np.ndarray] = {}
    for H in horizons:
        cols_out[f"r_long_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"r_short_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"r_al_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"r_fade_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"exit_ms_long_H{H}"] = np.full(n, -1, dtype=np.int64)
        cols_out[f"exit_ms_short_H{H}"] = np.full(n, -1, dtype=np.int64)
        cols_out[f"exit_ms_al_H{H}"] = np.full(n, -1, dtype=np.int64)
        cols_out[f"exit_ms_fade_H{H}"] = np.full(n, -1, dtype=np.int64)
        cols_out[f"exit3_long_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"exit3_short_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"exit3_al_H{H}"] = np.full(n, np.nan, dtype=np.float64)
        cols_out[f"exit3_ms_al_H{H}"] = np.full(n, -1, dtype=np.int64)
        cols_out[f"no_data_H{H}"] = np.zeros(n, dtype=np.int8)

    for (sym, ym), grp in work.group_by(["symbol", "_ym"], maintain_order=False):
        if is_holdout_month(ym):
            raise PermissionError(f"refused: month {ym} is in holdout")
        p_cur = root / "data" / "dukascopy" / sym / f"{ym}.parquet"
        if not p_cur.exists():
            rids = grp["_rid"].to_numpy()
            for H in horizons:
                cols_out[f"no_data_H{H}"][rids] = 1
            continue
        dfs_tk = [pl.read_parquet(p_cur, columns=["ts_ms", "bid", "ask"])]
        nxt = _next_month_str(ym)
        if not is_holdout_month(nxt):
            p_nxt = root / "data" / "dukascopy" / sym / f"{nxt}.parquet"
            if p_nxt.exists():
                # Only need first 2 days of next month for H=240m spill-over
                first_nxt_end = int(
                    datetime.datetime(int(nxt[:4]), int(nxt[5:7]), 3, tzinfo=datetime.timezone.utc).timestamp() * 1000
                )
                t_nxt = pl.read_parquet(p_nxt, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= first_nxt_end)
                if t_nxt.height > 0:
                    dfs_tk.append(t_nxt)
        tk = pl.concat(dfs_tk).filter(pl.col("ts_ms") <= lim).sort("ts_ms")
        ts = tk["ts_ms"].to_numpy().astype(np.int64)
        bid = tk["bid"].to_numpy().astype(np.float64)
        ask = tk["ask"].to_numpy().astype(np.float64)
        costs = Costs(
            tick=TICK_SIZE[sym],
            commission_per_m=commission_per_m(sym),
            latency_ms=1000,
            stop_latency_ms=1000,
        )

        rids = grp["_rid"].to_numpy()
        decs = grp["close_ms"].to_numpy().astype(np.int64)
        mids = grp["close"].to_numpy().astype(np.float64)
        sig5 = grp["sigma_5m"].to_numpy().astype(np.float64)
        sides = grp["side_trig"].to_numpy().astype(np.int8)

        for k in range(len(rids)):
            rid = int(rids[k])
            dec = int(decs[k])
            mid = float(mids[k])
            s5 = float(sig5[k])
            st = int(sides[k])
            if not (np.isfinite(mid) and mid > 0 and np.isfinite(s5) and s5 > 0):
                for H in horizons:
                    cols_out[f"no_data_H{H}"][rid] = 1
                continue
            for H in horizons:
                R = s5 * math.sqrt(H / 5.0)
                ex = flat_by(dec, H)
                # Slice ticks narrowly for speed: [dec, ex + 120_000]
                i0 = int(np.searchsorted(ts, dec, "left"))
                i1 = int(np.searchsorted(ts, ex + 120_000, "right"))
                ts_s, bid_s, ask_s = ts[i0:i1], bid[i0:i1], ask[i0:i1]
                fl = simulate(ts_s, bid_s, ask_s, Order(side=1, decision_ms=dec, exit_ms=ex), costs)
                fs = simulate(ts_s, bid_s, ask_s, Order(side=-1, decision_ms=dec, exit_ms=ex), costs)
                if not fl.filled or not fs.filled:
                    cols_out[f"no_data_H{H}"][rid] = 1
                    continue
                rl, rs = fl.net / R, fs.net / R
                cols_out[f"r_long_H{H}"][rid] = rl
                cols_out[f"r_short_H{H}"][rid] = rs
                cols_out[f"exit_ms_long_H{H}"][rid] = fl.exit_ms
                cols_out[f"exit_ms_short_H{H}"][rid] = fs.exit_ms
                if st > 0:
                    cols_out[f"r_al_H{H}"][rid] = rl
                    cols_out[f"r_fade_H{H}"][rid] = rs
                    cols_out[f"exit_ms_al_H{H}"][rid] = fl.exit_ms
                    cols_out[f"exit_ms_fade_H{H}"][rid] = fs.exit_ms
                else:
                    cols_out[f"r_al_H{H}"][rid] = rs
                    cols_out[f"r_fade_H{H}"][rid] = rl
                    cols_out[f"exit_ms_al_H{H}"][rid] = fs.exit_ms
                    cols_out[f"exit_ms_fade_H{H}"][rid] = fl.exit_ms

                # Real-tick triple-barrier exit3 (TP=+1.5R, SL=-1.0R)
                tl = simulate(
                    ts_s, bid_s, ask_s,
                    Order(side=1, decision_ms=dec, exit_ms=ex, tp=mid * (1.0 + 1.5 * R), sl=mid * (1.0 - 1.0 * R)),
                    costs,
                )
                ts_r = simulate(
                    ts_s, bid_s, ask_s,
                    Order(side=-1, decision_ms=dec, exit_ms=ex, tp=mid * (1.0 - 1.5 * R), sl=mid * (1.0 + 1.0 * R)),
                    costs,
                )
                if tl.filled and ts_r.filled:
                    cols_out[f"exit3_long_H{H}"][rid] = tl.net / R
                    cols_out[f"exit3_short_H{H}"][rid] = ts_r.net / R
                    if st > 0:
                        cols_out[f"exit3_al_H{H}"][rid] = tl.net / R
                        cols_out[f"exit3_ms_al_H{H}"][rid] = tl.exit_ms
                    else:
                        cols_out[f"exit3_al_H{H}"][rid] = ts_r.net / R
                        cols_out[f"exit3_ms_al_H{H}"][rid] = ts_r.exit_ms

    return df.with_columns([pl.Series(k, v) for k, v in cols_out.items()])
