"""
Causal Continuous Target-Position Rebalancing Simulator (`Δpos_t` with risk-unit no-trade buffer)
for multi-asset daily exploration across 49 clean, split-free Dukascopy M1 symbols.

Design rules:
- Strictly refuses holdout dates (`end_date >= 2025-01-01` or `is_holdout_month`).
- Hard upper timestamp cutoff `cutoff_ms = utc_ms(end_date + 1 day)` so execution bars on
  `end_date` NEVER peek into future months.
- Exact M1 bid/ask half-spread + per-side commission charged ONLY on traded delta `|Δw_t|`.
- Three honest financing regimes:
  * `fut_0x`   : zero financing (futures/benchmark proxy).
  * `cfd_mkp`  : symmetric pessimistic markup both ways (0 carry credit).
  * `cfd_real` : realistic conservative CFD (FX G10 reuses `daily_panel._swap_cost_frac`;
                 FX EM/Scandi 2.5%/yr symmetric; EQ/ETF/CMD/BONDS Long rf+2.5%, Short max(0, 2.5%-rf);
                 BTCUSD 10%/yr symmetric).
- `simulate_continuous_asset` and `simulate_continuous_reference` (plain-Python scalar spec)
  must agree to `< 1e-12` on every output array.
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.calendar import is_bad_day, ny_ms, skip_day
from goldenforest.daily_panel import FX_G10, _comm_per_m, _swap_cost_frac, is_fx_pair
from goldenforest.features import months_between
from goldenforest.fill import rollovers
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]

# ── 49 Clean, Split-Free Asset Universes ────────────────────────────────────────
EQ_11: tuple[str, ...] = (
    "USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD",
    "DEUIDXEUR", "EUSIDXEUR", "FRAIDXEUR", "ESPIDXEUR", "GBRIDXGBP",
    "JPNIDXJPY", "HKGIDXHKD", "AUSIDXAUD",
)
CMD_6: tuple[str, ...] = (
    "XAUUSD", "XAGUSD", "LIGHTCMDUSD", "BRENTCMDUSD", "COPPERCMDUSD", "GASCMDUSD",
)
FX_G10_11: tuple[str, ...] = (
    "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF",
    "EURJPY", "GBPJPY", "AUDJPY", "EURCHF",
)
FX_EM_5: tuple[str, ...] = ("USDCNH", "USDMXN", "USDNOK", "USDSEK", "USDZAR")
FX_16: tuple[str, ...] = FX_G10_11 + FX_EM_5

BONDS_TR3: tuple[str, ...] = ("BUNDTREUR", "UKGILTTRGBP", "USTBONDTRUSD")
BONDS_ETF2: tuple[str, ...] = ("TLTUSUSD", "IEFUSUSD")
BONDS_5: tuple[str, ...] = BONDS_TR3 + BONDS_ETF2

ETF_SECT_10: tuple[str, ...] = (
    "SPYUSUSD", "QQQUSUSD", "IWMUSUSD",
    "XLFUSUSD", "XLEUSUSD", "XLKUSUSD",
    "EEMUSUSD", "FXIUSUSD", "GLDUSUSD", "GDXUSUSD",
)
CRYPTO_1: tuple[str, ...] = ("BTCUSD",)

TIER_A_33: tuple[str, ...] = EQ_11 + CMD_6 + FX_16
ALL_CLEAN_49: tuple[str, ...] = TIER_A_33 + BONDS_5 + ETF_SECT_10 + CRYPTO_1

# Explicitly excluded split-contaminated CFDs (documented guard)
EXCLUDED_SPLIT_SYMS: frozenset[str] = frozenset({
    "VXXUSUSD", "AAPLUSUSD", "AMZNUSUSD", "MSFTUSUSD", "NVDAUSUSD",
})

FX_EM_CONSERVATIVE: frozenset[str] = frozenset(FX_EM_5) | {"EURCHF"}
FX_G10_SET: frozenset[str] = frozenset(FX_G10)

ASSET_CLASS_MAP: dict[str, str] = {}
for _s in EQ_11:
    ASSET_CLASS_MAP[_s] = "EQ"
for _s in CMD_6:
    ASSET_CLASS_MAP[_s] = "CMD"
for _s in FX_G10_11:
    ASSET_CLASS_MAP[_s] = "FX_G10"
for _s in FX_EM_5:
    ASSET_CLASS_MAP[_s] = "FX_EM"
for _s in BONDS_TR3:
    ASSET_CLASS_MAP[_s] = "BOND_TR"
for _s in BONDS_ETF2:
    ASSET_CLASS_MAP[_s] = "BOND_ETF"
for _s in ETF_SECT_10:
    ASSET_CLASS_MAP[_s] = "ETF_SECT"
for _s in CRYPTO_1:
    ASSET_CLASS_MAP[_s] = "CRYPTO"

VOL_FLOOR_DAILY: float = 0.01 / math.sqrt(252.0)  # 1% annualized vol floor
FOUR_DAYS_MS: int = 4 * 86_400_000


def _utc_ms(d: datetime.date) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def commission_1way(symbol: str) -> float:
    """One-way commission fraction of notional (Dukascopy >= $25k tier)."""
    return _comm_per_m(symbol) / 1e6


def financing_rate_daily(symbol: str, side: int, y3m: float, regime: str, r_foreign_pct: float = 0.0) -> float:
    """
    Daily financing cost fraction of |notional| per rollover night.
    Positive value = cost paid by position; negative = carry earned (only possible in `cfd_real` FX G10).
    `r_foreign_pct` (goldenforest.rates.foreign_rate_pct) matters for EURUSD and USDJPY in `cfd_real`.
    """
    if side == 0 or regime == "fut_0x":
        return 0.0
    rf = float(y3m) / 100.0 if (y3m is not None and math.isfinite(float(y3m))) else 0.01

    if regime == "cfd_mkp":
        if symbol == "BTCUSD":
            return 0.050 / 360.0
        if is_fx_pair(symbol):
            return 0.015 / 360.0
        return 0.025 / 360.0

    if regime == "cfd_real":
        if symbol == "BTCUSD":
            return 0.100 / 360.0
        if symbol in FX_G10_SET:
            return float(_swap_cost_frac(symbol, 1 if side > 0 else -1, 1, float(y3m) if math.isfinite(float(y3m)) else 1.0, 1.0, r_foreign_pct))
        if symbol in FX_EM_CONSERVATIVE:
            return 0.025 / 360.0
        # EQ / ETF / CMD / BONDS: Long pays rf + 2.5%, Short pays max(0, 2.5% - rf) (never fake carry)
        if side > 0:
            return (max(0.0, rf) + 0.025) / 360.0
        return max(0.0, 0.025 - max(0.0, rf)) / 360.0

    raise ValueError(f"unknown financing regime: {regime!r}")


def _load_symbol_m1_raw(symbol: str, months: list[str], cutoff_ms: int, root: Path = ROOT) -> pl.DataFrame:
    """Load active M1 bid/ask bars with hard holdout and cutoff guards."""
    for m in months:
        if is_holdout_month(m):
            raise PermissionError(f"refused: month {m} is in holdout")
    d_m1 = root / "data" / "dukascopy_m1" / symbol
    d_tk = root / "data" / "derived" / "m1_ticks" / symbol
    parts: list[pl.LazyFrame] = []
    for mo in months:
        fp_m1 = d_m1 / f"{mo}.parquet"
        fp_tk = d_tk / f"{mo}.parquet"
        if fp_m1.exists():
            lf = pl.scan_parquet(fp_m1)
            cols = lf.collect_schema().names()
            if "bid_vol" in cols and "ask_vol" in cols:
                lf = lf.filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
            parts.append(lf.select(
                pl.col("ts_ms").cast(pl.Int64),
                pl.col("bid_open").cast(pl.Float64),
                pl.col("ask_open").cast(pl.Float64),
                pl.col("bid_close").cast(pl.Float64),
                pl.col("ask_close").cast(pl.Float64),
            ))
        elif fp_tk.exists():
            parts.append(pl.scan_parquet(fp_tk).select(
                pl.col("ts_ms").cast(pl.Int64),
                pl.col("bid_open").cast(pl.Float64),
                pl.col("ask_open").cast(pl.Float64),
                pl.col("bid_close").cast(pl.Float64),
                pl.col("ask_close").cast(pl.Float64),
            ))
    if not parts:
        return pl.DataFrame(schema={
            "ts_ms": pl.Int64, "close_ms": pl.Int64,
            "bid_open": pl.Float64, "ask_open": pl.Float64,
            "bid_close": pl.Float64, "ask_close": pl.Float64,
        })
    lim = min(cutoff_ms, exploration_end_ms())
    return (
        pl.concat(parts)
        .filter(
            (pl.col("ts_ms") < lim)
            & (pl.col("bid_open") > 0) & (pl.col("ask_open") > 0) & (pl.col("ask_open") >= pl.col("bid_open"))
            & (pl.col("bid_close") > 0) & (pl.col("ask_close") > 0) & (pl.col("ask_close") >= pl.col("bid_close"))
        )
        .with_columns((pl.col("ts_ms") + 60_000).alias("close_ms"))
        .collect()
        .sort("ts_ms")
    )


def _nyse_grid_dates(start_date: datetime.date, end_date: datetime.date) -> list[datetime.date]:
    out: list[datetime.date] = []
    d = start_date
    while d <= end_date:
        if not skip_day(d, "index"):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _ewm_std_causal(r: np.ndarray, span: int, min_samples: int) -> np.ndarray:
    """Strictly causal EWM RMS volatility (zero-mean return std, matching daily_panel convention)."""
    n = len(r)
    out = np.full(n, np.nan, dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    var = np.nan
    cnt = 0
    for i in range(n):
        x = r[i]
        if math.isfinite(x):
            x2 = x * x
            if not math.isfinite(var):
                var = x2
            else:
                var = (1.0 - alpha) * var + alpha * x2
            cnt += 1
            if cnt >= min_samples:
                out[i] = math.sqrt(var)
        # On missing observation day, carry forward NaN (don't pollute with stale vol)
    return out


def build_continuous_daily_panel(
    symbols: tuple[str, ...] | list[str],
    start_date: datetime.date,
    end_date: datetime.date,
    root: Path = ROOT,
    cache_path: Path | None = None,
    force_rebuild: bool = False,
) -> pl.DataFrame:
    """
    Build strictly causal daily panel on NYSE trading-day grid (`dec_ms = 15:55 NY`).
    Hard cutoff `cutoff_ms = utc_ms(end_date + 1 day)` guarantees zero peek past `end_date`.
    """
    if end_date >= datetime.date(2025, 1, 1):
        raise PermissionError(f"refused: end_date {end_date} reaches the holdout")
    bad_syms = set(symbols) & EXCLUDED_SPLIT_SYMS
    if bad_syms:
        raise ValueError(f"refused: split-contaminated symbols included: {sorted(bad_syms)}")

    if cache_path is not None and cache_path.exists() and not force_rebuild:
        cached = pl.read_parquet(cache_path)
        if int(cached["dec_ms"].max()) >= _utc_ms(end_date + datetime.timedelta(days=1)):
            raise PermissionError("cached panel exceeds end_date cutoff")
        return cached

    cutoff_ms = _utc_ms(end_date + datetime.timedelta(days=1))
    lim = min(cutoff_ms, exploration_end_ms())

    # Include 10 days before start_date so first grid day can find obs_close
    mos = months_between(start_date - datetime.timedelta(days=10), end_date)
    for m in mos:
        if is_holdout_month(m):
            raise PermissionError(f"refused: month {m} is in holdout")

    dates = _nyse_grid_dates(start_date, end_date)
    dec_ms_arr = np.array([ny_ms(d, 15, 55) for d in dates], dtype=np.int64)
    n_days = len(dates)

    # Load strictly causal treasury y3m
    tr_path = root / "data" / "daily" / "treasury.parquet"
    if tr_path.exists():
        tr = (
            pl.read_parquet(tr_path)
            .sort("available_ms")
            .select(pl.col("available_ms").cast(pl.Int64).alias("_tav"), pl.col("y3m").cast(pl.Float64).alias("_y3m"))
            .filter(pl.col("_tav") <= lim)
        )
        tav = tr["_tav"].to_numpy()
        ty3 = tr["_y3m"].fill_null(1.0).to_numpy()
        iy = np.searchsorted(tav, dec_ms_arr, side="right") - 1
        y3m_grid = np.where(iy >= 0, ty3[np.maximum(iy, 0)], 1.0).astype(np.float64)
    else:
        y3m_grid = np.full(n_days, 1.0, dtype=np.float64)

    sym_frames: list[pl.DataFrame] = []
    for sym in symbols:
        m1 = _load_symbol_m1_raw(sym, mos, cutoff_ms=cutoff_ms, root=root)
        obs_close = np.full(n_days, np.nan, dtype=np.float64)
        exec_ts = np.full(n_days, -1, dtype=np.int64)
        exec_bid = np.full(n_days, np.nan, dtype=np.float64)
        exec_ask = np.full(n_days, np.nan, dtype=np.float64)
        exec_mid = np.full(n_days, np.nan, dtype=np.float64)
        hspr_buy = np.full(n_days, np.nan, dtype=np.float64)
        hspr_sell = np.full(n_days, np.nan, dtype=np.float64)
        tradable = np.zeros(n_days, dtype=bool)
        n_nights = np.zeros(n_days, dtype=np.int16)

        if m1.height > 0:
            ts = m1["ts_ms"].to_numpy().astype(np.int64)
            cms = m1["close_ms"].to_numpy().astype(np.int64)
            bo = m1["bid_open"].to_numpy().astype(np.float64)
            ao = m1["ask_open"].to_numpy().astype(np.float64)
            mc = ((m1["bid_close"].to_numpy() + m1["ask_close"].to_numpy()) * 0.5).astype(np.float64)

            # Observation close: last active bar with close_ms <= dec_ms (within 4 calendar days)
            i_obs = np.searchsorted(cms, dec_ms_arr, side="right") - 1
            ok_obs = (i_obs >= 0) & ((dec_ms_arr - cms[np.maximum(i_obs, 0)]) <= FOUR_DAYS_MS)
            obs_close[ok_obs] = mc[i_obs[ok_obs]]

            # Execution bar: first active bar with ts_ms >= dec_ms (and < cutoff_ms, within 4 calendar days)
            i_ex = np.searchsorted(ts, dec_ms_arr, side="left")
            in_bounds = i_ex < len(ts)
            safe_ex = np.minimum(i_ex, len(ts) - 1)
            ok_ex = in_bounds & ((ts[safe_ex] - dec_ms_arr) <= FOUR_DAYS_MS)
            exec_ts[ok_ex] = ts[safe_ex[ok_ex]]
            exec_bid[ok_ex] = bo[safe_ex[ok_ex]]
            exec_ask[ok_ex] = ao[safe_ex[ok_ex]]
            exec_mid[ok_ex] = 0.5 * (exec_bid[ok_ex] + exec_ask[ok_ex])

            hspr_buy[ok_ex] = np.maximum(0.0, (exec_ask[ok_ex] - exec_mid[ok_ex]) / exec_mid[ok_ex])
            hspr_sell[ok_ex] = np.maximum(0.0, (exec_mid[ok_ex] - exec_bid[ok_ex]) / exec_mid[ok_ex])

            bad_flags = np.array([is_bad_day(sym, d) for d in dates], dtype=bool)
            for t in range(n_days):
                if exec_ts[t] >= 0 and not bad_flags[t]:
                    if t == 0 or exec_ts[t] > exec_ts[t - 1]:
                        tradable[t] = True
                if t + 1 < n_days and exec_ts[t] >= 0 and exec_ts[t + 1] > exec_ts[t]:
                    n_nights[t] = int(rollovers(int(exec_ts[t]), int(exec_ts[t + 1])))

        # Causal daily return & Carver blended vol (0.7*EWM20 + 0.3*EWM60)
        obs_r1d = np.full(n_days, np.nan, dtype=np.float64)
        for t in range(1, n_days):
            if math.isfinite(obs_close[t]) and math.isfinite(obs_close[t - 1]) and obs_close[t - 1] > 0:
                obs_r1d[t] = math.log(obs_close[t] / obs_close[t - 1])
        s20 = _ewm_std_causal(obs_r1d, span=20, min_samples=15)
        s60 = _ewm_std_causal(obs_r1d, span=60, min_samples=20)
        sigma_eff = np.full(n_days, np.nan, dtype=np.float64)
        for t in range(n_days):
            if math.isfinite(s20[t]) and math.isfinite(s60[t]):
                sigma_eff[t] = max(VOL_FLOOR_DAILY, 0.7 * s20[t] + 0.3 * s60[t])
            elif math.isfinite(s20[t]):
                sigma_eff[t] = max(VOL_FLOOR_DAILY, s20[t])

        sym_frames.append(pl.DataFrame({
            "symbol": [sym] * n_days,
            "asset_class": [ASSET_CLASS_MAP.get(sym, "OTHER")] * n_days,
            "ny_date": dates,
            "year": np.array([d.year for d in dates], dtype=np.int32),
            "dec_ms": dec_ms_arr,
            "obs_close": obs_close,
            "obs_r1d": obs_r1d,
            "sigma_20d": s20,
            "sigma_60d": s60,
            "sigma_eff": sigma_eff,
            "exec_ts": exec_ts,
            "exec_bid": exec_bid,
            "exec_ask": exec_ask,
            "exec_mid": exec_mid,
            "hspr_buy": hspr_buy,
            "hspr_sell": hspr_sell,
            "tradable": tradable,
            "n_nights": n_nights,
            "y3m": y3m_grid,
        }))

    panel = pl.concat(sym_frames)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(cache_path)
    return panel


def simulate_continuous_asset(
    signal_f: np.ndarray,
    sigma_eff: np.ndarray,
    exec_mid: np.ndarray,
    hspr_buy: np.ndarray,
    hspr_sell: np.ndarray,
    tradable: np.ndarray,
    n_nights: np.ndarray,
    y3m: np.ndarray,
    symbol: str,
    *,
    target_vol_ann: float = 0.10,
    buffer_delta: float = 0.10,
    max_leverage: float = 4.0,
    band_mode: str = "to_edge",
    r_foreign: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """
    Simulate continuous daily target-position rebalancing with risk-unit no-trade buffer.
    Position `w[t]` is chosen at `dec_ms[t]` using ONLY `signal_f[t]` and `sigma_eff[t]`,
    executed at `exec_bar[t]`, held until `exec_bar[t+1]`, and its PnL/costs are attributed to `t+1`.
    """
    n = len(signal_f)
    if band_mode not in ("to_edge", "to_target"):
        raise ValueError(f"unknown band_mode: {band_mode!r}")

    sig = np.asarray(signal_f, dtype=np.float64)
    vol = np.asarray(sigma_eff, dtype=np.float64)
    mid = np.asarray(exec_mid, dtype=np.float64)
    hb = np.asarray(hspr_buy, dtype=np.float64)
    hs = np.asarray(hspr_sell, dtype=np.float64)
    trd = np.asarray(tradable, dtype=bool)
    nng = np.asarray(n_nights, dtype=np.float64)
    ym = np.asarray(y3m, dtype=np.float64)

    daily_tgt = target_vol_ann / math.sqrt(252.0)
    comm = commission_1way(symbol)

    vol_scale = np.zeros(n, dtype=np.float64)
    ok_vol = np.isfinite(vol) & (vol > 0.0)
    vol_scale[ok_vol] = daily_tgt / vol[ok_vol]

    target_w = np.zeros(n, dtype=np.float64)
    ok_sig = np.isfinite(sig) & ok_vol
    target_w[ok_sig] = np.clip(sig[ok_sig] * vol_scale[ok_sig], -max_leverage, max_leverage)

    buf = buffer_delta * vol_scale

    w = np.zeros(n, dtype=np.float64)
    dw = np.zeros(n, dtype=np.float64)
    w_prev = 0.0
    for t in range(n):
        if not trd[t]:
            w[t] = w_prev
            dw[t] = 0.0
            continue
        tw = target_w[t]
        diff = tw - w_prev
        bt = buf[t]
        if abs(diff) <= bt:
            w[t] = w_prev
            dw[t] = 0.0
        else:
            if band_mode == "to_edge":
                w_new = tw - (bt if diff > 0.0 else -bt)
            else:
                w_new = tw
            w[t] = w_new
            dw[t] = w_new - w_prev
            w_prev = w_new

    pnl_gross = np.zeros(n, dtype=np.float64)
    trade_cost = np.zeros(n, dtype=np.float64)
    fin_mkp = np.zeros(n, dtype=np.float64)
    fin_real = np.zeros(n, dtype=np.float64)

    if n >= 2:
        m0 = mid[:-1]
        m1 = mid[1:]
        ret = np.where(np.isfinite(m0) & np.isfinite(m1) & (m0 > 0.0), (m1 / m0) - 1.0, 0.0)
        pnl_gross[1:] = w[:-1] * ret

        dw0 = dw[:-1]
        hb0 = np.where(np.isfinite(hb[:-1]), hb[:-1], 0.0)
        hs0 = np.where(np.isfinite(hs[:-1]), hs[:-1], 0.0)
        spr_use = np.where(dw0 > 0.0, hb0, hs0)
        trade_cost[1:] = np.abs(dw0) * (spr_use + comm)

        w0 = w[:-1]
        ng0 = nng[:-1]
        ym0 = ym[:-1]
        for t in range(n - 1):
            wt = w0[t]
            nt = ng0[t]
            if wt != 0.0 and nt > 0.0:
                sd = 1 if wt > 0.0 else -1
                fin_mkp[t + 1] = abs(wt) * nt * financing_rate_daily(symbol, sd, ym0[t], "cfd_mkp")
                fin_real[t + 1] = abs(wt) * nt * financing_rate_daily(symbol, sd, ym0[t], "cfd_real", float(r_foreign[t]) if r_foreign is not None else 0.0)

    pnl_fut_0x = pnl_gross - trade_cost
    pnl_cfd_mkp = pnl_fut_0x - fin_mkp
    pnl_cfd_real = pnl_fut_0x - fin_real
    ann_turnover = float(np.sum(np.abs(dw)) * (252.0 / max(n, 1)))

    return {
        "w": w,
        "dw": dw,
        "pnl_gross": pnl_gross,
        "pnl_fut_0x": pnl_fut_0x,
        "pnl_cfd_mkp": pnl_cfd_mkp,
        "pnl_cfd_real": pnl_cfd_real,
        "trade_cost": trade_cost,
        "fin_mkp": fin_mkp,
        "fin_real": fin_real,
        "ann_turnover": ann_turnover,
    }


def simulate_continuous_reference(
    signal_f: np.ndarray,
    sigma_eff: np.ndarray,
    exec_mid: np.ndarray,
    hspr_buy: np.ndarray,
    hspr_sell: np.ndarray,
    tradable: np.ndarray,
    n_nights: np.ndarray,
    y3m: np.ndarray,
    symbol: str,
    *,
    target_vol_ann: float = 0.10,
    buffer_delta: float = 0.10,
    max_leverage: float = 4.0,
    band_mode: str = "to_edge",
    r_foreign: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Plain-Python scalar loop reference specification for unit-test parity verification."""
    n = len(signal_f)
    if band_mode not in ("to_edge", "to_target"):
        raise ValueError(f"unknown band_mode: {band_mode!r}")

    daily_tgt = target_vol_ann / math.sqrt(252.0)
    comm = commission_1way(symbol)

    w = [0.0] * n
    dw = [0.0] * n
    pnl_gross = [0.0] * n
    trade_cost = [0.0] * n
    fin_mkp = [0.0] * n
    fin_real = [0.0] * n

    w_prev = 0.0
    for t in range(n):
        v = float(sigma_eff[t])
        s = float(signal_f[t])
        if math.isfinite(v) and v > 0.0:
            vscale = daily_tgt / v
        else:
            vscale = 0.0

        if math.isfinite(s) and vscale > 0.0:
            tw = s * vscale
            if tw > max_leverage:
                tw = max_leverage
            elif tw < -max_leverage:
                tw = -max_leverage
        else:
            tw = 0.0

        if not bool(tradable[t]):
            w[t] = w_prev
            dw[t] = 0.0
        else:
            bt = buffer_delta * vscale
            diff = tw - w_prev
            if abs(diff) <= bt:
                w[t] = w_prev
                dw[t] = 0.0
            else:
                if band_mode == "to_edge":
                    w_new = tw - (bt if diff > 0.0 else -bt)
                else:
                    w_new = tw
                w[t] = w_new
                dw[t] = w_new - w_prev
                w_prev = w_new

        if t + 1 < n:
            m0 = float(exec_mid[t])
            m1 = float(exec_mid[t + 1])
            if math.isfinite(m0) and math.isfinite(m1) and m0 > 0.0:
                r = (m1 / m0) - 1.0
            else:
                r = 0.0
            pnl_gross[t + 1] = w[t] * r

            if dw[t] > 0.0:
                hspr = float(hspr_buy[t]) if math.isfinite(float(hspr_buy[t])) else 0.0
            else:
                hspr = float(hspr_sell[t]) if math.isfinite(float(hspr_sell[t])) else 0.0
            trade_cost[t + 1] = abs(dw[t]) * (hspr + comm)

            nt = float(n_nights[t])
            if w[t] != 0.0 and nt > 0.0:
                sd = 1 if w[t] > 0.0 else -1
                ymt = float(y3m[t])
                fin_mkp[t + 1] = abs(w[t]) * nt * financing_rate_daily(symbol, sd, ymt, "cfd_mkp")
                fin_real[t + 1] = abs(w[t]) * nt * financing_rate_daily(symbol, sd, ymt, "cfd_real", float(r_foreign[t]) if r_foreign is not None else 0.0)

    wa = np.array(w, dtype=np.float64)
    dwa = np.array(dw, dtype=np.float64)
    pga = np.array(pnl_gross, dtype=np.float64)
    tca = np.array(trade_cost, dtype=np.float64)
    fma = np.array(fin_mkp, dtype=np.float64)
    fra = np.array(fin_real, dtype=np.float64)
    p0 = pga - tca
    return {
        "w": wa,
        "dw": dwa,
        "pnl_gross": pga,
        "pnl_fut_0x": p0,
        "pnl_cfd_mkp": p0 - fma,
        "pnl_cfd_real": p0 - fra,
        "trade_cost": tca,
        "fin_mkp": fma,
        "fin_real": fra,
        "ann_turnover": float(np.sum(np.abs(dwa)) * (252.0 / max(n, 1))),
    }
