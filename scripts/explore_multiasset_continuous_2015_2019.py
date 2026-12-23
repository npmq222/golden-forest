#!/usr/bin/env python3
"""
Multi-Asset Continuous Target-Position Exploration (Dev ONLY: 2015-2019, warmup 2011-2014).
49 clean, split-free Dukascopy M1 symbols across Equities, Commodities, FX (G10+EM),
Sovereign Bonds, US Sector/Macro ETFs, and BTCUSD.

HARD BOUNDARIES:
- ZERO reads of OOS 2020-2024 or Holdout 2025+ (enforced via utc_ms(2020-01-01) cutoff).
- ZERO writes to research/trials.jsonl.
- $0 data cost.
"""

from __future__ import annotations

import datetime
import math
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.continuous_sim import (  # noqa: E402
    ALL_CLEAN_49,
    BONDS_5,
    BONDS_ETF2,
    BONDS_TR3,
    CMD_6,
    CRYPTO_1,
    EQ_11,
    ETF_SECT_10,
    FX_16,
    FX_EM_5,
    FX_G10_11,
    TIER_A_33,
    build_continuous_daily_panel,
    commission_1way,
    financing_rate_daily,
    simulate_continuous_asset,
)
from goldenforest.calendar import ny_ms  # noqa: E402
from goldenforest.daily_panel import COT_MARKET_MAP  # noqa: E402

DEV_START = datetime.date(2015, 1, 1)
DEV_END = datetime.date(2019, 12, 31)
WARMUP_START = datetime.date(2011, 1, 1)
CUTOFF_2020_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

COT_EXT_MAP: dict[str, str] = {
    **COT_MARKET_MAP,
    "EURCHF": "eur",
    "USDCNH": "dxy",
    "USDMXN": "dxy",
    "USDNOK": "dxy",
    "USDSEK": "dxy",
    "USDZAR": "dxy",
    "GASCMDUSD": "wti",
}


# ── Stats Helpers ───────────────────────────────────────────────────────────────
def _sharpe(v: np.ndarray) -> float:
    ok = np.isfinite(v)
    x = v[ok]
    if len(x) < 20:
        return math.nan
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _no_top3_sharpe(v: np.ndarray) -> float:
    x = np.where(np.isfinite(v), v, 0.0).copy()
    if len(x) < 25:
        return math.nan
    idx = np.argsort(x)[::-1][:3]
    x[idx] = 0.0
    return _sharpe(x)


def _max_dd(v: np.ndarray) -> float:
    x = np.where(np.isfinite(v), v, 0.0)
    eq = np.cumsum(x)
    peak = np.maximum.accumulate(np.maximum(eq, 0.0))
    return float(np.min(eq - peak)) if len(eq) > 0 else 0.0


def _p_sign_perm(v: np.ndarray, n_perm: int = 1000, seed: int = 42) -> float:
    nz = v[np.isfinite(v) & (v != 0.0)]
    if len(nz) < 10:
        return 1.0
    obs = float(np.mean(nz))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _block_shuffle_p(v_list: list[np.ndarray], obs_sh: float, block: int = 20, n_perm: int = 500, seed: int = 7) -> float:
    """Null of no edge: random sign per sleeve and block (the earlier time shift kept each sleeve's mean, so it did not test edge)."""
    rng = np.random.default_rng(seed)
    n = len(v_list[0])
    cnt = 0
    for _ in range(n_perm):
        s = np.zeros(n, dtype=np.float64)
        for v in v_list:
            s += v * np.repeat(rng.choice(np.array([-1.0, 1.0]), size=n // block + 1), block)[:n]
        if _sharpe(s / len(v_list)) >= obs_sh:
            cnt += 1
    return float((cnt + 1) / (n_perm + 1))


def _corr(a: np.ndarray, b: np.ndarray, min_n: int = 60) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < min_n:
        return math.nan
    sa, sb = float(np.std(a[ok])), float(np.std(b[ok]))
    if sa <= 0 or sb <= 0:
        return math.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _yr_sharpes(dates: np.ndarray, v: np.ndarray) -> str:
    yrs = np.array([d.year for d in dates])
    parts = []
    for y in sorted(np.unique(yrs)):
        sh = _sharpe(v[yrs == y])
        parts.append(f"{sh:+.2f}" if math.isfinite(sh) else "nan")
    return "[" + ",".join(parts) + "]"


def _inv_vol_combine(series_list: list[np.ndarray], lookback: int = 120) -> np.ndarray:
    """Strictly causal InvVol weighting across daily return arrays (uses t-lookback..t-1 only)."""
    mat = np.vstack([np.where(np.isfinite(v), v, 0.0) for v in series_list])  # (K, T)
    k, n = mat.shape
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        if t < 20:
            w = np.full(k, 1.0 / k)
        else:
            lo = max(0, t - lookback)
            sds = np.std(mat[:, lo:t], axis=1, ddof=1)
            active = sds > 1e-12
            if not np.any(active):
                w = np.full(k, 1.0 / k)
            else:
                inv = np.where(active, 1.0 / np.maximum(sds, 1e-12), 0.0)
                w = inv / np.sum(inv)
        out[t] = float(np.dot(w, mat[:, t]))
    return out


# ── Signal Math (Strictly Causal) ───────────────────────────────────────────────
def _ewm_mean_causal(x: np.ndarray, span: int) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    alpha = 2.0 / (span + 1.0)
    mu = np.nan
    for i in range(n):
        v = x[i]
        if math.isfinite(v):
            mu = v if not math.isfinite(mu) else (1.0 - alpha) * mu + alpha * v
            out[i] = mu
    return out


def _ewmac_rw_std(fast: int, slow: int) -> float:
    """Exact theoretical std of EMA(fast) - EMA(slow) on unit-variance random walk log price."""
    qf = 1.0 - 2.0 / (fast + 1.0)
    qs = 1.0 - 2.0 / (slow + 1.0)
    var = (qf * qf) / (1.0 - qf * qf) + (qs * qs) / (1.0 - qs * qs) - 2.0 * (qf * qs) / (1.0 - qf * qs)
    return math.sqrt(max(var, 1e-12))


def _ewmac_signal(log_c: np.ndarray, sigma_eff: np.ndarray, fast: int, slow: int) -> np.ndarray:
    ef = _ewm_mean_causal(log_c, fast)
    es = _ewm_mean_causal(log_c, slow)
    denom = sigma_eff * _ewmac_rw_std(fast, slow)
    out = np.full(len(log_c), np.nan, dtype=np.float64)
    ok = np.isfinite(ef) & np.isfinite(es) & np.isfinite(denom) & (denom > 0)
    out[ok] = np.clip((ef[ok] - es[ok]) / denom[ok], -2.0, 2.0)
    return out


def _donchian_signal(c: np.ndarray, n_win: int) -> np.ndarray:
    s = pd.Series(c)
    hi = s.rolling(n_win, min_periods=max(10, n_win // 2)).max().to_numpy()
    lo = s.rolling(n_win, min_periods=max(10, n_win // 2)).min().to_numpy()
    rng = hi - lo
    out = np.full(len(c), np.nan, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(rng) & (rng > 0)
    out[ok] = np.clip((2.0 * (c[ok] - lo[ok]) / rng[ok] - 1.0) * 1.5, -2.0, 2.0)
    return out


def _nanmean_cols(arrs: list[np.ndarray], scale: float = 1.0, clip_v: float = 2.0) -> np.ndarray:
    mat = np.vstack(arrs)
    cnt = np.sum(np.isfinite(mat), axis=0)
    s = np.nansum(mat, axis=0)
    out = np.full(mat.shape[1], np.nan, dtype=np.float64)
    ok = cnt > 0
    out[ok] = np.clip((s[ok] / cnt[ok]) * scale, -clip_v, clip_v)
    return out


def _rolling_ac1(r: np.ndarray, win: int = 20) -> np.ndarray:
    s = pd.Series(r)
    return s.rolling(win, min_periods=12).corr(s.shift(1)).to_numpy()


def _rolling_er(log_c: np.ndarray, win: int = 20) -> np.ndarray:
    s = pd.Series(log_c)
    num = (s - s.shift(win)).abs()
    den = s.diff().abs().rolling(win, min_periods=12).sum()
    return (num / den.replace(0.0, np.nan)).to_numpy()


def _basket_pnl(
    sym_data: dict[str, dict[str, np.ndarray]],
    symbols: tuple[str, ...] | list[str],
    signals: dict[str, np.ndarray],
    eval_mask: np.ndarray,
    buffer_delta: float = 0.10,
    target_vol_ann: float = 0.10,
    risk_scale_sqrt_k: bool = False,
) -> dict[str, np.ndarray | float | int]:
    """Run continuous sim per symbol over full array, slice to `eval_mask`, combine equally."""
    n_eval = int(np.sum(eval_mask))
    gross = np.zeros(n_eval, dtype=np.float64)
    f0 = np.zeros(n_eval, dtype=np.float64)
    mkp = np.zeros(n_eval, dtype=np.float64)
    real = np.zeros(n_eval, dtype=np.float64)
    tcost = np.zeros(n_eval, dtype=np.float64)
    cnt_active = np.zeros(n_eval, dtype=np.float64)
    turn_sum = 0.0
    n_syms_used = 0
    for s in symbols:
        if s not in sym_data or s not in signals:
            continue
        sd = sym_data[s]
        res = simulate_continuous_asset(
            signals[s], sd["sigma_eff"], sd["exec_mid"], sd["hspr_buy"], sd["hspr_sell"],
            sd["tradable"], sd["n_nights"], sd["y3m"], s,
            target_vol_ann=target_vol_ann, buffer_delta=buffer_delta, max_leverage=4.0,
        )
        pg = res["pnl_gross"][eval_mask]
        p0 = res["pnl_fut_0x"][eval_mask]
        pm = res["pnl_cfd_mkp"][eval_mask]
        pr = res["pnl_cfd_real"][eval_mask]
        tc = res["trade_cost"][eval_mask]
        wm = res["w"][eval_mask]
        active = np.isfinite(sd["exec_mid"][eval_mask]) & (np.abs(wm) > 0)
        # Active sleeve window = where exec_mid exists & sigma_eff exists (so inactive pre-2017 ETFs don't dilute denominator!)
        avail = np.isfinite(sd["exec_mid"][eval_mask]) & np.isfinite(sd["sigma_eff"][eval_mask])
        if int(np.sum(avail)) < 20:
            continue
        gross += np.where(avail, pg, 0.0)
        f0 += np.where(avail, p0, 0.0)
        mkp += np.where(avail, pm, 0.0)
        real += np.where(avail, pr, 0.0)
        tcost += np.where(avail, tc, 0.0)
        cnt_active += avail.astype(np.float64)
        # Annualized turnover over the symbol's available days
        dw_m = res["dw"][eval_mask]
        turn_sum += float(np.sum(np.abs(dw_m)) * (252.0 / max(int(np.sum(avail)), 1)))
        n_syms_used += 1

    denom = np.where(cnt_active > 0, np.sqrt(cnt_active) if risk_scale_sqrt_k else cnt_active, 1.0)
    valid = cnt_active > 0
    return {
        "gross": np.where(valid, gross / denom, 0.0),
        "fut_0x": np.where(valid, f0 / denom, 0.0),
        "cfd_mkp": np.where(valid, mkp / denom, 0.0),
        "cfd_real": np.where(valid, real / denom, 0.0),
        "trade_cost": np.where(valid, tcost / denom, 0.0),
        "ann_turn": turn_sum / max(n_syms_used, 1),
        "n_active_days": int(np.sum(valid)),
        "n_syms": n_syms_used,
    }


def _reconstruct_dev_int1(dates_dev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load INT 1 strictly on 2017-2019 (ZERO 2020+ access)."""
    z = np.load(ROOT / "data" / "derived" / "audit_fx_pillar1_2017_2024.npz", allow_pickle=True)
    d_all = np.array([str(x) for x in z["days_all"]])
    m1719 = d_all <= "2019-12-31"
    d_fx = d_all[m1719]
    fx_0x = {d_fx[i]: float(z["FX2_MLP_SW_k0.50__0x"][m1719][i]) for i in range(len(d_fx))}
    fx_mkp = {d_fx[i]: float(z["FX2_MLP_SW_k0.50__mkp"][m1719][i]) for i in range(len(d_fx))}
    fx_cfd = {d_fx[i]: float(z["FX2_MLP_SW_k0.50__cfd"][m1719][i]) for i in range(len(d_fx))}

    got = pl.read_parquet(ROOT / "data" / "derived" / "gotobi_risk_2015_2019.parquet").filter(pl.col("year") >= 2017)
    got_map: dict[str, float] = {}
    for row in got.select("ny_date", "r_time").iter_rows(named=True):
        k = str(row["ny_date"])
        got_map[k] = got_map.get(k, 0.0) + (float(row["r_time"]) if row["r_time"] is not None else 0.0)

    d_strs = [d.isoformat() for d in dates_dev]
    s_fx0 = np.array([fx_0x.get(x, 0.0) for x in d_strs], dtype=np.float64)
    s_fxm = np.array([fx_mkp.get(x, 0.0) for x in d_strs], dtype=np.float64)
    s_fxc = np.array([fx_cfd.get(x, 0.0) for x in d_strs], dtype=np.float64)
    s_got = np.array([got_map.get(x, 0.0) for x in d_strs], dtype=np.float64)

    int1_0x = _inv_vol_combine([s_fx0, s_got], lookback=120)
    int1_mkp = _inv_vol_combine([s_fxm, s_got], lookback=120)
    int1_cfd = _inv_vol_combine([s_fxc, s_got], lookback=120)
    return int1_0x, int1_mkp, int1_cfd


def _load_macro_daily_on_grid(dec_ms_grid: np.ndarray, dates_grid: np.ndarray) -> dict[str, np.ndarray]:
    """Strictly causal macro series joined `available_ms <= dec_ms` (< 2020-01-01)."""
    d = ROOT / "data" / "daily"
    lim = CUTOFF_2020_MS

    def _asof(df: pl.DataFrame, col: str, fill_val: float = np.nan) -> np.ndarray:
        df = df.filter(pl.col("available_ms") < lim).sort("available_ms")
        av = df["available_ms"].to_numpy().astype(np.int64)
        vals = df[col].to_numpy().astype(np.float64)
        idx = np.searchsorted(av, dec_ms_grid, side="right") - 1
        out = np.full(len(dec_ms_grid), fill_val, dtype=np.float64)
        ok = idx >= 0
        out[ok] = vals[idx[ok]]
        return out

    vix_df = pl.read_parquet(d / "vix.parquet").sort("date")
    vix_raw = _asof(vix_df, "close")
    vix_s = pd.Series(vix_raw)
    vix_pct252 = vix_s.rolling(252, min_periods=60).rank(pct=True).to_numpy()

    tr = pl.read_parquet(d / "treasury.parquet").sort("date").with_columns(
        (pl.col("y10") - pl.col("y2")).alias("slope"),
        pl.col("y10").diff(20).alias("dy10_20d"),
    )
    slope_raw = _asof(tr, "slope")
    sl_s = pd.Series(slope_raw)
    y10_y2_z = ((sl_s - sl_s.rolling(252, min_periods=60).mean()) / sl_s.rolling(252, min_periods=60).std()).to_numpy()
    y3m = _asof(tr, "y3m", 1.0)
    y10 = _asof(tr, "y10", 2.0)

    t10 = pl.read_parquet(d / "fred_t10yie.parquet").sort("date").rename({"value": "bei10"})
    tr_r = tr.select("date", "y10").join(t10.select("date", "bei10"), on="date", how="inner").sort("date")
    tr_r = tr_r.join(t10.select("date", "available_ms"), on="date", how="left").with_columns(
        ((pl.col("y10") - pl.col("bei10")) - (pl.col("y10") - pl.col("bei10")).shift(20)).alias("real_chg20")
    )
    real_y10_chg20d = _asof(tr_r, "real_chg20")

    def _weekly_causal(fname: str) -> tuple[np.ndarray, np.ndarray]:
        w = pl.read_parquet(d / fname).sort("date").with_columns(
            ((pl.col("value") - pl.col("value").rolling_mean(156, min_samples=52))
             / pl.col("value").rolling_std(156, min_samples=52)).alias("z"),
            ((pl.col("value") - pl.col("value").shift(4))
             / pl.col("value").rolling_std(156, min_samples=52)).alias("c4"),
        )
        return _asof(w, "z"), _asof(w, "c4")

    nfci_z, _ = _weekly_causal("fred_nfci.parquet")
    _, stlfsi_c4 = _weekly_causal("fred_stlfsi4.parquet")

    epu = pl.read_parquet(d / "fred_usepuindxd.parquet").sort("date").with_columns(
        pl.col("value").clip(lower_bound=0.0).log1p().ewm_mean(span=5, adjust=False, min_samples=5).alias("le")
    ).with_columns(
        ((pl.col("le") - pl.col("le").rolling_mean(252, min_samples=60))
         / pl.col("le").rolling_std(252, min_samples=60)).alias("epu_z")
    )
    epu_z = _asof(epu, "epu_z")

    # COT per market
    cot_df = pl.read_parquet(d / "cot.parquet").filter(pl.col("available_ms") < lim).sort("available_ms")
    cot_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mkt, grp in cot_df.group_by("market", maintain_order=False):
        g = grp.sort("available_ms").with_columns(
            ((pl.col("nc_long") - pl.col("nc_short")) / pl.col("oi").clip(lower_bound=1.0)).alias("net")
        ).with_columns(
            ((pl.col("net") - pl.col("net").rolling_mean(52, min_samples=20))
             / pl.col("net").rolling_std(52, min_samples=20)).alias("z52"),
            (pl.col("net") - pl.col("net").shift(4)).alias("c4"),
        )
        cot_map[str(mkt[0])] = (_asof(g, "z52", 0.0), _asof(g, "c4", 0.0))

    # Calendar: TOM flag, EOM trading days left, trading days to next scheduled FOMC
    n = len(dates_grid)
    tom_flag = np.zeros(n, dtype=np.float64)
    eom_days_left = np.full(n, 20.0, dtype=np.float64)
    ym_arr = np.array([(d.year, d.month) for d in dates_grid])
    for i in range(n):
        ym_cur = tuple(ym_arr[i])
        # days remaining in month including today
        rem = 0
        j = i
        while j < n and tuple(ym_arr[j]) == ym_cur:
            rem += 1
            j += 1
        eom_days_left[i] = float(rem - 1)  # 0 on last trading day of month
        # days elapsed in month including today
        elap = 0
        j = i
        while j >= 0 and tuple(ym_arr[j]) == ym_cur:
            elap += 1
            j -= 1
        if (rem == 1) or (elap <= 3):
            tom_flag[i] = 1.0

    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("event") == "fomc") & (pl.col("scheduled") == True) & (pl.col("ts_ms") < lim)  # noqa: E712
    ).sort("ts_ms")
    fomc_dates = sorted([datetime.date.fromisoformat(x) for x in ev["date"].to_list()])
    fomc_ts = ev["ts_ms"].to_numpy().astype(np.int64)
    date_to_idx = {d: i for i, d in enumerate(dates_grid)}
    fomc_idx = np.array([date_to_idx[d] for d in fomc_dates if d in date_to_idx], dtype=np.int64)
    days_to_fomc = np.full(n, 30.0, dtype=np.float64)
    for i in range(n):
        pos = int(np.searchsorted(fomc_idx, i, side="left"))
        if pos < len(fomc_idx):
            days_to_fomc[i] = float(min(30, fomc_idx[pos] - i))

    return {
        "vix": vix_raw,
        "vix_pct252": vix_pct252,
        "y10_y2_z": y10_y2_z,
        "y3m": y3m,
        "y10": y10,
        "real_y10_chg20d": real_y10_chg20d,
        "nfci_z": nfci_z,
        "stlfsi_c4": stlfsi_c4,
        "epu_z": epu_z,
        "cot_map": cot_map,
        "tom_flag": tom_flag,
        "eom_days_left": eom_days_left,
        "days_to_fomc": days_to_fomc,
        "fomc_dates": fomc_dates,
        "fomc_ts": fomc_ts,
    }


def _check_pre_fomc_24h(symbols: tuple[str, ...], dates_grid: np.ndarray, fomc_dates: list[datetime.date], fomc_ts: np.ndarray) -> dict[str, np.ndarray]:
    """Exact M1 bid/ask 24h Pre-FOMC drift: 15:55 NY day before FOMC -> 13:55 NY FOMC day (0 lookahead past 14:00)."""
    date_to_idx = {d: i for i, d in enumerate(dates_grid)}
    out: dict[str, np.ndarray] = {}
    pairs: list[tuple[int, int, int, int]] = []  # (idx_prev, dec_prev_ms, idx_fomc, exit_ms)
    for fd, fts in zip(fomc_dates, fomc_ts):
        if fd < DEV_START or fd > DEV_END or fd not in date_to_idx:
            continue
        i_f = date_to_idx[fd]
        if i_f <= 0:
            continue
        i_p = i_f - 1
        dec_p = ny_ms(dates_grid[i_p], 15, 55)
        ex_f = int(fts) - 5 * 60_000
        if ex_f <= dec_p or ex_f >= CUTOFF_2020_MS:
            continue
        pairs.append((i_p, dec_p, i_f, ex_f))

    n = len(dates_grid)
    for sym in symbols:
        pnl_0 = np.zeros(n, dtype=np.float64)
        pnl_m = np.zeros(n, dtype=np.float64)
        pnl_r = np.zeros(n, dtype=np.float64)
        d_m1 = ROOT / "data" / "dukascopy_m1" / sym
        comm = commission_1way(sym) * 2.0
        for i_p, dec_p, i_f, ex_f in pairs:
            ym = f"{dates_grid[i_p].year}-{dates_grid[i_p].month:02d}"
            ym2 = f"{dates_grid[i_f].year}-{dates_grid[i_f].month:02d}"
            dfs = []
            for mo in sorted({ym, ym2}):
                fp = d_m1 / f"{mo}.parquet"
                if fp.exists():
                    lf = pl.scan_parquet(fp)
                    cols = lf.collect_schema().names()
                    if "bid_vol" in cols:
                        lf = lf.filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
                    dfs.append(lf.select("ts_ms", "bid_open", "ask_open").filter(pl.col("ts_ms") < CUTOFF_2020_MS))
            if not dfs:
                continue
            df = pl.concat(dfs).collect().sort("ts_ms")
            if df.height == 0:
                continue
            ts = df["ts_ms"].to_numpy()
            bo = df["bid_open"].to_numpy()
            ao = df["ask_open"].to_numpy()
            ii = int(np.searchsorted(ts, dec_p, "left"))
            ie = int(np.searchsorted(ts, ex_f, "left"))
            if ii >= len(ts) or ie >= len(ts) or (ts[ii] - dec_p) > 4 * 3600_000 or abs(ts[ie] - ex_f) > 3600_000 or ie <= ii:
                continue
            ret = (float(bo[ie]) - float(ao[ii])) / float(ao[ii]) - comm
            pnl_0[i_f] = ret
            pnl_m[i_f] = ret - financing_rate_daily(sym, 1, 1.5, "cfd_mkp")
            pnl_r[i_f] = ret - financing_rate_daily(sym, 1, 1.5, "cfd_real")
        out[sym] = np.vstack([pnl_0, pnl_m, pnl_r])
    return out


def main() -> None:
    t0 = time.time()
    print("=" * 100)
    print("MULTI-ASSET CONTINUOUS REBALANCING EXPLORATION (DEV ONLY: 2015-2019, warmup 2011-2014)")
    print("=" * 100)

    cache_p = ROOT / "data" / "derived" / "continuous_daily_panel_2011_2019.parquet"
    print(f"[1] Loading/building daily panel for {len(ALL_CLEAN_49)} clean symbols...")
    panel = build_continuous_daily_panel(ALL_CLEAN_49, WARMUP_START, DEV_END, root=ROOT, cache_path=cache_p)
    assert int(panel["dec_ms"].max()) < CUTOFF_2020_MS, "LEAK: panel reaches 2020!"
    print(f"    Panel shape={panel.shape}, max_date={panel['ny_date'].max()}, elapsed={time.time()-t0:.1f}s")

    # Sanity check for unexpected jumps |obs_r1d| > 20%
    allowed_jmp = {"EURCHF", "USDCHF", "GASCMDUSD", "BTCUSD"}
    jmps = panel.filter((pl.col("ny_date") >= DEV_START) & (pl.col("obs_r1d").abs() > 0.20))
    bad_jmps = jmps.filter(~pl.col("symbol").is_in(list(allowed_jmp)))
    if bad_jmps.height > 0:
        print("    [WARN] Unexpected |obs_r1d|>20% jumps found:")
        print(bad_jmps.select("symbol", "ny_date", "obs_r1d").head(20))
    else:
        print(f"    Jump check CLEAN: {jmps.height} jumps >20% (all inside known macro/crypto {sorted(allowed_jmp)}).")

    # Split panel into per-symbol numpy dicts on unified NYSE grid
    sym_data: dict[str, dict[str, np.ndarray]] = {}
    dates_grid: np.ndarray | None = None
    dec_ms_grid: np.ndarray | None = None
    for s in ALL_CLEAN_49:
        sub = panel.filter(pl.col("symbol") == s).sort("ny_date")
        if dates_grid is None:
            dates_grid = np.array(sub["ny_date"].to_list())
            dec_ms_grid = sub["dec_ms"].to_numpy().astype(np.int64)
        oc = sub["obs_close"].to_numpy().astype(np.float64)
        sym_data[s] = {
            "obs_close": oc,
            "log_c": np.where(np.isfinite(oc) & (oc > 0), np.log(oc), np.nan),
            "obs_r1d": sub["obs_r1d"].to_numpy().astype(np.float64),
            "sigma_eff": sub["sigma_eff"].to_numpy().astype(np.float64),
            "exec_mid": sub["exec_mid"].to_numpy().astype(np.float64),
            "exec_bid": sub["exec_bid"].to_numpy().astype(np.float64),
            "exec_ask": sub["exec_ask"].to_numpy().astype(np.float64),
            "hspr_buy": sub["hspr_buy"].to_numpy().astype(np.float64),
            "hspr_sell": sub["hspr_sell"].to_numpy().astype(np.float64),
            "tradable": sub["tradable"].to_numpy().astype(bool),
            "n_nights": sub["n_nights"].to_numpy().astype(np.int16),
            "y3m": sub["y3m"].to_numpy().astype(np.float64),
        }

    assert dates_grid is not None and dec_ms_grid is not None
    dev_mask = np.array([(DEV_START <= d <= DEV_END) for d in dates_grid], dtype=bool)
    dev17_mask = np.array([(datetime.date(2017, 1, 1) <= d <= DEV_END) for d in dates_grid], dtype=bool)
    dates_dev = dates_grid[dev_mask]
    dates_1719 = dates_grid[dev17_mask]
    # Index mapping inside dev_mask for 2017-2019 slice
    dev_is_1719 = np.array([d.year >= 2017 for d in dates_dev], dtype=bool)

    # ── CHECK 0: Discrete vs Continuous Parity & Cost Audit ─────────────────────
    print("\n" + "-" * 100)
    print("CHECK 0 — DISCRETE VS CONTINUOUS PARITY (2015-2019)")
    print("-" * 100)
    for sym in ("EURUSD", "USA500IDXUSD"):
        sd = sym_data[sym]
        for hold in (1, 5):
            # Step 0 -> +1 -> 0 every 2*hold days
            sig = np.zeros(len(dates_grid), dtype=np.float64)
            idxs = np.where(dev_mask)[0]
            sig_disc, sig_cont = [], []
            for k in range(0, len(idxs) - hold, 2 * hold):
                t_in = idxs[k]
                t_ex = idxs[k + hold]
                if not (sd["tradable"][t_in] and sd["tradable"][t_ex] and math.isfinite(sd["sigma_eff"][t_in])):
                    continue
                sig[t_in : t_ex] = 1.0
            # Run continuous with fixed vol = 0.01 (so w_t = 1.0 when signal_f = 1.0 -> exact 100% notional compare!)
            vol_fix = np.full(len(dates_grid), 0.10 / math.sqrt(252.0), dtype=np.float64)
            res = simulate_continuous_asset(
                sig, vol_fix, sd["exec_mid"], sd["hspr_buy"], sd["hspr_sell"],
                sd["tradable"], sd["n_nights"], sd["y3m"], sym,
                target_vol_ann=0.10, buffer_delta=0.0, max_leverage=4.0,
            )
            comm_rt = 2.0 * commission_1way(sym)
            for k in range(0, len(idxs) - hold, 2 * hold):
                t_in, t_ex = idxs[k], idxs[k + hold]
                if sig[t_in] == 1.0 and np.all(sd["tradable"][t_in : t_ex + 1]):
                    disc = (sd["exec_bid"][t_ex] - sd["exec_ask"][t_in]) / sd["exec_ask"][t_in] - comm_rt
                    cont = float(np.sum(res["pnl_fut_0x"][t_in + 1 : t_ex + 1]))
                    sig_disc.append(disc)
                    sig_cont.append(cont)
            c_arr, d_arr = np.array(sig_cont), np.array(sig_disc)
            diff = np.abs(c_arr - d_arr)
            print(f"  {sym:13s} hold={hold}d  n={len(d_arr):3d}  corr={np.corrcoef(c_arr, d_arr)[0,1]:.6f}  mean|diff|={diff.mean()*1e4:.3f} bp  max|diff|={diff.max()*1e4:.3f} bp")

    # ── Precompute TSMOM & Breakout Signals for all 49 symbols ──────────────────
    sig_t1: dict[str, np.ndarray] = {}
    sig_t2: dict[str, np.ndarray] = {}
    sig_t3: dict[str, np.ndarray] = {}
    sig_t4: dict[str, np.ndarray] = {}
    sig_t5: dict[str, np.ndarray] = {}
    sig_bh: dict[str, np.ndarray] = {}
    for s in ALL_CLEAN_49:
        sd = sym_data[s]
        e4 = _ewmac_signal(sd["log_c"], sd["sigma_eff"], 4, 16)
        e8 = _ewmac_signal(sd["log_c"], sd["sigma_eff"], 8, 32)
        e16 = _ewmac_signal(sd["log_c"], sd["sigma_eff"], 16, 64)
        e32 = _ewmac_signal(sd["log_c"], sd["sigma_eff"], 32, 128)
        e64 = _ewmac_signal(sd["log_c"], sd["sigma_eff"], 64, 256)
        d20 = _donchian_signal(sd["obs_close"], 20)
        d60 = _donchian_signal(sd["obs_close"], 60)
        d120 = _donchian_signal(sd["obs_close"], 120)
        sig_t1[s] = _nanmean_cols([e4, e8], scale=1.2)
        sig_t2[s] = _nanmean_cols([e8, e16], scale=1.2)
        sig_t3[s] = _nanmean_cols([e16, e32, e64], scale=1.25)
        sig_t4[s] = _nanmean_cols([d20, d60, d120], scale=1.15)
        sig_t5[s] = _nanmean_cols([sig_t2[s], sig_t3[s], sig_t4[s]], scale=1.15)
        sig_bh[s] = np.where(np.isfinite(sd["sigma_eff"]), 1.0, np.nan)

    # Reconstruct INT 1 Dev (2017-2019) and BH_EQ11 baseline
    int1_0x, int1_mkp, int1_cfd = _reconstruct_dev_int1(dates_1719)
    bh_eq_res = _basket_pnl(sym_data, EQ_11, sig_bh, dev_mask, buffer_delta=0.10, risk_scale_sqrt_k=True)
    bh_eq_0x = bh_eq_res["fut_0x"]
    bh_eq_1719 = bh_eq_0x[dev_is_1719]
    print(f"\n  [REF] INT 1 Dev (2017-2019): 0x={_sharpe(int1_0x):+.2f} | mkp={_sharpe(int1_mkp):+.2f} | cfd={_sharpe(int1_cfd):+.2f}")
    print(f"  [REF] BH_EQ11  (2015-2019): 0x={_sharpe(bh_eq_res['fut_0x']):+.2f} | mkp={_sharpe(bh_eq_res['cfd_mkp']):+.2f} | real={_sharpe(bh_eq_res['cfd_real']):+.2f} | turn={bh_eq_res['ann_turn']:.1f}x")
    print(f"  [REF] BH_EQ11  (2017-2019): 0x={_sharpe(bh_eq_1719):+.2f} | corr_INT1={_corr(bh_eq_1719, int1_0x):+.2f}")

    # Cost drag audit per class on T2_MED
    print("\n  [COST AUDIT] Per-class avg spread, trading drag, financing drag (T2_MED, 10% vol tgt):")
    print(f"  {'CLASS':12s} {'SPR_BP':7s} {'COST_d0':8s} {'COST_d10':8s} {'COST_d25':8s} {'TURN_d10':8s} {'FIN_MKP':8s} {'FIN_REAL':8s}")
    for cname, syms in [
        ("EQ_11", EQ_11), ("CMD_6", CMD_6), ("FX_G10_11", FX_G10_11), ("FX_EM_5", FX_EM_5),
        ("BONDS_TR3", BONDS_TR3), ("BONDS_ETF2", BONDS_ETF2), ("ETF_SECT_10", ETF_SECT_10), ("BTCUSD", CRYPTO_1),
    ]:
        sprs = []
        for s in syms:
            sd = sym_data[s]
            m = dev_mask & np.isfinite(sd["hspr_buy"]) & np.isfinite(sd["hspr_sell"])
            if np.any(m):
                sprs.append(float(np.nanmedian((sd["hspr_buy"][m] + sd["hspr_sell"][m]) * 1e4)))
        m_use = dev_mask if cname in ("EQ_11", "CMD_6", "FX_G10_11", "FX_EM_5") else dev17_mask
        r0 = _basket_pnl(sym_data, syms, sig_t2, m_use, buffer_delta=0.0, risk_scale_sqrt_k=False)
        r1 = _basket_pnl(sym_data, syms, sig_t2, m_use, buffer_delta=0.10, risk_scale_sqrt_k=False)
        r2 = _basket_pnl(sym_data, syms, sig_t2, m_use, buffer_delta=0.25, risk_scale_sqrt_k=False)
        n_act = max(int(r1["n_active_days"]), 1)
        scale_ann = 252.0 / n_act
        fm = float(np.sum(r1["fut_0x"] - r1["cfd_mkp"]) * scale_ann * 100)
        fr = float(np.sum(r1["fut_0x"] - r1["cfd_real"]) * scale_ann * 100)
        print(
            f"  {cname:12s} {np.mean(sprs):7.2f} {np.sum(r0['trade_cost'])*scale_ann*100:7.2f}% "
            f"{np.sum(r1['trade_cost'])*scale_ann*100:7.2f}% {np.sum(r2['trade_cost'])*scale_ann*100:7.2f}% "
            f"{r1['ann_turn']:7.1f}x {fm:+7.2f}% {fr:+7.2f}%"
        )

    # Storage for all strategy results + daily series
    rows: list[dict] = []
    daily_series_mkp: dict[str, np.ndarray] = {}
    daily_series_real: dict[str, np.ndarray] = {}
    daily_series_0x: dict[str, np.ndarray] = {}

    def _record(group: str, name: str, pnl_dict: dict, dates_use: np.ndarray, is_1719_only: bool = False) -> None:
        g = pnl_dict["gross"]
        f0 = pnl_dict["fut_0x"]
        pm = pnl_dict["cfd_mkp"]
        pr = pnl_dict["cfd_real"]
        # Trim leading all-zero inactive period for short Tier B assets
        nz = np.where((np.abs(f0) + np.abs(g)) > 0)[0]
        if len(nz) >= 40:
            s0 = int(nz[0])
            gv, f0v, pmv, prv, dv = g[s0:], f0[s0:], pm[s0:], pr[s0:], dates_use[s0:]
        else:
            gv, f0v, pmv, prv, dv = g, f0, pm, pr, dates_use

        # Align onto dev17_mask (2017-2019) for correlations
        d_map_m = {d: float(v) for d, v in zip(dates_use, pm)}
        d_map_r = {d: float(v) for d, v in zip(dates_use, pr)}
        d_map_0 = {d: float(v) for d, v in zip(dates_use, f0)}
        a17_m = np.array([d_map_m.get(d, np.nan) for d in dates_1719], dtype=np.float64)
        a17_r = np.array([d_map_r.get(d, np.nan) for d in dates_1719], dtype=np.float64)
        a17_0 = np.array([d_map_0.get(d, np.nan) for d in dates_1719], dtype=np.float64)

        # Only compute corr where strategy was actually active (non-zero day or after start)
        start_d = dv[0] if len(dv) > 0 else dates_1719[0]
        act17 = np.array([d >= start_d for d in dates_1719], dtype=bool)
        c_int1 = _corr(np.where(act17, a17_0, np.nan), int1_0x, min_n=60)
        c_bheq = _corr(np.where(act17, a17_0, np.nan), bh_eq_1719, min_n=60)

        rec = {
            "group": group,
            "name": name,
            "n_days": len(dv),
            "start": str(dv[0]) if len(dv) > 0 else "",
            "ann_turn": round(float(pnl_dict["ann_turn"]), 2),
            "sh_gross": round(_sharpe(gv), 3),
            "sh_fut0x": round(_sharpe(f0v), 3),
            "sh_mkp": round(_sharpe(pmv), 3),
            "sh_real": round(_sharpe(prv), 3),
            "nT3_mkp": round(_no_top3_sharpe(pmv), 3),
            "nT3_real": round(_no_top3_sharpe(prv), 3),
            "p_mkp": round(_p_sign_perm(pmv), 4),
            "p_real": round(_p_sign_perm(prv), 4),
            "max_dd_mkp": round(_max_dd(pmv), 4),
            "corr_INT1": round(c_int1, 3) if math.isfinite(c_int1) else math.nan,
            "corr_BHEQ": round(c_bheq, 3) if math.isfinite(c_bheq) else math.nan,
            "yr_sh_0x": _yr_sharpes(dv, f0v),
        }
        rows.append(rec)
        daily_series_mkp[name] = a17_m
        daily_series_real[name] = a17_r
        daily_series_0x[name] = a17_0

    # ── PART 1: TSMOM & Breakout ────────────────────────────────────────────────
    print("\n" + "-" * 100)
    print("PART 1 — TIME-SERIES TREND / MOMENTUM (0 ML, continuous Δpos_t)")
    print("-" * 100)
    _record("REF", "BH_EQ11_d10", bh_eq_res, dates_dev)
    sig_sets = [("T1_FAST", sig_t1), ("T2_MED", sig_t2), ("T3_SLOW", sig_t3), ("T4_BRK", sig_t4), ("T5_CTA", sig_t5)]
    classes_p1 = [
        ("EQ_11", EQ_11, dev_mask, dates_dev),
        ("CMD_6", CMD_6, dev_mask, dates_dev),
        ("FX_G10", FX_G10_11, dev_mask, dates_dev),
        ("FX_EM5", FX_EM_5, dev_mask, dates_dev),
        ("FX_16", FX_16, dev_mask, dates_dev),
        ("BONDS_5", BONDS_5, dev17_mask, dates_1719),
        ("BONDS_TR3", BONDS_TR3, dev17_mask, dates_1719),
        ("BONDS_ETF2", BONDS_ETF2, dev17_mask, dates_1719),
        ("ETF_SECT10", ETF_SECT_10, dev17_mask, dates_1719),
        ("BTCUSD", CRYPTO_1, dev17_mask, dates_1719),
        ("CTA_TIERA33", TIER_A_33, dev_mask, dates_dev),
        ("CTA_ALL49", ALL_CLEAN_49, dev17_mask, dates_1719),
    ]
    for sname, sdict in sig_sets:
        for cname, syms, m_use, d_use in classes_p1:
            for dlt in (0.0, 0.10, 0.25):
                if dlt != 0.10 and cname not in ("CTA_TIERA33", "CTA_ALL49", "EQ_11", "CMD_6", "FX_16", "BONDS_5", "BTCUSD"):
                    continue
                res = _basket_pnl(sym_data, syms, sdict, m_use, buffer_delta=dlt, risk_scale_sqrt_k=True)
                _record("P1_TSMOM", f"{cname}_{sname}_d{int(dlt*100):02d}", res, d_use)

    for r in [x for x in rows if x["group"] == "P1_TSMOM" and x["name"].endswith("_d10")]:
        print(f"  {r['name']:28s} n={r['n_days']:4d} turn={r['ann_turn']:5.1f}x  sh(0/m/r)={r['sh_fut0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f}  nT3={r['nT3_real']:+.2f}  cI={r['corr_INT1']:+.2f} cE={r['corr_BHEQ']:+.2f}  {r['yr_sh_0x']}")

    # ── PART 2: Cross-Sectional Momentum & Reversal ─────────────────────────────
    print("\n" + "-" * 100)
    print("PART 2 — CROSS-SECTIONAL MOMENTUM & REVERSAL (Market-Neutral, 0 ML, δ=0.10)")
    print("-" * 100)

    def _build_xs_signals(syms: tuple[str, ...], H: int, rev: bool = False) -> dict[str, np.ndarray]:
        n = len(dates_grid)
        mat = np.full((len(syms), n), np.nan, dtype=np.float64)
        for i, s in enumerate(syms):
            lc = sym_data[s]["log_c"]
            sg = sym_data[s]["sigma_eff"]
            r_h = np.full(n, np.nan, dtype=np.float64)
            r_h[H:] = lc[H:] - lc[:-H]
            ok = np.isfinite(r_h) & np.isfinite(sg) & (sg > 0)
            z = np.full(n, np.nan, dtype=np.float64)
            z[ok] = r_h[ok] / (sg[ok] * math.sqrt(float(H)))
            if rev:
                z = -z
            mat[i] = z
        out_s: dict[str, np.ndarray] = {}
        f_mat = np.full_like(mat, np.nan)
        for t in range(n):
            col = mat[:, t]
            ok = np.isfinite(col)
            if int(ok.sum()) < max(2, len(syms) // 2):
                continue
            v = col[ok] - np.mean(col[ok])
            sd = float(np.std(v))
            if sd > 1e-8:
                vc = np.clip(v / sd, -2.0, 2.0)
                vc = vc - np.mean(vc)
                f_mat[ok, t] = vc
        for i, s in enumerate(syms):
            out_s[s] = f_mat[i]
        return out_s

    xs_specs = [
        ("X1_EQ11_MOM_10", EQ_11, 10, False, dev_mask, dates_dev),
        ("X1_EQ11_MOM_20", EQ_11, 20, False, dev_mask, dates_dev),
        ("X1_EQ11_MOM_60", EQ_11, 60, False, dev_mask, dates_dev),
        ("X2_EQ11_REV_05", EQ_11, 5, True, dev_mask, dates_dev),
        ("X2_EQ11_REV_10", EQ_11, 10, True, dev_mask, dates_dev),
        ("X3_CMD6_MOM_20", CMD_6, 20, False, dev_mask, dates_dev),
        ("X3_CMD6_MOM_60", CMD_6, 60, False, dev_mask, dates_dev),
        ("X3_CMD6_MOM_120", CMD_6, 120, False, dev_mask, dates_dev),
        ("X4_FX16_MOM_20", FX_16, 20, False, dev_mask, dates_dev),
        ("X4_FX16_MOM_60", FX_16, 60, False, dev_mask, dates_dev),
        ("X4b_FXEM5_MOM_20", FX_EM_5, 20, False, dev_mask, dates_dev),
        ("X4b_FXEM5_MOM_60", FX_EM_5, 60, False, dev_mask, dates_dev),
        ("X5_SECT10_MOM_10", ETF_SECT_10, 10, False, dev17_mask, dates_1719),
        ("X5_SECT10_MOM_20", ETF_SECT_10, 20, False, dev17_mask, dates_1719),
        ("X5_SECT10_MOM_60", ETF_SECT_10, 60, False, dev17_mask, dates_1719),
        ("X5b_SECT10_REV_05", ETF_SECT_10, 5, True, dev17_mask, dates_1719),
        ("X5b_SECT10_REV_10", ETF_SECT_10, 10, True, dev17_mask, dates_1719),
        ("X6_BONDS5_MOM_20", BONDS_5, 20, False, dev17_mask, dates_1719),
        ("X6_BONDS5_MOM_60", BONDS_5, 60, False, dev17_mask, dates_1719),
    ]
    xs_tiera_sigs: dict[str, dict[str, np.ndarray]] = {}
    for nm, syms, H, rev, m_use, d_use in xs_specs:
        xs_s = _build_xs_signals(syms, H, rev=rev)
        if nm in ("X1_EQ11_MOM_20", "X3_CMD6_MOM_60", "X4_FX16_MOM_20"):
            xs_tiera_sigs[nm] = xs_s
        res = _basket_pnl(sym_data, syms, xs_s, m_use, buffer_delta=0.10, risk_scale_sqrt_k=True)
        _record("P2_XS", nm, res, d_use)
    # Combined XS_TIERA
    comb_xs_sig: dict[str, np.ndarray] = {}
    for d in xs_tiera_sigs.values():
        comb_xs_sig.update(d)
    _record("P2_XS", "XS_TIERA_BLEND", _basket_pnl(sym_data, TIER_A_33, comb_xs_sig, dev_mask, buffer_delta=0.10, risk_scale_sqrt_k=True), dates_dev)
    for r in [x for x in rows if x["group"] == "P2_XS"]:
        print(f"  {r['name']:28s} n={r['n_days']:4d} turn={r['ann_turn']:5.1f}x  sh(0/m/r)={r['sh_fut0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f}  nT3={r['nT3_real']:+.2f}  cI={r['corr_INT1']:+.2f} cE={r['corr_BHEQ']:+.2f}  {r['yr_sh_0x']}")

    # ── PART 3: Institutional Calendar & Macro-Regime Flows ─────────────────────
    print("\n" + "-" * 100)
    print("PART 3 — INSTITUTIONAL CALENDAR & MACRO-REGIME FLOWS (0 ML)")
    print("-" * 100)
    macro = _load_macro_daily_on_grid(dec_ms_grid, dates_grid)
    n_grid = len(dates_grid)

    # C1a: TOM EQ_11
    sig_tom = {s: np.where(macro["tom_flag"] > 0.5, 1.0, 0.0) for s in EQ_11}
    _record("P3_CAL", "C1a_TOM_EQ11", _basket_pnl(sym_data, EQ_11, sig_tom, dev_mask, buffer_delta=0.0, risk_scale_sqrt_k=True), dates_dev)

    # C1b: EOM BONDS (last 4 trading days)
    eom4 = macro["eom_days_left"] <= 3.0
    _record("P3_CAL", "C1b_EOM4_BONDS5", _basket_pnl(sym_data, BONDS_5, {s: np.where(eom4, 1.0, 0.0) for s in BONDS_5}, dev17_mask, buffer_delta=0.0, risk_scale_sqrt_k=True), dates_1719)
    _record("P3_CAL", "C1b_EOM4_BONDS_TR3", _basket_pnl(sym_data, BONDS_TR3, {s: np.where(eom4, 1.0, 0.0) for s in BONDS_TR3}, dev17_mask, buffer_delta=0.0, risk_scale_sqrt_k=True), dates_1719)

    # C1c: EOM Pension Rebal (USA500 vs TLT / USTBOND, plus 5Y USA500 vs y10 proxy)
    def _month_start_idx(dates: np.ndarray) -> np.ndarray:
        ms = np.zeros(len(dates), dtype=np.int64)
        for i in range(len(dates)):
            if i == 0 or (dates[i].year, dates[i].month) != (dates[i - 1].year, dates[i - 1].month):
                ms[i] = i
            else:
                ms[i] = ms[i - 1]
        return ms

    def _qtr_start_idx(dates: np.ndarray) -> np.ndarray:
        qs = np.zeros(len(dates), dtype=np.int64)
        for i in range(len(dates)):
            q_cur = (dates[i].year, (dates[i].month - 1) // 3)
            q_prv = (dates[i - 1].year, (dates[i - 1].month - 1) // 3) if i > 0 else None
            qs[i] = i if q_cur != q_prv else qs[i - 1]
        return qs

    ms_idx = _month_start_idx(dates_grid)
    qs_idx = _qtr_start_idx(dates_grid)
    lc_sp = sym_data["USA500IDXUSD"]["log_c"]
    sg_sp = sym_data["USA500IDXUSD"]["sigma_eff"]
    y10_arr = macro["y10"]
    for b_sym, tag, m_use, d_use in [
        ("TLTUSUSD", "EOM_REBAL_SP_TLT", dev17_mask, dates_1719),
        ("USTBONDTRUSD", "EOM_REBAL_SP_UST", dev17_mask, dates_1719),
    ]:
        lc_b = sym_data[b_sym]["log_c"]
        sg_b = sym_data[b_sym]["sigma_eff"]
        f_sp = np.zeros(n_grid, dtype=np.float64)
        f_b = np.zeros(n_grid, dtype=np.float64)
        for t in range(n_grid):
            if eom4[t] and math.isfinite(lc_sp[t]) and math.isfinite(lc_b[t]) and math.isfinite(sg_sp[t]) and math.isfinite(sg_b[t]):
                t0_m = int(ms_idx[t])
                if math.isfinite(lc_sp[t0_m]) and math.isfinite(lc_b[t0_m]):
                    days_m = max(1, t - t0_m)
                    sp_z = (lc_sp[t] - lc_sp[t0_m]) / (sg_sp[t] * math.sqrt(days_m))
                    b_z = (lc_b[t] - lc_b[t0_m]) / (sg_b[t] * math.sqrt(days_m))
                    if abs(sp_z - b_z) > 0.5:
                        sgn = -1.0 if sp_z > b_z else 1.0
                        f_sp[t] = sgn
                        f_b[t] = -sgn
        _record("P3_CAL", f"C1c_{tag}", _basket_pnl(sym_data, ("USA500IDXUSD", b_sym), {"USA500IDXUSD": f_sp, b_sym: f_b}, m_use, buffer_delta=0.0, risk_scale_sqrt_k=True), d_use)

    # 5Y USA500 EOM/EOQ pension rebal vs duration-10 y10 proxy
    for mode, starts_arr in [("M", ms_idx), ("Q", qs_idx)]:
        f_sp = np.zeros(n_grid, dtype=np.float64)
        for t in range(n_grid):
            if eom4[t] and math.isfinite(lc_sp[t]) and math.isfinite(sg_sp[t]):
                if mode == "Q" and dates_grid[t].month not in (3, 6, 9, 12):
                    continue
                t0_s = int(starts_arr[t])
                if math.isfinite(lc_sp[t0_s]) and math.isfinite(y10_arr[t]) and math.isfinite(y10_arr[t0_s]):
                    days_s = max(1, t - t0_s)
                    r_sp = lc_sp[t] - lc_sp[t0_s]
                    r_bd_proxy = -10.0 * (y10_arr[t] - y10_arr[t0_s]) / 100.0
                    z_diff = (r_sp - r_bd_proxy) / (sg_sp[t] * math.sqrt(days_s))
                    if abs(z_diff) > 0.5:
                        f_sp[t] = -1.0 if z_diff > 0 else 1.0
        _record("P3_CAL", f"C1c_EO{mode}_SP_Y10_5Y", _basket_pnl(sym_data, ("USA500IDXUSD",), {"USA500IDXUSD": f_sp}, dev_mask, buffer_delta=0.0), dates_dev)

    # C2: Pre-FOMC 24h drift (exact M1 bid/ask bars!)
    for cname, syms in [("US_IDX", ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")), ("EQ_11", EQ_11), ("XAUUSD", ("XAUUSD",)), ("BONDS_5", BONDS_5)]:
        pmap = _check_pre_fomc_24h(syms, dates_grid, macro["fomc_dates"], macro["fomc_ts"])
        if not pmap:
            continue
        p0 = np.mean([pmap[s][0] for s in pmap], axis=0)
        pm = np.mean([pmap[s][1] for s in pmap], axis=0)
        pr = np.mean([pmap[s][2] for s in pmap], axis=0)
        # Volatility-normalize to ~10% annualized vol using active FOMC event days (approx 8/yr)
        m_use, d_use = (dev17_mask, dates_1719) if cname == "BONDS_5" else (dev_mask, dates_dev)
        sd_ref = float(np.std(p0[m_use], ddof=1))
        sc = (0.10 / math.sqrt(252.0)) / sd_ref if sd_ref > 1e-8 else 1.0
        _record("P3_CAL", f"C2_PRE_FOMC_{cname}", {
            "gross": p0[m_use] * sc, "fut_0x": p0[m_use] * sc, "cfd_mkp": pm[m_use] * sc, "cfd_real": pr[m_use] * sc,
            "trade_cost": np.zeros(int(m_use.sum())), "ann_turn": 16.0 * sc, "n_active_days": int(m_use.sum()), "n_syms": len(pmap),
        }, d_use)

    # C3: VRP & VIX-managed global equities (vs BH_EQ11!)
    sp_r1d = sym_data["USA500IDXUSD"]["obs_r1d"]
    rv20_sp_ann = pd.Series(sp_r1d).rolling(20, min_periods=15).std().to_numpy() * math.sqrt(252.0) * 100.0
    vrp = macro["vix"] - rv20_sp_ann
    sig_vrp = {s: np.where(np.isfinite(vrp) & (vrp > 0.0), 1.0, 0.0) for s in EQ_11}
    sig_vix_inv = {s: np.where(np.isfinite(macro["vix"]) & (macro["vix"] > 0), np.clip(15.0 / macro["vix"], 0.25, 1.5), np.nan) for s in EQ_11}
    _record("P3_CAL", "C3a_VRP_POS_EQ11", _basket_pnl(sym_data, EQ_11, sig_vrp, dev_mask, buffer_delta=0.10, risk_scale_sqrt_k=True), dates_dev)
    _record("P3_CAL", "C3b_VIX_INV_EQ11", _basket_pnl(sym_data, EQ_11, sig_vix_inv, dev_mask, buffer_delta=0.10, risk_scale_sqrt_k=True), dates_dev)

    # C4: Static vs Macro-Tilted Stock-Bond-Gold Risk Parity (2017-2019)
    rp_eq = _basket_pnl(sym_data, EQ_11, sig_bh, dev17_mask, buffer_delta=0.10, risk_scale_sqrt_k=True)
    rp_bd = _basket_pnl(sym_data, BONDS_5, sig_bh, dev17_mask, buffer_delta=0.10, risk_scale_sqrt_k=True)
    rp_au = _basket_pnl(sym_data, ("XAUUSD",), sig_bh, dev17_mask, buffer_delta=0.10)
    _record("P3_CAL", "C4a_STATIC_RP_1719", {
        k: (rp_eq[k] + rp_bd[k] + rp_au[k]) / math.sqrt(3.0) if isinstance(rp_eq[k], np.ndarray) else rp_eq[k]
        for k in ("gross", "fut_0x", "cfd_mkp", "cfd_real", "trade_cost", "ann_turn", "n_active_days", "n_syms")
    }, dates_1719)
    # Macro tilt: reduce EQ & add BOND+XAU when VIX_pct>0.7 or NFCI_z>0.5
    stress = np.where((macro["vix_pct252"] > 0.7) | (macro["nfci_z"] > 0.5), 1.0, 0.0)
    w_eq_t = np.where(stress > 0.5, 0.3, 1.0)
    w_bd_t = np.where(stress > 0.5, 1.3, 0.9)
    w_au_t = np.where(stress > 0.5, 1.2, 0.8)
    tm_eq = _basket_pnl(sym_data, EQ_11, {s: w_eq_t for s in EQ_11}, dev17_mask, buffer_delta=0.10, risk_scale_sqrt_k=True)
    tm_bd = _basket_pnl(sym_data, BONDS_5, {s: w_bd_t for s in BONDS_5}, dev17_mask, buffer_delta=0.10, risk_scale_sqrt_k=True)
    tm_au = _basket_pnl(sym_data, ("XAUUSD",), {"XAUUSD": w_au_t}, dev17_mask, buffer_delta=0.10)
    _record("P3_CAL", "C4b_MACRO_TILT_RP_1719", {
        k: (tm_eq[k] + tm_bd[k] + tm_au[k]) / math.sqrt(3.0) if isinstance(tm_eq[k], np.ndarray) else tm_eq[k]
        for k in ("gross", "fut_0x", "cfd_mkp", "cfd_real", "trade_cost", "ann_turn", "n_active_days", "n_syms")
    }, dates_1719)

    for r in [x for x in rows if x["group"] == "P3_CAL"]:
        print(f"  {r['name']:28s} n={r['n_days']:4d} turn={r['ann_turn']:5.1f}x  sh(0/m/r)={r['sh_fut0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f}  nT3={r['nT3_real']:+.2f}  cI={r['corr_INT1']:+.2f} cE={r['corr_BHEQ']:+.2f}  {r['yr_sh_0x']}")

    # ── PART 4: Slow-Horizon Regularized ML (H=10,20,60; strict purge = H) ──────
    print("\n" + "-" * 100)
    print("PART 4 — SLOW-HORIZON REGULARIZED ML ON TIER_A_33 (2015-2019, 20 quarterly folds, purge=H)")
    print("-" * 100)
    lc_dxy = -sym_data["EURUSD"]["log_c"] * 0.576 + sym_data["USDJPY"]["log_c"] * 0.136 - sym_data["GBPUSD"]["log_c"] * 0.119
    dxy_mom20 = np.full(n_grid, np.nan)
    dxy_mom20[20:] = lc_dxy[20:] - lc_dxy[:-20]
    cu_au = sym_data["COPPERCMDUSD"]["log_c"] - sym_data["XAUUSD"]["log_c"]
    cu_au_mom20 = np.full(n_grid, np.nan)
    cu_au_mom20[20:] = cu_au[20:] - cu_au[:-20]

    # Build feature matrix & targets for TIER_A_33 starting 2012-01
    t_ml_start = int(np.searchsorted(dates_grid, datetime.date(2012, 1, 1)))
    feat_names = [
        "r5", "r10", "r20", "r60", "r120", "r252",
        "don20", "don60", "don252", "vr_5_20", "vr_20_60", "ac1_20", "er_20",
        "xs_rk_20", "xs_rk_60",
        "vix_pct252", "vrp", "y10_y2_z", "y3m", "real_chg20", "nfci_z", "stlfsi_c4", "epu_z",
        "cot_z52", "cot_c4", "dxy_mom20", "cu_au_mom20",
        "tom_flag", "eom_left", "days_fomc",
    ]
    n_t = n_grid
    # Precompute cross-sectional ranks of r20, r60 inside each class
    raw_r: dict[str, dict[int, np.ndarray]] = {}
    for s in TIER_A_33:
        lc = sym_data[s]["log_c"]
        sg = sym_data[s]["sigma_eff"]
        d_r: dict[int, np.ndarray] = {}
        for h in (5, 10, 20, 60, 120, 252):
            arr = np.full(n_t, np.nan, dtype=np.float64)
            arr[h:] = lc[h:] - lc[:-h]
            ok = np.isfinite(arr) & np.isfinite(sg) & (sg > 0)
            z = np.full(n_t, np.nan, dtype=np.float64)
            z[ok] = np.clip(arr[ok] / (sg[ok] * math.sqrt(float(h))), -5.0, 5.0)
            d_r[h] = z
        raw_r[s] = d_r

    xs_rk: dict[int, dict[str, np.ndarray]] = {20: {}, 60: {}}
    for h in (20, 60):
        for grp_syms in (EQ_11, CMD_6, FX_16):
            mat = np.vstack([raw_r[s][h] for s in grp_syms])
            rk_mat = pd.DataFrame(mat.T).rank(axis=1, pct=True).to_numpy().T
            for i, s in enumerate(grp_syms):
                xs_rk[h][s] = rk_mat[i] - 0.5

    # Assemble long panel [t_ml_start .. n_t-1] x TIER_A_33
    X_chunks, y_chunks, idx_chunks, sym_chunks = [], {10: [], 20: [], 60: []}, [], []
    for s in TIER_A_33:
        sd = sym_data[s]
        oc, lc, r1, sg = sd["obs_close"], sd["log_c"], sd["obs_r1d"], sd["sigma_eff"]
        em = sd["exec_mid"]
        s5 = pd.Series(r1).rolling(5, min_periods=4).std().to_numpy()
        s20 = pd.Series(r1).rolling(20, min_periods=15).std().to_numpy()
        s60 = pd.Series(r1).rolling(60, min_periods=30).std().to_numpy()
        cmkt = COT_EXT_MAP.get(s, "es")
        cz, cc4 = macro["cot_map"].get(cmkt, (np.zeros(n_t), np.zeros(n_t)))
        mat = np.column_stack([
            raw_r[s][5], raw_r[s][10], raw_r[s][20], raw_r[s][60], raw_r[s][120], raw_r[s][252],
            _donchian_signal(oc, 20), _donchian_signal(oc, 60), _donchian_signal(oc, 252),
            np.where(s20 > 0, s5 / s20, np.nan), np.where(s60 > 0, s20 / s60, np.nan),
            _rolling_ac1(r1, 20), _rolling_er(lc, 20),
            xs_rk[20][s], xs_rk[60][s],
            macro["vix_pct252"], vrp, macro["y10_y2_z"], macro["y3m"], macro["real_y10_chg20d"],
            macro["nfci_z"], macro["stlfsi_c4"], macro["epu_z"],
            cz, cc4, dxy_mom20, cu_au_mom20,
            macro["tom_flag"], macro["eom_days_left"], macro["days_to_fomc"],
        ])
        sl = slice(t_ml_start, n_t)
        X_chunks.append(mat[sl])
        idx_chunks.append(np.arange(t_ml_start, n_t, dtype=np.int32))
        sym_chunks.append(np.array([s] * (n_t - t_ml_start)))
        for H in (10, 20, 60):
            yh = np.full(n_t, np.nan, dtype=np.float64)
            ok = np.isfinite(em[:-H]) & np.isfinite(em[H:]) & (em[:-H] > 0) & np.isfinite(sg[:-H]) & (sg[:-H] > 0)
            yh[:-H] = np.where(ok, (em[H:] / em[:-H] - 1.0) / (sg[:-H] * math.sqrt(float(H))), np.nan)
            y_chunks[H].append(yh[sl])

    X_all = np.vstack(X_chunks).astype(np.float64)
    idx_all = np.concatenate(idx_chunks)
    sym_all = np.concatenate(sym_chunks)
    sym_to_col = {s: i for i, s in enumerate(TIER_A_33)}
    sidx_all = np.array([sym_to_col[s] for s in sym_all], dtype=np.int32)
    y_all = {H: np.concatenate(y_chunks[H]) for H in (10, 20, 60)}

    # 20 quarterly test folds across 2015-2019
    folds: list[tuple[int, int]] = []
    for yr in range(2015, 2020):
        for q in range(4):
            m1 = q * 3 + 1
            m2 = m1 + 2
            ds = datetime.date(yr, m1, 1)
            de = datetime.date(yr + (1 if m2 == 12 else 0), 1 if m2 == 12 else m2 + 1, 1) - datetime.timedelta(days=1)
            i0 = int(np.searchsorted(dates_grid, ds, "left"))
            i1 = int(np.searchsorted(dates_grid, de, "right"))
            folds.append((i0, i1))

    for H in (10, 20, 60):
        yh = y_all[H]
        preds = {m: np.full((len(TIER_A_33), n_grid), np.nan, dtype=np.float64) for m in ("RankIC", "Ridge", "LGB")}
        ics = {m: [] for m in ("RankIC", "Ridge", "LGB")}
        for i_start, i_end in folds:
            # STRICT PURGE: train_idx + H < test_start_idx!
            tr_m = (idx_all + H < i_start) & np.isfinite(yh) & (np.sum(np.isfinite(X_all), axis=1) >= 15)
            te_m = (idx_all >= i_start) & (idx_all < i_end)
            if int(tr_m.sum()) < 500 or int(te_m.sum()) == 0:
                continue
            X_tr_raw = np.nan_to_num(X_all[tr_m].copy(), nan=0.0, posinf=0.0, neginf=0.0)
            y_tr = np.clip(yh[tr_m].copy(), -5.0, 5.0)
            X_te_raw = np.nan_to_num(X_all[te_m].copy(), nan=0.0, posinf=0.0, neginf=0.0)
            y_te = yh[te_m]

            # 1. RankIC (0 HP)
            meds = np.nanmedian(X_all[tr_m], axis=0)
            meds = np.where(np.isfinite(meds), meds, 0.0)
            Xtr_i = np.where(np.isfinite(X_all[tr_m]), X_all[tr_m], meds)
            Xte_i = np.where(np.isfinite(X_all[te_m]), X_all[te_m], meds)
            w_ic = np.zeros(Xtr_i.shape[1], dtype=np.float64)
            for j in range(Xtr_i.shape[1]):
                if np.std(Xtr_i[:, j]) > 1e-8:
                    rc = float(spearmanr(Xtr_i[:, j], y_tr).statistic)
                    if math.isfinite(rc):
                        w_ic[j] = rc
            sc_tr = RobustScaler().fit(Xtr_i)
            p_tr_ic = np.clip(sc_tr.transform(Xtr_i), -4.0, 4.0) @ w_ic
            p_te_ic = np.clip(sc_tr.transform(Xte_i), -4.0, 4.0) @ w_ic
            sd_ic = max(float(np.std(p_tr_ic)), 1e-8)

            # 2. Ridge(1e4)
            Xtr_s = np.clip(sc_tr.transform(Xtr_i), -4.0, 4.0)
            Xte_s = np.clip(sc_tr.transform(Xte_i), -4.0, 4.0)
            rg = Ridge(alpha=1e4).fit(Xtr_s, y_tr)
            p_tr_rg = rg.predict(Xtr_s)
            p_te_rg = rg.predict(Xte_s)
            sd_rg = max(float(np.std(p_tr_rg)), 1e-8)

            # 3. Shallow LGB (3 seeds)
            p_te_lgb = np.zeros(int(te_m.sum()), dtype=np.float64)
            p_tr_lgb = np.zeros(int(tr_m.sum()), dtype=np.float64)
            for seed in (0, 1, 2):
                mdl = lgb.LGBMRegressor(
                    n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=7,
                    min_child_samples=150, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                    reg_lambda=10.0, random_state=seed, verbose=-1, n_jobs=4,
                )
                mdl.fit(X_tr_raw, y_tr)
                p_te_lgb += mdl.predict(X_te_raw) / 3.0
                p_tr_lgb += mdl.predict(X_tr_raw) / 3.0
            sd_lgb = max(float(np.std(p_tr_lgb)), 1e-8)

            te_ti = idx_all[te_m]
            te_si = sidx_all[te_m]
            for m, pt, psd in [("RankIC", p_te_ic, sd_ic), ("Ridge", p_te_rg, sd_rg), ("LGB", p_te_lgb, sd_lgb)]:
                preds[m][te_si, te_ti] = np.clip(pt / psd, -2.0, 2.0)
                ok_ic = np.isfinite(y_te) & np.isfinite(pt)
                if int(ok_ic.sum()) >= 50:
                    ics[m].append(float(spearmanr(pt[ok_ic], y_te[ok_ic]).statistic))

        for m in ("RankIC", "Ridge", "LGB"):
            mic = float(np.nanmean(ics[m])) if ics[m] else math.nan
            s_dir = {s: preds[m][sym_to_col[s]] for s in TIER_A_33}
            # Cross-sectional demeaned version within each asset class
            s_xs: dict[str, np.ndarray] = {}
            for grp_syms in (EQ_11, CMD_6, FX_16):
                mat = np.vstack([s_dir[s] for s in grp_syms])
                mu = np.nanmean(mat, axis=0, keepdims=True)
                dm = np.clip(mat - mu, -2.0, 2.0)
                for i, s in enumerate(grp_syms):
                    s_xs[s] = dm[i]
            for cname, syms in [("TIERA33", TIER_A_33), ("EQ11", EQ_11), ("CMD6", CMD_6), ("FX16", FX_16)]:
                res_d = _basket_pnl(sym_data, syms, s_dir, dev_mask, buffer_delta=0.15, risk_scale_sqrt_k=True)
                _record("P4_ML", f"ML_H{H}_{m}_{cname}_DIR", res_d, dates_dev)
                res_x = _basket_pnl(sym_data, syms, s_xs, dev_mask, buffer_delta=0.15, risk_scale_sqrt_k=True)
                _record("P4_ML", f"ML_H{H}_{m}_{cname}_XS", res_x, dates_dev)
            print(f"  H={H:2d}d {m:6s} mean_IC={mic:+.4f}  | TIERA33 DIR/XS real={rows[-8]['sh_real']:+.2f}/{rows[-7]['sh_real']:+.2f}  EQ={rows[-6]['sh_real']:+.2f}/{rows[-5]['sh_real']:+.2f}  CMD={rows[-4]['sh_real']:+.2f}/{rows[-3]['sh_real']:+.2f}  FX={rows[-2]['sh_real']:+.2f}/{rows[-1]['sh_real']:+.2f}")

    # ── PART 5: Portfolio Integration with INT 1 (2017-2019 ONLY) ───────────────
    print("\n" + "-" * 100)
    print("PART 5 — CANDIDATE SELECTION & PORTFOLIO INTEGRATION WITH INT 1 (2017-2019 ONLY)")
    print("-" * 100)
    # Candidate filter: positive on both mkp & real, nT3_real > 0, low corr_INT1 < 0.25, non-pure beta (corr_BHEQ < 0.40 or not REF)
    cands = [
        r for r in rows
        if r["group"] != "REF"
        and r["n_days"] >= 450
        and math.isfinite(r["sh_real"]) and r["sh_real"] > 0.40
        and math.isfinite(r["nT3_real"]) and r["nT3_real"] > 0.10
        and math.isfinite(r["corr_INT1"]) and abs(r["corr_INT1"]) < 0.25
        and (not math.isfinite(r["corr_BHEQ"]) or r["corr_BHEQ"] < 0.45)
        and not r["name"].endswith("_d00")
        and not r["name"].endswith("_d25")
    ]
    cands.sort(key=lambda x: x["sh_real"], reverse=True)
    print(f"  Qualified orthogonal candidates (n_days>=450, sh_real>0.40, nT3_real>0.10, |cI|<0.25, cE<0.45): {len(cands)}")
    for r in cands[:18]:
        print(f"    {r['name']:30s} [{r['group']:8s}] n={r['n_days']:4d} sh(0/m/r)={r['sh_fut0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f}  nT3={r['nT3_real']:+.2f}  cI={r['corr_INT1']:+.2f} cE={r['corr_BHEQ']:+.2f}")

    # Pick up to 1 best representative per distinct family (TSMOM, XS, CAL, ML) to avoid cherry-picking duplicates
    picked: list[dict] = []
    seen_grp: set[str] = set()
    for r in cands:
        key = r["group"]
        if key not in seen_grp:
            picked.append(r)
            seen_grp.add(key)
    print("\n  Best-per-family portfolio tests with INT 1 (2017-2019, strictly causal InvVol120d & EW):")
    base_i = _sharpe(int1_0x)
    print(f"    INT1_ONLY            : 0x={base_i:+.2f} | mkp={_sharpe(int1_mkp):+.2f} | cfd={_sharpe(int1_cfd):+.2f}")
    for k in range(1, len(picked) + 1):
        sub = picked[:k]
        names = [x["name"] for x in sub]
        l0 = [int1_0x] + [np.where(np.isfinite(daily_series_0x[nm]), daily_series_0x[nm], 0.0) for nm in names]
        lm = [int1_mkp] + [np.where(np.isfinite(daily_series_mkp[nm]), daily_series_mkp[nm], 0.0) for nm in names]
        lr = [int1_cfd] + [np.where(np.isfinite(daily_series_real[nm]), daily_series_real[nm], 0.0) for nm in names]
        iv0, ivm, ivr = _inv_vol_combine(l0, 120), _inv_vol_combine(lm, 120), _inv_vol_combine(lr, 120)
        ewr = np.mean(lr, axis=0)
        pb = _block_shuffle_p(lr, _sharpe(ewr), block=20, n_perm=500, seed=7)
        print(f"    INT1 + {' + '.join(names)}:")
        print(f"      InvVol120d: 0x={_sharpe(iv0):+.2f} | mkp={_sharpe(ivm):+.2f} | real={_sharpe(ivr):+.2f} (nT3={_no_top3_sharpe(ivr):+.2f}, p={_p_sign_perm(ivr):.4f}, dd={_max_dd(ivr):+.3f})")
        print(f"      EW        : real={_sharpe(ewr):+.2f} (blkShuf_p={pb:.4f})")

    out_csv = ROOT / "data" / "derived" / "explore_multiasset_continuous_2015_2019.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[DONE] Saved {len(rows)} strategy rows to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
