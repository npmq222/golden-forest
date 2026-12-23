#!/usr/bin/env python3
"""
Logged OOS 2020-2024 Trial Runner for the 2 frozen 0-ML Dev survivors (`BTCUSD_T4_BRK_d10`
and `PF_CORE3` Pre-FOMC 24h) standalone AND combined with `INT 1` (`FX2_MLP_SW_k0.50` +
`G1a_UJ_POST_1500_S`), strictly implementing `research/PLAN.md` §4 & §5.1-§5.4.

Trials logged (append-only, dirty=False):
  T00011 (BTC_TREND)         : BTCUSD_T4_BRK_d10 (0 ML, continuous rebalancing, default cfd_real 10%/yr)
  T00012 (PRE_FOMC_24H)      : PF_CORE3 (USA30+XAUUSD+EURUSD, 0 ML, 100% real ticks, default cfd_real)
  T00013 (PORT3_MULTI_ASSET) : INT 1 + BTCUSD_T4_BRK_d10 (causal InvVol120d & 2019-scaled EW)
  T00014 (PORT4_MULTI_ASSET) : INT 1 + PF_CORE3 + BTCUSD_T4_BRK_d10 (causal InvVol120d & 2019-scaled EW)

HARD BOUNDARIES:
- ZERO reads of Holdout 2025+ (`is_holdout_month`, `exploration_end_ms()`, `end_date = 2024-12-31`).
- ZERO tuning on OOS 2020-2024.
- ZERO edits to existing `T00001`-`T00010` rows in `research/trials.jsonl`.
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.continuous_sim import (  # noqa: E402
    build_continuous_daily_panel,
    commission_1way,
    financing_rate_daily,
    simulate_continuous_asset,
)
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_TAB_COLS,
    TICK_SIZE,
    _comm_per_m,
    _next_valid_day,
    _swap_cost_frac,
)
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.rates import foreign_rate_pct  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402
from goldenforest.stats import stationary_bootstrap_ci  # noqa: E402
from goldenforest.trials import record  # noqa: E402

SEEDS_MLP = [0, 1, 2, 3, 4]
PF_SYMS = ("USA30IDXUSD", "XAUUSD", "EURUSD")
DEV_END = datetime.date(2019, 12, 31)
OOS_END = datetime.date(2024, 12, 31)
DEV_EVAL_YRS = (2017, 2018, 2019)
OOS_YRS = (2020, 2021, 2022, 2023, 2024)
ALL_EVAL_YRS = (*DEV_EVAL_YRS, *OOS_YRS)
MAX_NIGHTS = 6  # normal two-day FX trades last 2-6 nights; the only longer ones (14-17) span the year-end break
REGIMES = ("fut_0x", "cfd_mkp", "cfd_real")


# ── Helpers ─────────────────────────────────────────────────────────────────────
def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _clean_num(x) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _sharpe(v: np.ndarray) -> float:
    x = np.asarray(v, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return math.nan
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _no_top3_sharpe(v: np.ndarray) -> float:
    x = np.where(np.isfinite(v), v, 0.0).copy()
    if len(x) < 25:
        return math.nan
    x[np.argsort(x)[::-1][:3]] = 0.0
    return _sharpe(x)


def _max_dd(v: np.ndarray) -> float:
    x = np.where(np.isfinite(v), v, 0.0)
    eq = np.cumsum(x)
    peak = np.maximum.accumulate(np.maximum(eq, 0.0))
    return float(np.min(eq - peak)) if len(eq) > 0 else 0.0


def _p_sign_perm(v: np.ndarray, n_perm: int = 2000, seed: int = 42) -> float:
    nz = np.asarray(v, dtype=np.float64)
    nz = nz[np.isfinite(nz) & (nz != 0.0)]
    if len(nz) < 10:
        return 1.0
    obs = float(np.mean(nz))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _block_shuffle_p(series_list: list[np.ndarray], obs_sh: float, block: int = 20, n_perm: int = 500, seed: int = 7) -> dict:
    """Null of no edge: random sign per sleeve and 20-day block. (Until 2026-12-23 this rolled the sleeves in time, which keeps their
    mean, so the null was centred on the observed Sharpe; `blkShuf500` in T00013 and T00014 is not a test of edge.)"""
    rng = np.random.default_rng(seed)
    n = len(series_list[0])
    normed = []
    for v in series_list:
        sd = float(np.std(v, ddof=1))
        normed.append(v / sd if sd > 1e-12 else v.copy())
    nulls = np.empty(n_perm, dtype=np.float64)
    n_blk = (n + block - 1) // block
    for b in range(n_perm):
        s = np.zeros(n, dtype=np.float64)
        for v in normed:
            s += v * np.repeat(rng.choice(np.array([-1.0, 1.0]), size=n_blk), block)[:n]
        nulls[b] = _sharpe(s)
    return {
        "null_mean": _clean_num(np.mean(nulls)),
        "null_max": _clean_num(np.max(nulls)),
        "p_emp": _clean_num((np.sum(nulls >= obs_sh) + 1) / (n_perm + 1)),
    }


def _yr_sharpes(dates: np.ndarray, v: np.ndarray, yrs: tuple[int, ...]) -> dict[str, float | None]:
    ya = np.array([d.year for d in dates])
    return {str(y): _clean_num(_sharpe(v[ya == y])) for y in yrs}


def _corr_matrix(names: list[str], arrs: list[np.ndarray]) -> dict:
    mat = np.corrcoef(np.vstack(arrs))
    return {
        "names": names,
        "matrix": [[_clean_num(mat[i, j]) for j in range(len(names))] for i in range(len(names))],
    }


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if math.isfinite(r) else math.nan


def _boot_ci(v: np.ndarray) -> dict[str, list[float | None]]:
    out = {}
    for b in (1, 5, 20):
        lo, hi = stationary_bootstrap_ci(v, stat=_sharpe, mean_block=float(b), n_boot=2000, alpha=0.05, seed=0)
        out[f"ci95_b{b}"] = [_clean_num(lo), _clean_num(hi)]
    return out


def _inv_vol_series(series_list: list[np.ndarray], lookback: int = 120) -> np.ndarray:
    """Strictly causal InvVol weighting using trailing [t-lookback, t) window."""
    mat = np.vstack([np.where(np.isfinite(v), v, 0.0) for v in series_list])
    k, n = mat.shape
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        if t < 20:
            sds0 = np.std(mat[:, : max(t, 1)], axis=1, ddof=0)
            active = sds0 > 1e-12
            if not np.any(active):
                w = np.full(k, 1.0 / k)
            else:
                w = active.astype(np.float64) / float(np.sum(active))
        else:
            sds = np.std(mat[:, max(0, t - lookback) : t], axis=1, ddof=1)
            inv = np.where(sds > 1e-10, 1.0 / np.maximum(sds, 1e-10), 0.0)
            w = (inv / np.sum(inv)) if np.sum(inv) > 0 else np.full(k, 1.0 / k)
        out[t] = float(np.dot(w, mat[:, t]))
    return out


def _ew_2019_scaled(series_list: list[np.ndarray], warmup_mask: np.ndarray) -> np.ndarray:
    """Equal-weight portfolio after scaling each sleeve by its fixed 2019-only std (100% causal)."""
    normed = []
    for v in series_list:
        vw = v[warmup_mask]
        sd = float(np.std(vw, ddof=1))
        if not (math.isfinite(sd) and sd > 1e-10):
            sd = float(np.std(v[: max(int(np.sum(warmup_mask)), 20)], ddof=1))
        normed.append(v / max(sd, 1e-10) * (0.10 / math.sqrt(252.0)))
    return np.mean(np.vstack(normed), axis=0)


# ── Sleeve 1: BTCUSD_T4_BRK_d10 ─────────────────────────────────────────────────
def _donchian(c: np.ndarray, n_win: int) -> np.ndarray:
    s = pd.Series(c)
    hi = s.rolling(n_win, min_periods=max(10, n_win // 2)).max().to_numpy()
    lo = s.rolling(n_win, min_periods=max(10, n_win // 2)).min().to_numpy()
    rng = hi - lo
    out = np.full(len(c), np.nan, dtype=np.float64)
    ok = np.isfinite(c) & np.isfinite(rng) & (rng > 0.0)
    out[ok] = np.clip((2.0 * (c[ok] - lo[ok]) / rng[ok] - 1.0) * 1.5, -2.0, 2.0)
    return out


def _build_btc_sleeve(end_date: datetime.date) -> dict:
    if end_date >= datetime.date(2025, 1, 1):
        raise PermissionError("holdout guard")
    tag = "2017_2019" if end_date <= DEV_END else "2017_2024"
    cache_p = ROOT / "data" / "derived" / f"btc_continuous_{tag}.parquet"
    panel = build_continuous_daily_panel(("BTCUSD",), datetime.date(2017, 5, 1), end_date, root=ROOT, cache_path=cache_p)
    assert int(panel["dec_ms"].max()) < _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1)
    sub = panel.sort("ny_date")
    dates = np.array(sub["ny_date"].to_list())
    c = sub["obs_close"].to_numpy().astype(np.float64)
    r1 = sub["obs_r1d"].to_numpy().astype(np.float64)
    sg = sub["sigma_eff"].to_numpy().astype(np.float64)
    em = sub["exec_mid"].to_numpy().astype(np.float64)
    hb = sub["hspr_buy"].to_numpy().astype(np.float64)
    hs = sub["hspr_sell"].to_numpy().astype(np.float64)
    trd = sub["tradable"].to_numpy().astype(bool)
    nng = sub["n_nights"].to_numpy().astype(np.int16)
    ym = sub["y3m"].to_numpy().astype(np.float64)

    d20, d60, d120 = _donchian(c, 20), _donchian(c, 60), _donchian(c, 120)
    mat = np.vstack([d20, d60, d120])
    cnt = np.sum(np.isfinite(mat), axis=0)
    sig = np.full(len(c), np.nan, dtype=np.float64)
    ok = cnt > 0
    sig[ok] = np.clip((np.nansum(mat[:, ok], axis=0) / cnt[ok]) * 1.15, -2.0, 2.0)

    res = {}
    for dlt in (0.0, 0.10, 0.25):
        res[dlt] = simulate_continuous_asset(
            sig, sg, em, hb, hs, trd, nng, ym, "BTCUSD",
            target_vol_ann=0.10, buffer_delta=dlt, max_leverage=4.0, band_mode="to_edge",
        )
    # fee_hi sensitivity (+15/M each side = 52.5/M vs 37.5/M)
    r10 = res[0.10]
    dw = r10["dw"]
    extra_fee = np.zeros_like(dw)
    extra_fee[1:] = np.abs(dw[:-1]) * (15.0 / 1e6)
    pnl_real_feehi = r10["pnl_cfd_real"] - extra_fee

    # Buy-and-Hold benchmark (vol-targeted 10%)
    sig_bh = np.where(np.isfinite(sg), 1.0, np.nan)
    bh = simulate_continuous_asset(
        sig_bh, sg, em, hb, hs, trd, nng, ym, "BTCUSD",
        target_vol_ann=0.10, buffer_delta=0.10, max_leverage=4.0, band_mode="to_edge",
    )

    # Data quality diagnostics
    spr_bps = ((hb + hs) * 1e4)
    spr_ok = spr_bps[trd & np.isfinite(spr_bps)]
    r1_ok = r1[np.isfinite(r1)]
    return {
        "dates": dates,
        "res": res,
        "pnl_real_feehi": pnl_real_feehi,
        "bh": bh,
        "spr_diag": {
            "med_bp": _clean_num(np.median(spr_ok)),
            "p90_bp": _clean_num(np.quantile(spr_ok, 0.90)),
            "max_bp": _clean_num(np.max(spr_ok)),
        },
        "max_abs_r1d": _clean_num(np.max(np.abs(r1_ok))),
        "n_jmp50": int(np.sum(np.abs(r1_ok) > 0.50)),
    }


# ── Sleeve 2: PF_CORE3_PRE_FOMC_24H (100% Real Ticks) ───────────────────────────
def _load_ticks_window(sym: str, lo_ms: int, hi_ms: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lim = min(exploration_end_ms(), hi_ms)
    if lo_ms >= lim:
        return None
    d0 = datetime.datetime.fromtimestamp(lo_ms / 1000.0, datetime.timezone.utc).date()
    d1 = datetime.datetime.fromtimestamp((lim - 1) / 1000.0, datetime.timezone.utc).date()
    mos: list[str] = []
    y, m = d0.year, d0.month
    while (y, m) <= (d1.year, d1.month):
        ym = f"{y}-{m:02d}"
        if is_holdout_month(ym):
            raise PermissionError(f"holdout month {ym}")
        mos.append(ym)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    dfs = []
    for ym in mos:
        p = ROOT / "data" / "dukascopy" / sym / f"{ym}.parquet"
        if p.exists():
            dfs.append(pl.read_parquet(p, columns=["ts_ms", "bid", "ask"]))
    if not dfs:
        return None
    tk = pl.concat(dfs).filter((pl.col("ts_ms") >= lo_ms - 60_000) & (pl.col("ts_ms") <= lim)).sort("ts_ms")
    if tk.height == 0:
        return None
    return (
        tk["ts_ms"].to_numpy().astype(np.int64),
        tk["bid"].to_numpy().astype(np.float64),
        tk["ask"].to_numpy().astype(np.float64),
    )


def _build_pre_fomc_ticks(start_date: datetime.date, end_date: datetime.date) -> tuple[pl.DataFrame, dict]:
    if end_date >= datetime.date(2025, 1, 1):
        raise PermissionError("holdout guard")
    lim = min(exploration_end_ms(), _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1))
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("event") == "fomc")
        & (pl.col("scheduled") == True)  # noqa: E712
        & (pl.col("window_min") == 0)
        & (pl.col("date") >= start_date.isoformat())
        & (pl.col("date") <= end_date.isoformat())
        & (pl.col("ts_ms") < lim)
    ).sort("ts_ms")

    # Causal y3m lookup
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").filter(pl.col("available_ms") < lim).sort("available_ms")
    tav = tr["available_ms"].to_numpy().astype(np.int64)
    ty3 = tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)

    def _prev_nyse_day(d: datetime.date) -> datetime.date:
        x = d - datetime.timedelta(days=1)
        while skip_day(x, "index"):
            x -= datetime.timedelta(days=1)
        return x

    rows = []
    for r in ev.iter_rows(named=True):
        fd = datetime.date.fromisoformat(str(r["date"]))
        dp = _prev_nyse_day(fd)
        dec_ms = ny_ms(dp, 15, 55)
        exit_ms = int(r["ts_ms"]) - 5 * 60_000
        if exit_ms <= dec_ms or exit_ms >= lim:
            continue
        iy = int(np.searchsorted(tav, dec_ms, "right")) - 1
        y3m = float(ty3[iy]) if iy >= 0 else 1.0
        for sym in PF_SYMS:
            if is_bad_day(sym, dp) or is_bad_day(sym, fd):
                continue
            tk = _load_ticks_window(sym, dec_ms - 60_000, exit_ms + 120_000)
            if tk is None:
                continue
            ts, bid, ask = tk
            comm_def = _comm_per_m(sym)
            comm_hi = 35.0 if sym == "EURUSD" else 52.5
            fl = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE[sym], commission_per_m=comm_def, latency_ms=1000))
            if not fl.filled:
                continue
            nng = rollovers(fl.entry_ms, fl.exit_ms)
            f_mkp = nng * financing_rate_daily(sym, 1, y3m, "cfd_mkp")
            f_real = nng * financing_rate_daily(sym, 1, y3m, "cfd_real", foreign_rate_pct(sym, dp))

            # Sensitivity variants
            fl_hi = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE[sym], commission_per_m=comm_hi, latency_ms=1000))
            fl_l2 = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE[sym], commission_per_m=comm_def, latency_ms=2000))
            fl_l5 = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE[sym], commission_per_m=comm_def, latency_ms=5000))

            rows.append({
                "ny_date": fd,
                "year": fd.year,
                "symbol": sym,
                "dec_ms": dec_ms,
                "exit_ms": fl.exit_ms,
                "n_nights": nng,
                "fut_0x": fl.net,
                "cfd_mkp": fl.net - f_mkp,
                "cfd_real": fl.net - f_real,
                "real_feehi": (fl_hi.net - f_real) if fl_hi.filled else fl.net - f_real,
                "real_lat2s": (fl_l2.net - f_real) if fl_l2.filled else fl.net - f_real,
                "real_lat5s": (fl_l5.net - f_real) if fl_l5.filled else fl.net - f_real,
            })

    df = pl.DataFrame(rows)
    return df, {"n_events_sched": ev.height, "n_trades_sym": df.height}


# ── Sleeve 3: FX2_MLP_SW_k0.50 (exact audit_s1_carry_g10_2015_2024.py logic) ────
def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med)
    Xe = np.where(np.isfinite(X_ev), X_ev, med)
    return Xt, Xe


def _causal_roll_ranks(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    u_days = np.unique(days)
    order = np.argsort(days, kind="stable")
    rk = np.full(len(preds), np.nan, dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(u_days)}
    buckets: list[list[int]] = [[] for _ in range(len(u_days))]
    for i in order:
        buckets[day_pos[days[i]]].append(int(i))
    for di in range(len(u_days)):
        lo = max(0, di - lookback_days)
        hist = [preds[k] for b in range(lo, di) for k in buckets[b] if np.isfinite(preds[k])]
        if len(hist) < 30:
            continue
        ha = np.asarray(hist, dtype=np.float64)
        for k in buckets[di]:
            if np.isfinite(preds[k]):
                rk[k] = float(np.mean(ha <= preds[k]))
    return rk


def _fit_predict_mlp(Xt: np.ndarray, y: np.ndarray, Xe: np.ndarray, sd: int) -> np.ndarray:
    qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=sd)
    Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
    Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
    m = MLPRegressor(
        hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
        n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=sd,
    ).fit(Xq_tr, y)
    return m.predict(Xq_ev)


def _build_fx2_mlp_sw(end_date: datetime.date, dates_grid: np.ndarray, seeds: list[int] = SEEDS_MLP, n_jobs: int = 1) -> dict:
    """
    FX2_MLP_SW_k0.50. Fixed on 2026-12-23 (T00009-T00018 used the old version, see their commits): the swap includes the EUR and JPY
    policy rates, in the score and in the `cfd_real` return, and rows held over more than MAX_NIGHTS (the 22 Dec - 2 Jan break) are dropped.
    """
    df = pl.read_parquet(ROOT / "data" / "derived" / "oos_s1_fx_2015_2024.parquet")
    df = df.filter((pl.col("ny_date") <= end_date) & (pl.col("n_nights_H2d") <= MAX_NIGHTS)).sort(["dec_ms", "symbol"])
    max_ms = _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1)

    # Recompute exact mkp and swap columns (matching audit_s1_carry_g10_2015_2024.py)
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").filter(pl.col("available_ms") <= max_ms).sort("available_ms")
    tav = tr["available_ms"].to_numpy().astype(np.int64)
    ty3 = tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)
    syms = df["symbol"].to_list()
    dlist = df["ny_date"].to_list()
    decs = df["dec_ms"].to_numpy().astype(np.int64)
    s1s = df["sigma_1d"].to_numpy().astype(np.float64)
    ng_arr = df["n_nights_H2d"].to_numpy().astype(np.float64)
    R_arr = s1s * math.sqrt(2.0)
    mkp_cost_R = np.where(R_arr > 0, (ng_arr * 0.015 / 360.0) / R_arr, 0.0)
    sw_l = np.zeros(len(decs), dtype=np.float64)
    sw_s = np.zeros(len(decs), dtype=np.float64)
    for i in range(len(decs)):
        R = R_arr[i]
        if not (math.isfinite(R) and R > 0):
            continue
        cur = dlist[i]
        for _ in range(2):
            cur = _next_valid_day(cur, "fx")
        ng = rollovers(int(decs[i]), ny_ms(cur, 15, 55))
        iy = int(np.searchsorted(tav, int(decs[i]), "right")) - 1
        y3m = float(ty3[iy]) if iy >= 0 else 1.0
        rfx = foreign_rate_pct(syms[i], dlist[i])
        sw_l[i] = _swap_cost_frac(syms[i], 1, ng, y3m, 1.0, rfx) / R
        sw_s[i] = _swap_cost_frac(syms[i], -1, ng, y3m, 1.0, rfx) / R

    X = df.select(DAILY_TAB_COLS).to_numpy().astype(np.float64)
    ems = df["exit_ms_H2d"].to_numpy().astype(np.int64)
    yrs = df["year"].to_numpy().astype(np.int32)
    dys = df["ny_date"].cast(pl.String).to_numpy()
    y = 0.5 * (df["r_long_noswap_H2d"].to_numpy().astype(np.float64) - df["r_short_noswap_H2d"].to_numpy().astype(np.float64))

    eval_yrs = DEV_EVAL_YRS if end_date <= DEV_END else ALL_EVAL_YRS
    ev_mask = np.isin(yrs, eval_yrs)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(df), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    preds_seed = np.full((len(seeds), len(ev_idx)), np.nan, dtype=np.float64)

    folds = []
    for yr in eval_yrs:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(yr, m0, 1)
            end = _utc_ms(yr + 1, 1, 1) if m0 == 10 else _utc_ms(yr, m0 + 3, 1)
            tm = (decs >= _utc_ms(2015, 1, 1)) & (ems > 0) & (ems < cut) & np.isfinite(y)
            em = (decs >= cut) & (decs < end) & ev_mask
            if int(tm.sum()) < 40 or int(em.sum()) == 0:
                continue
            Xt, Xe = _prep_xy(X[tm], X[em])
            y_tr = y[tm]
            ep = ev_pos[em]
            folds.append((Xt, y_tr, Xe, ep))
    tasks = [(fi, si) for fi in range(len(folds)) for si in range(len(seeds))]
    done = Parallel(n_jobs=n_jobs)(delayed(_fit_predict_mlp)(*folds[fi][:3], seeds[si]) for fi, si in tasks)
    for (fi, si), pr in zip(tasks, done):
        preds_seed[si, folds[fi][3]] = pr

    ev_s = df["symbol"].to_numpy()[ev_idx]
    ev_d = dys[ev_idx]
    ev_dm = decs[ev_idx]
    ev_em = ems[ev_idx]
    sw_adj = 0.50 * (np.nan_to_num(sw_l[ev_idx], 0.0) - np.nan_to_num(sw_s[ev_idx], 0.0))

    r_cols = {
        "fut_0x": (df["r_long_noswap_H2d"].to_numpy()[ev_idx], df["r_short_noswap_H2d"].to_numpy()[ev_idx]),
        "cfd_mkp": (df["r_long_noswap_H2d"].to_numpy()[ev_idx] - mkp_cost_R[ev_idx], df["r_short_noswap_H2d"].to_numpy()[ev_idx] - mkp_cost_R[ev_idx]),
        "cfd_real": (df["r_long_noswap_H2d"].to_numpy()[ev_idx] - sw_l[ev_idx], df["r_short_noswap_H2d"].to_numpy()[ev_idx] - sw_s[ev_idx]),
    }
    d_strs = [d.isoformat() for d in dates_grid]
    d_idx = {x: i for i, x in enumerate(d_strs)}

    def _eval_scores(raw_scores: np.ndarray, size: np.ndarray | None = None) -> tuple[dict[str, np.ndarray], int]:
        """`size`: multiplier of the position of every evaluated row (default 1 = one unit of sigma_1d risk)."""
        sc = raw_scores - sw_adj
        rk = _causal_roll_ranks(sc, ev_d, 120)
        out_d = {reg: np.zeros(len(dates_grid), dtype=np.float64) for reg in REGIMES}
        n_tr = 0
        for reg in REGIMES:
            rl, rs = r_cols[reg]
            busy: dict[str, int] = {}
            for i in range(len(ev_dm)):
                s = str(ev_s[i])
                if ev_dm[i] < busy.get(s, -1) or ev_em[i] <= ev_dm[i]:
                    continue
                if not np.isfinite(rk[i]):
                    continue
                side = 1 if rk[i] >= 0.80 else (-1 if rk[i] <= 0.20 else 0)
                if side == 0:
                    continue
                ret = rl[i] if side > 0 else rs[i]
                if not np.isfinite(ret):
                    continue
                busy[s] = int(ev_em[i])
                if str(ev_d[i]) in d_idx:
                    # Constant /100 conversion from R-units to ~10%-vol scale (0 lookahead)
                    out_d[reg][d_idx[str(ev_d[i])]] += float(ret) / 100.0 * (1.0 if size is None else float(size[i]))
                if reg == "fut_0x":
                    n_tr += 1
        return out_d, n_tr

    ens_raw = np.nanmean(preds_seed, axis=0)
    ens_daily, n_tr = _eval_scores(ens_raw)
    # 3-seed subsets for dispersion reporting
    combos3 = list(itertools.combinations(range(min(len(seeds), 5)), 3))
    c3_daily = [_eval_scores(np.nanmean(preds_seed[list(cb)], axis=0))[0] for cb in combos3]
    return {"daily": ens_daily, "c3_daily": c3_daily, "n_trades": n_tr, "combos3": combos3, "preds_seed": preds_seed, "eval": _eval_scores,
            "rows": {"symbol": ev_s, "dec_ms": ev_dm, "sigma_1d": s1s[ev_idx]}}


# ── Sleeve 4: G1a_UJ_POST_1500_S (Zero-swap Real Ticks) ─────────────────────────
def _load_gotobi(end_date: datetime.date, dates_grid: np.ndarray) -> dict:
    df = pl.read_parquet(ROOT / "data" / "derived" / "oos_zeroswap_3sleeves_2015_2024.parquet")
    df = df.filter((pl.col("sleeve") == "N4_POST_GOTOBI_S") & (pl.col("ny_date") <= end_date))
    assert int(df["n_nights"].max()) == 0, "Gotobi must have rollovers == 0!"
    d_idx = {d.isoformat(): i for i, d in enumerate(dates_grid)}
    arr = np.zeros(len(dates_grid), dtype=np.float64)
    for r in df.select("ny_date", "r_net").iter_rows(named=True):
        k = str(r["ny_date"])
        if k in d_idx and r["r_net"] is not None and math.isfinite(float(r["r_net"])):
            # Constant /100 conversion from R-units to ~10%-vol scale (0 lookahead)
            arr[d_idx[k]] += float(r["r_net"]) / 100.0
    return {"daily": {reg: arr.copy() for reg in REGIMES}, "n_trades": df.height}


# ── Summary Builders ────────────────────────────────────────────────────────────
def _summarize_daily(v: np.ndarray, dates: np.ndarray, yrs: tuple[int, ...]) -> dict:
    return {
        "sharpe": _clean_num(_sharpe(v)),
        "noTop3": _clean_num(_no_top3_sharpe(v)),
        "p_sign": _clean_num(_p_sign_perm(v)),
        "max_dd": _clean_num(_max_dd(v)),
        "sh_by_year": _yr_sharpes(dates, v, yrs),
        **_boot_ci(v),
    }


def _nyse_dates(start: datetime.date, end: datetime.date) -> np.ndarray:
    out, d = [], start
    while d <= end:
        if not skip_day(d, "index"):
            out.append(d)
        d += datetime.timedelta(days=1)
    return np.array(out)


def _align_to_grid(src_dates: np.ndarray, src_vals: np.ndarray, tgt_dates: np.ndarray) -> np.ndarray:
    m = {d: float(v) for d, v in zip(src_dates, src_vals)}
    return np.array([m.get(d, 0.0) for d in tgt_dates], dtype=np.float64)


def _run_all(end_date: datetime.date, do_record: bool = False) -> None:
    t0 = time.time()
    is_dev_only = end_date <= DEV_END
    mode_lbl = "VERIFY DEV (<=2019)" if is_dev_only else "OOS 2020-2024 TRIALS (T00011-T00014)"
    print("=" * 100)
    print(f"{mode_lbl}  |  end_date={end_date}  |  holdout=2025+ SEALED")
    print("=" * 100)

    dates_grid = _nyse_dates(datetime.date(2017, 1, 1), end_date)
    dates_19_end = _nyse_dates(datetime.date(2019, 1, 1), end_date)
    m_1719 = np.array([d.year in DEV_EVAL_YRS for d in dates_grid])
    m_2024 = np.array([d.year in OOS_YRS for d in dates_grid])
    m_19_warm = np.array([d.year == 2019 for d in dates_19_end])
    m_2024_from19 = np.array([d.year in OOS_YRS for d in dates_19_end])

    # 1. BTCUSD_T4_BRK_d10
    print("\n[1] Building BTCUSD_T4_BRK_d10...", flush=True)
    btc = _build_btc_sleeve(end_date)
    print(f"    BTCUSD spread diag: {btc['spr_diag']}, max|r1d|={btc['max_abs_r1d']}, n_jmp50={btc['n_jmp50']}")
    btc_d = {reg: _align_to_grid(btc["dates"], btc["res"][0.10][f"pnl_{reg}"], dates_grid) for reg in REGIMES}
    btc_d00 = _align_to_grid(btc["dates"], btc["res"][0.0]["pnl_cfd_real"], dates_grid)
    btc_d25 = _align_to_grid(btc["dates"], btc["res"][0.25]["pnl_cfd_real"], dates_grid)
    btc_feehi = _align_to_grid(btc["dates"], btc["pnl_real_feehi"], dates_grid)
    btc_bh_r = _align_to_grid(btc["dates"], btc["bh"]["pnl_cfd_real"], dates_grid)

    # 2. PF_CORE3 (100% real ticks)
    print("[2] Building PF_CORE3_PRE_FOMC_24H (100% real ticks)...", flush=True)
    pf_start = datetime.date(2015, 1, 1)
    pf_df, pf_meta = _build_pre_fomc_ticks(pf_start, end_date)
    print(f"    Scheduled FOMC={pf_meta['n_events_sched']}, filled sym-trades={pf_meta['n_trades_sym']}")
    pf_dates_15 = _nyse_dates(datetime.date(2015, 1, 1), end_date)
    pf_15_idx = {d: i for i, d in enumerate(pf_dates_15)}
    pf_15 = {reg: np.zeros(len(pf_dates_15), dtype=np.float64) for reg in REGIMES}
    pf_15_sens = {k: np.zeros(len(pf_dates_15), dtype=np.float64) for k in ("real_feehi", "real_lat2s", "real_lat5s")}
    pf_sym_15 = {s: {reg: np.zeros(len(pf_dates_15), dtype=np.float64) for reg in REGIMES} for s in PF_SYMS}
    for r in pf_df.iter_rows(named=True):
        i = pf_15_idx.get(r["ny_date"])
        if i is None:
            continue
        s = r["symbol"]
        for reg in REGIMES:
            pf_15[reg][i] += float(r[reg]) / 3.0
            pf_sym_15[s][reg][i] += float(r[reg])
        for sk in pf_15_sens:
            pf_15_sens[sk][i] += float(r[sk]) / 3.0
    pf_d = {reg: _align_to_grid(pf_dates_15, pf_15[reg], dates_grid) for reg in REGIMES}

    # 3. FX2_MLP_SW_k0.50 & Gotobi (100% real ticks)
    print("[3] Building FX2_MLP_SW_k0.50 (5 seeds) & loading Gotobi (n_nights==0)...", flush=True)
    fx2 = _build_fx2_mlp_sw(end_date, dates_grid)
    got = _load_gotobi(end_date, dates_grid)

    # Parity check against audit_fx_pillar1_2017_2024.npz
    z_aud = np.load(ROOT / "data" / "derived" / "audit_fx_pillar1_2017_2024.npz", allow_pickle=True)
    da = np.array([str(x) for x in z_aud["days_all"]])
    m_aud = da <= end_date.isoformat()
    fx_aud_ref = _align_to_grid(
        np.array([datetime.date.fromisoformat(x) for x in da[m_aud]]),
        z_aud["FX2_MLP_SW_k0.50__0x"][m_aud] / 100.0,
        dates_grid,
    )
    corr_fx = float(np.corrcoef(fx2["daily"]["fut_0x"][m_1719], fx_aud_ref[m_1719])[0, 1])
    print(f"    FX2_MLP_SW_k0.50 parity vs audit npz (17-19): corr={corr_fx:.6f}, sh0={_sharpe(fx2['daily']['fut_0x'][m_1719]):+.3f} vs ref {_sharpe(fx_aud_ref[m_1719]):+.3f}")

    # ── Dev Parity Summary ──────────────────────────────────────────────────────
    print("\n" + "-" * 100)
    print("DEV VERIFICATION (2015-2019 / 2017-2019)")
    print("-" * 100)
    m_btc_dev = np.array([datetime.date(2017, 5, 31) <= d <= DEV_END for d in dates_grid])
    print(f"  BTCUSD_T4_BRK_d10 (17-05..19): 0x={_sharpe(btc_d['fut_0x'][m_btc_dev]):+.3f} | mkp={_sharpe(btc_d['cfd_mkp'][m_btc_dev]):+.3f} | real={_sharpe(btc_d['cfd_real'][m_btc_dev]):+.3f}")
    m_pf_dev = np.array([d <= DEV_END for d in pf_dates_15])
    print(f"  PF_CORE3 REAL-TICK (15-19)   : 0x={_sharpe(pf_15['fut_0x'][m_pf_dev]):+.3f} | mkp={_sharpe(pf_15['cfd_mkp'][m_pf_dev]):+.3f} | real={_sharpe(pf_15['cfd_real'][m_pf_dev]):+.3f}")
    print(f"  FX2_MLP_SW_k0.50   (17-19)   : 0x={_sharpe(fx2['daily']['fut_0x'][m_1719]):+.3f} | mkp={_sharpe(fx2['daily']['cfd_mkp'][m_1719]):+.3f} | real={_sharpe(fx2['daily']['cfd_real'][m_1719]):+.3f}")
    print(f"  G1a_GOTOBI_S       (17-19)   : 0x={_sharpe(got['daily']['fut_0x'][m_1719]):+.3f}")
    p4_dev_r = _inv_vol_series([fx2["daily"]["cfd_real"][m_1719], got["daily"]["cfd_real"][m_1719], pf_d["cfd_real"][m_1719], btc_d["cfd_real"][m_1719]], 120)
    print(f"  PORT4 InvVol120d   (17-19)   : real={_sharpe(p4_dev_r):+.3f}")

    if is_dev_only:
        print(f"\n[VERIFY DONE] elapsed={time.time()-t0:.1f}s")
        return

    # ── OOS 2020-2024 RESULTS ───────────────────────────────────────────────────
    print("\n" + "=" * 100)
    print("OFFICIAL OOS 2020-2024 RESULTS (ZERO TUNING, DEFAULT COST = cfd_real)")
    print("=" * 100)

    # T00011: BTCUSD_T4_BRK_d10
    btc_oos = {reg: _summarize_daily(btc_d[reg][m_2024], dates_grid[m_2024], OOS_YRS) for reg in REGIMES}
    btc_8y = {reg: _clean_num(_sharpe(btc_d[reg][m_btc_dev | m_2024])) for reg in REGIMES}
    btc_corr_bh = float(np.corrcoef(btc_d["cfd_real"][m_2024], btc_bh_r[m_2024])[0, 1])
    btc_gate = bool(btc_oos["cfd_real"]["sharpe"] is not None and btc_oos["cfd_real"]["sharpe"] > 2.0)
    print(f"\n[T00011] BTCUSD_T4_BRK_d10 (OOS 2020-2024, cfd_real=10%/yr default):")
    print(f"  sh(0x/mkp/real) = {btc_oos['fut_0x']['sharpe']:+.3f} / {btc_oos['cfd_mkp']['sharpe']:+.3f} / {btc_oos['cfd_real']['sharpe']:+.3f}  (gate>2.0: {btc_gate})")
    print(f"  nT3_real={btc_oos['cfd_real']['noTop3']:+.3f}, p_real={btc_oos['cfd_real']['p_sign']:.4f}, dd_real={btc_oos['cfd_real']['max_dd']:+.3f}, turn={btc['res'][0.10]['ann_turnover']:.2f}x")
    print(f"  yr_real={btc_oos['cfd_real']['sh_by_year']}")
    print(f"  sens(d00/d25/feehi)={_sharpe(btc_d00[m_2024]):+.3f} / {_sharpe(btc_d25[m_2024]):+.3f} / {_sharpe(btc_feehi[m_2024]):+.3f}  | BTC_BH_real={_sharpe(btc_bh_r[m_2024]):+.3f}, corr_BH={btc_corr_bh:+.3f}")
    print(f"  Full 2017-05..2024 (0x/mkp/real): {btc_8y['fut_0x']:+.3f} / {btc_8y['cfd_mkp']:+.3f} / {btc_8y['cfd_real']:+.3f}")

    # T00012: PF_CORE3_PRE_FOMC_24H
    m_pf_oos = np.array([d.year in OOS_YRS for d in pf_dates_15])
    pf_oos = {reg: _summarize_daily(pf_15[reg][m_pf_oos], pf_dates_15[m_pf_oos], OOS_YRS) for reg in REGIMES}
    pf_10y = {reg: _clean_num(_sharpe(pf_15[reg])) for reg in REGIMES}
    pf_sym_oos = {}
    for s in PF_SYMS:
        sdf = pf_df.filter((pl.col("symbol") == s) & (pl.col("year") >= 2020))
        pf_sym_oos[s] = {
            "n_trades": sdf.height,
            "mean_bp_0x": _clean_num(sdf["fut_0x"].mean() * 1e4),
            "mean_bp_real": _clean_num(sdf["cfd_real"].mean() * 1e4),
            "sh_0x": _clean_num(_sharpe(pf_sym_15[s]["fut_0x"][m_pf_oos])),
            "sh_real": _clean_num(_sharpe(pf_sym_15[s]["cfd_real"][m_pf_oos])),
            "sh_by_year_real": _yr_sharpes(pf_dates_15[m_pf_oos], pf_sym_15[s]["cfd_real"][m_pf_oos], OOS_YRS),
        }
    pf_gate = bool(pf_oos["cfd_real"]["sharpe"] is not None and pf_oos["cfd_real"]["sharpe"] > 2.0)
    print(f"\n[T00012] PF_CORE3_PRE_FOMC_24H (100% real ticks, OOS 2020-2024):")
    print(f"  sh(0x/mkp/real) = {pf_oos['fut_0x']['sharpe']:+.3f} / {pf_oos['cfd_mkp']['sharpe']:+.3f} / {pf_oos['cfd_real']['sharpe']:+.3f}  (gate>2.0: {pf_gate})")
    print(f"  nT3_real={pf_oos['cfd_real']['noTop3']:+.3f}, p_real={pf_oos['cfd_real']['p_sign']:.4f}, yr_real={pf_oos['cfd_real']['sh_by_year']}")
    print(f"  sens(feehi/lat2s/lat5s)={_sharpe(pf_15_sens['real_feehi'][m_pf_oos]):+.3f} / {_sharpe(pf_15_sens['real_lat2s'][m_pf_oos]):+.3f} / {_sharpe(pf_15_sens['real_lat5s'][m_pf_oos]):+.3f}")
    for s in PF_SYMS:
        st = pf_sym_oos[s]
        print(f"    {s:12s} n={st['n_trades']:2d} bp(0/r)={st['mean_bp_0x']:+.2f}/{st['mean_bp_real']:+.2f} sh(0/r)={st['sh_0x']:+.2f}/{st['sh_real']:+.2f} yr={st['sh_by_year_real']}")
    print(f"  Full 10Y 2015-2024 (0x/mkp/real): {pf_10y['fut_0x']:+.3f} / {pf_10y['cfd_mkp']:+.3f} / {pf_10y['cfd_real']:+.3f}")

    # Helper to build causal 2019-warmed portfolios for OOS 2020-2024 + 8Y 2017-2024
    def _eval_portfolio(names: list[str], sl_maps_full: list[dict[str, np.ndarray]], seed_fx_idx_list=None) -> dict:
        port_oos = {}
        port_8y = {}
        for reg in REGIMES:
            lst_19 = [_align_to_grid(dates_grid, sm[reg], dates_19_end) for sm in sl_maps_full]
            lst_17 = [sm[reg] for sm in sl_maps_full]
            iv_oos = _inv_vol_series(lst_19, 120)[m_2024_from19]
            ew_oos = _ew_2019_scaled(lst_19, m_19_warm)[m_2024_from19]
            iv_8y = _inv_vol_series(lst_17, 120)
            ew_8y = _ew_2019_scaled(lst_17, np.array([d.year in DEV_EVAL_YRS for d in dates_grid]))
            s_iv = _summarize_daily(iv_oos, dates_grid[m_2024], OOS_YRS)
            s_iv["blkShuf500"] = _block_shuffle_p([x[m_2024_from19] for x in lst_19], float(s_iv["sharpe"] or 0.0))
            s_ew = _summarize_daily(ew_oos, dates_grid[m_2024], OOS_YRS)
            s_ew["blkShuf500"] = _block_shuffle_p([x[m_2024_from19] for x in lst_19], float(s_ew["sharpe"] or 0.0))
            port_oos[f"InvVol120d_{reg}"] = s_iv
            port_oos[f"EW_{reg}"] = s_ew
            port_8y[f"InvVol120d_{reg}"] = _clean_num(_sharpe(iv_8y))
            port_8y[f"EW_{reg}"] = _clean_num(_sharpe(ew_8y))

        # 3-seed dispersion (replace sleeve 0 = FX2 with each C(5,3) combo)
        iv_c3, ew_c3 = [], []
        for cb_d in fx2["c3_daily"]:
            lst_c = [_align_to_grid(dates_grid, cb_d["cfd_real"], dates_19_end)] + [
                _align_to_grid(dates_grid, sm["cfd_real"], dates_19_end) for sm in sl_maps_full[1:]
            ]
            iv_c3.append(_sharpe(_inv_vol_series(lst_c, 120)[m_2024_from19]))
            ew_c3.append(_sharpe(_ew_2019_scaled(lst_c, m_19_warm)[m_2024_from19]))

        corr = _corr_matrix(names, [sm["cfd_real"][m_2024] for sm in sl_maps_full])
        gate = bool(
            (port_oos["InvVol120d_cfd_real"]["sharpe"] is not None and port_oos["InvVol120d_cfd_real"]["sharpe"] > 2.0)
            or (port_oos["EW_cfd_real"]["sharpe"] is not None and port_oos["EW_cfd_real"]["sharpe"] > 2.0)
        )
        return {
            "portfolio_oos": port_oos,
            "portfolio_8y": port_8y,
            "corr_real_oos": corr,
            "seed_dispersion": {
                "InvVol120d_real_3seed_range": [_clean_num(min(iv_c3)), _clean_num(max(iv_c3))],
                "EW_real_3seed_range": [_clean_num(min(ew_c3)), _clean_num(max(ew_c3))],
            },
            "gate_pass": gate,
        }

    # Reference INT 1 standalone OOS check (NOT a new trial)
    int1_res = _eval_portfolio(["FX2_MLP_SW_k0.50", "G1a_GOTOBI_S"], [fx2["daily"], got["daily"]])
    print(f"\n[REF] INT 1 (FX2 + Gotobi, OOS 2020-2024):")
    print(f"  InvVol120d(0x/mkp/real): {int1_res['portfolio_oos']['InvVol120d_fut_0x']['sharpe']:+.3f} / {int1_res['portfolio_oos']['InvVol120d_cfd_mkp']['sharpe']:+.3f} / {int1_res['portfolio_oos']['InvVol120d_cfd_real']['sharpe']:+.3f}")
    print(f"  8Y InvVol120d real     : {int1_res['portfolio_8y']['InvVol120d_cfd_real']:+.3f}")

    # T00013: PORT3 = INT 1 + BTCUSD_T4_BRK_d10
    p3_res = _eval_portfolio(["FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "BTCUSD_T4_BRK_d10"], [fx2["daily"], got["daily"], btc_d])
    print(f"\n[T00013] PORT3 = INT 1 + BTCUSD_T4_BRK_d10 (OOS 2020-2024):")
    print(f"  InvVol120d(0x/mkp/real): {p3_res['portfolio_oos']['InvVol120d_fut_0x']['sharpe']:+.3f} / {p3_res['portfolio_oos']['InvVol120d_cfd_mkp']['sharpe']:+.3f} / {p3_res['portfolio_oos']['InvVol120d_cfd_real']['sharpe']:+.3f}  (gate>2.0: {p3_res['gate_pass']})")
    print(f"    nT3={p3_res['portfolio_oos']['InvVol120d_cfd_real']['noTop3']:+.3f}, p={p3_res['portfolio_oos']['InvVol120d_cfd_real']['p_sign']:.4f}, blkP={p3_res['portfolio_oos']['InvVol120d_cfd_real']['blkShuf500']['p_emp']:.4f}, yr={p3_res['portfolio_oos']['InvVol120d_cfd_real']['sh_by_year']}")
    print(f"  EW(0x/mkp/real)        : {p3_res['portfolio_oos']['EW_fut_0x']['sharpe']:+.3f} / {p3_res['portfolio_oos']['EW_cfd_mkp']['sharpe']:+.3f} / {p3_res['portfolio_oos']['EW_cfd_real']['sharpe']:+.3f}")
    print(f"  3-seed InvVol range    : {p3_res['seed_dispersion']['InvVol120d_real_3seed_range']}")
    print(f"  8Y (17-24) InvVol/EW   : {p3_res['portfolio_8y']['InvVol120d_cfd_real']:+.3f} / {p3_res['portfolio_8y']['EW_cfd_real']:+.3f}")

    # T00014: PORT4 = INT 1 + PF_CORE3 + BTCUSD_T4_BRK_d10
    p4_res = _eval_portfolio(["FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "BTCUSD_T4_BRK_d10"], [fx2["daily"], got["daily"], pf_d, btc_d])
    print(f"\n[T00014] PORT4 = INT 1 + PF_CORE3 + BTCUSD_T4_BRK_d10 (OOS 2020-2024):")
    print(f"  InvVol120d(0x/mkp/real): {p4_res['portfolio_oos']['InvVol120d_fut_0x']['sharpe']:+.3f} / {p4_res['portfolio_oos']['InvVol120d_cfd_mkp']['sharpe']:+.3f} / {p4_res['portfolio_oos']['InvVol120d_cfd_real']['sharpe']:+.3f}  (gate>2.0: {p4_res['gate_pass']})")
    print(f"    nT3={p4_res['portfolio_oos']['InvVol120d_cfd_real']['noTop3']:+.3f}, p={p4_res['portfolio_oos']['InvVol120d_cfd_real']['p_sign']:.4f}, blkP={p4_res['portfolio_oos']['InvVol120d_cfd_real']['blkShuf500']['p_emp']:.4f}, yr={p4_res['portfolio_oos']['InvVol120d_cfd_real']['sh_by_year']}")
    print(f"  EW(0x/mkp/real)        : {p4_res['portfolio_oos']['EW_fut_0x']['sharpe']:+.3f} / {p4_res['portfolio_oos']['EW_cfd_mkp']['sharpe']:+.3f} / {p4_res['portfolio_oos']['EW_cfd_real']['sharpe']:+.3f}")
    print(f"  3-seed InvVol range    : {p4_res['seed_dispersion']['InvVol120d_real_3seed_range']}")
    print(f"  8Y (17-24) InvVol/EW   : {p4_res['portfolio_8y']['InvVol120d_cfd_real']:+.3f} / {p4_res['portfolio_8y']['EW_cfd_real']:+.3f}")

    # ── Record to research/trials.jsonl (ONLY when --record passed) ────────────
    if do_record:
        t11_id = record(
            family="BTC_TREND",
            config={
                "candidate": "BTCUSD_T4_BRK_d10",
                "symbol": "BTCUSD",
                "signal": "mean(Donchian 20,60,120)*1.15 clipped [-2,2]",
                "simulator": "goldenforest.continuous_sim (target_vol=0.10, buffer_delta=0.10, band_mode=to_edge, max_lev=4.0)",
                "costs": {"default_regime": "cfd_real (10%/yr symmetric)", "commission_per_m": 37.5},
                "oos_window": "2020-01-01..2024-12-31",
                "search_space_size": 1,
            },
            folds={
                "oos_2020_2024": btc_oos,
                "full_2017_2024_sh": btc_8y,
                "ann_turnover": _clean_num(btc["res"][0.10]["ann_turnover"]),
                "sensitivity": {
                    "d00_real_sh": _clean_num(_sharpe(btc_d00[m_2024])),
                    "d25_real_sh": _clean_num(_sharpe(btc_d25[m_2024])),
                    "fee52.5_real_sh": _clean_num(_sharpe(btc_feehi[m_2024])),
                    "btc_bh_real_sh": _clean_num(_sharpe(btc_bh_r[m_2024])),
                    "corr_btc_bh": _clean_num(btc_corr_bh),
                },
                "data_diag": {"spread": btc["spr_diag"], "max_abs_r1d": btc["max_abs_r1d"], "n_jmp50": btc["n_jmp50"]},
                "gate_pass": btc_gate,
            },
            baselines={"b4_btc_bh_real_sh": _clean_num(_sharpe(btc_bh_r[m_2024]))} if btc_gate else {},
            seeds=[],
            note=f"OOS 2020-2024 BTCUSD_T4_BRK_d10 (0 ML, cfd_real 10%/yr). gate_pass={btc_gate}",
        )

        t12_id = record(
            family="PRE_FOMC_24H",
            config={
                "candidate": "PF_CORE3_PRE_FOMC_24H",
                "symbols": list(PF_SYMS),
                "window": "prev_nyse_day 15:55 NY -> fomc_ts - 5m (13:55 NY), Long EW 1/3",
                "simulator": "goldenforest.fill.simulate (100% real ticks, latency=1000ms)",
                "costs": {"default_regime": "cfd_real", "commission_fx_per_m": 25.0, "commission_idx_gold_per_m": 37.5},
                "oos_window": "2020-01-01..2024-12-31",
                "search_space_size": 1,
            },
            folds={
                "oos_2020_2024": pf_oos,
                "by_symbol_oos": pf_sym_oos,
                "full_10y_sh": pf_10y,
                "sensitivity": {
                    "fee_hi_real_sh": _clean_num(_sharpe(pf_15_sens["real_feehi"][m_pf_oos])),
                    "lat2s_real_sh": _clean_num(_sharpe(pf_15_sens["real_lat2s"][m_pf_oos])),
                    "lat5s_real_sh": _clean_num(_sharpe(pf_15_sens["real_lat5s"][m_pf_oos])),
                },
                "gate_pass": pf_gate,
            },
            baselines={} if not pf_gate else {"p_sign": pf_oos["cfd_real"]["p_sign"]},
            seeds=[],
            note=f"OOS 2020-2024 PF_CORE3 Pre-FOMC 24h (0 ML, 100% real ticks). gate_pass={pf_gate}",
        )

        t13_id = record(
            family="PORT3_MULTI_ASSET",
            config={
                "candidate": "PORT3_INT1_BTC",
                "sleeves": ["FX2_MLP_SW_k0.50 (real ticks, 5 seeds)", "G1a_UJ_POST_1500_S (real ticks, 0 swap)", "BTCUSD_T4_BRK_d10 (continuous M1, cfd_real 10%/yr)"],
                "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW",
                "unit_scaling": "R-unit sleeves divided by constant 100.0 (zero lookahead)",
                "oos_window": "2020-01-01..2024-12-31",
                "search_space_size": 1,
            },
            folds=p3_res,
            baselines={} if not p3_res["gate_pass"] else {"b0_p_sign": p3_res["portfolio_oos"]["InvVol120d_cfd_real"]["p_sign"]},
            seeds=SEEDS_MLP,
            note=f"OOS 2020-2024 PORT3 (INT1 + BTC_T4_BRK). gate_pass={p3_res['gate_pass']}",
        )

        t14_id = record(
            family="PORT4_MULTI_ASSET",
            config={
                "candidate": "PORT4_INT1_FOMC_BTC",
                "sleeves": ["FX2_MLP_SW_k0.50 (real ticks, 5 seeds)", "G1a_UJ_POST_1500_S (real ticks, 0 swap)", "PF_CORE3 (real ticks)", "BTCUSD_T4_BRK_d10 (continuous M1, cfd_real 10%/yr)"],
                "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW",
                "unit_scaling": "R-unit sleeves divided by constant 100.0 (zero lookahead)",
                "oos_window": "2020-01-01..2024-12-31",
                "search_space_size": 1,
            },
            folds=p4_res,
            baselines={} if not p4_res["gate_pass"] else {"b0_p_sign": p4_res["portfolio_oos"]["InvVol120d_cfd_real"]["p_sign"]},
            seeds=SEEDS_MLP,
            note=f"OOS 2020-2024 PORT4 (INT1 + PF_CORE3 + BTC_T4_BRK). gate_pass={p4_res['gate_pass']}",
        )
        print(f"\n[RECORDED] {t11_id}, {t12_id}, {t13_id}, {t14_id} -> research/trials.jsonl (dirty=False)")

    print(f"\n[DONE] elapsed={time.time()-t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-2015-2019", action="store_true")
    ap.add_argument("--run-oos", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.verify_2015_2019:
        _run_all(DEV_END, do_record=False)
    elif args.run_oos:
        _run_all(OOS_END, do_record=args.record)
    else:
        ap.error("Pass --verify-2015-2019 or --run-oos [--record]")


if __name__ == "__main__":
    main()
