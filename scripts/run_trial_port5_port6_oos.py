#!/usr/bin/env python3
"""
Logged OOS 2020-2024 Trial Runner for the 2 frozen 0-ML Dev survivors
(`F1a_PRE_ECB_24H_EU_EQ3_L` and `F1c_PRE_CPI_XAUUSD_L`) standalone AND integrated
with `PORT4` (`FX2_MLP_SW_k0.50 + G1a_GOTOBI_S + PF_CORE3 + BTCUSD_T4_BRK_d10`),
strictly implementing `research/PLAN.md` §4 & §5.1-§5.4.

Trials logged (append-only, dirty=False):
  T00015 (PRE_ECB_24H)       : F1a_PRE_ECB_24H_EU_EQ3_L (0 ML, exact M1 bid/ask, default cfd_real)
  T00016 (PRE_CPI_XAU)       : F1c_PRE_CPI_XAUUSD_L (0 ML, 100% real ticks, default cfd_real)
  T00017 (PORT5_MULTI_ASSET) : PORT4 + PRE_ECB_24H_EU_EQ3 (5 sleeves, InvVol120d & 2019-scaled EW)
  T00018 (PORT6_MULTI_ASSET) : PORT4 + PRE_ECB_24H_EU_EQ3 + PRE_CPI_XAUUSD (6 sleeves, InvVol120d & 2019-scaled EW)

HARD BOUNDARIES:
- ZERO reads of Holdout 2025+ (`is_holdout_month`, `exploration_end_ms()`, `end_date = 2024-12-31`).
- ZERO tuning on OOS 2020-2024.
- ZERO edits to existing `T00001`-`T00014` rows in `research/trials.jsonl`.
"""

from __future__ import annotations

import argparse
import datetime
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import ttest_ind

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.continuous_sim import (  # noqa: E402
    build_continuous_daily_panel,
    commission_1way,
    financing_rate_daily,
    simulate_continuous_asset,
)
from goldenforest.daily_panel import TICK_SIZE, _comm_per_m  # noqa: E402
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402
from goldenforest.trials import record  # noqa: E402
from run_trial_int1_btc_fomc_oos import (  # noqa: E402
    ALL_EVAL_YRS,
    DEV_END,
    DEV_EVAL_YRS,
    OOS_END,
    OOS_YRS,
    REGIMES,
    SEEDS_MLP,
    _align_to_grid,
    _build_btc_sleeve,
    _build_fx2_mlp_sw,
    _build_pre_fomc_ticks,
    _clean_num,
    _corr_matrix,
    _ew_2019_scaled,
    _load_gotobi,
    _load_ticks_window,
    _nyse_dates,
    _p_sign_perm,
    _sharpe,
    _summarize_daily,
    _utc_ms,
    _yr_sharpes,
)

EU_EQ3 = ("DEUIDXEUR", "EUSIDXEUR", "FRAIDXEUR")


def _prev_nyse_day(d: datetime.date) -> datetime.date:
    x = d - datetime.timedelta(days=1)
    while skip_day(x, "index"):
        x -= datetime.timedelta(days=1)
    return x


def _load_m1_sym(sym: str, start_date: datetime.date, end_date: datetime.date) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lim = min(
        exploration_end_ms(),
        _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1),
    )
    parts = []
    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        ym = f"{y}-{m:02d}"
        if is_holdout_month(ym):
            raise PermissionError(f"holdout month {ym}")
        fp = ROOT / "data" / "dukascopy_m1" / sym / f"{ym}.parquet"
        if fp.exists():
            lf = pl.scan_parquet(fp)
            if "bid_vol" in lf.collect_schema().names():
                lf = lf.filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
            parts.append(lf.select(
                pl.col("ts_ms").cast(pl.Int64),
                pl.col("bid_open").cast(pl.Float64),
                pl.col("ask_open").cast(pl.Float64),
            ).filter(pl.col("ts_ms") < lim))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    df = (
        pl.concat(parts)
        .filter((pl.col("bid_open") > 0) & (pl.col("ask_open") >= pl.col("bid_open")))
        .collect()
        .sort("ts_ms")
    )
    return (
        df["ts_ms"].to_numpy().astype(np.int64),
        df["bid_open"].to_numpy().astype(np.float64),
        df["ask_open"].to_numpy().astype(np.float64),
    )


def _load_y3m_arr(end_date: datetime.date) -> tuple[np.ndarray, np.ndarray]:
    lim = min(
        exploration_end_ms(),
        _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1),
    )
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").filter(pl.col("available_ms") < lim).sort("available_ms")
    return tr["available_ms"].to_numpy().astype(np.int64), tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)


def _get_y3m(tav: np.ndarray, ty3: np.ndarray, t_ms: int) -> float:
    i = int(np.searchsorted(tav, t_ms, "right")) - 1
    return float(ty3[i]) if i >= 0 else 1.0


def _inv_vol_with_weights(series_list: list[np.ndarray], names: list[str], lookback: int = 120) -> tuple[np.ndarray, dict]:
    """Strictly causal InvVol weighting returning BOTH portfolio returns AND weight/risk audit."""
    mat = np.vstack([np.where(np.isfinite(v), v, 0.0) for v in series_list])
    k, n = mat.shape
    out = np.zeros(n, dtype=np.float64)
    w_hist = np.zeros((n, k), dtype=np.float64)
    for t in range(n):
        if t < 20:
            sds0 = np.std(mat[:, : max(t, 1)], axis=1, ddof=0)
            active = sds0 > 1e-12
            w = (active.astype(np.float64) / float(np.sum(active))) if np.any(active) else np.full(k, 1.0 / k)
        else:
            sds = np.std(mat[:, max(0, t - lookback) : t], axis=1, ddof=1)
            inv = np.where(sds > 1e-10, 1.0 / np.maximum(sds, 1e-10), 0.0)
            w = (inv / np.sum(inv)) if np.sum(inv) > 0 else np.full(k, 1.0 / k)
        w_hist[t] = w
        out[t] = float(np.dot(w, mat[:, t]))
    return out, {"w_hist": w_hist, "names": names}


def _block5_sign_perm_p(v: np.ndarray, n_perm: int = 10000, seed: int = 123) -> float:
    x = np.where(np.isfinite(v), v, 0.0)
    n_blk = len(x) // 5
    if n_blk < 10:
        return 1.0
    bsums = x[: n_blk * 5].reshape(n_blk, 5).sum(axis=1)
    obs = float(bsums.sum())
    rng = np.random.default_rng(seed)
    null = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n_blk)) @ bsums
    return float((np.sum(null >= obs) + 1) / (n_perm + 1))


# ── Sleeve 5: F1a_PRE_ECB_24H_EU_EQ3_L (0 ML, exact M1 bid/ask) ─────────────────
def _build_pre_ecb_m1(end_date: datetime.date) -> tuple[pl.DataFrame, dict]:
    if end_date >= datetime.date(2025, 1, 1):
        raise PermissionError("holdout guard")
    lim = min(
        exploration_end_ms(),
        _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1),
    )
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("event") == "ecb")
        & (pl.col("scheduled") == True)  # noqa: E712
        & (pl.col("window_min") == 0)
        & (pl.col("date") >= "2015-01-01")
        & (pl.col("date") <= end_date.isoformat())
        & (pl.col("ts_ms") < lim)
    ).sort("ts_ms")
    ecb_map = {datetime.date.fromisoformat(str(r["date"])): int(r["ts_ms"]) for r in ev.iter_rows(named=True)}
    tav, ty3 = _load_y3m_arr(end_date)
    dates_15 = _nyse_dates(datetime.date(2015, 1, 1), end_date)
    rows = []
    ctrl_by_sym: dict[str, list[float]] = {s: [] for s in EU_EQ3}
    ev_by_sym: dict[str, list[float]] = {s: [] for s in EU_EQ3}
    ctrl_oos_by_sym: dict[str, list[float]] = {s: [] for s in EU_EQ3}
    ev_oos_by_sym: dict[str, list[float]] = {s: [] for s in EU_EQ3}

    for sym in EU_EQ3:
        ts, bo, ao = _load_m1_sym(sym, datetime.date(2014, 12, 20), end_date)
        comm_def = 2.0 * commission_1way(sym)
        comm_hi = 2.0 * (52.5 / 1e6)
        for k in range(1, len(dates_15)):
            fd, dp = dates_15[k], dates_15[k - 1]
            is_ecb = fd in ecb_map
            t_in = ny_ms(dp, 15, 55)
            t_ex = (ecb_map[fd] - 300_000) if is_ecb else (ny_ms(fd, 7, 40) if fd < datetime.date(2022, 7, 1) else ny_ms(fd, 8, 10))
            if t_ex <= t_in or t_ex >= lim:
                continue
            if is_ecb and (is_bad_day(sym, dp) or is_bad_day(sym, fd)):
                continue
            ii = int(np.searchsorted(ts, t_in, "left"))
            ie = int(np.searchsorted(ts, t_ex, "left"))
            if ii >= len(ts) or ie >= len(ts) or ie <= ii:
                continue
            if (int(ts[ii]) - t_in) > 14_400_000 or (int(ts[ie]) - t_ex) > 3_600_000:
                continue
            r0 = (float(bo[ie]) - float(ao[ii])) / float(ao[ii]) - comm_def
            if is_ecb:
                nng = rollovers(int(ts[ii]), int(ts[ie]))
                y3 = _get_y3m(tav, ty3, t_in)
                fm = nng * financing_rate_daily(sym, 1, y3, "cfd_mkp")
                fr = nng * financing_rate_daily(sym, 1, y3, "cfd_real")
                r_hi = (float(bo[ie]) - float(ao[ii])) / float(ao[ii]) - comm_hi - fr
                ev_by_sym[sym].append(r0 * 1e4)
                if fd.year >= 2020:
                    ev_oos_by_sym[sym].append(r0 * 1e4)
                rows.append({
                    "ny_date": fd, "year": fd.year, "symbol": sym,
                    "dec_ms": t_in, "exit_ms": int(ts[ie]), "n_nights": nng,
                    "fut_0x": r0, "cfd_mkp": r0 - fm, "cfd_real": r0 - fr, "real_feehi": r_hi,
                })
            else:
                ctrl_by_sym[sym].append(r0 * 1e4)
                if fd.year >= 2020:
                    ctrl_oos_by_sym[sym].append(r0 * 1e4)

    ctrl_diag = {}
    for sym in EU_EQ3:
        ea = np.array(ev_oos_by_sym[sym]) if end_date > DEV_END else np.array(ev_by_sym[sym])
        ca = np.array(ctrl_oos_by_sym[sym]) if end_date > DEV_END else np.array(ctrl_by_sym[sym])
        pv = float(ttest_ind(ea, ca, equal_var=False, alternative="greater").pvalue) if len(ea) >= 5 and len(ca) >= 20 else math.nan
        ctrl_diag[sym] = {
            "n_ev": len(ea), "ev_bp0": _clean_num(np.mean(ea)), "ctrl_bp0": _clean_num(np.mean(ca)),
            "diff_bp": _clean_num(np.mean(ea) - np.mean(ca)), "p_vs_ctrl": _clean_num(pv),
        }
    return pl.DataFrame(rows), {"n_events_sched": ev.height, "ctrl_diag": ctrl_diag}


# ── Sleeve 6: F1c_PRE_CPI_XAUUSD_L (0 ML, 100% Real Ticks) ──────────────────────
def _build_pre_cpi_xau_ticks(end_date: datetime.date) -> tuple[pl.DataFrame, dict]:
    if end_date >= datetime.date(2025, 1, 1):
        raise PermissionError("holdout guard")
    lim = min(
        exploration_end_ms(),
        _utc_ms(end_date.year + (1 if end_date.month == 12 else 0), 1 if end_date.month == 12 else end_date.month + 1, 1),
    )
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("event") == "cpi")
        & (pl.col("scheduled") == True)  # noqa: E712
        & (pl.col("window_min") == 0)
        & (pl.col("date") >= "2015-01-01")
        & (pl.col("date") <= end_date.isoformat())
        & (pl.col("ts_ms") < lim)
    ).sort("ts_ms")
    cpi_set = {datetime.date.fromisoformat(str(r["date"])) for r in ev.iter_rows(named=True)}
    tav, ty3 = _load_y3m_arr(end_date)

    rows = []
    for r in ev.iter_rows(named=True):
        fd = datetime.date.fromisoformat(str(r["date"]))
        dp = _prev_nyse_day(fd)
        if is_bad_day("XAUUSD", dp) or is_bad_day("XAUUSD", fd):
            continue
        dec_ms = ny_ms(dp, 15, 55)
        exit_ms = int(r["ts_ms"]) - 300_000
        if exit_ms <= dec_ms or exit_ms >= lim:
            continue
        tk = _load_ticks_window("XAUUSD", dec_ms - 60_000, exit_ms + 120_000)
        if tk is None:
            continue
        ts, bid, ask = tk
        y3 = _get_y3m(tav, ty3, dec_ms)
        comm_def = _comm_per_m("XAUUSD")
        fl = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE["XAUUSD"], commission_per_m=comm_def, latency_ms=1000))
        if not fl.filled:
            continue
        nng = rollovers(fl.entry_ms, fl.exit_ms)
        fm = nng * financing_rate_daily("XAUUSD", 1, y3, "cfd_mkp")
        fr = nng * financing_rate_daily("XAUUSD", 1, y3, "cfd_real")
        fl_hi = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE["XAUUSD"], commission_per_m=52.5, latency_ms=1000))
        fl_l2 = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE["XAUUSD"], commission_per_m=comm_def, latency_ms=2000))
        fl_l5 = simulate(ts, bid, ask, Order(side=1, decision_ms=dec_ms, exit_ms=exit_ms), Costs(tick=TICK_SIZE["XAUUSD"], commission_per_m=comm_def, latency_ms=5000))
        rows.append({
            "ny_date": fd, "year": fd.year, "dec_ms": dec_ms, "exit_ms": fl.exit_ms, "n_nights": nng,
            "fut_0x": fl.net, "cfd_mkp": fl.net - fm, "cfd_real": fl.net - fr,
            "real_feehi": (fl_hi.net - fr) if fl_hi.filled else fl.net - fr,
            "real_lat2s": (fl_l2.net - fr) if fl_l2.filled else fl.net - fr,
            "real_lat5s": (fl_l5.net - fr) if fl_l5.filled else fl.net - fr,
        })

    # Non-CPI control days via M1 XAUUSD (fast exact check)
    ts_m, bo_m, ao_m = _load_m1_sym("XAUUSD", datetime.date(2014, 12, 20), end_date)
    dates_15 = _nyse_dates(datetime.date(2015, 1, 1), end_date)
    comm_rt = 2.0 * commission_1way("XAUUSD")
    ev_bp, ct_bp = [], []
    for k in range(1, len(dates_15)):
        fd, dp = dates_15[k], dates_15[k - 1]
        if end_date > DEV_END and fd.year < 2020:
            continue
        t_in, t_ex = ny_ms(dp, 15, 55), ny_ms(fd, 8, 25)
        ii, ie = int(np.searchsorted(ts_m, t_in, "left")), int(np.searchsorted(ts_m, t_ex, "left"))
        if ii >= len(ts_m) or ie >= len(ts_m) or ie <= ii or (int(ts_m[ii]) - t_in) > 14_400_000 or (int(ts_m[ie]) - t_ex) > 3_600_000:
            continue
        r0 = ((float(bo_m[ie]) - float(ao_m[ii])) / float(ao_m[ii]) - comm_rt) * 1e4
        (ev_bp if fd in cpi_set else ct_bp).append(r0)
    ea, ca = np.array(ev_bp), np.array(ct_bp)
    pv = float(ttest_ind(ea, ca, equal_var=False, alternative="greater").pvalue) if len(ea) >= 5 and len(ca) >= 20 else math.nan
    return pl.DataFrame(rows), {
        "n_events_sched": ev.height,
        "ctrl_diag": {"n_ev": len(ea), "ev_bp0": _clean_num(np.mean(ea)), "ctrl_bp0": _clean_num(np.mean(ca)), "diff_bp": _clean_num(np.mean(ea) - np.mean(ca)), "p_vs_ctrl": _clean_num(pv)},
    }


def _build_b4_benchmarks(end_date: datetime.date, dates_oos: np.ndarray) -> dict[str, float | None]:
    """Always-Long / Always-Short cfd_real Sharpes on portfolio's asset classes over OOS 2020-2024."""
    syms = (*EU_EQ3, "XAUUSD", "BTCUSD", "EURUSD", "USDJPY")
    cache_p = ROOT / "data" / "derived" / "b4_bench_2017_2024.parquet"
    panel = build_continuous_daily_panel(syms, datetime.date(2017, 1, 1), end_date, root=ROOT, cache_path=cache_p)
    out = {}
    for label, s_list, side in [
        ("EU_EQ3_LONG", EU_EQ3, 1.0),
        ("EU_EQ3_SHORT", EU_EQ3, -1.0),
        ("XAUUSD_LONG", ("XAUUSD",), 1.0),
        ("BTCUSD_LONG", ("BTCUSD",), 1.0),
        ("FX2_LONG_USD", ("EURUSD", "USDJPY"), 0.0),  # handled specially below
    ]:
        acc = np.zeros(len(dates_oos), dtype=np.float64)
        for s in s_list:
            sub = panel.filter(pl.col("symbol") == s).sort("ny_date")
            sgs = sub["sigma_eff"].to_numpy()
            sd = (-1.0 if s == "EURUSD" else 1.0) if label == "FX2_LONG_USD" else side
            res = simulate_continuous_asset(
                np.where(np.isfinite(sgs), sd, np.nan), sgs, sub["exec_mid"].to_numpy(),
                sub["hspr_buy"].to_numpy(), sub["hspr_sell"].to_numpy(), sub["tradable"].to_numpy(),
                sub["n_nights"].to_numpy(), sub["y3m"].to_numpy(), s, target_vol_ann=0.10, buffer_delta=0.10,
            )
            acc += _align_to_grid(np.array(sub["ny_date"].to_list()), res["pnl_cfd_real"], dates_oos) / math.sqrt(len(s_list))
        out[label] = _clean_num(_sharpe(acc))
    return out


def _run_all(end_date: datetime.date, do_record: bool = False) -> None:
    t0 = time.time()
    is_dev = end_date <= DEV_END
    print("=" * 104)
    print(f"{'VERIFY DEV (<=2019)' if is_dev else 'OOS 2020-2024 TRIALS (T00015-T00018)'}  |  end_date={end_date}  |  holdout=2025+ SEALED")
    print("=" * 104)

    dates_grid = _nyse_dates(datetime.date(2017, 1, 1), end_date)
    dates_15 = _nyse_dates(datetime.date(2015, 1, 1), end_date)
    dates_19_end = _nyse_dates(datetime.date(2019, 1, 1), end_date)
    m_1719 = np.array([d.year in DEV_EVAL_YRS for d in dates_grid])
    m_2024 = np.array([d.year in OOS_YRS for d in dates_grid])
    m_15_dev = np.array([d <= DEV_END for d in dates_15])
    m_15_oos = np.array([d.year in OOS_YRS for d in dates_15])
    m_19_warm = np.array([d.year == 2019 for d in dates_19_end])
    m_2024_f19 = np.array([d.year in OOS_YRS for d in dates_19_end])

    # Build all 6 sleeves
    print("[1] Building PRE_ECB_24H_EU_EQ3 (M1 exact)...", flush=True)
    ecb_df, ecb_meta = _build_pre_ecb_m1(end_date)
    ecb_15 = {reg: np.zeros(len(dates_15)) for reg in REGIMES}
    ecb_feehi_15 = np.zeros(len(dates_15))
    ecb_sym_15 = {s: {reg: np.zeros(len(dates_15)) for reg in REGIMES} for s in EU_EQ3}
    d15_i = {d: i for i, d in enumerate(dates_15)}
    for r in ecb_df.iter_rows(named=True):
        i = d15_i.get(r["ny_date"])
        if i is None:
            continue
        s = r["symbol"]
        for reg in REGIMES:
            ecb_15[reg][i] += float(r[reg]) / 3.0
            ecb_sym_15[s][reg][i] += float(r[reg])
        ecb_feehi_15[i] += float(r["real_feehi"]) / 3.0
    ecb_d = {reg: _align_to_grid(dates_15, ecb_15[reg], dates_grid) for reg in REGIMES}

    print("[2] Building PRE_CPI_XAUUSD (100% real ticks)...", flush=True)
    cpi_df, cpi_meta = _build_pre_cpi_xau_ticks(end_date)
    cpi_15 = {reg: np.zeros(len(dates_15)) for reg in REGIMES}
    cpi_sens_15 = {k: np.zeros(len(dates_15)) for k in ("real_feehi", "real_lat2s", "real_lat5s")}
    for r in cpi_df.iter_rows(named=True):
        i = d15_i.get(r["ny_date"])
        if i is None:
            continue
        for reg in REGIMES:
            cpi_15[reg][i] += float(r[reg])
        for sk in cpi_sens_15:
            cpi_sens_15[sk][i] += float(r[sk])
    cpi_d = {reg: _align_to_grid(dates_15, cpi_15[reg], dates_grid) for reg in REGIMES}

    print("[3] Building PORT4 sleeves (FX2, Gotobi, PF_CORE3, BTC_T4_BRK)...", flush=True)
    btc = _build_btc_sleeve(end_date)
    btc_d = {reg: _align_to_grid(btc["dates"], btc["res"][0.10][f"pnl_{reg}"], dates_grid) for reg in REGIMES}
    pf_df, _ = _build_pre_fomc_ticks(datetime.date(2015, 1, 1), end_date)
    pf_15 = {reg: np.zeros(len(dates_15)) for reg in REGIMES}
    for r in pf_df.iter_rows(named=True):
        i = d15_i.get(r["ny_date"])
        if i is not None:
            for reg in REGIMES:
                pf_15[reg][i] += float(r[reg]) / 3.0
    pf_d = {reg: _align_to_grid(dates_15, pf_15[reg], dates_grid) for reg in REGIMES}
    fx2 = _build_fx2_mlp_sw(end_date, dates_grid)
    got = _load_gotobi(end_date, dates_grid)

    # ── DEV VERIFICATION ────────────────────────────────────────────────────────
    print("\n" + "-" * 104)
    print("DEV VERIFICATION (2015-2019 / 2017-2019)")
    print("-" * 104)
    print(f"  PRE_ECB_EU_EQ3  (15-19) : 0x={_sharpe(ecb_15['fut_0x'][m_15_dev]):+.3f} | mkp={_sharpe(ecb_15['cfd_mkp'][m_15_dev]):+.3f} | real={_sharpe(ecb_15['cfd_real'][m_15_dev]):+.3f}")
    print(f"  PRE_CPI_XAUUSD  (15-19) : 0x={_sharpe(cpi_15['fut_0x'][m_15_dev]):+.3f} | mkp={_sharpe(cpi_15['cfd_mkp'][m_15_dev]):+.3f} | real={_sharpe(cpi_15['cfd_real'][m_15_dev]):+.3f}")
    p4_17, _ = _inv_vol_with_weights([fx2["daily"]["cfd_real"][m_1719], got["daily"]["cfd_real"][m_1719], pf_d["cfd_real"][m_1719], btc_d["cfd_real"][m_1719]], ["FX2", "Got", "PF", "BTC"])
    p5_17, _ = _inv_vol_with_weights([fx2["daily"]["cfd_real"][m_1719], got["daily"]["cfd_real"][m_1719], pf_d["cfd_real"][m_1719], btc_d["cfd_real"][m_1719], ecb_d["cfd_real"][m_1719]], ["FX2", "Got", "PF", "BTC", "ECB"])
    p6_17, _ = _inv_vol_with_weights([fx2["daily"]["cfd_real"][m_1719], got["daily"]["cfd_real"][m_1719], pf_d["cfd_real"][m_1719], btc_d["cfd_real"][m_1719], ecb_d["cfd_real"][m_1719], cpi_d["cfd_real"][m_1719]], ["FX2", "Got", "PF", "BTC", "ECB", "CPI"])
    print(f"  PORT4 InvVol120d (17-19): real={_sharpe(p4_17):+.3f}")
    print(f"  PORT5 InvVol120d (17-19): real={_sharpe(p5_17):+.3f}")
    print(f"  PORT6 InvVol120d (17-19): real={_sharpe(p6_17):+.3f}")
    if is_dev:
        print(f"\n[VERIFY DONE] elapsed={time.time()-t0:.1f}s")
        return

    # ── OFFICIAL OOS 2020-2024 RESULTS ──────────────────────────────────────────
    print("\n" + "=" * 104)
    print("OFFICIAL OOS 2020-2024 RESULTS (ZERO TUNING, DEFAULT COST = cfd_real)")
    print("=" * 104)

    # T00015: PRE_ECB_24H_EU_EQ3
    ecb_oos = {reg: _summarize_daily(ecb_15[reg][m_15_oos], dates_15[m_15_oos], OOS_YRS) for reg in REGIMES}
    ecb_10y = {reg: _clean_num(_sharpe(ecb_15[reg])) for reg in REGIMES}
    ecb_sym_oos = {}
    for s in EU_EQ3:
        sdf = ecb_df.filter((pl.col("symbol") == s) & (pl.col("year") >= 2020))
        ecb_sym_oos[s] = {
            "n_trades": sdf.height,
            "mean_bp_0x": _clean_num(sdf["fut_0x"].mean() * 1e4),
            "mean_bp_real": _clean_num(sdf["cfd_real"].mean() * 1e4),
            "sh_0x": _clean_num(_sharpe(ecb_sym_15[s]["fut_0x"][m_15_oos])),
            "sh_real": _clean_num(_sharpe(ecb_sym_15[s]["cfd_real"][m_15_oos])),
            "sh_by_year_real": _yr_sharpes(dates_15[m_15_oos], ecb_sym_15[s]["cfd_real"][m_15_oos], OOS_YRS),
        }
    ecb_gate = bool(ecb_oos["cfd_real"]["sharpe"] is not None and ecb_oos["cfd_real"]["sharpe"] > 2.0)
    print(f"\n[T00015] F1a_PRE_ECB_24H_EU_EQ3_L (OOS 2020-2024, M1 exact):")
    print(f"  sh(0x/mkp/real) = {ecb_oos['fut_0x']['sharpe']:+.3f} / {ecb_oos['cfd_mkp']['sharpe']:+.3f} / {ecb_oos['cfd_real']['sharpe']:+.3f}  (gate>2.0: {ecb_gate})")
    print(f"  nT3_real={ecb_oos['cfd_real']['noTop3']:+.3f}, p_real={ecb_oos['cfd_real']['p_sign']:.4f}, fee_hi={_sharpe(ecb_feehi_15[m_15_oos]):+.3f}, yr={ecb_oos['cfd_real']['sh_by_year']}")
    for s in EU_EQ3:
        st = ecb_sym_oos[s]; cd = ecb_meta["ctrl_diag"][s]
        print(f"    {s:10s} n={st['n_trades']:2d} bp(0/r)={st['mean_bp_0x']:+.2f}/{st['mean_bp_real']:+.2f} sh(0/r)={st['sh_0x']:+.2f}/{st['sh_real']:+.2f} | ctrl_diff={cd['diff_bp']:+.2f}bp (p={cd['p_vs_ctrl']:.4f})")
    print(f"  Full 10Y (0x/mkp/real): {ecb_10y['fut_0x']:+.3f} / {ecb_10y['cfd_mkp']:+.3f} / {ecb_10y['cfd_real']:+.3f}")

    # T00016: PRE_CPI_XAUUSD
    cpi_oos = {reg: _summarize_daily(cpi_15[reg][m_15_oos], dates_15[m_15_oos], OOS_YRS) for reg in REGIMES}
    cpi_10y = {reg: _clean_num(_sharpe(cpi_15[reg])) for reg in REGIMES}
    cdf_o = cpi_df.filter(pl.col("year") >= 2020)
    cpi_gate = bool(cpi_oos["cfd_real"]["sharpe"] is not None and cpi_oos["cfd_real"]["sharpe"] > 2.0)
    print(f"\n[T00016] F1c_PRE_CPI_XAUUSD_L (OOS 2020-2024, 100% real ticks, n={cdf_o.height}):")
    print(f"  bp(0/r)={cdf_o['fut_0x'].mean()*1e4:+.2f}/{cdf_o['cfd_real'].mean()*1e4:+.2f} | sh(0x/mkp/real) = {cpi_oos['fut_0x']['sharpe']:+.3f} / {cpi_oos['cfd_mkp']['sharpe']:+.3f} / {cpi_oos['cfd_real']['sharpe']:+.3f}  (gate>2.0: {cpi_gate})")
    print(f"  nT3_real={cpi_oos['cfd_real']['noTop3']:+.3f}, p_real={cpi_oos['cfd_real']['p_sign']:.4f}, yr={cpi_oos['cfd_real']['sh_by_year']}")
    print(f"  sens(feehi/lat2s/lat5s)={_sharpe(cpi_sens_15['real_feehi'][m_15_oos]):+.3f} / {_sharpe(cpi_sens_15['real_lat2s'][m_15_oos]):+.3f} / {_sharpe(cpi_sens_15['real_lat5s'][m_15_oos]):+.3f}")
    print(f"  ctrl_diag={cpi_meta['ctrl_diag']}")
    print(f"  Full 10Y (0x/mkp/real): {cpi_10y['fut_0x']:+.3f} / {cpi_10y['cfd_mkp']:+.3f} / {cpi_10y['cfd_real']:+.3f}")

    # Portfolio evaluator with full weight & risk contribution audit
    b4_cache: dict[str, float | None] | None = None

    def _eval_port(names: list[str], sl_maps: list[dict[str, np.ndarray]]) -> tuple[dict, dict]:
        nonlocal b4_cache
        port_oos, port_8y, wt_audit = {}, {}, {}
        iv_real_oos_arr = None
        for reg in REGIMES:
            lst_19 = [_align_to_grid(dates_grid, sm[reg], dates_19_end) for sm in sl_maps]
            lst_17 = [sm[reg] for sm in sl_maps]
            iv_full, winfo = _inv_vol_with_weights(lst_19, names, 120)
            iv_oos = iv_full[m_2024_f19]
            ew_oos = _ew_2019_scaled(lst_19, m_19_warm)[m_2024_f19]
            iv_8y, _ = _inv_vol_with_weights(lst_17, names, 120)
            ew_8y = _ew_2019_scaled(lst_17, m_1719)
            port_oos[f"InvVol120d_{reg}"] = _summarize_daily(iv_oos, dates_grid[m_2024], OOS_YRS)
            port_oos[f"EW_{reg}"] = _summarize_daily(ew_oos, dates_grid[m_2024], OOS_YRS)
            port_8y[f"InvVol120d_{reg}"] = _clean_num(_sharpe(iv_8y))
            port_8y[f"EW_{reg}"] = _clean_num(_sharpe(ew_8y))
            if reg == "cfd_real":
                iv_real_oos_arr = iv_oos
                wo = winfo["w_hist"][m_2024_f19]
                mat_o = np.vstack([x[m_2024_f19] for x in lst_19])  # (K, T)
                contrib = wo.T * mat_o  # (K, T)
                tot_var = float(np.var(iv_oos, ddof=1))
                wt_audit = {
                    names[i]: {
                        "mean_weight": _clean_num(np.mean(wo[:, i])),
                        "max_weight": _clean_num(np.max(wo[:, i])),
                        "risk_contrib_pct": _clean_num(np.cov(contrib[i], iv_oos)[0, 1] / max(tot_var, 1e-18) * 100.0),
                        "pnl_share_pct": _clean_num(np.sum(contrib[i]) / max(abs(np.sum(iv_oos)), 1e-12) * 100.0),
                    }
                    for i in range(len(names))
                }
        # 3-seed dispersion
        iv_c3, ew_c3 = [], []
        for cb_d in fx2["c3_daily"]:
            lst_c = [_align_to_grid(dates_grid, cb_d["cfd_real"], dates_19_end)] + [
                _align_to_grid(dates_grid, sm["cfd_real"], dates_19_end) for sm in sl_maps[1:]
            ]
            iv_c, _ = _inv_vol_with_weights(lst_c, names, 120)
            iv_c3.append(_sharpe(iv_c[m_2024_f19]))
            ew_c3.append(_sharpe(_ew_2019_scaled(lst_c, m_19_warm)[m_2024_f19]))
        corr = _corr_matrix(names, [sm["cfd_real"][m_2024] for sm in sl_maps])
        sh_iv = port_oos["InvVol120d_cfd_real"]["sharpe"]
        sh_ew = port_oos["EW_cfd_real"]["sharpe"]
        gate_iv = bool(sh_iv is not None and sh_iv > 2.0)
        gate_ew = bool(sh_ew is not None and sh_ew > 2.0)
        gate_any = gate_iv or gate_ew
        baselines = {}
        if gate_any and iv_real_oos_arr is not None:
            if b4_cache is None:
                b4_cache = _build_b4_benchmarks(end_date, dates_grid[m_2024])
            baselines = {
                "b0_sign_perm_p_10k_invvol": _clean_num(_p_sign_perm(iv_real_oos_arr, n_perm=10000, seed=0)),
                "b0_block5_sign_perm_p_10k_invvol": _clean_num(_block5_sign_perm_p(iv_real_oos_arr, n_perm=10000, seed=123)),
                "b4_always_long_short_real": b4_cache,
                "invvol_weight_audit": wt_audit,
            }
        return {
            "portfolio_oos": port_oos,
            "portfolio_8y": port_8y,
            "invvol_weight_audit": wt_audit,
            "corr_real_oos": corr,
            "seed_dispersion": {
                "InvVol120d_real_3seed_range": [_clean_num(min(iv_c3)), _clean_num(max(iv_c3))],
                "EW_real_3seed_range": [_clean_num(min(ew_c3)), _clean_num(max(ew_c3))],
            },
            "gate_pass": gate_any,
            "gate_pass_invvol": gate_iv,
            "gate_pass_ew": gate_ew,
        }, baselines

    # T00017: PORT5 = PORT4 + PRE_ECB
    p5_names = ["FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "BTCUSD_T4_BRK_d10", "PRE_ECB_EU_EQ3"]
    p5_res, p5_base = _eval_port(p5_names, [fx2["daily"], got["daily"], pf_d, btc_d, ecb_d])
    print(f"\n[T00017] PORT5 = PORT4 + PRE_ECB_EU_EQ3 (OOS 2020-2024):")
    print(f"  InvVol120d(0x/mkp/real): {p5_res['portfolio_oos']['InvVol120d_fut_0x']['sharpe']:+.3f} / {p5_res['portfolio_oos']['InvVol120d_cfd_mkp']['sharpe']:+.3f} / {p5_res['portfolio_oos']['InvVol120d_cfd_real']['sharpe']:+.3f} (gate={p5_res['gate_pass_invvol']})")
    print(f"    nT3={p5_res['portfolio_oos']['InvVol120d_cfd_real']['noTop3']:+.3f}, p={p5_res['portfolio_oos']['InvVol120d_cfd_real']['p_sign']:.4f}, yr={p5_res['portfolio_oos']['InvVol120d_cfd_real']['sh_by_year']}")
    print(f"  EW(0x/mkp/real)        : {p5_res['portfolio_oos']['EW_fut_0x']['sharpe']:+.3f} / {p5_res['portfolio_oos']['EW_cfd_mkp']['sharpe']:+.3f} / {p5_res['portfolio_oos']['EW_cfd_real']['sharpe']:+.3f} (gate={p5_res['gate_pass_ew']})")
    print(f"  3-seed InvVol/EW range : {p5_res['seed_dispersion']['InvVol120d_real_3seed_range']} / {p5_res['seed_dispersion']['EW_real_3seed_range']}")
    print(f"  8Y (17-24) InvVol/EW   : {p5_res['portfolio_8y']['InvVol120d_cfd_real']:+.3f} / {p5_res['portfolio_8y']['EW_cfd_real']:+.3f}")

    # T00018: PORT6 = PORT4 + PRE_ECB + PRE_CPI_XAU
    p6_names = [*p5_names, "PRE_CPI_XAUUSD"]
    p6_res, p6_base = _eval_port(p6_names, [fx2["daily"], got["daily"], pf_d, btc_d, ecb_d, cpi_d])
    print(f"\n[T00018] PORT6 = PORT4 + PRE_ECB_EU_EQ3 + PRE_CPI_XAUUSD (OOS 2020-2024):")
    print(f"  InvVol120d(0x/mkp/real): {p6_res['portfolio_oos']['InvVol120d_fut_0x']['sharpe']:+.3f} / {p6_res['portfolio_oos']['InvVol120d_cfd_mkp']['sharpe']:+.3f} / {p6_res['portfolio_oos']['InvVol120d_cfd_real']['sharpe']:+.3f} (gate={p6_res['gate_pass_invvol']})")
    print(f"    nT3={p6_res['portfolio_oos']['InvVol120d_cfd_real']['noTop3']:+.3f}, p={p6_res['portfolio_oos']['InvVol120d_cfd_real']['p_sign']:.4f}, yr={p6_res['portfolio_oos']['InvVol120d_cfd_real']['sh_by_year']}")
    print(f"  EW(0x/mkp/real)        : {p6_res['portfolio_oos']['EW_fut_0x']['sharpe']:+.3f} / {p6_res['portfolio_oos']['EW_cfd_mkp']['sharpe']:+.3f} / {p6_res['portfolio_oos']['EW_cfd_real']['sharpe']:+.3f} (gate={p6_res['gate_pass_ew']})")
    print(f"  3-seed InvVol/EW range : {p6_res['seed_dispersion']['InvVol120d_real_3seed_range']} / {p6_res['seed_dispersion']['EW_real_3seed_range']}")
    print(f"  8Y (17-24) InvVol/EW   : {p6_res['portfolio_8y']['InvVol120d_cfd_real']:+.3f} / {p6_res['portfolio_8y']['EW_cfd_real']:+.3f}")
    print("  PORT6 InvVol120d weight/risk audit:")
    for nm, st in p6_res["invvol_weight_audit"].items():
        print(f"    {nm:20s}: mean_w={st['mean_weight']:.3f}, max_w={st['max_weight']:.3f}, risk_c={st['risk_contrib_pct']:.1f}%, pnl_c={st['pnl_share_pct']:.1f}%")
    if p6_base:
        print(f"  B0/B4 baselines: b0_1d={p6_base['b0_sign_perm_p_10k_invvol']}, b0_blk5={p6_base['b0_block5_sign_perm_p_10k_invvol']}, b4={p6_base['b4_always_long_short_real']}")

    if do_record:
        t15 = record(
            family="PRE_ECB_24H",
            config={
                "candidate": "F1a_PRE_ECB_24H_EU_EQ3_L",
                "symbols": list(EU_EQ3),
                "window": "prev_nyse_day 15:55 NY -> ecb_ts - 5m (respects 2022-07 13:45->14:15 CET shift)",
                "simulator": "exact M1 bid/ask (buy@ask_open, sell@bid_open)",
                "costs": {"default_regime": "cfd_real", "commission_per_m": 37.5},
                "oos_window": "2020-01-01..2024-12-31", "search_space_size": 1,
            },
            folds={"oos_2020_2024": ecb_oos, "by_symbol_oos": ecb_sym_oos, "full_10y_sh": ecb_10y, "ctrl_diag_oos": ecb_meta["ctrl_diag"], "fee_hi_real_sh": _clean_num(_sharpe(ecb_feehi_15[m_15_oos])), "gate_pass": ecb_gate},
            baselines={}, seeds=[], note=f"OOS 2020-2024 F1a_PRE_ECB_24H_EU_EQ3_L (0 ML, M1 exact). gate_pass={ecb_gate}",
        )
        t16 = record(
            family="PRE_CPI_XAU",
            config={
                "candidate": "F1c_PRE_CPI_XAUUSD_L",
                "symbol": "XAUUSD",
                "window": "prev_nyse_day 15:55 NY -> cpi_ts - 5m (08:25 NY)",
                "simulator": "goldenforest.fill.simulate (100% real ticks, latency=1000ms)",
                "costs": {"default_regime": "cfd_real", "commission_per_m": 37.5},
                "oos_window": "2020-01-01..2024-12-31", "search_space_size": 1,
            },
            folds={
                "oos_2020_2024": cpi_oos, "full_10y_sh": cpi_10y, "ctrl_diag_oos": cpi_meta["ctrl_diag"],
                "sensitivity": {"fee_hi_real_sh": _clean_num(_sharpe(cpi_sens_15["real_feehi"][m_15_oos])), "lat2s_real_sh": _clean_num(_sharpe(cpi_sens_15["real_lat2s"][m_15_oos])), "lat5s_real_sh": _clean_num(_sharpe(cpi_sens_15["real_lat5s"][m_15_oos]))},
                "gate_pass": cpi_gate,
            },
            baselines={}, seeds=[], note=f"OOS 2020-2024 F1c_PRE_CPI_XAUUSD_L (0 ML, 100% real ticks). gate_pass={cpi_gate}",
        )
        t17 = record(
            family="PORT5_MULTI_ASSET",
            config={"candidate": "PORT5_INT1_FOMC_BTC_ECB", "sleeves": p5_names, "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW", "oos_window": "2020-01-01..2024-12-31", "search_space_size": 1},
            folds=p5_res, baselines=p5_base, seeds=SEEDS_MLP, note=f"OOS 2020-2024 PORT5 (PORT4 + PRE_ECB_EU_EQ3). gate_pass={p5_res['gate_pass']}",
        )
        t18 = record(
            family="PORT6_MULTI_ASSET",
            config={"candidate": "PORT6_INT1_FOMC_BTC_ECB_CPI", "sleeves": p6_names, "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW", "oos_window": "2020-01-01..2024-12-31", "search_space_size": 1},
            folds=p6_res, baselines=p6_base, seeds=SEEDS_MLP, note=f"OOS 2020-2024 PORT6 (PORT4 + PRE_ECB + PRE_CPI_XAU). gate_pass={p6_res['gate_pass']}",
        )
        print(f"\n[RECORDED] {t15}, {t16}, {t17}, {t18} -> research/trials.jsonl (dirty=False)")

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
