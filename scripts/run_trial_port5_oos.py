#!/usr/bin/env python3
"""
Logged OOS 2020-2024 Trial Runner for the 4 frozen 100%-real-tick 5-sleeve portfolios (T00003-T00006),
strictly implementing `research/PLAN.md` §4 & §5.1-§5.4.

ZERO reads of holdout 2025+ (`is_holdout_month`, `exploration_end_ms()`).
Long (side=+1) and Short (side=-1) are ALWAYS simulated separately via `goldenforest.fill.simulate`.
Every trade in the 3 zero-swap sleeves (`N4_POST_GOTOBI_S`, `M2a_ECB_STMT_EU_30M_CONT`, `M2b_NFP_EU_30M_FADE`)
explicitly asserts `rollovers(entry_ms, exit_ms) == 0`.

Frozen candidates (5 orthogonal real-tick sleeves, expanding quarterly purged WF, 2019 warm-up, 5 seeds for MLP_RG):
  T00003 CLEAN_5_BASE    : S1(MLP_RG, R0)   + S2(RankIC, R0)    + N4_POST + M2a_ECB30 + M2b_NFP30
  T00004 CLEAN_5_PLS1    : S1(MLP_RG, R0)   + S2(PLS_1,  R0)    + N4_POST + M2a_ECB30 + M2b_NFP30
  T00005 CLEAN_5_SWAP_TB : S1(MLP_RG, SW)   + S2(RankIC, TB2010)+ N4_POST + M2a_ECB30 + M2b_NFP30
  T00006 CLEAN_5_TANH    : S1(MLP_RG, TANH) + S2(RankIC, R0)    + N4_POST + M2a_ECB30 + M2b_NFP30

Modes:
  --verify-2015-2019   Reads ONLY <= 2019; checks parity vs cached 2015-2019 parquets & reproduces 2017-2019 Sharpes.
  --run-oos [--record] Builds/loads 2015-2024 caches (<= 2024-12-31), runs OOS 2020-2024, prints full diagnostics,
                       runs B0-B4 baselines ONLY if a trial passes Sharpe > 2.0 (at default costs, swap=1x),
                       and appends T00003-T00006 to research/trials.jsonl when --record is passed.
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
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_TAB_COLS,
    MACRO_EV_COLS,
    MACRO_TYPE_COLS,
    TICK_SIZE,
    _comm_per_m,
    _next_valid_day,
    _swap_cost_frac,
    attach_multiday_real_tick_labels,
    build_daily_panel,
    build_macro_multiday_dataset,
)
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402
from goldenforest.stats import stationary_bootstrap_ci  # noqa: E402
from goldenforest.trials import record  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
SEEDS_MLP = [0, 1, 2, 3, 4]
DEV_YEARS = (2015, 2016, 2017, 2018, 2019)
OOS_YEARS = (2020, 2021, 2022, 2023, 2024)
S1_FEATS = list(DAILY_TAB_COLS)
S2_FEATS = [*DAILY_TAB_COLS, *MACRO_EV_COLS, *MACRO_TYPE_COLS]
TANH_FIXED_SCALE = 0.55  # fixed constant (approx 2017-2019 mean active tanh weight), zero OOS lookahead


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _clean_num(x) -> float | None:
    if x is None:
        return None
    v = float(x)
    return v if np.isfinite(v) else None


def _clean_list(xs) -> list[float | None]:
    return [_clean_num(v) for v in xs]


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _valid_days(start: datetime.date, end: datetime.date, mkt: str = "fx") -> list[datetime.date]:
    out, d = [], start
    while d <= end:
        if not skip_day(d, mkt):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _daily_series(days_all: list[str], trade_days: np.ndarray, trade_r: np.ndarray) -> np.ndarray:
    if len(trade_r) == 0:
        return np.zeros(len(days_all), dtype=np.float64)
    s = pd.Series(trade_r).groupby(trade_days).sum()
    return np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)


def _sharpe(v: np.ndarray) -> float:
    if len(v) < 20:
        return math.nan
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _no_top3(v: np.ndarray) -> float:
    if len(v) < 25:
        return math.nan
    return _sharpe(np.delete(v, np.argsort(v)[-3:]))


def _max_dd(v: np.ndarray) -> float:
    if len(v) == 0:
        return math.nan
    eq = np.cumsum(v)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float(np.min(eq - peak))


def _p_sign_perm(dv: np.ndarray, n_perm: int = 2000, seed: int = 123) -> float:
    nz = dv[dv != 0.0]
    if len(nz) < 10:
        return 1.0
    obs = float(nz.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _block_shuffle_p_emp(dv_mat: np.ndarray, weights: np.ndarray, n_shuf: int = 200, block: int = 5, seed: int = 77) -> tuple[float, float, float]:
    T, K = dv_mat.shape
    obs_sh = _sharpe(dv_mat @ weights)
    if not np.isfinite(obs_sh):
        return 1.0, math.nan, math.nan
    rng = np.random.default_rng(seed)
    n_blk = (T + block - 1) // block
    nulls = np.empty(n_shuf, dtype=np.float64)
    for b in range(n_shuf):
        flips = rng.choice(np.array([-1.0, 1.0]), size=(n_blk, K))
        rep = np.repeat(flips, block, axis=0)[:T, :]
        nulls[b] = _sharpe((dv_mat * rep) @ weights)
    return float((np.sum(nulls >= obs_sh) + 1) / (n_shuf + 1)), float(np.nanmean(nulls)), float(np.nanmax(nulls))


def _y3m_lookup(max_ms: int) -> tuple[np.ndarray, np.ndarray]:
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").sort("available_ms").filter(
        pl.col("available_ms") <= max_ms
    )
    return tr["available_ms"].to_numpy().astype(np.int64), tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)


def _get_y3m(tav: np.ndarray, ty3: np.ndarray, dec_ms: int) -> float:
    i = int(np.searchsorted(tav, dec_ms, "right")) - 1
    return float(ty3[i]) if i >= 0 else 1.0


def _load_ticks_sym_ym(sym: str, ym: str, max_ms: int, spill_days: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if is_holdout_month(ym):
        raise PermissionError(f"holdout month {ym}")
    lim = min(exploration_end_ms(), max_ms)
    p = ROOT / "data" / "dukascopy" / sym / f"{ym}.parquet"
    if not p.exists():
        return None
    dfs = [pl.read_parquet(p, columns=["ts_ms", "bid", "ask"])]
    if spill_days > 0:
        y, m = int(ym[:4]), int(ym[5:7])
        nxt = f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"
        if not is_holdout_month(nxt):
            pn = ROOT / "data" / "dukascopy" / sym / f"{nxt}.parquet"
            if pn.exists():
                end_n = _utc_ms(int(nxt[:4]), int(nxt[5:7]), min(28, 1 + spill_days))
                tn = pl.read_parquet(pn, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= end_n)
                if tn.height > 0:
                    dfs.append(tn)
    tk = pl.concat(dfs).filter(pl.col("ts_ms") <= lim).sort("ts_ms")
    if tk.height == 0:
        return None
    return (
        tk["ts_ms"].to_numpy().astype(np.int64),
        tk["bid"].to_numpy().astype(np.float64),
        tk["ask"].to_numpy().astype(np.float64),
    )


def _mid_at_or_before(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray, t_ms: int, max_stale_ms: int = 1_800_000) -> float | None:
    i = int(np.searchsorted(ts, t_ms, "right")) - 1
    if i < 0 or (t_ms - int(ts[i])) > max_stale_ms:
        return None
    m = 0.5 * (float(bid[i]) + float(ask[i]))
    return m if (np.isfinite(m) and m > 0) else None


def _is_gotobi_jst(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.day in (5, 10, 15, 20, 25, 30):
        return True
    if d.weekday() == 4:
        for off in (1, 2):
            if (d + datetime.timedelta(days=off)).day in (5, 10, 15, 20, 25, 30):
                return True
    return False


# ---------------------------------------------------------------------------
# Dataset Builders (strictly <= exploration_end_ms())
# ---------------------------------------------------------------------------
def _attach_s1_causal_swap(df: pl.DataFrame, max_ms: int) -> pl.DataFrame:
    tav, ty3 = _y3m_lookup(max_ms)
    syms = df["symbol"].to_list()
    dates = df["ny_date"].to_list()
    decs = df["dec_ms"].to_numpy().astype(np.int64)
    s1s = df["sigma_1d"].to_numpy().astype(np.float64)
    sw_l = np.full(len(decs), 0.0, dtype=np.float64)
    sw_s = np.full(len(decs), 0.0, dtype=np.float64)
    for i in range(len(decs)):
        d0 = dates[i]
        cur = d0
        for _ in range(2):
            cur = _next_valid_day(cur, "fx")
        sched_ex = ny_ms(cur, 15, 55)
        ng = rollovers(int(decs[i]), sched_ex)
        y3m = _get_y3m(tav, ty3, int(decs[i]))
        R = float(s1s[i]) * math.sqrt(2.0)
        if np.isfinite(R) and R > 0:
            sw_l[i] = _swap_cost_frac(syms[i], 1, ng, y3m, 1.0) / R
            sw_s[i] = _swap_cost_frac(syms[i], -1, ng, y3m, 1.0) / R
    return df.with_columns(
        pl.Series("sw_l_R_causal", sw_l),
        pl.Series("sw_s_R_causal", sw_s),
    )


def _attach_s2_tb2010(df: pl.DataFrame, max_ms: int) -> pl.DataFrame:
    """Attach exact real-tick TP=2.0R / SL=1.0R labels (separate side=+1/-1, swap 0x/1x/2x) to S2."""
    tav, ty3 = _y3m_lookup(max_ms)
    work = df.with_columns(pl.from_epoch("dec_ms", time_unit="ms").dt.strftime("%Y-%m").alias("_ym")).with_row_index("_rid")
    n = work.height
    cols = ("tb2010_al_noswap", "tb2010_fade_noswap", "tb2010_al_cfd", "tb2010_fade_cfd", "tb2010_al_cfd2", "tb2010_fade_cfd2")
    out = {c: np.full(n, np.nan, dtype=np.float64) for c in cols}
    for (sym, ym), grp in work.group_by(["symbol", "_ym"], maintain_order=False):
        tk = _load_ticks_sym_ym(sym, ym, max_ms, spill_days=8)
        if tk is None:
            continue
        ts, bid, ask = tk
        costs = Costs(tick=TICK_SIZE[sym], commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)
        rids = grp["_rid"].to_numpy()
        dms = grp["dec_ms"].to_numpy().astype(np.int64)
        ems = grp["exit_ms_H1d"].to_numpy().astype(np.int64)
        s1s = grp["sigma_1d"].to_numpy().astype(np.float64)
        trigs = grp["side_trig"].to_numpy().astype(np.int8)
        for k in range(len(rids)):
            rid, dec, ex, R, trig = int(rids[k]), int(dms[k]), int(ems[k]), float(s1s[k]), int(trigs[k])
            if not (np.isfinite(R) and R > 0 and ex > dec):
                continue
            y3m = _get_y3m(tav, ty3, dec)
            i0 = int(np.searchsorted(ts, dec, "left"))
            i1 = int(np.searchsorted(ts, ex + 600_000, "right"))
            if i1 <= i0:
                continue
            ir = int(np.searchsorted(ts, dec, "right")) - 1
            if ir < 0:
                continue
            e_ref = 0.5 * (float(bid[ir]) + float(ask[ir]))
            if not (np.isfinite(e_ref) and e_ref > 0):
                continue
            res = {}
            for sd in (1, -1):
                o = Order(side=sd, decision_ms=dec, exit_ms=ex, tp=e_ref * (1.0 + sd * 2.0 * R), sl=e_ref * (1.0 - sd * 1.0 * R))
                fl = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], o, costs)
                if fl.filled:
                    sw = _swap_cost_frac(sym, sd, rollovers(fl.entry_ms, fl.exit_ms), y3m, 1.0)
                    res[sd] = (fl.net / R, (fl.net - sw) / R, (fl.net - 2.0 * sw) / R)
            if 1 in res and -1 in res:
                al_r, fd_r = (res[1], res[-1]) if trig >= 0 else (res[-1], res[1])
                out["tb2010_al_noswap"][rid], out["tb2010_al_cfd"][rid], out["tb2010_al_cfd2"][rid] = al_r
                out["tb2010_fade_noswap"][rid], out["tb2010_fade_cfd"][rid], out["tb2010_fade_cfd2"][rid] = fd_r
    return work.with_columns([pl.Series(k, v) for k, v in out.items()]).sort("_rid").drop("_rid", "_ym")


def _build_zeroswap_3sleeves(fx_panel: pl.DataFrame, start: datetime.date, end: datetime.date, max_ms: int) -> pl.DataFrame:
    """Build exact real-tick trade table for N4_POST_GOTOBI_S, M2a_ECB_STMT_EU_30M_CONT, M2b_NFP_EU_30M_FADE."""
    lim = min(exploration_end_ms(), max_ms)
    lut = {}
    for s in ("EURUSD", "USDJPY"):
        sub = fx_panel.filter(pl.col("symbol") == s).sort("dec_ms")
        lut[s] = (sub["dec_ms"].to_numpy().astype(np.int64), sub["sigma_1d"].to_numpy().astype(np.float64))

    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("scheduled") == True)  # noqa: E712
        & (pl.col("window_min") == 0)
        & (pl.col("event").is_in(["ecb", "nfp"]))
        & (pl.col("date") >= start.isoformat())
        & (pl.col("date") <= end.isoformat())
        & (pl.col("ts_ms") <= lim)
    )
    ev_by_ym: dict[str, dict[str, list[tuple[datetime.date, int]]]] = {}
    for rw in ev.to_dicts():
        tms = int(rw["ts_ms"])
        ym = datetime.datetime.fromtimestamp(tms / 1000, tz=datetime.timezone.utc).strftime("%Y-%m")
        ev_by_ym.setdefault(ym, {}).setdefault(rw["event"], []).append((datetime.date.fromisoformat(rw["date"]), tms))

    recs = []
    months = [f"{y}-{m:02d}" for y in range(start.year, end.year + 1) for m in range(1, 13)]
    for ym in months:
        if is_holdout_month(ym):
            raise PermissionError(f"holdout month {ym}")
        # 1) N4_POST_GOTOBI_S on USDJPY
        tk_uj = _load_ticks_sym_ym("USDJPY", ym, max_ms, spill_days=2)
        if tk_uj is not None:
            ts, bid, ask = tk_uj
            costs = Costs(tick=TICK_SIZE["USDJPY"], commission_per_m=_comm_per_m("USDJPY"), latency_ms=1000, stop_latency_ms=1000)
            y, m = int(ym[:4]), int(ym[5:7])
            d = datetime.date(y, m, 1)
            dms_u, s1s_u = lut["USDJPY"]
            while d.month == m:
                if d >= start and d <= end and _is_gotobi_jst(d) and not skip_day(d, "fx") and not is_bad_day("USDJPY", d):
                    dec = int(datetime.datetime(d.year, d.month, d.day, 9, 55, tzinfo=TOKYO).timestamp() * 1000)
                    ex = int(datetime.datetime(d.year, d.month, d.day, 15, 0, tzinfo=TOKYO).timestamp() * 1000)
                    j = int(np.searchsorted(dms_u, dec, "left")) - 1
                    if j >= 0 and np.isfinite(s1s_u[j]) and s1s_u[j] > 0:
                        i0 = int(np.searchsorted(ts, dec, "left"))
                        i1 = int(np.searchsorted(ts, ex + 600_000, "right"))
                        fs = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=-1, decision_ms=dec, exit_ms=ex), costs)
                        if fs.filled:
                            ng = rollovers(fs.entry_ms, fs.exit_ms)
                            if ng != 0:
                                raise AssertionError(f"N4_POST_GOTOBI_S rollover={ng} on {d}")
                            R = float(s1s_u[j]) * math.sqrt(5.0 / 24.0)
                            recs.append({
                                "sleeve": "N4_POST_GOTOBI_S", "symbol": "USDJPY", "ny_date": d, "year": d.year,
                                "dec_ms": dec, "exit_ms": fs.exit_ms, "side": -1, "R": R,
                                "r_net": fs.net / R, "bps": fs.net * 1e4, "n_nights": ng,
                            })
                d += datetime.timedelta(days=1)

        # 2) M2a_ECB_STMT_EU_30M_CONT & M2b_NFP_EU_30M_FADE on EURUSD
        ev_m = ev_by_ym.get(ym, {})
        if not ev_m:
            continue
        tk_eu = _load_ticks_sym_ym("EURUSD", ym, max_ms, spill_days=2)
        if tk_eu is None:
            continue
        ts, bid, ask = tk_eu
        costs = Costs(tick=TICK_SIZE["EURUSD"], commission_per_m=_comm_per_m("EURUSD"), latency_ms=1000, stop_latency_ms=1000)
        dms_e, s1s_e = lut["EURUSD"]
        for et, sname, is_fade in (("ecb", "M2a_ECB_STMT_EU_30M_CONT", False), ("nfp", "M2b_NFP_EU_30M_FADE", True)):
            for d, tms in ev_m.get(et, []):
                if is_bad_day("EURUSD", d):
                    continue
                j = int(np.searchsorted(dms_e, tms, "left")) - 1
                if j < 0 or not (np.isfinite(s1s_e[j]) and s1s_e[j] > 0):
                    continue
                p0 = _mid_at_or_before(ts, bid, ask, tms)
                p5 = _mid_at_or_before(ts, bid, ask, tms + 300_000, max_stale_ms=60_000)
                if not (p0 and p5):
                    continue
                spk = math.log(p5 / p0)
                if spk == 0.0:
                    continue
                side = (-1 if spk > 0 else 1) if is_fade else (1 if spk > 0 else -1)
                dec = tms + 300_000
                ex = tms + 35 * 60_000
                i0 = int(np.searchsorted(ts, dec, "left"))
                i1 = int(np.searchsorted(ts, ex + 600_000, "right"))
                fl = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=side, decision_ms=dec, exit_ms=ex), costs)
                if fl.filled:
                    ng = rollovers(fl.entry_ms, fl.exit_ms)
                    if ng != 0:
                        raise AssertionError(f"{sname} rollover={ng} on {d} tms={tms}")
                    R = float(s1s_e[j]) * math.sqrt(30.0 / 1440.0)
                    recs.append({
                        "sleeve": sname, "symbol": "EURUSD", "ny_date": d, "year": d.year,
                        "dec_ms": dec, "exit_ms": fl.exit_ms, "side": side, "R": R,
                        "r_net": fl.net / R, "bps": fl.net * 1e4, "n_nights": ng,
                    })
    return pl.DataFrame(recs).sort("dec_ms", "sleeve")


def build_or_load_oos_caches() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    d_dir = ROOT / "data" / "derived"
    p_s1 = d_dir / "oos_s1_fx_2015_2024.parquet"
    p_s2 = d_dir / "oos_s2_us_macro_2015_2024.parquet"
    p_z3 = d_dir / "oos_zeroswap_3sleeves_2015_2024.parquet"
    max_ms = exploration_end_ms()
    start, end = datetime.date(2015, 1, 1), datetime.date(2024, 12, 31)

    if p_s1.exists() and p_s2.exists() and p_z3.exists():
        print("  [Cache HIT] oos_{s1_fx,s2_us_macro,zeroswap_3sleeves}_2015_2024.parquet", flush=True)
        return pl.read_parquet(p_s1), pl.read_parquet(p_s2), pl.read_parquet(p_z3)

    t0 = time.time()
    peer_cache: dict[str, pl.DataFrame] = {}
    if not p_s1.exists():
        print("  Building oos_s1_fx_2015_2024.parquet...", flush=True)
        fx = build_daily_panel("FX", start, end, root=ROOT, peer_cache=peer_cache)
        fx = attach_multiday_real_tick_labels(fx, horizons=("H2d",), is_macro=False, root=ROOT)
        fx = _attach_s1_causal_swap(fx, max_ms)
        fx.write_parquet(p_s1)
        print(f"    -> saved {fx.shape} ({time.time() - t0:.1f}s)", flush=True)
    else:
        fx = pl.read_parquet(p_s1)

    if not p_s2.exists():
        t1 = time.time()
        print("  Building oos_s2_us_macro_2015_2024.parquet...", flush=True)
        us_dp = build_daily_panel("US_IDX", start, end, root=ROOT, peer_cache=peer_cache)
        mac = build_macro_multiday_dataset("US_IDX", us_dp, start, end, root=ROOT)
        mac = attach_multiday_real_tick_labels(mac, horizons=("H1d",), is_macro=True, root=ROOT)
        mac = _attach_s2_tb2010(mac, max_ms)
        mac.write_parquet(p_s2)
        print(f"    -> saved {mac.shape} ({time.time() - t1:.1f}s)", flush=True)
    else:
        mac = pl.read_parquet(p_s2)

    if not p_z3.exists():
        t2 = time.time()
        print("  Building oos_zeroswap_3sleeves_2015_2024.parquet...", flush=True)
        z3 = _build_zeroswap_3sleeves(fx, start, end, max_ms)
        z3.write_parquet(p_z3)
        print(f"    -> saved {z3.shape} ({time.time() - t2:.1f}s)", flush=True)
    else:
        z3 = pl.read_parquet(p_z3)

    return fx, mac, z3


# ---------------------------------------------------------------------------
# Modeling & Portfolio Evaluation
# ---------------------------------------------------------------------------
def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med)
    Xe = np.where(np.isfinite(X_ev), X_ev, med)
    mu = Xt.mean(axis=0)
    sd = np.where(Xt.std(axis=0) > 1e-12, Xt.std(axis=0), 1.0)
    return Xt, Xe, np.clip((Xt - mu) / sd, -5.0, 5.0), np.clip((Xe - mu) / sd, -5.0, 5.0)


def _fold_cuts_quarterly(eval_years: tuple[int, ...]) -> list[tuple[int, int, int]]:
    tr_start = _utc_ms(2015, 1, 1)
    cuts = []
    for y in eval_years:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            cuts.append((tr_start, cut, end))
    return cuts


def _causal_roll_stats(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> tuple[np.ndarray, np.ndarray]:
    u_days = np.unique(days)
    order = np.argsort(days, kind="stable")
    rk = np.full(len(preds), np.nan, dtype=np.float64)
    zs = np.full(len(preds), np.nan, dtype=np.float64)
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
        mu, sd = float(ha.mean()), float(ha.std(ddof=1))
        for k in buckets[di]:
            if np.isfinite(preds[k]):
                rk[k] = float(np.mean(ha <= preds[k]))
                if sd > 1e-12:
                    zs[k] = float(np.clip((preds[k] - mu) / sd, -5.0, 5.0))
    return rk, zs


def _predict_wf(df: pl.DataFrame, feat_cols: list[str], model: str, exit_col: str, rl0_col: str, rs0_col: str, eval_years: tuple[int, ...], seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Returns (preds_by_seed [len(seeds), len(ev_idx)], ev_idx) using strictly purged expanding quarterly WF."""
    X = df.select(feat_cols).to_numpy().astype(np.float64)
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df[exit_col].to_numpy().astype(np.int64)
    dys = df["ny_date"].cast(pl.String).to_numpy()
    yrs = df["year"].to_numpy().astype(np.int32)
    y = 0.5 * (df[rl0_col].to_numpy().astype(np.float64) - df[rs0_col].to_numpy().astype(np.float64))

    ev_mask = np.isin(yrs, eval_years)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(df), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    eff_seeds = seeds if model == "MLP_RG" else [0]
    preds = np.full((len(eff_seeds), len(ev_idx)), np.nan, dtype=np.float64)

    for tr_s, cut, end in _fold_cuts_quarterly(eval_years):
        tm = (dms >= tr_s) & (ems > 0) & (ems < cut) & np.isfinite(y)
        em = (dms >= cut) & (dms < end) & ev_mask
        if tm.sum() < 40 or em.sum() == 0:
            continue
        Xt, Xe, Xtz, Xez = _prep_xy(X[tm], X[em])
        y_tr = y[tm]
        ep = ev_pos[em]
        if model == "RankIC":
            ics = np.array([_spearman(Xtz[:, j], y_tr, 25) for j in range(Xtz.shape[1])])
            ics = np.where(np.isfinite(ics), ics, 0.0)
            dn = float(np.sum(np.abs(ics)))
            preds[0, ep] = ((Xez @ ics) / dn) if dn > 1e-12 else 0.0
        elif model == "PLS_1":
            m = PLSRegression(n_components=1, scale=False)
            m.fit(Xtz, y_tr)
            preds[0, ep] = m.predict(Xez).ravel()
        elif model == "MLP_RG":
            for si, sd in enumerate(eff_seeds):
                qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=sd)
                Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
                Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
                m = MLPRegressor(
                    hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
                    n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=sd,
                )
                m.fit(Xq_tr, y_tr)
                preds[si, ep] = m.predict(Xq_ev)
        else:
            raise ValueError(model)
    return preds, ev_idx


def _predict_frozen_2015_2019(df: pl.DataFrame, feat_cols: list[str], model: str, exit_col: str, rl0_col: str, rs0_col: str, seeds: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Train ONCE on 2015-2019 (strictly purged before 2020-01-01), predict 2019-2024 (2019 used only for rank warm-up)."""
    X = df.select(feat_cols).to_numpy().astype(np.float64)
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df[exit_col].to_numpy().astype(np.int64)
    yrs = df["year"].to_numpy().astype(np.int32)
    y = 0.5 * (df[rl0_col].to_numpy().astype(np.float64) - df[rs0_col].to_numpy().astype(np.float64))
    cut = _utc_ms(2020, 1, 1)
    tm = (dms >= _utc_ms(2015, 1, 1)) & (ems > 0) & (ems < cut) & np.isfinite(y)
    ev_mask = np.isin(yrs, (2019, *OOS_YEARS))
    ev_idx = np.flatnonzero(ev_mask)
    Xt, Xe, Xtz, Xez = _prep_xy(X[tm], X[ev_idx])
    y_tr = y[tm]
    if model == "RankIC":
        ics = np.array([_spearman(Xtz[:, j], y_tr, 25) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        dn = float(np.sum(np.abs(ics)))
        return (((Xez @ ics) / dn) if dn > 1e-12 else np.zeros(len(ev_idx))), ev_idx
    if model == "PLS_1":
        m = PLSRegression(n_components=1, scale=False).fit(Xtz, y_tr)
        return m.predict(Xez).ravel(), ev_idx
    if model == "MLP_RG":
        acc = np.zeros(len(ev_idx), dtype=np.float64)
        for sd in seeds:
            qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=sd)
            Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
            Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
            m = MLPRegressor(
                hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
                n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=sd,
            ).fit(Xq_tr, y_tr)
            acc += m.predict(Xq_ev)
        return acc / len(seeds), ev_idx
    raise ValueError(model)


def _eval_ml_sleeve(
    p: np.ndarray,
    df: pl.DataFrame,
    ev_idx: np.ndarray,
    days_eval: list[str],
    rule: str,
    col_map: dict[str, tuple[str, str]],
    exit_col: str,
    r_mult: float,
    fee_extra_per_m: float,
    sw_adj_k: float = 0.5,
) -> tuple[dict[str, np.ndarray], dict, list[dict]]:
    """
    Evaluate an ML sleeve strictly on `days_eval` (earlier years in `ev_idx` serve strictly as causal rank/z warm-up).
    Returns (dv_dict {"0x","1x","2x","1x_feehi"}, summary_dict, trades_list_for_baselines).
    """
    eval_set = set(days_eval)
    ev_s = df["symbol"].to_numpy()[ev_idx]
    ev_d = df["ny_date"].cast(pl.String).to_numpy()[ev_idx]
    ev_yr = df["year"].to_numpy().astype(np.int32)[ev_idx]
    ev_dm = df["dec_ms"].to_numpy().astype(np.int64)[ev_idx]
    ev_em = df[exit_col].to_numpy().astype(np.int64)[ev_idx]
    ev_s1 = df["sigma_1d"].to_numpy().astype(np.float64)[ev_idx]
    y_true = 0.5 * (df[col_map["0x"][0]].to_numpy()[ev_idx] - df[col_map["0x"][1]].to_numpy()[ev_idx])

    p_eff = p.copy()
    if rule == "R5b_SWAP_ADJ":
        sw_l = df["sw_l_R_causal"].to_numpy().astype(np.float64)[ev_idx]
        sw_s = df["sw_s_R_causal"].to_numpy().astype(np.float64)[ev_idx]
        p_eff = p_eff - sw_adj_k * (np.nan_to_num(sw_l, 0.0) - np.nan_to_num(sw_s, 0.0))
    rk, rz = _causal_roll_stats(p_eff, ev_d, 120)

    dvs: dict[str, np.ndarray] = {}
    trades_1x: list[dict] = []
    for tag in ("0x", "1x", "2x", "1x_feehi"):
        base_tag = "1x" if tag == "1x_feehi" else tag
        rl = df[col_map[base_tag][0]].to_numpy().astype(np.float64)[ev_idx]
        rs = df[col_map[base_tag][1]].to_numpy().astype(np.float64)[ev_idx]
        busy: dict[str, int] = {}
        td, tr = [], []
        for i in range(len(ev_dm)):
            ds = str(ev_d[i])
            if ds not in eval_set:
                continue
            s = str(ev_s[i])
            if ev_dm[i] < busy.get(s, -1) or ev_em[i] <= ev_dm[i]:
                continue
            side_sel, wt = 0, 0.0
            if rule in ("R0_B80_TIME", "R5b_SWAP_ADJ", "R3_TB_20_10"):
                if not np.isfinite(rk[i]):
                    continue
                if rk[i] >= 0.80:
                    side_sel, wt = 1, 1.0
                elif rk[i] <= 0.20:
                    side_sel, wt = -1, 1.0
            elif rule == "R1_CONT_TANH":
                if not np.isfinite(rz[i]) or abs(rz[i]) < 0.5:
                    continue
                side_sel = 1 if rz[i] > 0 else -1
                wt = math.tanh((abs(rz[i]) - 0.5) / 1.5) / TANH_FIXED_SCALE
            else:
                raise ValueError(rule)
            if side_sel == 0:
                continue
            ret = rl[i] if side_sel > 0 else rs[i]
            if not np.isfinite(ret):
                continue
            R = float(ev_s1[i]) * r_mult
            if tag == "1x_feehi":
                ret = ret - (2.0 * fee_extra_per_m / 1e6) / max(R, 1e-8)
            busy[s] = int(ev_em[i])
            td.append(ds)
            tr.append(float(ret * wt))
            if tag == "1x":
                trades_1x.append({"day": ds, "dec_ms": int(ev_dm[i]), "side": side_sel, "wt": wt, "ret": float(ret * wt), "bps": float(ret * R * 1e4), "rl": float(rl[i]), "rs": float(rs[i])})
        dvs[tag] = _daily_series(days_eval, np.asarray(td), np.asarray(tr, dtype=np.float64))

    eval_years_set = sorted({int(d[:4]) for d in days_eval})
    m_ev = np.isin(ev_yr, eval_years_set)
    ic_p = _spearman(p[m_ev], y_true[m_ev], 20)
    ic_by_yr = {str(y): _clean_num(_spearman(p[ev_yr == y], y_true[ev_yr == y], 15)) for y in eval_years_set}
    sh_by_yr_1x = {str(y): _clean_num(_sharpe(dvs["1x"][[k for k, ds in enumerate(days_eval) if ds.startswith(f"{y}-")]])) for y in eval_years_set}
    rets_1x = np.array([t["ret"] for t in trades_1x], dtype=np.float64)
    bps_1x = np.array([t["bps"] for t in trades_1x], dtype=np.float64)
    summ = {
        "n_trades": len(trades_1x),
        "ic_pooled": _clean_num(ic_p),
        "ic_by_year": ic_by_yr,
        "mean_R_1x": _clean_num(rets_1x.mean()) if len(rets_1x) else None,
        "mean_bps_1x": _clean_num(bps_1x.mean()) if len(bps_1x) else None,
        "win_rate_1x": _clean_num((rets_1x > 0).mean()) if len(rets_1x) else None,
        "sh_0x": _clean_num(_sharpe(dvs["0x"])),
        "sh_1x": _clean_num(_sharpe(dvs["1x"])),
        "sh_2x": _clean_num(_sharpe(dvs["2x"])),
        "sh_1x_feehi": _clean_num(_sharpe(dvs["1x_feehi"])),
        "noTop3_1x": _clean_num(_no_top3(dvs["1x"])),
        "max_dd_1x": _clean_num(_max_dd(dvs["1x"])),
        "sh_by_year_1x": sh_by_yr_1x,
    }
    return dvs, summ, trades_1x


def _eval_zeroswap_sleeve(z3: pl.DataFrame, sname: str, days_eval: list[str]) -> tuple[dict[str, np.ndarray], dict, list[dict]]:
    eval_set = set(days_eval)
    sub = z3.filter(pl.col("sleeve") == sname).sort("dec_ms")
    td, tr, bps, dm_l = [], [], [], []
    trades = []
    for rw in sub.to_dicts():
        ds = rw["ny_date"].isoformat()
        if ds not in eval_set:
            continue
        assert int(rw["n_nights"]) == 0
        td.append(ds); tr.append(float(rw["r_net"])); bps.append(float(rw["bps"])); dm_l.append(int(rw["dec_ms"]))
        trades.append({"day": ds, "dec_ms": int(rw["dec_ms"]), "side": int(rw["side"]), "wt": 1.0, "ret": float(rw["r_net"]), "bps": float(rw["bps"])})
    dv = _daily_series(days_eval, np.asarray(td), np.asarray(tr, dtype=np.float64))
    # Extra <$5k FX fee delta: 35 - 25 = 10/M per side = 20/M RT
    tr_hi = [float(rw["r_net"]) - (20.0 / 1e6) / max(float(rw["R"]), 1e-8) for rw in sub.to_dicts() if rw["ny_date"].isoformat() in eval_set]
    dv_hi = _daily_series(days_eval, np.asarray(td), np.asarray(tr_hi, dtype=np.float64))
    eval_years_set = sorted({int(d[:4]) for d in days_eval})
    tra, bpsa = np.asarray(tr), np.asarray(bps)
    summ = {
        "n_trades": len(tr),
        "mean_R": _clean_num(tra.mean()) if len(tra) else None,
        "mean_bps": _clean_num(bpsa.mean()) if len(bpsa) else None,
        "med_bps": _clean_num(np.median(bpsa)) if len(bpsa) else None,
        "win_rate": _clean_num((bpsa > 0).mean()) if len(bpsa) else None,
        "sh_0x": _clean_num(_sharpe(dv)),
        "sh_1x": _clean_num(_sharpe(dv)),
        "sh_2x": _clean_num(_sharpe(dv)),
        "sh_1x_feehi": _clean_num(_sharpe(dv_hi)),
        "noTop3": _clean_num(_no_top3(dv)),
        "max_dd": _clean_num(_max_dd(dv)),
        "sh_by_year": {str(y): _clean_num(_sharpe(dv[[k for k, ds in enumerate(days_eval) if ds.startswith(f"{y}-")]])) for y in eval_years_set},
    }
    return {"0x": dv, "1x": dv, "2x": dv, "1x_feehi": dv_hi}, summ, trades


def _combine_port(dvs_map: dict[str, dict[str, np.ndarray]], keys: list[str], tag: str, wmode: str, warm_map: dict[str, dict[str, np.ndarray]] | None = None) -> np.ndarray:
    mt = np.column_stack([dvs_map[k][tag] for k in keys])
    T, K = mt.shape
    if wmode == "EW":
        return mt.mean(axis=1)
    # Causal InvVol120d using prior days (prepended with warm_map if provided so day 1 of OOS is warmed up!)
    if warm_map is not None:
        mw = np.column_stack([warm_map[k][tag] for k in keys])
        full = np.vstack([mw, mt])
        off = len(mw)
    else:
        full = mt
        off = 0
    p = np.zeros(T, dtype=np.float64)
    for t in range(T):
        idx = off + t
        if idx < 30:
            wt = np.ones(K) / K
        else:
            sds = np.std(full[max(0, idx - 120):idx], axis=0, ddof=1)
            inv = np.where(sds > 1e-8, 1.0 / sds, 0.0)
            wt = inv / inv.sum() if inv.sum() > 0 else np.ones(K) / K
        p[t] = float(np.dot(mt[t], wt))
    return p


def _port_metrics(p: np.ndarray, mt_raw: np.ndarray, days_eval: list[str], with_boot: bool = True) -> dict:
    eval_years_set = sorted({int(d[:4]) for d in days_eval})
    K = mt_raw.shape[1]
    p_emp, n_mu, n_max = _block_shuffle_p_emp(mt_raw, np.ones(K) / K, n_shuf=200, block=5, seed=77)
    out = {
        "sharpe": _clean_num(_sharpe(p)),
        "noTop3": _clean_num(_no_top3(p)),
        "max_dd": _clean_num(_max_dd(p)),
        "p_sign": _clean_num(_p_sign_perm(p, 2000, 123)),
        "blkShuf200_p_emp": _clean_num(p_emp),
        "blkShuf200_null": _clean_num(n_mu),
        "blkShuf200_max": _clean_num(n_max),
        "sh_by_year": {str(y): _clean_num(_sharpe(p[[k for k, ds in enumerate(days_eval) if ds.startswith(f"{y}-")]])) for y in eval_years_set},
    }
    if with_boot:
        for b in (1, 5, 20):
            lo, hi = stationary_bootstrap_ci(p, stat=_sharpe, mean_block=float(b), n_boot=2000, seed=42 + b)
            out[f"ci95_b{b}"] = [_clean_num(lo), _clean_num(hi)]
    return out


def _compute_baselines_for_pass(dvs_oos: dict[str, dict[str, np.ndarray]], keys: list[str], s1_trades: list[dict], s2_trades: list[dict], days_oos: list[str]) -> dict:
    """B0 (10,000 cluster sign flips on portfolio daily series), B4 (always Long / Short on S1 & S2), B1/B2 on S2."""
    mt = np.column_stack([dvs_oos[k]["1x"] for k in keys])
    p = _combine_port(dvs_oos, keys, "1x", "InvVol120d")
    obs = float(p.mean())
    rng = np.random.default_rng(2026)
    # B0: 10,000 sign flips per day (conservative cluster)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(10_000, len(p)))
    null = (signs @ p) / float(len(p))
    b0_p = float((np.sum(null >= obs) + 1) / 10_001)
    b0_pct = float(100.0 * np.mean(null <= obs))
    # B4 on S1 & S2 trades
    s1_long = _sharpe(_daily_series(days_oos, np.asarray([t["day"] for t in s1_trades]), np.asarray([t["rl"] * t["wt"] for t in s1_trades])))
    s1_short = _sharpe(_daily_series(days_oos, np.asarray([t["day"] for t in s1_trades]), np.asarray([t["rs"] * t["wt"] for t in s1_trades])))
    s2_al = _sharpe(_daily_series(days_oos, np.asarray([t["day"] for t in s2_trades]), np.asarray([t["rl"] * t["wt"] for t in s2_trades])))
    s2_fd = _sharpe(_daily_series(days_oos, np.asarray([t["day"] for t in s2_trades]), np.asarray([t["rs"] * t["wt"] for t in s2_trades])))
    return {
        "B0_p_10k": _clean_num(b0_p),
        "B0_pct": _clean_num(b0_pct),
        "S1_B4_LONG_sh1x": _clean_num(s1_long),
        "S1_B4_SHORT_sh1x": _clean_num(s1_short),
        "S2_B1_FOLLOW_sh1x": _clean_num(s2_al),
        "S2_B2_FADE_sh1x": _clean_num(s2_fd),
    }


def verify_2015_2019() -> None:
    print("=== VERIFY 2015-2019 PARITY (strictly <= 2019-12-31) ===", flush=True)
    d_dir = ROOT / "data" / "derived"
    max_2019 = _utc_ms(2019, 12, 31) + 86_399_999
    ref_fx = pl.read_parquet(d_dir / "daily_panel_FX_2015_2019.parquet").filter(pl.col("no_data_H2d") == 0).sort("dec_ms", "symbol")
    ref_mac = pl.read_parquet(d_dir / "macro_multiday_US_IDX_2015_2019.parquet").filter(pl.col("no_data_H1d") == 0).sort("dec_ms", "symbol")
    for col in MACRO_TYPE_COLS:
        if col not in ref_mac.columns:
            ref_mac = ref_mac.with_columns((pl.col("event") == col[len("ev_is_"):]).cast(pl.Float64).alias(col))
    # Attach causal swap to S1 and real-tick TB2010 to S2 on <= 2019 ONLY
    fx = _attach_s1_causal_swap(ref_fx, max_2019)
    mac = _attach_s2_tb2010(ref_mac, max_2019)
    # Verify cached TB2010 parity if step 2 cache exists
    p_lbl2 = d_dir / "tick_path_labels_S2_2015_2019.parquet"
    if p_lbl2.exists():
        l2 = pl.read_parquet(p_lbl2).sort("dec_ms", "symbol")
        j = mac.select("symbol", "dec_ms", "tb2010_al_noswap").join(l2.select("symbol", "dec_ms", "tb2010_l0"), on=["symbol", "dec_ms"], how="inner")
        ok = j["tb2010_al_noswap"].is_finite() & j["tb2010_l0"].is_finite()
        md = float(np.max(np.abs(j.filter(ok)["tb2010_al_noswap"].to_numpy() - j.filter(ok)["tb2010_l0"].to_numpy())))
        print(f"  [Parity S2 TB2010 vs Step 2 cache] matched={ok.sum()} max|diff|={md:.3e} R", flush=True)
        if md > 1e-6:
            raise RuntimeError(f"S2 TB2010 parity failed: {md}")

    z3 = _build_zeroswap_3sleeves(fx, datetime.date(2015, 1, 1), datetime.date(2019, 12, 31), max_2019)
    days_17_19 = [d.isoformat() for d in _valid_days(datetime.date(2017, 1, 1), datetime.date(2019, 12, 31), "fx")]
    fx = fx.with_columns(
        (2.0 * pl.col("r_long_cfd_H2d") - pl.col("r_long_noswap_H2d")).alias("r_long_cfd2_H2d"),
        (2.0 * pl.col("r_short_cfd_H2d") - pl.col("r_short_noswap_H2d")).alias("r_short_cfd2_H2d"),
    )
    mac = mac.with_columns(
        (2.0 * pl.col("r_al_cfd_H1d") - pl.col("r_al_noswap_H1d")).alias("r_al_cfd2_H1d"),
        (2.0 * pl.col("r_fade_cfd_H1d") - pl.col("r_fade_noswap_H1d")).alias("r_fade_cfd2_H1d"),
    )
    cmap_s1 = {"0x": ("r_long_noswap_H2d", "r_short_noswap_H2d"), "1x": ("r_long_cfd_H2d", "r_short_cfd_H2d"), "2x": ("r_long_cfd2_H2d", "r_short_cfd2_H2d")}
    cmap_s2 = {"0x": ("r_al_noswap_H1d", "r_fade_noswap_H1d"), "1x": ("r_al_cfd_H1d", "r_fade_cfd_H1d"), "2x": ("r_al_cfd2_H1d", "r_fade_cfd2_H1d")}
    cmap_s2_tb = {"0x": ("tb2010_al_noswap", "tb2010_fade_noswap"), "1x": ("tb2010_al_cfd", "tb2010_fade_cfd"), "2x": ("tb2010_al_cfd2", "tb2010_fade_cfd2")}

    p1_mlp, idx1 = _predict_wf(fx, S1_FEATS, "MLP_RG", "exit_ms_H2d", "r_long_noswap_H2d", "r_short_noswap_H2d", (2017, 2018, 2019), [0, 1, 2])
    p2_ric, idx2 = _predict_wf(mac, S2_FEATS, "RankIC", "exit_ms_H1d", "r_al_noswap_H1d", "r_fade_noswap_H1d", (2017, 2018, 2019), [0])
    p2_pls, _ = _predict_wf(mac, S2_FEATS, "PLS_1", "exit_ms_H1d", "r_al_noswap_H1d", "r_fade_noswap_H1d", (2017, 2018, 2019), [0])

    dvs = {
        "N4": _eval_zeroswap_sleeve(z3, "N4_POST_GOTOBI_S", days_17_19)[0],
        "ECB": _eval_zeroswap_sleeve(z3, "M2a_ECB_STMT_EU_30M_CONT", days_17_19)[0],
        "NFP": _eval_zeroswap_sleeve(z3, "M2b_NFP_EU_30M_FADE", days_17_19)[0],
        "S1_R0": _eval_ml_sleeve(p1_mlp.mean(axis=0), fx, idx1, days_17_19, "R0_B80_TIME", cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)[0],
        "S1_SW": _eval_ml_sleeve(p1_mlp.mean(axis=0), fx, idx1, days_17_19, "R5b_SWAP_ADJ", cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)[0],
        "S1_TANH": _eval_ml_sleeve(p1_mlp.mean(axis=0), fx, idx1, days_17_19, "R1_CONT_TANH", cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)[0],
        "S2_RIC": _eval_ml_sleeve(p2_ric[0], mac, idx2, days_17_19, "R0_B80_TIME", cmap_s2, "exit_ms_H1d", 1.0, 15.0)[0],
        "S2_PLS": _eval_ml_sleeve(p2_pls[0], mac, idx2, days_17_19, "R0_B80_TIME", cmap_s2, "exit_ms_H1d", 1.0, 15.0)[0],
        "S2_TB": _eval_ml_sleeve(p2_ric[0], mac, idx2, days_17_19, "R3_TB_20_10", cmap_s2_tb, "exit_ms_H1d", 1.0, 15.0)[0],
    }
    print(f"  Zero-swap 3y: N4={_sharpe(dvs['N4']['1x']):+.2f}, ECB30={_sharpe(dvs['ECB']['1x']):+.2f}, NFP30={_sharpe(dvs['NFP']['1x']):+.2f}", flush=True)
    for nm, ks in (
        ("CLEAN_5_BASE", ["S1_R0", "S2_RIC", "N4", "ECB", "NFP"]),
        ("CLEAN_5_PLS1", ["S1_R0", "S2_PLS", "N4", "ECB", "NFP"]),
        ("CLEAN_5_SWAP_TB", ["S1_SW", "S2_TB", "N4", "ECB", "NFP"]),
        ("CLEAN_5_TANH", ["S1_TANH", "S2_RIC", "N4", "ECB", "NFP"]),
    ):
        pe0 = _combine_port(dvs, ks, "0x", "EW")
        pi0 = _combine_port(dvs, ks, "0x", "InvVol120d")
        pi1 = _combine_port(dvs, ks, "1x", "InvVol120d")
        print(f"  2017-2019 {nm:16s}: EW(0x)={_sharpe(pe0):+.2f} | InvVol(0x)={_sharpe(pi0):+.2f} | InvVol(1x)={_sharpe(pi1):+.2f}", flush=True)
    print("VERIFY 2015-2019 PASSED.", flush=True)


def run_oos(do_record: bool = False) -> None:
    t0 = time.time()
    print("=== RUNNING OOS 2020-2024 TRIALS (T00003-T00006, 100% REAL TICKS, ZERO HOLDOUT 2025+) ===", flush=True)
    fx_raw, mac_raw, z3 = build_or_load_oos_caches()

    # Verify 2015-2019 slice of newly built 2015-2024 caches vs old caches!
    d_dir = ROOT / "data" / "derived"
    for nm, df_new, ref_fn, check_col in (
        ("S1_FX", fx_raw, "daily_panel_FX_2015_2019.parquet", "r_long_noswap_H2d"),
        ("S2_MAC", mac_raw, "macro_multiday_US_IDX_2015_2019.parquet", "r_al_noswap_H1d"),
    ):
        ref = pl.read_parquet(d_dir / ref_fn).filter(pl.col("no_data_" + ("H2d" if nm == "S1_FX" else "H1d")) == 0)
        sub = df_new.filter((pl.col("year") <= 2019) & (pl.col("no_data_" + ("H2d" if nm == "S1_FX" else "H1d")) == 0))
        j = sub.select("symbol", "dec_ms", check_col).join(ref.select("symbol", "dec_ms", check_col), on=["symbol", "dec_ms"], how="inner", suffix="_ref")
        ok = j[check_col].is_finite() & j[f"{check_col}_ref"].is_finite()
        md = float(np.max(np.abs(j.filter(ok)[check_col].to_numpy() - j.filter(ok)[f"{check_col}_ref"].to_numpy()))) if ok.sum() else math.nan
        print(f"  [2015-2019 Cache Parity {nm:6s}] matched={ok.sum()}/{ref.height} max|diff|={md:.3e} R", flush=True)
        if not np.isfinite(md) or md > 1e-4:
            raise RuntimeError(f"2015-2019 slice mismatch for {nm}: {md}")

    fx = fx_raw.filter(pl.col("no_data_H2d") == 0).sort("dec_ms", "symbol").with_columns(
        (2.0 * pl.col("r_long_cfd_H2d") - pl.col("r_long_noswap_H2d")).alias("r_long_cfd2_H2d"),
        (2.0 * pl.col("r_short_cfd_H2d") - pl.col("r_short_noswap_H2d")).alias("r_short_cfd2_H2d"),
    )
    mac = mac_raw.filter(pl.col("no_data_H1d") == 0).sort("dec_ms", "symbol").with_columns(
        (2.0 * pl.col("r_al_cfd_H1d") - pl.col("r_al_noswap_H1d")).alias("r_al_cfd2_H1d"),
        (2.0 * pl.col("r_fade_cfd_H1d") - pl.col("r_fade_noswap_H1d")).alias("r_fade_cfd2_H1d"),
    )
    print(f"  Active rows (2015-2024): S1_FX={fx.height:,} (OOS={fx.filter(pl.col('year')>=2020).height:,}), S2_MAC={mac.height:,} (OOS={mac.filter(pl.col('year')>=2020).height:,}), Z3={z3.height:,}", flush=True)

    cmap_s1 = {"0x": ("r_long_noswap_H2d", "r_short_noswap_H2d"), "1x": ("r_long_cfd_H2d", "r_short_cfd_H2d"), "2x": ("r_long_cfd2_H2d", "r_short_cfd2_H2d")}
    cmap_s2 = {"0x": ("r_al_noswap_H1d", "r_fade_noswap_H1d"), "1x": ("r_al_cfd_H1d", "r_fade_cfd_H1d"), "2x": ("r_al_cfd2_H1d", "r_fade_cfd2_H1d")}
    cmap_s2_tb = {"0x": ("tb2010_al_noswap", "tb2010_fade_noswap"), "1x": ("tb2010_al_cfd", "tb2010_fade_cfd"), "2x": ("tb2010_al_cfd2", "tb2010_fade_cfd2")}

    days_warm = [d.isoformat() for d in _valid_days(datetime.date(2019, 1, 1), datetime.date(2019, 12, 31), "fx")]
    days_oos = [d.isoformat() for d in _valid_days(datetime.date(2020, 1, 1), datetime.date(2024, 12, 31), "fx")]

    print("\n  Running expanding quarterly purged walk-forward (2019 warm-up + 2020-2024 OOS, 5 seeds MLP_RG)...", flush=True)
    p1_mlp_seeds, idx1 = _predict_wf(fx, S1_FEATS, "MLP_RG", "exit_ms_H2d", "r_long_noswap_H2d", "r_short_noswap_H2d", (2019, *OOS_YEARS), SEEDS_MLP)
    p1_mlp = p1_mlp_seeds.mean(axis=0)
    p2_ric_seeds, idx2 = _predict_wf(mac, S2_FEATS, "RankIC", "exit_ms_H1d", "r_al_noswap_H1d", "r_fade_noswap_H1d", (2019, *OOS_YEARS), [0])
    p2_ric = p2_ric_seeds[0]
    p2_pls_seeds, _ = _predict_wf(mac, S2_FEATS, "PLS_1", "exit_ms_H1d", "r_al_noswap_H1d", "r_fade_noswap_H1d", (2019, *OOS_YEARS), [0])
    p2_pls = p2_pls_seeds[0]

    # Frozen 2015-2019 models (no retraining during 2020-2024!)
    fp1_mlp, fidx1 = _predict_frozen_2015_2019(fx, S1_FEATS, "MLP_RG", "exit_ms_H2d", "r_long_noswap_H2d", "r_short_noswap_H2d", SEEDS_MLP)
    fp2_ric, fidx2 = _predict_frozen_2015_2019(mac, S2_FEATS, "RankIC", "exit_ms_H1d", "r_al_noswap_H1d", "r_fade_noswap_H1d", [0])
    fp2_pls, _ = _predict_frozen_2015_2019(mac, S2_FEATS, "PLS_1", "exit_ms_H1d", "r_al_noswap_H1d", "r_fade_noswap_H1d", [0])

    # Evaluate zero-swap sleeves (warm 2019 + OOS 2020-2024)
    z_warm, z_oos, z_summs = {}, {}, {}
    print("\n=== PER-SLEEVE OOS 2020-2024 DIAGNOSTICS (100% REAL TICKS) ===", flush=True)
    for sn in ("N4_POST_GOTOBI_S", "M2a_ECB_STMT_EU_30M_CONT", "M2b_NFP_EU_30M_FADE"):
        z_warm[sn], _, _ = _eval_zeroswap_sleeve(z3, sn, days_warm)
        z_oos[sn], z_summs[sn], _ = _eval_zeroswap_sleeve(z3, sn, days_oos)
        s = z_summs[sn]
        print(f"  {sn:26s} | n={s['n_trades']:3d} bps={s['mean_bps']:+6.2f}(med{s['med_bps']:+6.2f}) w={100*s['win_rate']:4.1f}% R={s['mean_R']:+.4f} sh={s['sh_1x']:+.2f} (fee<$5k:{s['sh_1x_feehi']:+.2f}) nT3={s['noTop3']:+.2f} yr={[round(s['sh_by_year'][str(y)],2) if s['sh_by_year'][str(y)] is not None else None for y in OOS_YEARS]}", flush=True)

    # Evaluate ML sleeves (warm 2019 + OOS 2020-2024)
    s1_variants = ("R0_B80_TIME", "R5b_SWAP_ADJ", "R1_CONT_TANH")
    s1_w, s1_o, s1_summs, s1_trades = {}, {}, {}, {}
    for rl in s1_variants:
        s1_w[rl], _, _ = _eval_ml_sleeve(p1_mlp, fx, idx1, days_warm, rl, cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)
        s1_o[rl], s1_summs[rl], s1_trades[rl] = _eval_ml_sleeve(p1_mlp, fx, idx1, days_oos, rl, cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)
        s = s1_summs[rl]
        print(f"  S1_FX_H2d|MLP|{rl:12s} | n={s['n_trades']:3d} IC={s['ic_pooled']:+.4f} bps={s['mean_bps_1x']:+6.2f} w={100*s['win_rate_1x']:4.1f}% sh(0/1/2x)={s['sh_0x']:+.2f}/{s['sh_1x']:+.2f}/{s['sh_2x']:+.2f} (fee:{s['sh_1x_feehi']:+.2f}) nT3={s['noTop3_1x']:+.2f} yr={[round(s['sh_by_year_1x'][str(y)],2) for y in OOS_YEARS]}", flush=True)

    s2_variants = [("RankIC", "R0_B80_TIME", p2_ric, cmap_s2), ("PLS_1", "R0_B80_TIME", p2_pls, cmap_s2), ("RankIC", "R3_TB_20_10", p2_ric, cmap_s2_tb)]
    s2_w, s2_o, s2_summs, s2_trades = {}, {}, {}, {}
    for mn, rl, pr, cm in s2_variants:
        key = f"{mn}|{rl}"
        s2_w[key], _, _ = _eval_ml_sleeve(pr, mac, idx2, days_warm, rl, cm, "exit_ms_H1d", 1.0, 15.0)
        s2_o[key], s2_summs[key], s2_trades[key] = _eval_ml_sleeve(pr, mac, idx2, days_oos, rl, cm, "exit_ms_H1d", 1.0, 15.0)
        s = s2_summs[key]
        print(f"  S2_MAC|{key:18s} | n={s['n_trades']:3d} IC={s['ic_pooled']:+.4f} bps={s['mean_bps_1x']:+6.2f} w={100*s['win_rate_1x']:4.1f}% sh(0/1/2x)={s['sh_0x']:+.2f}/{s['sh_1x']:+.2f}/{s['sh_2x']:+.2f} (fee:{s['sh_1x_feehi']:+.2f}) nT3={s['noTop3_1x']:+.2f} yr={[round(s['sh_by_year_1x'][str(y)],2) for y in OOS_YEARS]}", flush=True)

    # 4 Frozen Trials
    specs = [
        ("CLEAN_5_BASE", "R0_B80_TIME", "RankIC|R0_B80_TIME", fp2_ric, cmap_s2, "RankIC", "R0_B80_TIME", "T00003"),
        ("CLEAN_5_PLS1", "R0_B80_TIME", "PLS_1|R0_B80_TIME", fp2_pls, cmap_s2, "PLS_1", "R0_B80_TIME", "T00004"),
        ("CLEAN_5_SWAP_TB", "R5b_SWAP_ADJ", "RankIC|R3_TB_20_10", fp2_ric, cmap_s2_tb, "RankIC", "R3_TB_20_10", "T00005"),
        ("CLEAN_5_TANH", "R1_CONT_TANH", "RankIC|R0_B80_TIME", fp2_ric, cmap_s2, "RankIC", "R0_B80_TIME", "T00006"),
    ]

    for cname, s1_rl, s2_key, fp2_arr, fp2_cm, s2_mn, s2_rl, fix_id in specs:
        print(f"\n{'='*118}\nTRIAL CANDIDATE: {cname} (S1 MLP_RG {s1_rl} + S2 {s2_key} + N4_POST + M2a_ECB30 + M2b_NFP30)\n{'='*118}", flush=True)
        keys = ["S1", "S2", "N4", "ECB30", "NFP30"]
        dw = {"S1": s1_w[s1_rl], "S2": s2_w[s2_key], "N4": z_warm["N4_POST_GOTOBI_S"], "ECB30": z_warm["M2a_ECB_STMT_EU_30M_CONT"], "NFP30": z_warm["M2b_NFP_EU_30M_FADE"]}
        do = {"S1": s1_o[s1_rl], "S2": s2_o[s2_key], "N4": z_oos["N4_POST_GOTOBI_S"], "ECB30": z_oos["M2a_ECB_STMT_EU_30M_CONT"], "NFP30": z_oos["M2b_NFP_EU_30M_FADE"]}

        # 5x5 Correlation Matrix (OOS 2020-2024, swap=1x)
        m1 = np.column_stack([do[k]["1x"] for k in keys])
        corr = np.corrcoef(m1.T)
        print("  [Corr matrix OOS 2020-2024, swap=1x]", flush=True)
        print("         " + " ".join(f"{k:>7s}" for k in keys), flush=True)
        for i, k in enumerate(keys):
            print(f"  {k:6s} " + " ".join(f"{corr[i,j]:+7.2f}" for j in range(5)), flush=True)

        port_res: dict[str, dict] = {}
        for wm in ("InvVol120d", "EW"):
            for tag in ("0x", "1x", "2x", "1x_feehi"):
                mt = np.column_stack([do[k][tag] for k in keys])
                p = _combine_port(do, keys, tag, wm, warm_map=dw)
                res = _port_metrics(p, mt, days_oos, with_boot=(tag == "1x"))
                port_res[f"{wm}_{tag}"] = res
                if tag != "1x_feehi":
                    yr_s = ",".join(f"{res['sh_by_year'][str(y)]:+.2f}" for y in OOS_YEARS)
                    ci_s = f" CI5=[{res['ci95_b5'][0]:+.2f},{res['ci95_b5'][1]:+.2f}]" if tag == "1x" else ""
                    print(f"  {wm:10s} swap={tag} | sh={res['sharpe']:+.3f} | nT3={res['noTop3']:+.2f} | DD={res['max_dd']:+.1f} | yr=[{yr_s}] | p={res['p_sign']:.3f} blkP={res['blkShuf200_p_emp']:.4f}{ci_s}", flush=True)
                else:
                    print(f"  {wm:10s} fee<$5k | sh={res['sharpe']:+.3f}", flush=True)

        # Frozen 2015-2019 (no retraining)
        fs1_w, _, _ = _eval_ml_sleeve(fp1_mlp, fx, fidx1, days_warm, s1_rl, cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)
        fs1_o, _, _ = _eval_ml_sleeve(fp1_mlp, fx, fidx1, days_oos, s1_rl, cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)
        fs2_w, _, _ = _eval_ml_sleeve(fp2_arr, mac, fidx2, days_warm, s2_rl, fp2_cm, "exit_ms_H1d", 1.0, 15.0)
        fs2_o, _, _ = _eval_ml_sleeve(fp2_arr, mac, fidx2, days_oos, s2_rl, fp2_cm, "exit_ms_H1d", 1.0, 15.0)
        fdw = {"S1": fs1_w, "S2": fs2_w, "N4": dw["N4"], "ECB30": dw["ECB30"], "NFP30": dw["NFP30"]}
        fdo = {"S1": fs1_o, "S2": fs2_o, "N4": do["N4"], "ECB30": do["ECB30"], "NFP30": do["NFP30"]}
        fp_iv1 = _combine_port(fdo, keys, "1x", "InvVol120d", warm_map=fdw)
        fp_ew1 = _combine_port(fdo, keys, "1x", "EW", warm_map=fdw)
        n_20_21 = sum(1 for d in days_oos if d < "2022")
        frozen_info = {
            "InvVol120d_1x_2020_2021": _clean_num(_sharpe(fp_iv1[:n_20_21])),
            "InvVol120d_1x_2020_2024": _clean_num(_sharpe(fp_iv1)),
            "EW_1x_2020_2021": _clean_num(_sharpe(fp_ew1[:n_20_21])),
            "EW_1x_2020_2024": _clean_num(_sharpe(fp_ew1)),
        }
        print(f"  [Frozen 2015-2019, no retrain] InvVol(1x): 20-21={frozen_info['InvVol120d_1x_2020_2021']:+.2f}, 20-24={frozen_info['InvVol120d_1x_2020_2024']:+.2f} | EW(1x): 20-21={frozen_info['EW_1x_2020_2021']:+.2f}, 20-24={frozen_info['EW_1x_2020_2024']:+.2f}", flush=True)

        # Seed dispersion across C(5,3)=10 3-seed subsets of MLP_RG
        s1_seed_sh, port_iv_seed_sh, port_ew_seed_sh = [], [], []
        for comb in itertools.combinations(range(len(SEEDS_MLP)), 3):
            pc = p1_mlp_seeds[list(comb)].mean(axis=0)
            cw_s1, _, _ = _eval_ml_sleeve(pc, fx, idx1, days_warm, s1_rl, cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)
            co_s1, cs_s1, _ = _eval_ml_sleeve(pc, fx, idx1, days_oos, s1_rl, cmap_s1, "exit_ms_H2d", math.sqrt(2.0), 10.0)
            s1_seed_sh.append(cs_s1["sh_1x"])
            dw_c = {**dw, "S1": cw_s1}
            do_c = {**do, "S1": co_s1}
            port_iv_seed_sh.append(_sharpe(_combine_port(do_c, keys, "1x", "InvVol120d", warm_map=dw_c)))
            port_ew_seed_sh.append(_sharpe(_combine_port(do_c, keys, "1x", "EW", warm_map=dw_c)))
        seed_disp = {
            "s1_sh1x_3seed_range": [_clean_num(min(s1_seed_sh)), _clean_num(max(s1_seed_sh))],
            "port_invvol_1x_3seed_range": [_clean_num(min(port_iv_seed_sh)), _clean_num(max(port_iv_seed_sh))],
            "port_ew_1x_3seed_range": [_clean_num(min(port_ew_seed_sh)), _clean_num(max(port_ew_seed_sh))],
        }
        print(f"  [Seed dispersion C(5,3)=10, swap=1x] S1={seed_disp['s1_sh1x_3seed_range']} | InvVol={seed_disp['port_invvol_1x_3seed_range']} | EW={seed_disp['port_ew_1x_3seed_range']}", flush=True)

        gate_pass = bool(
            (port_res["InvVol120d_1x"]["sharpe"] is not None and port_res["InvVol120d_1x"]["sharpe"] > 2.0)
            or (port_res["EW_1x"]["sharpe"] is not None and port_res["EW_1x"]["sharpe"] > 2.0)
        )
        baselines = _compute_baselines_for_pass(do, keys, s1_trades[s1_rl], s2_trades[s2_key], days_oos) if gate_pass else {}
        print(f"  >>> GATE (OOS 2020-2024 default swap=1x Sharpe > 2.0): {'PASS' if gate_pass else 'FAIL'}", flush=True)
        if baselines:
            print(f"  >>> BASELINES: {baselines}", flush=True)

        if do_record:
            cfg = {
                "candidate": cname,
                "sleeves": {
                    "S1_FX_TICK_H2d": {"symbols": ["EURUSD", "USDJPY"], "model": "MLP_RG", "seeds": SEEDS_MLP, "features": S1_FEATS, "rule": s1_rl, "horizon": "H2d"},
                    "S2_US_MACRO_TICK_H1d": {"symbols": ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"], "model": s2_mn, "features": S2_FEATS, "rule": s2_rl, "horizon": "H1d"},
                    "N4_POST_GOTOBI_S": {"symbol": "USDJPY", "window": "09:55->15:00 JST Short Gotobi", "swap": 0},
                    "M2a_ECB_STMT_EU_30M_CONT": {"symbol": "EURUSD", "window": "ts+5m->ts+35m CONT", "swap": 0},
                    "M2b_NFP_EU_30M_FADE": {"symbol": "EURUSD", "window": "ts+5m->ts+35m FADE", "swap": 0},
                },
                "weighting": "InvVol120d (causal, 2019 warm-up) + EW reported",
                "walk_forward": "expanding_quarterly_2020_2024_purged_2019_warmup",
                "costs": {"commission_fx_per_m": 25.0, "commission_idx_per_m": 37.5, "swap": "1x CFD default (0x/2x reported)", "latency_ms": 1000, "tick": "data_default"},
                "search_space_size": 1,
            }
            folds_out = {
                "portfolio": port_res,
                "by_sleeve": {"S1": s1_summs[s1_rl], "S2": s2_summs[s2_key], "N4": z_summs["N4_POST_GOTOBI_S"], "ECB30": z_summs["M2a_ECB_STMT_EU_30M_CONT"], "NFP30": z_summs["M2b_NFP_EU_30M_FADE"]},
                "corr_1x": [[_clean_num(corr[i, j]) for j in range(5)] for i in range(5)],
                "frozen_2015_2019": frozen_info,
                "seed_dispersion": seed_disp,
                "gate_pass": gate_pass,
            }
            tid = record(
                family="PORT5_MULTI_SLEEVE",
                config=cfg,
                folds=folds_out,
                baselines=baselines,
                seeds=SEEDS_MLP,
                fixes=fix_id,
                note=f"OOS 2020-2024 5-sleeve real-tick portfolio: {cname} (fix missing side_sel==0 skip in {fix_id}). gate_pass={gate_pass}",
            )
            print(f"  >>> RECORDED {tid} in research/trials.jsonl", flush=True)

    print(f"\nDone in {time.time() - t0:.1f}s.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-2015-2019", action="store_true")
    ap.add_argument("--run-oos", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.verify_2015_2019:
        verify_2015_2019()
    elif args.run_oos:
        run_oos(do_record=args.record)
    else:
        ap.error("Specify --verify-2015-2019 or --run-oos")


if __name__ == "__main__":
    main()
