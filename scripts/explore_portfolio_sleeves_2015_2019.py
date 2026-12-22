#!/usr/bin/env python3
"""
5-Sleeve Orthogonal Multi-Day & Macro Portfolio Stress Test (2015-2019 ONLY).
ZERO OOS 2020-2024, ZERO holdout 2025+, NOTHING written to research/trials.jsonl.

Check 0: M1 bid/ask vs real-tick `fill.py` parity audit on all 6 tick-backed symbols (H1d, H2d, H5d).
Sleeves (12 purged quarterly folds, 2017-2019, `exp_quarterly`, 1 pos/sym non-overlapping):
  - Core Tick (6 symbols, real-tick `fill.py`):
      S1_FX_TICK_H2d, S2_US_MACRO_TICK_H1d, S3_FX_TICK_MACRO_FADE_H1d, S4_US_H1d_noWk
  - Expanded 23-Symbol Multi-Asset (M1 bid/ask fills verified by Check 0):
      S1_FX_G10_H2d (+ S1b_FX_G10_H5d), S2_EQ_GLOBAL_MACRO_H1d, S3_FX_G10_MACRO_FADE_H1d (+ H2d),
      S4_EQ_GLOBAL_H1d_noWk, S5_CMD5_H2d (+ S5b_CMD5_H5d)
Models: RankIC (0 HP), Ridge_1e4, LGB_Huber (3 seeds), MLP_RG (3 seeds), ens_4.
Stress tests: swap 0x / 1x / 2x, yearly [17,18,19], no_top3 days, p_sign_perm (1000x), 5-day block shuffle (100x).
"""

from __future__ import annotations

import datetime
import gc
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
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import skip_day  # noqa: E402
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_GROUPS,
    DAILY_TAB_COLS,
    MACRO_EV_COLS,
    MACRO_TYPE_COLS,
    XM_PEERS,
    attach_m1_bidask_labels,
    build_daily_bars,
    build_daily_panel,
    build_macro_multiday_dataset,
)
from goldenforest.features import months_between  # noqa: E402

DATA_START = datetime.date(2015, 1, 1)
DATA_END = datetime.date(2019, 12, 31)
EVAL_YEARS = (2017, 2018, 2019)
SEEDS = (0, 1, 2)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
MODELS = ("RankIC", "Ridge_1e4", "LGB_Huber", "MLP_RG")
ALL_M = (*MODELS, "ens_4")


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _valid_eval_days(mkt: str = "fx") -> list[str]:
    out = []
    d = datetime.date(2017, 1, 1)
    while d <= DATA_END:
        if not skip_day(d, mkt):
            out.append(d.isoformat())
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


def _no_top3_sh(v: np.ndarray) -> float:
    if len(v) < 25:
        return math.nan
    idx = np.argsort(v)[-3:]
    vv = np.delete(v, idx)
    return _sharpe(vv)


def _p_sign_perm(dv: np.ndarray, n_perm: int = 1000, seed: int = 123) -> float:
    nz = dv[dv != 0.0]
    if len(nz) < 10:
        return 1.0
    obs = float(nz.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _block_shuffle_p_emp(dv_mat: np.ndarray, weights: np.ndarray, n_shuf: int = 100, block: int = 5, seed: int = 77) -> tuple[float, float, float]:
    """
    Null test: independently permute 5-day blocks of each sleeve (breaking cross-sleeve timing & trend
    while keeping each sleeve's autocorrelation & marginals), wait — better: randomly flip sign of 5-day
    blocks per sleeve to test whether Sharpe > 0 comes from lucky blocks. Returns (p_emp, null_mean, null_max).
    """
    T, K = dv_mat.shape
    port_obs = dv_mat @ weights
    obs_sh = _sharpe(port_obs)
    if not np.isfinite(obs_sh):
        return 1.0, math.nan, math.nan
    rng = np.random.default_rng(seed)
    n_blk = (T + block - 1) // block
    nulls = np.empty(n_shuf, dtype=np.float64)
    for b in range(n_shuf):
        flips = rng.choice(np.array([-1.0, 1.0]), size=(n_blk, K))
        rep = np.repeat(flips, block, axis=0)[:T, :]
        p_b = (dv_mat * rep) @ weights
        nulls[b] = _sharpe(p_b)
    p_emp = float((np.sum(nulls >= obs_sh) + 1) / (n_shuf + 1))
    return p_emp, float(np.nanmean(nulls)), float(np.nanmax(nulls))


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


def _fold_cuts() -> list[tuple[int, int, int]]:
    cuts = []
    tr_start = _utc_ms(2015, 1, 1)
    for y in EVAL_YEARS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            cuts.append((tr_start, cut, end))
    return cuts


def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med)
    Xe = np.where(np.isfinite(X_ev), X_ev, med)
    mu = Xt.mean(axis=0)
    sd = Xt.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return Xt, Xe, np.clip((Xt - mu) / sd, -5.0, 5.0), np.clip((Xe - mu) / sd, -5.0, 5.0)


def _fit_pred(model_name: str, Xt, Xe, Xtz, Xez, y_tr, w_tr, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if model_name == "RankIC":
        ics = np.array([_spearman(Xtz[:, j], y_tr, min_n=30) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        denom = float(np.sum(np.abs(ics)))
        if denom <= 1e-12:
            return np.zeros(len(Xt)), np.zeros(len(Xe))
        return (Xtz @ ics) / denom, (Xez @ ics) / denom
    if model_name == "Ridge_1e4":
        ws = np.sqrt(w_tr)
        Xw = Xtz * ws[:, None]
        yw = y_tr * ws
        alpha = 1e4 if len(y_tr) > 2000 else 1e3
        beta = np.linalg.solve(Xw.T @ Xw + alpha * np.eye(Xtz.shape[1]), Xw.T @ yw)
        return Xtz @ beta, Xez @ beta
    if model_name == "LGB_Huber":
        m = lgb.LGBMRegressor(
            objective="huber", n_estimators=150, learning_rate=0.03,
            num_leaves=7, max_depth=3, min_child_samples=max(25, min(80, len(y_tr) // 25)),
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=15.0, n_jobs=-1, verbose=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)
    if model_name == "MLP_RG":
        qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=seed)
        Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
        Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
        m = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
            n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=seed,
        )
        m.fit(Xq_tr, y_tr)
        return m.predict(Xq_tr), m.predict(Xq_ev)
    raise ValueError(model_name)


def _load_or_build_expanded():
    """Load cached real-tick core panels + build/cache expanded 23-symbol M1 bid/ask panels."""
    d_dir = ROOT / "data" / "derived"
    out = {}
    # 1. Core tick panels (already cached from previous run)
    for g in ("US_IDX", "FX", "XAUUSD"):
        dp = pl.read_parquet(d_dir / f"daily_panel_{g}_2015_2019.parquet")
        mp = pl.read_parquet(d_dir / f"macro_multiday_{g}_2015_2019.parquet")
        # Add exact cfd2 = 2*cfd - noswap and deterministic event-type flags
        for H in ("H1d", "H2d", "H5d"):
            dp = dp.with_columns(
                (2.0 * pl.col(f"r_long_cfd_{H}") - pl.col(f"r_long_noswap_{H}")).alias(f"r_long_cfd2_{H}"),
                (2.0 * pl.col(f"r_short_cfd_{H}") - pl.col(f"r_short_noswap_{H}")).alias(f"r_short_cfd2_{H}"),
            )
            mp = mp.with_columns(
                (2.0 * pl.col(f"r_long_cfd_{H}") - pl.col(f"r_long_noswap_{H}")).alias(f"r_long_cfd2_{H}"),
                (2.0 * pl.col(f"r_short_cfd_{H}") - pl.col(f"r_short_noswap_{H}")).alias(f"r_short_cfd2_{H}"),
                (2.0 * pl.col(f"r_al_cfd_{H}") - pl.col(f"r_al_noswap_{H}")).alias(f"r_al_cfd2_{H}"),
                (2.0 * pl.col(f"r_fade_cfd_{H}") - pl.col(f"r_fade_noswap_{H}")).alias(f"r_fade_cfd2_{H}"),
            )
        for col in MACRO_TYPE_COLS:
            if col not in mp.columns:
                ev_n = col[len("ev_is_"):]
                mp = mp.with_columns((pl.col("event") == ev_n).cast(pl.Float64).alias(col))
        out[f"tick_daily_{g}"] = dp
        out[f"tick_macro_{g}"] = mp

    # 2. Expanded panels (FX_G10, EQ_GLOBAL, CMD_5)
    need_exp = any(
        not (d_dir / f"port_{k}_2015_2019.parquet").exists()
        for k in ("daily_FX_G10", "daily_EQ_GLOBAL", "daily_CMD_5", "macro_FX_G10", "macro_EQ_GLOBAL")
    )
    peer_cache: dict[str, pl.DataFrame] = {}
    if need_exp:
        all_months = months_between(datetime.date(2014, 1, 1), DATA_END)
        all_syms = sorted(set((*XM_PEERS, *DAILY_GROUPS["FX_G10"], *DAILY_GROUPS["EQ_GLOBAL"], *DAILY_GROUPS["CMD_5"])))
        print(f"Preloading {len(all_syms)} daily bars (2014-01..2019-12)...", flush=True)
        tp = time.time()
        for s in all_syms:
            peer_cache[s] = build_daily_bars(s, all_months, root=ROOT)
        print(f"Loaded {len(all_syms)} daily bars in {time.time() - tp:.1f}s", flush=True)

    for grp in ("FX_G10", "EQ_GLOBAL", "CMD_5"):
        dp_p = d_dir / f"port_daily_{grp}_2015_2019.parquet"
        if dp_p.exists():
            dp = pl.read_parquet(dp_p)
            print(f"Loaded cached port_daily_{grp}: {dp.height:,} rows", flush=True)
        else:
            t0 = time.time()
            dp = build_daily_panel(grp, DATA_START, DATA_END, warmup_months=12, root=ROOT, peer_cache=peer_cache)
            dp = attach_m1_bidask_labels(dp, horizons=("H1d", "H2d", "H5d"), root=ROOT, is_macro=False)
            assert int(dp["year"].max()) <= 2019 and int(dp["dec_ms"].max()) < MAX_2019_END_MS
            dp.write_parquet(dp_p)
            print(f"Built & cached port_daily_{grp}: {dp.height:,} rows ({time.time() - t0:.1f}s)", flush=True)
        out[f"exp_daily_{grp}"] = dp

        if grp in ("FX_G10", "EQ_GLOBAL"):
            mp_p = d_dir / f"port_macro_{grp}_2015_2019.parquet"
            if mp_p.exists():
                mp = pl.read_parquet(mp_p)
                print(f"Loaded cached port_macro_{grp}: {mp.height:,} rows", flush=True)
            else:
                t0 = time.time()
                mp = build_macro_multiday_dataset(grp, dp, DATA_START, DATA_END, root=ROOT)
                mp = attach_m1_bidask_labels(mp, horizons=("H1d", "H2d", "H5d"), root=ROOT, is_macro=True)
                assert int(mp["year"].max()) <= 2019 and int(mp["dec_ms"].max()) < MAX_2019_END_MS
                mp.write_parquet(mp_p)
                print(f"Built & cached port_macro_{grp}: {mp.height:,} rows ({time.time() - t0:.1f}s)", flush=True)
            out[f"exp_macro_{grp}"] = mp

    peer_cache.clear()
    gc.collect()
    return out


def _check0_parity(data: dict) -> None:
    print(f"\n{'='*110}\nCHECK 0: M1 BID/ASK vs REAL-TICK `fill.py` PARITY AUDIT (6 tick-backed symbols, 2015-2019)\n{'='*110}", flush=True)
    pairs = [
        ("tick_daily_US_IDX", "exp_daily_EQ_GLOBAL"),
        ("tick_daily_FX", "exp_daily_FX_G10"),
        ("tick_daily_XAUUSD", "exp_daily_CMD_5"),
    ]
    for H in ("H1d", "H2d", "H5d"):
        rs_tk, rs_m1 = [], []
        nd_m1 = 0; tot_m1 = 0
        for tk_k, ex_k in pairs:
            tk = data[tk_k].select("symbol", "ny_date", f"no_data_{H}", pl.col(f"r_long_noswap_{H}").alias("rtk"))
            ex = data[ex_k].select("symbol", "ny_date", pl.col(f"no_data_{H}").alias("ndm"), pl.col(f"r_long_noswap_{H}").alias("rm1"))
            j = tk.join(ex, on=["symbol", "ny_date"], how="inner")
            tot_m1 += j.height
            nd_m1 += int(j["ndm"].sum())
            ok = j.filter((pl.col(f"no_data_{H}") == 0) & (pl.col("ndm") == 0))
            rs_tk.append(ok["rtk"].to_numpy())
            rs_m1.append(ok["rm1"].to_numpy())
        a = np.concatenate(rs_tk); b = np.concatenate(rs_m1)
        corr = float(np.corrcoef(a, b)[0, 1])
        diff = b - a
        print(
            f"  {H} | n={len(a):,} | corr={corr:.6f} | mean(m1-tick)={diff.mean():+.5f} R | "
            f"med|diff|={np.median(np.abs(diff)):.5f} R | m1 no_data={nd_m1}/{tot_m1} ({nd_m1/max(tot_m1,1)*100:.2f}%)",
            flush=True,
        )


def _sim_abs(preds_rk, syms, dec_ms, exit_ms, days, rl, rs, days_all, q_hi=0.80, q_lo=0.20, no_wknd=None):
    order = np.argsort(dec_ms, kind="stable")
    busy: dict[str, int] = {}
    t_r, t_d = [], []
    for i in order:
        if no_wknd is not None and no_wknd[i]:
            continue
        p = preds_rk[i]
        if not np.isfinite(p):
            continue
        sym = str(syms[i]); t = int(dec_ms[i])
        if t < busy.get(sym, -1) or exit_ms[i] <= t:
            continue
        if p >= q_hi and np.isfinite(rl[i]):
            t_r.append(float(rl[i])); t_d.append(str(days[i])); busy[sym] = int(exit_ms[i])
        elif p <= q_lo and np.isfinite(rs[i]):
            t_r.append(float(rs[i])); t_d.append(str(days[i])); busy[sym] = int(exit_ms[i])
    return _daily_series(days_all, np.asarray(t_d), np.asarray(t_r)), len(t_r)


def _sim_xs(preds, syms, dec_ms, exit_ms, days, rl, rs, days_all, top_k=2, no_wknd=None):
    """Cross-sectional: each day go Long top_k & Short bottom_k predicted symbols (1 pos/sym, non-overlapping)."""
    u_days = np.unique(days)
    order_days = np.sort(u_days)
    day_buckets: dict[str, list[int]] = {}
    for i, d in enumerate(days):
        day_buckets.setdefault(str(d), []).append(i)
    busy: dict[str, int] = {}
    t_r, t_d = [], []
    for d in order_days:
        idxs = [i for i in day_buckets[str(d)] if np.isfinite(preds[i]) and exit_ms[i] > dec_ms[i] and (no_wknd is None or not no_wknd[i])]
        if len(idxs) < 2 * top_k:
            continue
        # Only rank eligible symbols that are not currently busy
        avail = [i for i in idxs if int(dec_ms[i]) >= busy.get(str(syms[i]), -1)]
        if len(avail) < 2 * top_k:
            continue
        av = np.asarray(avail)
        sc = preds[av]
        ord_s = np.argsort(sc)
        bots = av[ord_s[:top_k]]
        tops = av[ord_s[-top_k:]]
        for i in tops:
            if np.isfinite(rl[i]):
                t_r.append(float(rl[i])); t_d.append(str(d)); busy[str(syms[i])] = int(exit_ms[i])
        for i in bots:
            if np.isfinite(rs[i]):
                t_r.append(float(rs[i])); t_d.append(str(d)); busy[str(syms[i])] = int(exit_ms[i])
    return _daily_series(days_all, np.asarray(t_d), np.asarray(t_r)), len(t_r)


def _run_sleeve(
    name: str,
    df: pl.DataFrame,
    H: str,
    feat_cols: list[str],
    days_all: list[str],
    *,
    is_macro: bool = False,
    macro_target: str = "al",  # "al" (follow) or "fade"
    no_wknd: bool = False,
    xs_k: int | None = None,
    print_drivers: bool = False,
) -> tuple[list[dict], dict[str, dict[str, np.ndarray]]]:
    """Return (summary_rows, daily_series[model][swap_tag])."""
    t0 = time.time()
    d = df.filter(pl.col(f"no_data_{H}") == 0).sort("dec_ms", "symbol")
    X_all = d.select(feat_cols).to_numpy().astype(np.float64)
    dec_ms = d["dec_ms"].to_numpy().astype(np.int64)
    ex_ms = d[f"exit_ms_{H}"].to_numpy().astype(np.int64)
    days = d["ny_date"].cast(pl.String).to_numpy()
    years = d["year"].to_numpy().astype(np.int32)
    syms = d["symbol"].to_numpy()
    wknd = (d[f"crosses_wknd_{H}"].to_numpy() == 1) if no_wknd else None

    if is_macro:
        if macro_target == "fade":
            r0_p, r0_n = d[f"r_fade_noswap_{H}"].to_numpy(), d[f"r_al_noswap_{H}"].to_numpy()
            r1_p, r1_n = d[f"r_fade_cfd_{H}"].to_numpy(), d[f"r_al_cfd_{H}"].to_numpy()
            r2_p, r2_n = d[f"r_fade_cfd2_{H}"].to_numpy(), d[f"r_al_cfd2_{H}"].to_numpy()
        else:
            r0_p, r0_n = d[f"r_al_noswap_{H}"].to_numpy(), d[f"r_fade_noswap_{H}"].to_numpy()
            r1_p, r1_n = d[f"r_al_cfd_{H}"].to_numpy(), d[f"r_fade_cfd_{H}"].to_numpy()
            r2_p, r2_n = d[f"r_al_cfd2_{H}"].to_numpy(), d[f"r_fade_cfd2_{H}"].to_numpy()
        y_all = r0_p.astype(np.float64)
    else:
        r0_p, r0_n = d[f"r_long_noswap_{H}"].to_numpy(), d[f"r_short_noswap_{H}"].to_numpy()
        r1_p, r1_n = d[f"r_long_cfd_{H}"].to_numpy(), d[f"r_short_cfd_{H}"].to_numpy()
        r2_p, r2_n = d[f"r_long_cfd2_{H}"].to_numpy(), d[f"r_short_cfd2_{H}"].to_numpy()
        y_all = 0.5 * (r0_p - r0_n)

    eval_mask = np.isin(years, EVAL_YEARS)
    eval_idx = np.flatnonzero(eval_mask)
    eval_pos = np.full(len(y_all), -1, dtype=np.int64)
    eval_pos[eval_idx] = np.arange(len(eval_idx))

    preds_map = {m: np.full(len(eval_idx), np.nan) for m in MODELS}
    z_map = {m: np.full(len(eval_idx), np.nan) for m in MODELS}
    gaps_map = {m: [] for m in MODELS}
    feat_ic_folds = []

    for tr_start, cut, end in _fold_cuts():
        tr_m = (dec_ms >= tr_start) & (ex_ms > 0) & (ex_ms < cut) & np.isfinite(y_all)
        ev_m = (dec_ms >= cut) & (dec_ms < end) & eval_mask
        if tr_m.sum() < 80 or ev_m.sum() == 0:
            continue
        Xt, Xe, Xtz, Xez = _prep_xy(X_all[tr_m], X_all[ev_m])
        y_tr = y_all[tr_m]
        _, inv, cnts = np.unique(days[tr_m], return_inverse=True, return_counts=True)
        w_tr = 1.0 / cnts[inv].astype(np.float64)
        ev_p = eval_pos[ev_m]

        if print_drivers:
            feat_ic_folds.append(np.array([_spearman(Xtz[:, j], y_tr, min_n=30) for j in range(Xtz.shape[1])]))

        for mn in MODELS:
            ms = (0,) if mn in ("RankIC", "Ridge_1e4") else SEEDS
            tp_acc = np.zeros(len(y_tr)); ep_acc = np.zeros(len(ev_p))
            for sd in ms:
                tp, ep = _fit_pred(mn, Xt, Xe, Xtz, Xez, y_tr, w_tr, sd)
                tp_acc += tp; ep_acc += ep
            tp_acc /= len(ms); ep_acc /= len(ms)
            preds_map[mn][ev_p] = ep_acc
            mu_p, sd_p = float(np.nanmean(tp_acc)), float(np.nanstd(tp_acc))
            z_map[mn][ev_p] = (ep_acc - mu_p) / sd_p if sd_p > 1e-12 else 0.0
            it, ie = _spearman(tp_acc, y_tr), _spearman(ep_acc, y_all[ev_m])
            if np.isfinite(it) and np.isfinite(ie):
                gaps_map[mn].append(it - ie)

    preds_map["ens_4"] = np.nanmean(np.vstack([z_map[m] for m in MODELS]), axis=0)
    gaps_map["ens_4"] = []

    if print_drivers and feat_ic_folds:
        mat = np.vstack(feat_ic_folds)
        mean_ic = np.nanmean(mat, axis=0)
        order = np.argsort(np.abs(mean_ic))[::-1][:8]
        print(f"  [Top 8 train-IC drivers: {name}]", flush=True)
        for j in order:
            col_v = mat[:, j]
            sgn = 1 if mean_ic[j] >= 0 else -1
            stab = int(np.sum(np.sign(col_v) == sgn))
            print(f"    {feat_cols[j]:28s}: mean_tr_IC={mean_ic[j]:+.4f} ({stab}/{len(feat_ic_folds)} folds same sign)", flush=True)

    ev_y = y_all[eval_idx]; ev_d = days[eval_idx]; ev_yr = years[eval_idx]
    ev_s = syms[eval_idx]; ev_dm = dec_ms[eval_idx]; ev_em = ex_ms[eval_idx]
    ev_wk = wknd[eval_idx] if wknd is not None else None
    ev_r = {"0x": (r0_p[eval_idx], r0_n[eval_idx]), "1x": (r1_p[eval_idx], r1_n[eval_idx]), "2x": (r2_p[eval_idx], r2_n[eval_idx])}

    print(f"\n  [{name:26s}] n_ev={len(eval_idx):,} ({d['symbol'].n_unique()} syms) done in {time.time() - t0:.1f}s", flush=True)
    rows = []
    dvs: dict[str, dict[str, np.ndarray]] = {}
    for mn in ALL_M:
        p = preds_map[mn]
        ic = _spearman(p, ev_y)
        yic = [_spearman(p[ev_yr == yr], ev_y[ev_yr == yr]) for yr in EVAL_YEARS]
        gap = float(np.nanmean(gaps_map[mn])) if gaps_map[mn] else math.nan
        dvs[mn] = {}
        mode_tag = f"XS{xs_k}" if xs_k is not None else "B80"
        shs, ps, n_tr = {}, {}, 0
        for tag in ("0x", "1x", "2x"):
            rp, rn = ev_r[tag]
            if xs_k is not None:
                dv, nt = _sim_xs(p, ev_s, ev_dm, ev_em, ev_d, rp, rn, days_all, top_k=xs_k, no_wknd=ev_wk)
            else:
                rk = _causal_roll_ranks(p, ev_d, 120)
                dv, nt = _sim_abs(rk, ev_s, ev_dm, ev_em, ev_d, rp, rn, days_all, 0.80, 0.20, no_wknd=ev_wk)
            dvs[mn][tag] = dv
            shs[tag] = _sharpe(dv)
            ps[tag] = _p_sign_perm(dv, 1000, 123)
            if tag == "0x":
                n_tr = nt
        yr_sh = [_sharpe(dvs[mn]["0x"][[k for k, ds in enumerate(days_all) if ds.startswith(f"{yr}-")]]) for yr in EVAL_YEARS]
        nt3 = _no_top3_sh(dvs[mn]["0x"])
        print(
            f"    {mn:9s} ({mode_tag}) | IC={ic:+.4f} [{yic[0]:+.3f},{yic[1]:+.3f},{yic[2]:+.3f}] gap={gap:+.3f} | "
            f"n={n_tr:4d} sh(0/1/2x)={shs['0x']:+.2f}/{shs['1x']:+.2f}/{shs['2x']:+.2f} "
            f"p(0/1x)={ps['0x']:.3f}/{ps['1x']:.3f} yr=[{yr_sh[0]:+.2f},{yr_sh[1]:+.2f},{yr_sh[2]:+.2f}] noTop3={nt3:+.2f}",
            flush=True,
        )
        rows.append({
            "sleeve": name, "H": H, "mode": mode_tag, "model": mn, "n_syms": int(d["symbol"].n_unique()),
            "ic": ic, "ic_17": yic[0], "ic_18": yic[1], "ic_19": yic[2], "gap": gap,
            "n_trades": n_tr, "sh_0x": shs["0x"], "sh_1x": shs["1x"], "sh_2x": shs["2x"],
            "p_0x": ps["0x"], "p_1x": ps["1x"], "p_2x": ps["2x"],
            "yr_sh_0x": str([round(x, 2) if np.isfinite(x) else None for x in yr_sh]),
            "no_top3_0x": nt3,
        })
    return rows, dvs


def _eval_portfolio(pname: str, sleeve_names: list[str], dv_dict: dict[str, dict[str, dict[str, np.ndarray]]], model_name: str, days_all: list[str]) -> None:
    print(f"\n{'='*110}\n{pname} | model={model_name} | sleeves={sleeve_names}\n{'='*110}", flush=True)
    # Daily return correlation matrix (swap=0x)
    mat0 = np.column_stack([dv_dict[s][model_name]["0x"] for s in sleeve_names])
    # Normalize each sleeve strictly causally using trailing 120d std (InvVol) OR simple EW fixed std
    print("  [Daily return correlation matrix (2017-2019, swap=0x)]", flush=True)
    corr = np.corrcoef(mat0.T)
    header = "  " + " " * 26 + " ".join(f"{s[:7]:>7s}" for s in sleeve_names)
    print(header, flush=True)
    for i, s in enumerate(sleeve_names):
        vals = " ".join(f"{corr[i, j]:+7.2f}" for j in range(len(sleeve_names)))
        print(f"  {s:26s} {vals}", flush=True)

    for weight_mode in ("EW", "InvVol120d"):
        parts = []
        for tag in ("0x", "1x", "2x"):
            m_tag = np.column_stack([dv_dict[s][model_name][tag] for s in sleeve_names])
            T, K = m_tag.shape
            if weight_mode == "EW":
                # Fixed equal weight on raw R returns
                w = np.ones((T, K), dtype=np.float64) / float(K)
                p = np.sum(m_tag * w, axis=1)
                w_vec = np.ones(K, dtype=np.float64) / float(K)
            else:
                # Strictly causal trailing 120d inverse-vol weighting (uses strictly prior days [t-120, t))
                p = np.zeros(T, dtype=np.float64)
                for t in range(T):
                    if t < 30:
                        wt = np.ones(K) / float(K)
                    else:
                        lo = max(0, t - 120)
                        sds = np.std(m_tag[lo:t, :], axis=0, ddof=1)
                        inv = np.where(sds > 1e-8, 1.0 / sds, 0.0)
                        wt = inv / inv.sum() if inv.sum() > 0 else np.ones(K) / float(K)
                    p[t] = float(np.dot(m_tag[t, :], wt))
                w_vec = np.ones(K, dtype=np.float64) / float(K)
            sh = _sharpe(p)
            nt3 = _no_top3_sh(p)
            pm = _p_sign_perm(p, 1000, 123)
            yr_sh = [_sharpe(p[[k for k, ds in enumerate(days_all) if ds.startswith(f"{yr}-")]]) for yr in EVAL_YEARS]
            p_emp, n_mu, n_max = _block_shuffle_p_emp(m_tag, w_vec, n_shuf=100, block=5, seed=77)
            parts.append((tag, sh, nt3, pm, yr_sh, p_emp, n_mu, n_max))
        for tag, sh, nt3, pm, yr_sh, p_emp, n_mu, n_max in parts:
            print(
                f"  {weight_mode:10s} swap={tag} | sh={sh:+.2f} | noTop3={nt3:+.2f} | "
                f"yr=[{yr_sh[0]:+.2f},{yr_sh[1]:+.2f},{yr_sh[2]:+.2f}] | "
                f"p_sign={pm:.3f} | blkShuf100: p_emp={p_emp:.4f} null={n_mu:+.2f} max={n_max:+.2f}",
                flush=True,
            )


def main() -> None:
    t0 = time.time()
    print("=== 5-SLEEVE ORTHOGONAL PORTFOLIO STRESS TEST (2015-2019 ONLY) ===", flush=True)
    data = _load_or_build_expanded()
    _check0_parity(data)

    days_all = _valid_eval_days("fx")
    macro_feats = [*DAILY_TAB_COLS, *MACRO_EV_COLS, *MACRO_TYPE_COLS]
    all_rows: list[dict] = []
    dv_dict: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    print(f"\n{'='*110}\nEVALUATING INDIVIDUAL SLEEVES (exp_quarterly, 2017-2019 purged)\n{'='*110}", flush=True)
    specs = [
        # Core Tick (6 symbols, real-tick fill.py)
        ("S1_FX_TICK_H2d",          data["tick_daily_FX"],        "H2d", DAILY_TAB_COLS, False, "al",   False, None, False),
        ("S2_US_MACRO_TICK_H1d",    data["tick_macro_US_IDX"],    "H1d", macro_feats,    True,  "al",   False, None, True),
        ("S3_FX_TICK_MAC_FADE_H1d", data["tick_macro_FX"],        "H1d", macro_feats,    True,  "fade", False, None, False),
        ("S4_US_H1d_noWk",          data["tick_daily_US_IDX"],    "H1d", DAILY_TAB_COLS, False, "al",   True,  None, False),
        # Expanded 23-Symbol Multi-Asset (verified M1 bid/ask fills)
        ("S1_FX_G10_H2d_B80",       data["exp_daily_FX_G10"],     "H2d", DAILY_TAB_COLS, False, "al",   False, None, True),
        ("S1_FX_G10_H2d_XS2",       data["exp_daily_FX_G10"],     "H2d", DAILY_TAB_COLS, False, "al",   False, 2,    False),
        ("S1b_FX_G10_H5d_B80",      data["exp_daily_FX_G10"],     "H5d", DAILY_TAB_COLS, False, "al",   False, None, False),
        ("S2_EQ_GLOB_MAC_H1d",      data["exp_macro_EQ_GLOBAL"],  "H1d", macro_feats,    True,  "al",   False, None, False),
        ("S3_FX_G10_MAC_FADE_H1d",  data["exp_macro_FX_G10"],     "H1d", macro_feats,    True,  "fade", False, None, False),
        ("S3b_FX_G10_MAC_FADE_H2d", data["exp_macro_FX_G10"],     "H2d", macro_feats,    True,  "fade", False, None, False),
        ("S4_EQ_GLOB_H1d_noWk_B80", data["exp_daily_EQ_GLOBAL"],  "H1d", DAILY_TAB_COLS, False, "al",   True,  None, False),
        ("S4_EQ_GLOB_H1d_noWk_XS2", data["exp_daily_EQ_GLOBAL"],  "H1d", DAILY_TAB_COLS, False, "al",   True,  2,    False),
        ("S5_CMD5_H2d_B80",         data["exp_daily_CMD_5"],      "H2d", DAILY_TAB_COLS, False, "al",   False, None, False),
        ("S5_CMD5_H2d_XS1",         data["exp_daily_CMD_5"],      "H2d", DAILY_TAB_COLS, False, "al",   False, 1,    False),
        ("S5b_CMD5_H5d_B80",        data["exp_daily_CMD_5"],      "H5d", DAILY_TAB_COLS, False, "al",   False, None, False),
    ]
    for sname, sdf, H, fcols, is_mac, mtgt, nowk, xsk, pdri in specs:
        r, dv = _run_sleeve(sname, sdf, H, fcols, days_all, is_macro=is_mac, macro_target=mtgt, no_wknd=nowk, xs_k=xsk, print_drivers=pdri)
        all_rows.extend(r)
        dv_dict[sname] = dv

    out_csv = ROOT / "data" / "derived" / "explore_portfolio_sleeves_2015_2019.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {len(all_rows)} sleeve rows -> {out_csv.name}", flush=True)

    # Assemble strictly causal Portfolios (ZERO in-sample weight fitting!)
    core_sleeves = ["S1_FX_TICK_H2d", "S2_US_MACRO_TICK_H1d", "S3_FX_TICK_MAC_FADE_H1d", "S4_US_H1d_noWk"]
    exp_sleeves_b80 = ["S1_FX_G10_H2d_B80", "S2_EQ_GLOB_MAC_H1d", "S3_FX_G10_MAC_FADE_H1d", "S4_EQ_GLOB_H1d_noWk_B80", "S5_CMD5_H2d_B80"]
    exp_sleeves_xs = ["S1_FX_G10_H2d_XS2", "S2_EQ_GLOB_MAC_H1d", "S3_FX_G10_MAC_FADE_H1d", "S4_EQ_GLOB_H1d_noWk_XS2", "S5_CMD5_H2d_XS1"]
    exp_top4 = ["S1_FX_G10_H2d_B80", "S2_EQ_GLOB_MAC_H1d", "S3_FX_G10_MAC_FADE_H1d", "S4_EQ_GLOB_H1d_noWk_B80"]

    for mn in ("RankIC", "ens_4", "LGB_Huber", "MLP_RG"):
        _eval_portfolio("PORTFOLIO A — 100% REAL-TICK CORE (4 sleeves)", core_sleeves, dv_dict, mn, days_all)
    for mn in ("RankIC", "ens_4", "LGB_Huber", "MLP_RG"):
        _eval_portfolio("PORTFOLIO B — EXPANDED 23-SYM B80 (5 sleeves)", exp_sleeves_b80, dv_dict, mn, days_all)
    for mn in ("RankIC", "ens_4"):
        _eval_portfolio("PORTFOLIO B-XS — EXPANDED 23-SYM XS (5 sleeves)", exp_sleeves_xs, dv_dict, mn, days_all)
    for mn in ("RankIC", "ens_4"):
        _eval_portfolio("PORTFOLIO B-4 — EXPANDED 4 SLEEVES (no CMD5)", exp_top4, dv_dict, mn, days_all)

    print(f"\nTotal runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
