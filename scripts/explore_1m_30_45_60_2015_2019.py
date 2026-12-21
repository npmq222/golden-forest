#!/usr/bin/env python3
"""
Continuous 1-minute decision-grid exploration for holding horizons H in {30, 45, 60} min
strictly inside 2015-2019 (zero OOS 2020-2024, zero holdout 2025+, nothing in research/trials.jsonl).

Pipeline:
1. Build shared 1m cross-asset peer table (`build_1m_peer_table`) for 2014-12..2019-12.
2. Process 1 symbol at a time: EURUSD, USDJPY, USA30IDXUSD, USATECHIDXUSD, USA500IDXUSD.
   - Build causal 1m features (`st1_*`, `ib1_*`, `ms1_*`, `xm1_*`, `cal1_*`, `dy_*`).
   - Filter causal decision rows (08:00-14:55 NY, skip_day, is_bad_day, R_H >= 5 * cost_1m).
   - 5-year LOYO (val_yr in 2015..2019): train stride=5m, validate ALL 1m rows.
   - Models: RankIC (0 HP), Ridge (1e4, 1e5), LightGBM (depth=4, nl=15, mcs=200, 2 seeds).
   - Strictly causal daily rolling 20-day thresholds for tail_p in {0.01, 0.02, 0.05}.
   - 1-pass REAL-TICK simulation (`fill.py`, 1s latency, commission_per_m) for time / sl1_notp / tp2_sl1.
3. Save summary -> data/derived/explore_1m_30_45_60_2015_2019.csv
   and top-config trades -> data/derived/explore_1m_trades_2015_2019.parquet.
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
from scipy.stats import rankdata

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import NY, is_bad_day, skip_day  # noqa: E402
from goldenforest.events import commission_per_m  # noqa: E402
from goldenforest.features import months_between  # noqa: E402
from goldenforest.features_1m import (  # noqa: E402
    attach_1m_context,
    build_1m_peer_table,
    build_1m_symbol_features,
    feature_columns_1m,
    load_daily_context_1m,
    load_m1_ohlc,
)
from goldenforest.fill import Costs, Order, flat_by, in_rollover, simulate  # noqa: E402
from goldenforest.stats import clusters, sign_permutation_p, stationary_bootstrap_ci  # noqa: E402

SYMS = ["EURUSD", "USDJPY", "USA30IDXUSD", "USATECHIDXUSD", "USA500IDXUSD"]
INDEX_SYMS = {"USA30IDXUSD", "USATECHIDXUSD", "USA500IDXUSD"}
HS = (30, 45, 60)
YEARS = (2015, 2016, 2017, 2018, 2019)
TAIL_PS = (0.01, 0.02, 0.05)
MODELS = ("RankIC", "Ridge_1e4", "Ridge_1e5", "LGB")
STRIDE_TRAIN = 5


def _fast_spearman(x: np.ndarray, y: np.ndarray, min_n: int = 50) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    rx = rankdata(x[ok])
    ry = rankdata(y[ok])
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / den) if den > 0 else math.nan


def _daily_vec(days_all: list[int], td: np.ndarray, tp: np.ndarray) -> np.ndarray:
    if len(tp) == 0:
        return np.zeros(len(days_all), dtype=np.float64)
    s = pd.Series(tp).groupby(td).sum()
    return np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)


def _sharpe(v: np.ndarray) -> float:
    if len(v) < 20:
        return math.nan
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _fit_prep(X: np.ndarray) -> tuple:
    p = X.shape[1]
    keep = np.zeros(p, dtype=bool)
    med = np.zeros(p, dtype=np.float64)
    lo = np.zeros(p, dtype=np.float64)
    hi = np.zeros(p, dtype=np.float64)
    mu = np.zeros(p, dtype=np.float64)
    sd = np.ones(p, dtype=np.float64)
    for j in range(p):
        c = X[:, j]
        ok = np.isfinite(c)
        if ok.sum() < max(100, int(0.15 * len(c))):
            continue
        v = c[ok]
        s0 = float(np.std(v))
        if not (s0 > 1e-12):
            continue
        keep[j] = True
        med[j] = float(np.median(v))
        lo[j], hi[j] = float(np.quantile(v, 0.005)), float(np.quantile(v, 0.995))
        cl = np.clip(np.where(ok, c, med[j]), lo[j], hi[j])
        mu[j] = float(cl.mean())
        s = float(cl.std())
        sd[j] = s if s > 1e-12 else 1.0
    return (np.flatnonzero(keep), med, lo, hi, mu, sd)


def _app_prep(X: np.ndarray, st: tuple) -> np.ndarray:
    idx, med, lo, hi, mu, sd = st
    out = np.empty((X.shape[0], len(idx)), dtype=np.float32)
    for k, j in enumerate(idx):
        col = X[:, j]
        x = np.where(np.isfinite(col), col, med[j])
        x = np.clip(x, lo[j], hi[j])
        out[:, k] = ((x - mu[j]) / sd[j]).astype(np.float32)
    return out


def _fit_linear_models(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, feat_names: list[str]) -> dict:
    st = _fit_prep(Xtr)
    idx_kept = st[0]
    Xs = _app_prep(Xtr, st)
    Xv = _app_prep(Xva, st)
    yc = np.clip(ytr, -4.0, 4.0).astype(np.float64)
    p = Xs.shape[1]
    res = {}

    # RankIC (0 hyperparameters!)
    signs = np.zeros(p, dtype=np.float64)
    for k in range(p):
        ic = _fast_spearman(Xs[:, k], yc, min_n=100)
        if np.isfinite(ic) and abs(ic) > 0:
            signs[k] = 1.0 if ic > 0 else -1.0
    den = max(float(np.sum(np.abs(signs))), 1.0)
    res["RankIC"] = (
        ((Xs @ signs) / den).astype(np.float32),
        ((Xv @ signs) / den).astype(np.float32),
        None,
    )

    # Ridge 1e4 and 1e5
    Xs64 = Xs.astype(np.float64)
    ym = float(yc.mean())
    yc0 = yc - ym
    xtx = Xs64.T @ Xs64
    xty = Xs64.T @ yc0
    for lbl, alpha in (("Ridge_1e4", 1e4), ("Ridge_1e5", 1e5)):
        A = xtx.copy()
        A[np.diag_indices(p)] += alpha
        coef = np.linalg.solve(A, xty)
        ptr = (Xs64 @ coef + ym).astype(np.float32)
        pva = (Xv.astype(np.float64) @ coef + ym).astype(np.float32)
        full_coef = np.zeros(len(feat_names), dtype=np.float64)
        for k, j in enumerate(idx_kept):
            full_coef[j] = coef[k]
        res[lbl] = (ptr, pva, full_coef)
    return res


def _fit_lgb(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yc = np.clip(ytr, -4.0, 4.0).astype(np.float32)
    ptrs, pvas, gains = [], [], []
    for seed in (0, 1):
        m = lgb.LGBMRegressor(
            n_estimators=150,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=200,
            max_bin=63,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=5.0,
            reg_lambda=50.0,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        )
        m.fit(Xtr, yc)
        ptrs.append(m.predict(Xtr).astype(np.float32))
        pvas.append(m.predict(Xva).astype(np.float32))
        gains.append(m.booster_.feature_importance(importance_type="gain"))
    return np.mean(ptrs, axis=0), np.mean(pvas, axis=0), np.mean(gains, axis=0)


def _emit_causal_orders(
    dec_ms: np.ndarray,
    day_ord: np.ndarray,
    mid_dec: np.ndarray,
    r_h: np.ndarray,
    cost_1m: np.ndarray,
    ptr: np.ndarray,
    pva: np.ndarray,
    h_min: int,
    tail_p: float,
) -> list[tuple]:
    """
    Strictly causal daily rolling 20-day thresholds + greedy 1-position-per-symbol spacing.
    First 20 trading days of each year fall back to train-fold quantiles (strictly causal!).
    """
    tr_hi = float(np.quantile(ptr, 1.0 - tail_p))
    tr_lo = float(np.quantile(ptr, tail_p))

    u_days, starts = np.unique(day_ord, return_index=True)
    ends = np.append(starts[1:], len(day_ord))
    orders = []
    busy_until = -1

    # Store rolling 20-day buffer of predictions (past strictly completed days only!)
    day_buf: list[np.ndarray] = []
    for di in range(len(u_days)):
        s0, s1 = int(starts[di]), int(ends[di])
        if len(day_buf) >= 20:
            hist = np.concatenate(day_buf[-20:])
            q_hi = float(np.quantile(hist, 1.0 - tail_p))
            q_lo = float(np.quantile(hist, tail_p))
        else:
            q_hi, q_lo = tr_hi, tr_lo

        pv_d = pva[s0:s1]
        cand = np.flatnonzero((pv_d >= q_hi) | (pv_d <= q_lo))
        for k in cand:
            i = s0 + int(k)
            d_ms = int(dec_ms[i])
            if d_ms < busy_until:
                continue
            side = 1 if pv_d[k] >= q_hi else -1
            ex_ms = flat_by(d_ms, h_min)
            if ex_ms <= d_ms + 60_000:
                continue
            orders.append((d_ms, int(day_ord[i]), ex_ms, side, float(mid_dec[i]), float(r_h[i]), float(cost_1m[i]), float(pv_d[k])))
            busy_until = ex_ms
        day_buf.append(pv_d)
    return orders


def _run_real_tick_sim(sym: str, cand_by_cfg: dict[tuple, list[tuple]], months_2015_2019: list[str]) -> tuple[dict, int]:
    """1-pass real-tick simulation across all (H, model, tail_p) configs for one symbol."""
    comm = commission_per_m(sym)
    tick_inc = 0.00001 if sym == "EURUSD" else 0.001
    costs = Costs(tick=tick_inc, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)

    # Index candidate orders by month -> list of (cfg_key, order_tuple)
    by_mo: dict[str, list[tuple[tuple, tuple]]] = {}
    for cfg_key, ords in cand_by_cfg.items():
        for o in ords:
            mo = datetime.datetime.fromtimestamp(o[0] / 1000.0, datetime.timezone.utc).strftime("%Y-%m")
            by_mo.setdefault(mo, []).append((cfg_key, o))

    results: dict[tuple, list[tuple]] = {k: [] for k in cand_by_cfg}
    busy_time: dict[tuple, int] = {k: -1 for k in cand_by_cfg}
    busy_sl1: dict[tuple, int] = {k: -1 for k in cand_by_cfg}
    busy_tp2: dict[tuple, int] = {k: -1 for k in cand_by_cfg}
    n_nodata = 0

    for mo in sorted(by_mo):
        f = ROOT / "data" / "dukascopy" / sym / f"{mo}.parquet"
        if not f.exists():
            continue
        df_m = pl.read_parquet(f).with_row_index("_i").sort("ts_ms", "_i", maintain_order=True).drop("_i")
        ts = df_m["ts_ms"].to_numpy().astype(np.int64)
        bid = df_m["bid"].to_numpy().astype(np.float64)
        ask = df_m["ask"].to_numpy().astype(np.float64)

        items = sorted(by_mo[mo], key=lambda x: x[1][0])
        for cfg_key, o in items:
            d_ms, d_ord, ex_ms, side, mD, R, c_est, pred = o
            if d_ms < busy_time[cfg_key]:
                continue
            yr = datetime.datetime.fromtimestamp(d_ms / 1000.0, NY).year
            f_t = simulate(ts, bid, ask, Order(side=side, decision_ms=d_ms, exit_ms=ex_ms), costs)
            if not f_t.filled:
                n_nodata += 1
                continue
            busy_time[cfg_key] = f_t.exit_ms

            r_sl1 = math.nan
            if d_ms >= busy_sl1[cfg_key]:
                f_s = simulate(ts, bid, ask, Order(side=side, decision_ms=d_ms, exit_ms=ex_ms, sl=mD * (1.0 - side * R)), costs)
                if f_s.filled:
                    busy_sl1[cfg_key] = f_s.exit_ms
                    r_sl1 = f_s.net / R

            r_tp2 = math.nan
            if d_ms >= busy_tp2[cfg_key]:
                f_p = simulate(
                    ts, bid, ask,
                    Order(side=side, decision_ms=d_ms, exit_ms=ex_ms, tp=mD * (1.0 + side * 2.0 * R), sl=mD * (1.0 - side * R)),
                    costs,
                )
                if f_p.filled:
                    busy_tp2[cfg_key] = f_p.exit_ms
                    r_tp2 = f_p.net / R

            results[cfg_key].append((
                d_ms, d_ord, yr, side, R, c_est / R, f_t.net / R, f_t.net * 1e4, r_sl1, r_tp2, pred,
            ))
    return results, n_nodata


def _build_valid_days_all(sym: str) -> list[int]:
    mkt = "index" if sym in INDEX_SYMS else "fx"
    out = []
    d = datetime.date(2015, 1, 1)
    end = datetime.date(2019, 12, 31)
    while d <= end:
        if not skip_day(d, mkt) and not is_bad_day(sym, d):
            out.append(d.toordinal())
        d += datetime.timedelta(days=1)
    return out


def main() -> None:
    t0 = time.perf_counter()
    months = months_between(datetime.date(2014, 12, 1), datetime.date(2019, 12, 31))
    months_eval = [m for m in months if m >= "2015-01"]
    assert all(m < "2020-01" for m in months)

    print("Loading calendar events & daily macro tables...", flush=True)
    cal_events = pl.read_csv(ROOT / "research" / "calendar" / "events.csv", infer_schema_length=10000)
    daily_tables = load_daily_context_1m(ROOT)

    print(f"Building shared 1m peer table ({len(months)} months: {months[0]}..{months[-1]})...", flush=True)
    tp0 = time.perf_counter()
    peer_tbl = build_1m_peer_table(months, root=ROOT)
    print(f"Peer table: {peer_tbl.height:,} rows x {peer_tbl.width} cols in {time.perf_counter() - tp0:.1f}s\n", flush=True)

    summary_rows = []
    top_trades_frames = []

    for sym in SYMS:
        tsym = time.perf_counter()
        mkt = "index" if sym in INDEX_SYMS else "fx"
        m = load_m1_ohlc(sym, months, root=ROOT)
        tib = time.perf_counter()
        feat_df = build_1m_symbol_features(sym, m, include_interbar=True)
        ib_sec = time.perf_counter() - tib
        del m
        gc.collect()
        print(f"=== {sym}: built 1m features ({feat_df.height:,} x {feat_df.width}) in {ib_sec:.1f}s ===", flush=True)

        # Attach peer, clock, news proximity, daily macro
        full = attach_1m_context(feat_df, sym, peer_tbl, cal_events, daily_tables)
        del feat_df
        gc.collect()

        # Build forward mid targets strictly for H in {30, 45, 60} via backward join_asof on close_ms + H*60_000
        # Using right table shifted by -H*60_000 so matching right row has close_ms_fwd <= dec_ms + H*60_000 (within 120s)
        tgt_src = full.select(pl.col("close_ms").alias("_fwd_cms"), pl.col("close").alias("_fwd_close")).sort("_fwd_cms")
        for h in HS:
            q_df = full.select((pl.col("close_ms") + h * 60_000).alias("_q_cms"))
            matched = q_df.join_asof(tgt_src, left_on="_q_cms", right_on="_fwd_cms", strategy="backward", tolerance=120_000)
            full = full.with_columns(
                matched["_fwd_close"].alias(f"_fwd_{h}"),
                (pl.col("_sigma_1m") * math.sqrt(h)).alias(f"_R_{h}"),
            ).with_columns(
                pl.when((pl.col(f"_fwd_{h}") > 0) & (pl.col(f"_R_{h}") > 0))
                .then((pl.col(f"_fwd_{h}") / pl.col("close")).log() / pl.col(f"_R_{h}"))
                .otherwise(None)
                .cast(pl.Float32)
                .alias(f"y_{h}")
            )

        # Calendar / session filter (strictly 2015-2019, 08:00-14:55 NY, skip_day, is_bad_day, not in_rollover)
        t_ny = pl.from_epoch(full["close_ms"], time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
        ny_yr = t_ny.dt.year().cast(pl.Int32)
        ny_tod = t_ny.dt.hour().cast(pl.Int32) * 60 + t_ny.dt.minute().cast(pl.Int32)
        ny_date = t_ny.dt.date()
        full = full.with_columns(
            ny_yr.alias("year"),
            ny_tod.alias("_tod"),
            ny_date.alias("day"),
            ny_date.to_physical().cast(pl.Int32).alias("_day_phys"),
        )
        assert int(full.filter(pl.col("close_ms") >= int(datetime.datetime(2015, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000))["year"].max()) <= 2019

        # Precompute valid NY dates mask (fast dict lookup)
        u_dates = full.filter((pl.col("year") >= 2015) & (pl.col("year") <= 2019))["day"].unique().to_list()
        good_dates = [d for d in u_dates if not skip_day(d, mkt) and not is_bad_day(sym, d)]
        base = full.filter(
            (pl.col("year") >= 2015)
            & (pl.col("year") <= 2019)
            & (pl.col("_tod") >= 8 * 60)
            & (pl.col("_tod") <= 14 * 60 + 55)
            & pl.col("day").is_in(good_dates)
            & pl.col("_sigma_1m").is_not_null()
            & (pl.col("_sigma_1m") > 0)
            & pl.col("cost_1m").is_not_null()
        ).sort("close_ms")
        del full
        gc.collect()

        # Drop all-null feature cols (e.g. ms1_vol_imbal_* on US indices)
        fcols_all = feature_columns_1m(base)
        fcols = [c for c in fcols_all if base[c].is_not_null().sum() >= 1000]
        print(f"  Active decision rows (2015-2019, 08:00-14:55 NY): {base.height:,}, usable features: {len(fcols)}", flush=True)

        days_all = _build_valid_days_all(sym)
        cand_by_cfg: dict[tuple, list[tuple]] = {}
        ic_stats: dict[tuple, dict] = {}
        imp_store: dict[tuple, tuple[list[np.ndarray], list[np.ndarray]]] = {}

        for h in HS:
            sub = base.filter(
                pl.col(f"y_{h}").is_not_null()
                & pl.col(f"y_{h}").is_finite()
                & (pl.col(f"_R_{h}") >= 5.0 * pl.col("cost_1m"))
            )
            if sub.height < 10_000:
                print(f"  H={h}: skipped (only {sub.height:,} rows pass R_H >= 5*cost)", flush=True)
                continue

            X = sub.select(fcols).to_numpy().astype(np.float32)
            y = sub[f"y_{h}"].to_numpy().astype(np.float32)
            yr = sub["year"].to_numpy().astype(np.int32)
            cms = sub["close_ms"].to_numpy().astype(np.int64)
            # True Python date ordinal for clean matching with _build_valid_days_all
            d_ord = (sub["day"].to_physical().to_numpy().astype(np.int64) + 719163).astype(np.int32)
            mid_dec = sub["close"].to_numpy().astype(np.float64)
            r_h = sub[f"_R_{h}"].to_numpy().astype(np.float64)
            c_1m = sub["cost_1m"].to_numpy().astype(np.float64)
            minute_idx = (cms // 60_000)

            for mod in MODELS:
                ic_stats[(h, mod)] = {"tr": [], "va": [], "va_no": []}
                for tp in TAIL_PS:
                    cand_by_cfg[(h, mod, tp)] = []
            imp_store[h] = ([], [])  # (lgb_gains, ridge_1e4_coefs)

            for yv in YEARS:
                va_m = yr == yv
                tr_m = (yr != yv) & ((minute_idx % STRIDE_TRAIN) == 0)
                if va_m.sum() < 1000 or tr_m.sum() < 2000:
                    continue
                Xtr, ytr = X[tr_m], y[tr_m]
                Xva, yva = X[va_m], y[va_m]
                no_m = (minute_idx[va_m] % h) == 0  # non-overlapping H-min val check

                lin_out = _fit_linear_models(Xtr, ytr, Xva, fcols)
                lgb_tr, lgb_va, lgb_gain = _fit_lgb(Xtr, ytr, Xva)
                imp_store[h][0].append(lgb_gain)
                if lin_out["Ridge_1e4"][2] is not None:
                    imp_store[h][1].append(lin_out["Ridge_1e4"][2])

                all_preds = {
                    "RankIC": (lin_out["RankIC"][0], lin_out["RankIC"][1]),
                    "Ridge_1e4": (lin_out["Ridge_1e4"][0], lin_out["Ridge_1e4"][1]),
                    "Ridge_1e5": (lin_out["Ridge_1e5"][0], lin_out["Ridge_1e5"][1]),
                    "LGB": (lgb_tr, lgb_va),
                }
                for mod, (ptr, pva) in all_preds.items():
                    ic_tr = _fast_spearman(ptr, ytr, min_n=100)
                    ic_va = _fast_spearman(pva, yva, min_n=100)
                    ic_no = _fast_spearman(pva[no_m], yva[no_m], min_n=50)
                    ic_stats[(h, mod)]["tr"].append(ic_tr)
                    ic_stats[(h, mod)]["va"].append(ic_va)
                    ic_stats[(h, mod)]["va_no"].append(ic_no)
                    for tp in TAIL_PS:
                        ords = _emit_causal_orders(cms[va_m], d_ord[va_m], mid_dec[va_m], r_h[va_m], c_1m[va_m], ptr, pva, h, tp)
                        cand_by_cfg[(h, mod, tp)].extend(ords)

            print(
                f"  H={h} (rows={sub.height:,}) OOF IC: "
                + " | ".join(
                    f"{m}: {np.nanmean(ic_stats[(h,m)]['va']):+.4f} (no-ov {np.nanmean(ic_stats[(h,m)]['va_no']):+.4f}, gap {np.nanmean(ic_stats[(h,m)]['tr'])-np.nanmean(ic_stats[(h,m)]['va']):+.4f})"
                    for m in MODELS
                ),
                flush=True,
            )
            del X, y
            gc.collect()

        # 1-pass REAL-TICK simulation across all (H, model, tail_p)
        print(f"  Running 1-pass real-tick simulation ({sum(len(v) for v in cand_by_cfg.values()):,} candidate orders)...", flush=True)
        tr_start = time.perf_counter()
        tick_res, n_nodata = _run_real_tick_sim(sym, cand_by_cfg, months_eval)
        total_filled = sum(len(v) for v in tick_res.values())
        nodata_pct = 100.0 * n_nodata / max(total_filled + n_nodata, 1)
        print(f"  Tick sim done in {time.perf_counter() - tr_start:.1f}s (filled={total_filled:,}, no_data={n_nodata} / {nodata_pct:.2f}%)", flush=True)

        sym_rows = []
        best_key = None
        best_sh = -99.0
        for (h, mod, tp), trades in sorted(tick_res.items()):
            if len(trades) < 50:
                continue
            arr = np.asarray(trades, dtype=np.float64)
            d_ms_a = arr[:, 0].astype(np.int64)
            d_ord_a = arr[:, 1].astype(np.int32)
            yr_a = arr[:, 2].astype(np.int32)
            cost_ra = arr[:, 5]
            r_time = arr[:, 6]
            bps_t = arr[:, 7]
            r_sl1 = arr[:, 8]
            r_tp2 = arr[:, 9]

            dv_r = _daily_vec(days_all, d_ord_a, r_time)
            dv_b = _daily_vec(days_all, d_ord_a, bps_t)
            dv_c3 = _daily_vec(days_all, d_ord_a, np.clip(r_time, -3.0, 3.0))
            dv_sl = _daily_vec(days_all, d_ord_a[np.isfinite(r_sl1)], r_sl1[np.isfinite(r_sl1)])
            dv_tp = _daily_vec(days_all, d_ord_a[np.isfinite(r_tp2)], r_tp2[np.isfinite(r_tp2)])

            sh_r = _sharpe(dv_r)
            yr_shs = []
            for yv in YEARS:
                ydays = [d for d in days_all if datetime.date.fromordinal(d).year == yv]
                ym = yr_a == yv
                yr_shs.append(_sharpe(_daily_vec(ydays, d_ord_a[ym], r_time[ym])))

            # Fast sign permutation p-value clustered by day
            p_perm = sign_permutation_p(r_time, d_ord_a, n_perm=2000, seed=0)
            row = {
                "symbol": sym, "H": h, "model": mod, "tail_p": tp,
                "n_trades": len(trades), "trades_per_day": len(trades) / max(len(days_all), 1),
                "ic_va": float(np.nanmean(ic_stats[(h, mod)]["va"])),
                "ic_noov": float(np.nanmean(ic_stats[(h, mod)]["va_no"])),
                "overfit_gap": float(np.nanmean(ic_stats[(h, mod)]["tr"]) - np.nanmean(ic_stats[(h, mod)]["va"])),
                "sh_R": sh_r, "sh_sl1": _sharpe(dv_sl), "sh_tp2": _sharpe(dv_tp),
                "sh_bps": _sharpe(dv_b), "sh_clip3": _sharpe(dv_c3),
                "mean_bps": float(bps_t.mean()), "mean_R": float(r_time.mean()),
                "win_rate": float((r_time > 0).mean()), "avg_cost_R": float(cost_ra.mean()),
                "p_sign_perm": p_perm,
                "pos_yrs": int(sum(1 for v in yr_shs if np.isfinite(v) and v > 0)),
                "yr_vec": "[" + ",".join(f"{v:+.2f}" if np.isfinite(v) else "na" for v in yr_shs) + "]",
            }
            sym_rows.append(row)
            if np.isfinite(sh_r) and sh_r > best_sh:
                best_sh = sh_r
                best_key = (h, mod, tp, dv_r, trades)

        summary_rows.extend(sym_rows)
        if best_key is not None:
            bh, bmod, btp, bdv, btrades = best_key
            ci = stationary_bootstrap_ci(bdv, _sharpe, mean_block=5.0, n_boot=2000, seed=0)
            print(f"  BEST {sym}: H={bh} {bmod} tail={btp} | sh_R={best_sh:+.2f} CI=[{ci[0]:+.2f},{ci[1]:+.2f}]", flush=True)
            # Save best config trades per symbol for forensic follow-up
            tdf = pl.DataFrame(
                btrades,
                schema=["dec_ms", "day_ord", "year", "side", "R", "cost_R", "r_time", "bps_time", "r_sl1", "r_tp2", "pred"],
                orient="row",
            ).with_columns(
                pl.lit(sym).alias("symbol"),
                pl.lit(bh).alias("H"),
                pl.lit(bmod).alias("model"),
                pl.lit(btp).alias("tail_p"),
            )
            top_trades_frames.append(tdf)

            # Print top-15 feature importances for best H
            gains, coefs = imp_store[bh]
            g_mean = np.mean(gains, axis=0) if gains else np.zeros(len(fcols))
            c_mat = np.asarray(coefs) if coefs else np.zeros((1, len(fcols)))
            c_mean = c_mat.mean(axis=0)
            c_agree = np.sum(np.sign(c_mat) == np.sign(c_mean), axis=0)
            top_g = np.argsort(g_mean)[::-1][:12]
            print(f"  Top-12 LGB gain features ({sym} H={bh}): " + ", ".join(f"{fcols[j]}({g_mean[j]/max(g_mean.sum(),1)*100:.1f}%)" for j in top_g))
            top_c = np.argsort(np.abs(c_mean))[::-1][:12]
            print(f"  Top-12 Ridge|coef| features ({sym} H={bh}): " + ", ".join(f"{fcols[j]}({c_mean[j]:+.4f},{int(c_agree[j])}/{c_mat.shape[0]})" for j in top_c))

        print(f"Finished {sym} total {time.perf_counter() - tsym:.1f}s\n", flush=True)
        del base, cand_by_cfg, tick_res
        gc.collect()

    out_dir = ROOT / "data" / "derived"
    sdf = pd.DataFrame(summary_rows)
    csv_path = out_dir / "explore_1m_30_45_60_2015_2019.csv"
    sdf.to_csv(csv_path, index=False)
    if top_trades_frames:
        pl.concat(top_trades_frames).write_parquet(out_dir / "explore_1m_trades_2015_2019.parquet", compression="zstd")

    print("=" * 105)
    print(f"SUMMARY: {len(sdf)} real-tick single-symbol configs (2015-2019, 1m -> H in 30/45/60m) in {time.perf_counter() - t0:.1f}s")
    print("=" * 105)
    if len(sdf):
        cols = ["symbol", "H", "model", "tail_p", "n_trades", "trades_per_day", "ic_va", "ic_noov", "sh_R", "sh_sl1", "sh_tp2", "sh_bps", "sh_clip3", "mean_bps", "win_rate", "avg_cost_R", "p_sign_perm", "pos_yrs", "yr_vec"]
        print("TOP 25 BY `sh_R` (time exit, real ticks):")
        print(sdf.sort_values("sh_R", ascending=False).head(25)[cols].round(3).to_string(index=False))
        print("\nGRID MEANS BY (symbol, H):")
        print(sdf.groupby(["symbol", "H"], as_index=False)[["ic_va", "ic_noov", "sh_R", "sh_bps", "mean_bps", "avg_cost_R"]].mean().round(3).to_string(index=False))
        print("\nGRID MEANS BY (model, tail_p):")
        print(sdf.groupby(["model", "tail_p"], as_index=False)[["ic_va", "sh_R", "sh_bps", "mean_bps", "trades_per_day"]].mean().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
