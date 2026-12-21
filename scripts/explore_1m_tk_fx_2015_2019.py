#!/usr/bin/env python3
"""
Controlled raw-tick 1m microstructure (`tk1_*`) + no-`dy_*` ablation for FX (`EURUSD`, `USDJPY`)
for holding horizons H in {30, 45, 60} min strictly inside 2015-2019.
(Zero OOS 2020-2024, zero holdout 2025+, nothing written to research/trials.jsonl.)

Variants:
1. BASE_NO_DY          (08:00-14:55 NY): st1_* + ib1_* + ms1_* + xm1_* + cal1_*
2. TK1_ONLY            (08:00-14:55 NY): tk1_* + ms1_* + cal1_*
3. ALL_NO_DY_TK1_FULL  (08:00-14:55 NY): st1_* + ib1_* + ms1_* + xm1_* + cal1_* + tk1_*
4. ALL_NO_DY_TK1_PEAK  (08:00-11:30 NY): st1_* + ib1_* + ms1_* + xm1_* + cal1_* + tk1_*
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
    load_m1_ohlc,
)
from goldenforest.fill import Costs, Order, flat_by, simulate  # noqa: E402
from goldenforest.stats import sign_permutation_p, stationary_bootstrap_ci  # noqa: E402
from goldenforest.tick_micro_1m import (  # noqa: E402
    build_or_load_tick_micro_1m,
    build_tk1_features,
    tk1_feature_columns,
)

SYMS = ["EURUSD", "USDJPY"]
HS_DIAG = (5, 15, 30, 45, 60)
HS_TRADE = (30, 45, 60)
YEARS = (2015, 2016, 2017, 2018, 2019)
TAIL_PS = (0.01, 0.02, 0.05)
MODELS = ("RankIC", "Ridge_1e4", "Ridge_1e5", "LGB")
VARIANTS = ("BASE_NO_DY", "TK1_ONLY", "ALL_NO_DY_TK1_FULL", "ALL_NO_DY_TK1_PEAK")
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
        if not (float(np.std(v)) > 1e-12):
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
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=300,
            max_bin=63,
            subsample=0.7,
            subsample_freq=1,
            colsample_bytree=0.5,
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
    tr_hi = float(np.quantile(ptr, 1.0 - tail_p))
    tr_lo = float(np.quantile(ptr, tail_p))
    u_days, starts = np.unique(day_ord, return_index=True)
    ends = np.append(starts[1:], len(day_ord))
    orders = []
    busy_until = -1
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


def _run_real_tick_sim(sym: str, cand_by_cfg: dict[tuple, list[tuple]]) -> tuple[dict, int]:
    comm = commission_per_m(sym)
    tick_inc = 0.00001 if sym == "EURUSD" else 0.001
    costs = Costs(tick=tick_inc, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)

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
    out = []
    d = datetime.date(2015, 1, 1)
    end = datetime.date(2019, 12, 31)
    while d <= end:
        if not skip_day(d, "fx") and not is_bad_day(sym, d):
            out.append(d.toordinal())
        d += datetime.timedelta(days=1)
    return out


def _print_univariate_decay(sym: str, base: pl.DataFrame, all_cols: list[str]) -> None:
    sub = base.filter(((pl.col("close_ms") // 60_000) % 5) == 0)
    ys = {h: sub[f"y_{h}"].to_numpy().astype(np.float64) for h in HS_DIAG}
    rows = []
    for c in all_cols:
        x = sub[c].to_numpy().astype(np.float64)
        ics = {h: _fast_spearman(x, ys[h], min_n=500) for h in HS_DIAG}
        mx = max(abs(v) for v in ics.values() if np.isfinite(v)) if any(np.isfinite(v) for v in ics.values()) else 0.0
        rows.append((c, mx, ics))
    tk_rows = sorted([r for r in rows if r[0].startswith("tk1_")], key=lambda r: r[1], reverse=True)[:10]
    ot_rows = sorted([r for r in rows if not r[0].startswith("tk1_")], key=lambda r: r[1], reverse=True)[:10]
    print(f"  [Diag 0] {sym} Univariate Spearman IC decay (08:00-14:55 NY, stride=5m, n={sub.height:,}):")
    print("    Top-10 raw-tick `tk1_*`:")
    for c, _, ics in tk_rows:
        print(f"      {c:26s} " + " ".join(f"H{h}={ics[h]:+.4f}" for h in HS_DIAG))
    print("    Top-10 non-tk1 (`st1/ib1/ms1/xm1/cal1`):")
    for c, _, ics in ot_rows:
        print(f"      {c:26s} " + " ".join(f"H{h}={ics[h]:+.4f}" for h in HS_DIAG))


def main() -> None:
    t0 = time.perf_counter()
    months = months_between(datetime.date(2014, 12, 1), datetime.date(2019, 12, 31))
    assert all(m < "2020-01" for m in months)

    print("Loading calendar events & building shared 1m peer table (2014-12..2019-12)...", flush=True)
    cal_events = pl.read_csv(ROOT / "research" / "calendar" / "events.csv", infer_schema_length=10000)
    tp0 = time.perf_counter()
    peer_tbl = build_1m_peer_table(months, root=ROOT)
    print(f"Peer table: {peer_tbl.height:,} x {peer_tbl.width} in {time.perf_counter() - tp0:.1f}s\n", flush=True)

    summary_rows = []
    cache_dir = ROOT / "data" / "derived" / "tick_micro_1m"

    for sym in SYMS:
        tsym = time.perf_counter()
        cache_p = cache_dir / f"{sym}_2014-12_2019-12.parquet"
        ttk0 = time.perf_counter()
        tick_stats = build_or_load_tick_micro_1m(sym, months, root=ROOT, cache_path=cache_p)
        tk_sec = time.perf_counter() - ttk0
        print(f"=== {sym}: raw-tick stats ({tick_stats.height:,} min) in {tk_sec:.1f}s (cache={cache_p.name}) ===", flush=True)

        m = load_m1_ohlc(sym, months, root=ROOT)
        tf0 = time.perf_counter()
        feat_df = build_1m_symbol_features(sym, m, include_interbar=True)
        del m
        gc.collect()
        # Attach peer, clock, news proximity — PASS EMPTY daily_tables so ZERO dy_* columns are attached
        full = attach_1m_context(feat_df, sym, peer_tbl, cal_events, daily_tables={})
        del feat_df
        gc.collect()
        full = build_tk1_features(full, tick_stats)
        del tick_stats
        gc.collect()
        print(f"  Built 1m + tk1 features ({full.height:,} x {full.width}) in {time.perf_counter() - tf0:.1f}s", flush=True)

        # Forward mid targets strictly for H in {5, 15, 30, 45, 60}
        tgt_src = full.select(pl.col("close_ms").alias("_fwd_cms"), pl.col("close").alias("_fwd_close")).sort("_fwd_cms")
        for h in HS_DIAG:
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

        t_ny = pl.from_epoch(full["close_ms"], time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
        ny_yr = t_ny.dt.year().cast(pl.Int32)
        ny_tod = t_ny.dt.hour().cast(pl.Int32) * 60 + t_ny.dt.minute().cast(pl.Int32)
        ny_date = t_ny.dt.date()
        full = full.with_columns(
            ny_yr.alias("year"),
            ny_tod.alias("_tod"),
            ny_date.alias("day"),
        )
        assert int(full.filter(pl.col("close_ms") >= int(datetime.datetime(2015, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000))["year"].max()) <= 2019

        u_dates = full.filter((pl.col("year") >= 2015) & (pl.col("year") <= 2019))["day"].unique().to_list()
        good_dates = [d for d in u_dates if not skip_day(d, "fx") and not is_bad_day(sym, d)]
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

        # Verify ZERO dy_* columns and check tk1_* alignment null%
        base_fcols = [c for c in feature_columns_1m(base) if not c.startswith("dy_") and base[c].is_not_null().sum() >= 1000]
        tk_fcols = [c for c in tk1_feature_columns(base) if base[c].is_not_null().sum() >= 1000]
        assert not any(c.startswith("dy_") for c in base_fcols + tk_fcols)
        null_ofi_pct = 100.0 * base["tk1_ofi_l1_1m"].null_count() / max(base.height, 1)
        print(f"  Active rows: {base.height:,} | base_no_dy: {len(base_fcols)} | tk1: {len(tk_fcols)} | tk1_ofi_l1_1m null%: {null_ofi_pct:.2f}%", flush=True)
        if null_ofi_pct > 5.0:
            print(f"  WARNING: high null% ({null_ofi_pct:.2f}%) on tk1_ofi_l1_1m!", flush=True)

        # Build exact variant feature lists (NO dy_*)
        var_cols = {
            "BASE_NO_DY": base_fcols,
            "TK1_ONLY": sorted(set(tk_fcols + [c for c in base_fcols if c.startswith(("ms1_", "cal1_"))])),
            "ALL_NO_DY_TK1_FULL": base_fcols + tk_fcols,
            "ALL_NO_DY_TK1_PEAK": base_fcols + tk_fcols,
        }
        union_cols = base_fcols + tk_fcols
        col_to_idx = {c: i for i, c in enumerate(union_cols)}
        var_idx = {v: np.array([col_to_idx[c] for c in cs], dtype=np.int32) for v, cs in var_cols.items()}

        _print_univariate_decay(sym, base, union_cols)

        days_all = _build_valid_days_all(sym)
        cand_by_cfg: dict[tuple, list[tuple]] = {}
        ic_stats: dict[tuple, dict] = {}
        imp_store: dict[tuple, tuple[list[np.ndarray], list[np.ndarray]]] = {}

        for h in HS_TRADE:
            sub = base.filter(
                pl.col(f"y_{h}").is_not_null()
                & pl.col(f"y_{h}").is_finite()
                & (pl.col(f"_R_{h}") >= 5.0 * pl.col("cost_1m"))
            )
            X_all = sub.select(union_cols).to_numpy().astype(np.float32)
            y_all = sub[f"y_{h}"].to_numpy().astype(np.float32)
            yr_all = sub["year"].to_numpy().astype(np.int32)
            tod_all = sub["_tod"].to_numpy().astype(np.int32)
            cms_all = sub["close_ms"].to_numpy().astype(np.int64)
            d_ord_all = (sub["day"].to_physical().to_numpy().astype(np.int64) + 719163).astype(np.int32)
            mid_all = sub["close"].to_numpy().astype(np.float64)
            rh_all = sub[f"_R_{h}"].to_numpy().astype(np.float64)
            c1m_all = sub["cost_1m"].to_numpy().astype(np.float64)
            min_idx_all = cms_all // 60_000
            peak_mask = tod_all <= (11 * 60 + 30)

            for var in VARIANTS:
                fnames = var_cols[var]
                cidx = var_idx[var]
                rmask = peak_mask if var == "ALL_NO_DY_TK1_PEAK" else np.ones(len(y_all), dtype=bool)
                Xv = X_all[rmask][:, cidx]
                yv_a = y_all[rmask]
                yr = yr_all[rmask]
                cms = cms_all[rmask]
                d_ord = d_ord_all[rmask]
                mid_dec = mid_all[rmask]
                r_h = rh_all[rmask]
                c_1m = c1m_all[rmask]
                min_idx = min_idx_all[rmask]

                for mod in MODELS:
                    ic_stats[(var, h, mod)] = {"tr": [], "va": [], "va_no": []}
                    for tp in TAIL_PS:
                        cand_by_cfg[(var, h, mod, tp)] = []
                imp_store[(var, h)] = ([], [])

                for yv in YEARS:
                    va_m = yr == yv
                    tr_m = (yr != yv) & ((min_idx % STRIDE_TRAIN) == 0)
                    if va_m.sum() < 1000 or tr_m.sum() < 2000:
                        continue
                    Xtr, ytr = Xv[tr_m], yv_a[tr_m]
                    Xva, yva = Xv[va_m], yv_a[va_m]
                    no_m = (min_idx[va_m] % h) == 0

                    lin_out = _fit_linear_models(Xtr, ytr, Xva, fnames)
                    lgb_tr, lgb_va, lgb_gain = _fit_lgb(Xtr, ytr, Xva)
                    imp_store[(var, h)][0].append(lgb_gain)
                    if lin_out["Ridge_1e4"][2] is not None:
                        imp_store[(var, h)][1].append(lin_out["Ridge_1e4"][2])

                    all_preds = {
                        "RankIC": (lin_out["RankIC"][0], lin_out["RankIC"][1]),
                        "Ridge_1e4": (lin_out["Ridge_1e4"][0], lin_out["Ridge_1e4"][1]),
                        "Ridge_1e5": (lin_out["Ridge_1e5"][0], lin_out["Ridge_1e5"][1]),
                        "LGB": (lgb_tr, lgb_va),
                    }
                    for mod, (ptr, pva) in all_preds.items():
                        ic_stats[(var, h, mod)]["tr"].append(_fast_spearman(ptr, ytr, min_n=100))
                        ic_stats[(var, h, mod)]["va"].append(_fast_spearman(pva, yva, min_n=100))
                        ic_stats[(var, h, mod)]["va_no"].append(_fast_spearman(pva[no_m], yva[no_m], min_n=50))
                        for tp in TAIL_PS:
                            cand_by_cfg[(var, h, mod, tp)].extend(
                                _emit_causal_orders(cms[va_m], d_ord[va_m], mid_dec[va_m], r_h[va_m], c_1m[va_m], ptr, pva, h, tp)
                            )

                print(
                    f"  {var:18s} H={h} (n={int(rmask.sum()):,}, p={len(fnames)}): "
                    + " | ".join(
                        f"{m}:{np.nanmean(ic_stats[(var,h,m)]['va']):+.4f}(no {np.nanmean(ic_stats[(var,h,m)]['va_no']):+.4f}, gap {np.nanmean(ic_stats[(var,h,m)]['tr'])-np.nanmean(ic_stats[(var,h,m)]['va']):+.3f})"
                        for m in MODELS
                    ),
                    flush=True,
                )
            del X_all, y_all
            gc.collect()

        # 1-pass real-tick simulation across all 144 configs for this symbol
        n_cand = sum(len(v) for v in cand_by_cfg.values())
        print(f"  Running 1-pass real-tick simulation ({n_cand:,} candidate orders across {len(cand_by_cfg)} configs)...", flush=True)
        ts0 = time.perf_counter()
        tick_res, n_nodata = _run_real_tick_sim(sym, cand_by_cfg)
        n_filled = sum(len(v) for v in tick_res.values())
        nd_pct = 100.0 * n_nodata / max(n_filled + n_nodata, 1)
        print(f"  Tick sim done in {time.perf_counter() - ts0:.1f}s (filled={n_filled:,}, no_data={n_nodata} / {nd_pct:.2f}%)", flush=True)

        best_by_var: dict[str, tuple] = {}
        for (var, h, mod, tp), trades in sorted(tick_res.items()):
            if len(trades) < 50:
                continue
            arr = np.asarray(trades, dtype=np.float64)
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

            p_perm = sign_permutation_p(r_time, d_ord_a, n_perm=2000, seed=0)
            row = {
                "symbol": sym, "variant": var, "H": h, "model": mod, "tail_p": tp,
                "n_trades": len(trades), "trades_per_day": len(trades) / max(len(days_all), 1),
                "ic_va": float(np.nanmean(ic_stats[(var, h, mod)]["va"])),
                "ic_noov": float(np.nanmean(ic_stats[(var, h, mod)]["va_no"])),
                "overfit_gap": float(np.nanmean(ic_stats[(var, h, mod)]["tr"]) - np.nanmean(ic_stats[(var, h, mod)]["va"])),
                "sh_R": sh_r, "sh_sl1": _sharpe(dv_sl), "sh_tp2": _sharpe(dv_tp),
                "sh_bps": _sharpe(dv_b), "sh_clip3": _sharpe(dv_c3),
                "mean_bps": float(bps_t.mean()), "mean_R": float(r_time.mean()),
                "win_rate": float((r_time > 0).mean()), "avg_cost_R": float(cost_ra.mean()),
                "p_sign_perm": p_perm,
                "pos_yrs": int(sum(1 for v in yr_shs if np.isfinite(v) and v > 0)),
                "yr_vec": "[" + ",".join(f"{v:+.2f}" if np.isfinite(v) else "na" for v in yr_shs) + "]",
            }
            summary_rows.append(row)
            if np.isfinite(sh_r) and (var not in best_by_var or sh_r > best_by_var[var][0]):
                best_by_var[var] = (sh_r, h, mod, tp, dv_r, row)

        print(f"  BEST PER VARIANT ({sym}):")
        for var in VARIANTS:
            if var not in best_by_var:
                continue
            bsh, bh, bmod, btp, bdv, brow = best_by_var[var]
            ci = stationary_bootstrap_ci(bdv, _sharpe, mean_block=5.0, n_boot=2000, seed=0)
            print(
                f"    {var:18s}: H={bh} {bmod:9s} tail={btp:.2f} | sh_R={bsh:+.2f} CI=[{ci[0]:+.2f},{ci[1]:+.2f}] "
                f"sh_bps={brow['sh_bps']:+.2f} p={brow['p_sign_perm']:.3f} pos={brow['pos_yrs']}/5 {brow['yr_vec']}"
            )
            fnames = var_cols[var]
            gains, coefs = imp_store[(var, bh)]
            g_mean = np.mean(gains, axis=0) if gains else np.zeros(len(fnames))
            g_sum = max(float(g_mean.sum()), 1e-12)
            tk_share = 100.0 * sum(g_mean[j] for j, c in enumerate(fnames) if c.startswith("tk1_")) / g_sum
            ib_share = 100.0 * sum(g_mean[j] for j, c in enumerate(fnames) if c.startswith("ib1_")) / g_sum
            dy_share = 100.0 * sum(g_mean[j] for j, c in enumerate(fnames) if c.startswith("dy_")) / g_sum
            assert dy_share == 0.0
            top_g = np.argsort(g_mean)[::-1][:12]
            print(f"      LGB gain shares: tk1={tk_share:.1f}%, ib1={ib_share:.1f}%, dy={dy_share:.1f}% | top-12: " + ", ".join(f"{fnames[j]}({g_mean[j]/g_sum*100:.1f}%)" for j in top_g))
            if coefs:
                cm = np.asarray(coefs)
                c_mean = cm.mean(axis=0)
                c_ag = np.sum(np.sign(cm) == np.sign(c_mean), axis=0)
                top_c = np.argsort(np.abs(c_mean))[::-1][:12]
                print(f"      Ridge|coef| top-12: " + ", ".join(f"{fnames[j]}({c_mean[j]:+.4f},{int(c_ag[j])}/{cm.shape[0]})" for j in top_c))

        print(f"Finished {sym} total {time.perf_counter() - tsym:.1f}s\n", flush=True)
        del base, cand_by_cfg, tick_res
        gc.collect()

    out_csv = ROOT / "data" / "derived" / "explore_1m_tk_fx_2015_2019.csv"
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(out_csv, index=False)

    print("=" * 115)
    print(f"SUMMARY: {len(sdf)} real-tick FX configs (2015-2019, raw-tick tk1_* & no-dy_* ablation) in {time.perf_counter() - t0:.1f}s")
    print("=" * 115)
    if len(sdf):
        cols = ["symbol", "variant", "H", "model", "tail_p", "n_trades", "trades_per_day", "ic_va", "ic_noov", "overfit_gap", "sh_R", "sh_sl1", "sh_tp2", "sh_bps", "sh_clip3", "mean_bps", "avg_cost_R", "p_sign_perm", "pos_yrs", "yr_vec"]
        print("TOP 25 BY `sh_R` (time exit, real ticks):")
        print(sdf.sort_values("sh_R", ascending=False).head(25)[cols].round(3).to_string(index=False))
        print("\nGRID MEANS BY (symbol, variant, H):")
        print(sdf.groupby(["symbol", "variant", "H"], as_index=False)[["ic_va", "ic_noov", "overfit_gap", "sh_R", "sh_bps", "mean_bps", "avg_cost_R"]].mean().round(3).to_string(index=False))
        print("\nGRID MEANS BY (variant, model, tail_p):")
        print(sdf.groupby(["variant", "model", "tail_p"], as_index=False)[["ic_va", "overfit_gap", "sh_R", "sh_bps", "mean_bps", "trades_per_day"]].mean().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
