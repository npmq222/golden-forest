#!/usr/bin/env python3
"""
Step (c) v2: Purged CV strictly inside 2015-2019 with REAL TICK PNL (fill.py, ref=dec, R=slot_vol_20),
separated asset classes (US_INDICES vs FX_GOLD), cluster sample weights (1 / N_cluster),
and head-to-head comparison of Ridge (wide alpha), LightGBM (5 seeds), XGBoost (5 seeds), and RandomForest (5 seeds).

NOT a trial: zero OOS 2020-2024 data read, zero holdout data read, nothing written to trials.jsonl.

Outputs (git-ignored under data/derived/):
  tick_pnl_2015_2019.parquet   (cached real-tick outcomes for C_us_open, B_shock, A_all on 6 raw-tick symbols)
  cv_ml_2015_2019.csv
  cv_ml_2015_2019_summary.csv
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
import pandas as pd
import polars as pl

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from goldenforest.events import commission_per_m  # noqa: E402
from goldenforest.features import feature_columns, feature_group  # noqa: E402
from goldenforest.fill import Costs, Order, flat_by, simulate  # noqa: E402
from goldenforest.ticks import load as load_ticks  # noqa: E402
from screen_features_2015_2019 import spearman_ic  # noqa: E402

US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
FX_GOLD = ["EURUSD", "USDJPY", "XAUUSD"]
TICK_SYMS = US_IDX + FX_GOLD
SEEDS = (0, 1, 2, 3, 4)
WIDE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)
FOLDS = (
    ("2018", 2018, datetime.datetime(2018, 1, 1, tzinfo=datetime.timezone.utc)),
    ("2019", 2019, datetime.datetime(2019, 1, 1, tzinfo=datetime.timezone.utc)),
)

KEYS = ["symbol", "family", "event_name", "T", "dec_ms"]


def _utc_ms(dt: datetime.datetime) -> int:
    return int(dt.timestamp() * 1000)


def build_tick_pnl_cache(df: pl.DataFrame, out_path: Path, h_min: int = 60) -> pl.DataFrame:
    """Compute real-tick fill outcomes (ref=dec, R=slot_vol_20) for continuation & fade directions (both pay real spread+fee!)."""
    sub_all = df.filter(
        pl.col("symbol").is_in(TICK_SYMS)
        & (
            (pl.col("family") == "C_us_open")
            | (pl.col("family") == "B_shock")
            | pl.col("family").str.starts_with("A_")
        )
        & (pl.col("side_dir") != 0)
        & pl.col("slot_vol_20").is_not_null()
        & (pl.col("slot_vol_20") > 0)
    )
    t0 = time.perf_counter()
    rows = []
    for sym in TICK_SYMS:
        comm = commission_per_m(sym)
        costs = Costs(tick=0.001 if sym != "EURUSD" else 0.00001, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
        s = sub_all.filter(pl.col("symbol") == sym).sort("dec_ms").with_columns(
            pl.from_epoch("dec_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.strftime("%Y-%m").alias("_mo")
        )
        cnt = 0
        for mo in sorted(s["_mo"].unique().to_list()):
            sm = s.filter(pl.col("_mo") == mo)
            lo = int(sm["dec_ms"].min()) - 60_000
            hi = flat_by(int(sm["dec_ms"].max()), h_min) + 120_000
            ts, bid, ask = load_ticks(sym, lo, hi)
            if len(ts) == 0:
                continue
            for r in sm.iter_rows(named=True):
                dec = int(r["dec_ms"])
                side = int(r["side_dir"])
                R = float(r["slot_vol_20"])
                i_dec = int(np.searchsorted(ts, dec, "right")) - 1
                if i_dec < 0 or (dec - int(ts[i_dec])) > 120_000:
                    continue
                ref = 0.5 * (float(bid[i_dec]) + float(ask[i_dec]))
                cost_dec = (float(ask[i_dec]) - float(bid[i_dec])) / ref + 2.0 * comm / 1e6
                if R < 5.0 * cost_dec:
                    continue
                ex_ms = flat_by(dec, h_min)
                f_c_time = simulate(ts, bid, ask, Order(side=side, decision_ms=dec, exit_ms=ex_ms, tp=ref * (1 + side * 100 * R), sl=ref * (1 - side * 100 * R)), costs)
                f_f_time = simulate(ts, bid, ask, Order(side=-side, decision_ms=dec, exit_ms=ex_ms, tp=ref * (1 - side * 100 * R), sl=ref * (1 + side * 100 * R)), costs)
                f_c_tp2 = simulate(ts, bid, ask, Order(side=side, decision_ms=dec, exit_ms=ex_ms, tp=ref * (1 + side * 2 * R), sl=ref * (1 - side * R)), costs)
                f_c_tp1 = simulate(ts, bid, ask, Order(side=side, decision_ms=dec, exit_ms=ex_ms, tp=ref * (1 + side * R), sl=ref * (1 - side * R)), costs)
                if not (f_c_time.filled and f_f_time.filled):
                    continue
                rows.append((
                    sym, r["family"], r["event_name"], int(r["T"]), dec,
                    R, cost_dec / R,
                    f_c_time.net / R, f_f_time.net / R,
                    (f_c_tp2.net / R) if f_c_tp2.filled else math.nan,
                    (f_c_tp1.net / R) if f_c_tp1.filled else math.nan,
                ))
                cnt += 1
        print(f"Tick PnL {sym}: {cnt:,} valid trades ({time.perf_counter() - t0:.1f}s)", flush=True)
    res = pl.DataFrame(
        rows,
        schema=KEYS + ["tick_R", "tick_cost_R", "tk_time_cont_R", "tk_time_fade_R", "tk_tp2_cont_R", "tk_tp1_cont_R"],
        orient="row",
    ).with_columns(pl.col(pl.Float64).fill_nan(None))
    res.write_parquet(out_path, compression="zstd")
    return res


def _cluster_weights(dec_ms: np.ndarray) -> np.ndarray:
    """Inverse event-count weight per 5-minute cluster (so 3 US indices at 09:30 share weight 1.0)."""
    bucket = dec_ms // 300_000
    _, inv, cnts = np.unique(bucket, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def _fit_ridge_prep(X: np.ndarray) -> dict:
    p = X.shape[1]
    keep = np.zeros(p, dtype=bool)
    med = np.zeros(p)
    lo = np.zeros(p)
    hi = np.zeros(p)
    mu = np.zeros(p)
    sd = np.ones(p)
    for j in range(p):
        col = X[:, j]
        ok = np.isfinite(col)
        if ok.sum() < max(30, int(0.1 * len(col))):
            continue
        v = col[ok]
        if np.std(v) <= 1e-12:
            continue
        keep[j] = True
        med[j] = float(np.median(v))
        lo[j], hi[j] = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
        cl = np.clip(np.where(ok, col, med[j]), lo[j], hi[j])
        mu[j] = float(np.mean(cl))
        s = float(np.std(cl))
        sd[j] = s if s > 1e-12 else 1.0
    return {"keep": keep, "med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd}


def _apply_ridge_prep(X: np.ndarray, st: dict) -> np.ndarray:
    idx = np.flatnonzero(st["keep"])
    out = np.empty((X.shape[0], len(idx)), dtype=np.float64)
    for k, j in enumerate(idx):
        x = np.where(np.isfinite(X[:, j]), X[:, j], st["med"][j])
        out[:, k] = (np.clip(x, st["lo"][j], st["hi"][j]) - st["mu"][j]) / st["sd"][j]
    return out


def _fit_ridge_w(X: np.ndarray, y: np.ndarray, w: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    ws = float(w.sum())
    ym = float(np.dot(w, y) / ws)
    yc = y - ym
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = yc * sw
    p = X.shape[1]
    if p == 0:
        return np.zeros(0), ym
    A = Xw.T @ Xw
    A[np.diag_indices(p)] += alpha
    coef = np.linalg.solve(A, Xw.T @ yw)
    return coef, ym


def fit_predict_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    yr_tr: np.ndarray,
    ex_tr: np.ndarray,
    X_va: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return (pred_tr, pred_va, info)."""
    yc = np.clip(y_tr, -5.0, 5.0)
    if model_name == "ridge_z":
        # Inner purged CV on last train year
        ly = int(yr_tr.max())
        cm = _utc_ms(datetime.datetime(ly, 1, 1, tzinfo=datetime.timezone.utc))
        itr = ex_tr < cm
        iva = yr_tr == ly
        best_a = 1e4
        if itr.sum() >= 150 and iva.sum() >= 80:
            st0 = _fit_ridge_prep(X_tr[itr])
            Xi0 = _apply_ridge_prep(X_tr[itr], st0)
            Xv0 = _apply_ridge_prep(X_tr[iva], st0)
            best_ic = -2.0
            for a in WIDE_ALPHAS:
                coef, b = _fit_ridge_w(Xi0, yc[itr], w_tr[itr], a)
                ic, _ = spearman_ic(Xv0 @ coef + b, y_tr[iva], min_n=30)
                if np.isfinite(ic) and ic > best_ic:
                    best_ic = ic
                    best_a = a
        st = _fit_ridge_prep(X_tr)
        Xtr_s = _apply_ridge_prep(X_tr, st)
        Xva_s = _apply_ridge_prep(X_va, st)
        coef, b = _fit_ridge_w(Xtr_s, yc, w_tr, best_a)
        return Xtr_s @ coef + b, Xva_s @ coef + b, f"a={best_a:g}"

    if model_name == "lgb":
        import lightgbm as lgb
        ptrs, pvas = [], []
        for s in SEEDS:
            m = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.03, num_leaves=7, max_depth=3,
                min_child_samples=60, subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                reg_alpha=5.0, reg_lambda=20.0, random_state=s, n_jobs=-1, verbosity=-1,
            )
            m.fit(X_tr, yc, sample_weight=w_tr)
            ptrs.append(m.predict(X_tr))
            pvas.append(m.predict(X_va))
        return np.mean(ptrs, axis=0), np.mean(pvas, axis=0), "5s"

    if model_name == "xgb":
        import xgboost as xgb
        ptrs, pvas = [], []
        for s in SEEDS:
            m = xgb.XGBRegressor(
                n_estimators=120, learning_rate=0.03, max_depth=3, min_child_weight=60,
                subsample=0.7, colsample_bytree=0.7, reg_alpha=5.0, reg_lambda=20.0,
                random_state=s, n_jobs=4, verbosity=0, tree_method="hist",
            )
            m.fit(X_tr, yc, sample_weight=w_tr)
            ptrs.append(m.predict(X_tr))
            pvas.append(m.predict(X_va))
        return np.mean(ptrs, axis=0), np.mean(pvas, axis=0), "5s"

    if model_name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        # Median impute for sklearn RF (keeps NaN indicator implicitly via column copy not needed for clean sets)
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_i = np.where(np.isfinite(X_tr), X_tr, med)
        Xva_i = np.where(np.isfinite(X_va), X_va, med)
        ptrs, pvas = [], []
        for s in SEEDS:
            m = RandomForestRegressor(
                n_estimators=150, max_depth=5, min_samples_leaf=40, max_features="sqrt",
                random_state=s, n_jobs=-1,
            )
            m.fit(Xtr_i, yc, sample_weight=w_tr)
            ptrs.append(m.predict(Xtr_i))
            pvas.append(m.predict(Xva_i))
        return np.mean(ptrs, axis=0), np.mean(pvas, axis=0), "5s"

    raise ValueError(model_name)


def daily_sharpe_all_days(days_all: list, trade_days: np.ndarray, trade_pnl: np.ndarray) -> float:
    if len(days_all) < 20 or len(trade_pnl) == 0:
        return math.nan
    s = pd.Series(trade_pnl).groupby(trade_days).sum()
    vec = np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)
    sd = float(vec.std())
    return float(vec.mean() / sd * math.sqrt(252)) if sd > 0 else math.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=str(ROOT / "data" / "derived" / "features_v2_2015_2019.parquet"))
    ap.add_argument("--tick-pnl", default=str(ROOT / "data" / "derived" / "tick_pnl_2015_2019.parquet"))
    ap.add_argument("--rebuild-tick", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "derived"))
    args = ap.parse_args()

    df = pl.read_parquet(args.features)
    assert int(df["year"].max()) <= 2019, "refused: >= 2020 row detected"
    tp_path = Path(args.tick_pnl)
    if args.rebuild_tick or not tp_path.exists():
        tp = build_tick_pnl_cache(df, tp_path, h_min=60)
    else:
        tp = pl.read_parquet(tp_path)
    full = df.join(tp, on=KEYS, how="inner")
    print(f"CV dataset with REAL tick PnL: {full.height:,} rows x {full.width} cols", flush=True)

    all_feats = feature_columns(df)
    ev_clean = [
        "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
        "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
        "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_gap_fill_frac",
        "ev_d_ret_slot", "ev_d_adv_slot", "ev_d_z", "ev_pre_r5_z", "cal_has_0830_news_today",
    ]
    tk_top = [
        "tk_d_adv_frac", "tk_d_underwater_tw", "tk_d_adverse_ext_slot", "tk_d_er_5s", "tk_d_r2_lin",
        "tk_d_drift_tstat", "tk_d_rv_expansion", "tk_d_time_to_peak", "tk_d_late_share", "tk_d_jump_ratio",
        "tk_tick_imbal_d", "tk_run_len_asym_d", "tk_lift_vs_pull_d", "tk_quote_dir_imbal_d",
        "tk_pre_rate_ramp", "tk_pre_rv_coil", "tk_pre_spr_ramp", "tk_spr_peak_rel_d", "tk_spr_recovery_d",
        "tk_rate_decay_d", "tk_burstiness_d", "tk_max_freeze_rel_d", "tk_ac1_5s_d", "tk_ac1_5s_pre",
        "tk_vr_5s_60s", "tk_break_hold_tw_d", "tk_fakeout_flag_d",
        "tk_first30s_sp_z", "tk_first30s_nq_z", "tk_lead_nq_minus_sp_30s",
    ]
    tier1_new = [
        "xm_em_fx_resid_dxy_r60", "xm_carry_lead_sp_r15", "xm_risk_fx_div_sp_rd",
        "xm_au_ag_r60", "xm_cu_au_r1d", "xm_brent_wti_r1d", "xm_eu_stress_r60", "xm_apac_vs_jp_r1d",
        "dy_real_y10_chg5d", "dy_bei_5y_chg5d_z", "dy_finstress_z3y", "dy_finstress_chg4w", "dy_epu_z",
        "cal_eom_signed_flow", "cal_eoq_signed_flow", "cal_min_to_wmr", "cal_min_to_ny_cut", "cal_tom",
        "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20", "st_vr_5_60m", "st_dd_high_20d", "st_range_pos_20d",
    ]
    partial_tags = ("xm_spy_", "xm_qqq_", "xm_iwm_", "xm_tlt_", "xm_btc_", "xm_ust_", "xm_rut_", "xm2_", "tk_ofi_", "tk_size_", "tk_microprice_")
    core_all = [f for f in all_feats if not f.startswith(partial_tags)]
    # Keep only columns present
    have = set(full.columns)
    sets = [
        ("F_ev_clean", [c for c in ev_clean if c in have]),
        ("F_tk_only", [c for c in tk_top if c in have]),
        ("F_ev_plus_tk", [c for c in dict.fromkeys(ev_clean + tk_top) if c in have]),
        ("F_ev_tk_t1", [c for c in dict.fromkeys(ev_clean + tk_top + tier1_new) if c in have]),
        ("F_full_core", [c for c in core_all if c in have]),
    ]

    # Scenarios: asset class x family
    scenarios = [
        ("US_IDX", US_IDX, "C_us_open"),
        ("US_IDX", US_IDX, "B_shock"),
        ("US_IDX", US_IDX, "A_all"),
        ("FX_GOLD", FX_GOLD, "C_us_open"),
        ("FX_GOLD", FX_GOLD, "B_shock"),
        ("FX_GOLD", FX_GOLD, "A_all"),
    ]
    models = ["ridge_z", "lgb", "xgb", "rf"]

    rows = []
    t0 = time.perf_counter()
    for grp, syms, fam in scenarios:
        base_s = full.filter(pl.col("symbol").is_in(syms))
        base_s = base_s.filter(pl.col("family").str.starts_with("A_")) if fam == "A_all" else base_s.filter(pl.col("family") == fam)
        base_s = base_s.filter(pl.col("tk_time_cont_R").is_not_null() & pl.col("tk_time_cont_R").is_finite() & (pl.col("y_exit_ms") > 0))
        if base_s.height < 1000:
            continue
        y_all = base_s["tk_time_cont_R"].to_numpy().astype(np.float64)
        yf_all = base_s["tk_time_fade_R"].to_numpy().astype(np.float64)
        ytp2_all = base_s["tk_tp2_cont_R"].to_numpy().astype(np.float64)
        yr_all = base_s["year"].to_numpy().astype(np.int32)
        ex_all = base_s["y_exit_ms"].to_numpy().astype(np.int64)
        dec_all = base_s["dec_ms"].to_numpy().astype(np.int64)
        day_all = base_s["day"].cast(pl.String).to_numpy()
        sym_all = base_s["symbol"].to_numpy()
        w_all = _cluster_weights(dec_all)

        for sname, flist in sets:
            X_all = base_s.select(flist).to_numpy().astype(np.float64)
            for mod in models:
                for fold_name, val_yr, cut_dt in FOLDS:
                    cm = _utc_ms(cut_dt)
                    tr_m = ex_all < cm
                    va_m = yr_all == val_yr
                    if tr_m.sum() < 400 or va_m.sum() < 150:
                        continue
                    pred_tr, pred_va, info = fit_predict_model(
                        mod, X_all[tr_m], y_all[tr_m], w_all[tr_m], yr_all[tr_m], ex_all[tr_m], X_all[va_m]
                    )
                    ic, n = spearman_ic(pred_va, y_all[va_m], min_n=50)
                    # Real-tick evaluation at train top 20% (q80 continuation) and bottom 20% (q20 fade)
                    q80 = float(np.quantile(pred_tr, 0.80))
                    q70 = float(np.quantile(pred_tr, 0.70))
                    q20 = float(np.quantile(pred_tr, 0.20))
                    m_c80 = pred_va >= q80
                    m_c70 = pred_va >= q70
                    m_f20 = pred_va <= q20
                    d_all_yr = sorted(set(day_all[va_m].tolist()))

                    c80_R = float(y_all[va_m][m_c80].mean()) if m_c80.any() else math.nan
                    c70_R = float(y_all[va_m][m_c70].mean()) if m_c70.any() else math.nan
                    f20_R = float(yf_all[va_m][m_f20].mean()) if m_f20.any() else math.nan
                    c80_tp2 = float(np.nanmean(ytp2_all[va_m][m_c80])) if m_c80.any() else math.nan
                    # Portfolio daily Sharpe (equal-weight across active symbols on each day; 0 on non-traded days!)
                    n_syms = len(syms)
                    sh_c80 = daily_sharpe_all_days(d_all_yr, day_all[va_m][m_c80], y_all[va_m][m_c80] / n_syms)
                    sh_c70 = daily_sharpe_all_days(d_all_yr, day_all[va_m][m_c70], y_all[va_m][m_c70] / n_syms)
                    # Per-symbol q80 real-tick Sharpe & mean R
                    sym_stats = {}
                    for sy in syms:
                        sm_v = sym_all[va_m] == sy
                        sc = sm_v & m_c80
                        d_sy = sorted(set(day_all[va_m][sm_v].tolist()))
                        sym_stats[f"meanR_{sy[:6]}"] = float(y_all[va_m][sc].mean()) if sc.any() else math.nan
                        sym_stats[f"sh_{sy[:6]}"] = daily_sharpe_all_days(d_sy, day_all[va_m][sc], y_all[va_m][sc])
                    rows.append({
                        "group": grp, "family": fam, "feature_set": sname, "model": mod, "info": info,
                        "fold": fold_name, "n_val": n, "n_feat": len(flist), "ic": ic,
                        "n_c80": int(m_c80.sum()), "c80_R": c80_R, "c80_sh": sh_c80,
                        "n_c70": int(m_c70.sum()), "c70_R": c70_R, "c70_sh": sh_c70,
                        "c80_tp2_R": c80_tp2, "n_f20": int(m_f20.sum()), "f20_R": f20_R,
                        **sym_stats,
                    })
        print(f"Done {grp} | {fam} ({time.perf_counter() - t0:.1f}s)", flush=True)

    res = pd.DataFrame(rows)
    out_dir = Path(args.out_dir)
    res.to_csv(out_dir / "cv_ml_2015_2019.csv", index=False)

    g = (
        res.sort_values("fold")
        .groupby(["group", "family", "feature_set", "model"], as_index=False)
        .agg(
            n_feat=("n_feat", "first"),
            ic_18=("ic", lambda s: s.iloc[0]),
            ic_19=("ic", lambda s: s.iloc[1] if len(s) > 1 else math.nan),
            ic_mean=("ic", "mean"),
            both_pos_ic=("ic", lambda s: int((s > 0).all() and len(s) == 2)),
            c80_R_18=("c80_R", lambda s: s.iloc[0]),
            c80_R_19=("c80_R", lambda s: s.iloc[1] if len(s) > 1 else math.nan),
            c80_R_mean=("c80_R", "mean"),
            c80_sh_mean=("c80_sh", "mean"),
            c70_R_mean=("c70_R", "mean"),
            c70_sh_mean=("c70_sh", "mean"),
            f20_R_mean=("f20_R", "mean"),
            c80_tp2_mean=("c80_tp2_R", "mean"),
            both_pos_R=("c80_R", lambda s: int((s > 0).all() and len(s) == 2)),
        )
    )
    g.to_csv(out_dir / "cv_ml_2015_2019_summary.csv", index=False)

    for grp in ("US_IDX", "FX_GOLD"):
        print(f"\n=== {grp}: Top 15 by REAL-TICK c80_sh_mean (positive IC or R in both 2018 & 2019) ===")
        top = g.query("group == @grp and both_pos_R == 1").sort_values("c80_sh_mean", ascending=False).head(15)
        if len(top) == 0:
            top = g.query("group == @grp").sort_values("ic_mean", ascending=False).head(10)
        print(top[["family", "feature_set", "model", "n_feat", "ic_18", "ic_19", "c80_R_18", "c80_R_19", "c80_sh_mean", "c70_sh_mean", "c80_tp2_mean", "f20_R_mean"]].round(3).to_string(index=False))
    print(f"\nFinished in {time.perf_counter() - t0:.1f}s -> {out_dir / 'cv_ml_2015_2019.csv'}")


if __name__ == "__main__":
    main()
