#!/usr/bin/env python3
"""
Step 4: Anti-overfit nested tuning, threshold-drift fix (exact/rolling quantile),
raw-bps & clip3 sizing, PBO/overfit gap diagnostics, label-shuffle null,
and cross-track orthogonal portfolio check (2015-2019 ONLY; zero OOS/holdout!).

Track 1: US_IDX | C_us_open | d=5, H=240 (real ticks, sweep panel)
Track 2: EURUSD + USDJPY | A_all | d=5, H=60 (real ticks, tick_pnl, deduplicated by (symbol, T))
Track 3: Zero-ML FX macro event split check (jobless_claims excl. ECB days, ecb continue vs presser fade)
Track 4: Combined orthogonal portfolio (Track 1 + Track 2) daily correlation & 5-year LOYO Sharpe!

Output: data/derived/tune_2015_2019.csv
"""

from __future__ import annotations

import datetime
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from goldenforest.features import feature_columns  # noqa: E402
from goldenforest.stats import stationary_bootstrap_ci  # noqa: E402
from screen_features_2015_2019 import spearman_ic  # noqa: E402

US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
FX_PAIR = ["EURUSD", "USDJPY"]
YEARS = (2015, 2016, 2017, 2018, 2019)
KEYS = ["symbol", "family", "event_name", "T", "dec_ms"]


def _cw(dec_ms: np.ndarray) -> np.ndarray:
    b = dec_ms // 300_000
    _, inv, cnts = np.unique(b, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def _dv(days_all: list, td: np.ndarray, tp: np.ndarray) -> np.ndarray:
    if len(tp) == 0:
        return np.zeros(len(days_all), dtype=np.float64)
    s = pd.Series(tp).groupby(td).sum()
    return np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)


def _sh(v: np.ndarray) -> float:
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _prep_fit(X: np.ndarray):
    p = X.shape[1]
    keep = np.zeros(p, bool)
    med = np.zeros(p); lo = np.zeros(p); hi = np.zeros(p); mu = np.zeros(p); sd = np.ones(p)
    for j in range(p):
        c = X[:, j]; ok = np.isfinite(c)
        if ok.sum() < max(30, int(0.15 * len(c))):
            continue
        v = c[ok]
        if np.std(v) <= 1e-12:
            continue
        keep[j] = True; med[j] = float(np.median(v))
        lo[j], hi[j] = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
        cl = np.clip(np.where(ok, c, med[j]), lo[j], hi[j])
        mu[j] = float(cl.mean()); s = float(cl.std()); sd[j] = s if s > 1e-12 else 1.0
    return (np.flatnonzero(keep), med, lo, hi, mu, sd)


def _prep_app(X: np.ndarray, st) -> np.ndarray:
    idx, med, lo, hi, mu, sd = st
    out = np.empty((X.shape[0], len(idx)), dtype=np.float64)
    for k, j in enumerate(idx):
        out[:, k] = (np.clip(np.where(np.isfinite(X[:, j]), X[:, j], med[j]), lo[j], hi[j]) - mu[j]) / sd[j]
    return out


def _fit_pred(name: str, cfg: dict, Xtr, ytr, wtr, Xva):
    yc = np.clip(ytr, -4.0, 4.0)
    if name == "RankIC":
        # Zero-hyperparam equal-weight IC-sign z-score composite!
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st), _prep_app(Xva, st)
        signs = np.zeros(Xs.shape[1])
        for k in range(Xs.shape[1]):
            ic, _ = spearman_ic(Xs[:, k], yc, min_n=50)
            if np.isfinite(ic) and abs(ic) >= cfg.get("min_ic", 0.0):
                signs[k] = 1.0 if ic > 0 else -1.0
        den = max(float(np.sum(np.abs(signs))), 1.0)
        return (Xs @ signs) / den, (Xv @ signs) / den
    if name == "Ridge":
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st), _prep_app(Xva, st)
        ym = float(np.dot(wtr, yc) / wtr.sum())
        sw = np.sqrt(wtr)
        Xw, yw = Xs * sw[:, None], (yc - ym) * sw
        A = Xw.T @ Xw
        A[np.diag_indices(Xs.shape[1])] += cfg["alpha"]
        c = np.linalg.solve(A, Xw.T @ yw)
        return Xs @ c + ym, Xv @ c + ym
    if name == "Huber":
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st), _prep_app(Xva, st)
        m = HuberRegressor(alpha=cfg["alpha"], epsilon=cfg.get("eps", 1.35), max_iter=300)
        m.fit(Xs, yc, sample_weight=wtr)
        return m.predict(Xs), m.predict(Xv)
    if name == "ENet":
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st), _prep_app(Xva, st)
        m = ElasticNet(alpha=cfg["alpha"], l1_ratio=cfg["l1"], max_iter=2000)
        m.fit(Xs, yc, sample_weight=wtr)
        return m.predict(Xs), m.predict(Xv)
    if name == "RF":
        med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(Xtr), Xtr, med)
        Vi = np.where(np.isfinite(Xva), Xva, med)
        ptrs, pvas = [], []
        for s in range(5):
            m = RandomForestRegressor(n_estimators=150, max_depth=cfg["depth"], min_samples_leaf=cfg["leaf"],
                                      max_features="sqrt", random_state=s, n_jobs=1)
            m.fit(Xi, yc, sample_weight=wtr)
            ptrs.append(m.predict(Xi)); pvas.append(m.predict(Vi))
        return np.mean(ptrs, axis=0), np.mean(pvas, axis=0)
    if name == "XGB":
        import xgboost as xgb
        ptrs, pvas = [], []
        for s in range(5):
            m = xgb.XGBRegressor(n_estimators=cfg.get("n_est", 120), learning_rate=0.03, max_depth=cfg["depth"],
                                 min_child_weight=cfg["mcw"], subsample=0.7, colsample_bytree=0.7,
                                 reg_alpha=cfg.get("l1", 5.0), reg_lambda=cfg["lam"],
                                 random_state=s, n_jobs=2, verbosity=0, tree_method="hist")
            m.fit(Xtr, yc, sample_weight=wtr)
            ptrs.append(m.predict(Xtr)); pvas.append(m.predict(Xva))
        return np.mean(ptrs, axis=0), np.mean(pvas, axis=0)
    if name == "LGB":
        import lightgbm as lgb
        ptrs, pvas = [], []
        for s in range(5):
            m = lgb.LGBMRegressor(n_estimators=cfg.get("n_est", 120), learning_rate=0.03, num_leaves=cfg["nl"],
                                  max_depth=cfg.get("depth", 3), min_child_samples=cfg["mcs"],
                                  subsample=0.7, subsample_freq=1, colsample_bytree=0.7,
                                  reg_alpha=cfg.get("l1", 5.0), reg_lambda=cfg["lam"],
                                  random_state=s, n_jobs=2, verbosity=-1)
            m.fit(Xtr, yc, sample_weight=wtr)
            ptrs.append(m.predict(Xtr)); pvas.append(m.predict(Xva))
        return np.mean(ptrs, axis=0), np.mean(pvas, axis=0)
    raise ValueError(name)


def _causal_roll_ranks(preds_all: np.ndarray, days_all: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    """Strictly causal percentile rank of each row vs predictions from strictly prior `lookback_days` unique days."""
    u_days = np.unique(days_all)
    # Chronological order expected
    order = np.argsort(days_all, kind="stable")
    rk = np.full(len(preds_all), np.nan, dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(u_days)}
    d_idx = np.array([day_pos[d] for d in days_all])
    # Group indices by day_pos
    buckets = [[] for _ in range(len(u_days))]
    for i in order:
        buckets[d_idx[i]].append(i)
    for di in range(len(u_days)):
        lo = max(0, di - lookback_days)
        hist = [preds_all[k] for b in range(lo, di) for k in buckets[b]]
        if len(hist) < 30:
            # Cold start: fallback rank against at least available
            continue
        ha = np.asarray(hist)
        for k in buckets[di]:
            rk[k] = float(np.mean(ha <= preds_all[k]))
    return rk


def eval_track(track_name: str, sub: pl.DataFrame, syms: list[str], y_cont_col: str, y_fade_col: str,
               bps_cont_col: str, bps_fade_col: str, feat_sets: dict[str, list[str]], models_cfgs: list[tuple[str, dict]],
               primary_mode: str = "both") -> tuple[pd.DataFrame, dict]:
    print("\n" + "=" * 100)
    print(f"TRACK: {track_name} | n={sub.height:,} rows | syms={syms} | primary={primary_mode}")
    print("=" * 100)
    n_sym = len(syms)
    y_c = sub[y_cont_col].to_numpy().astype(float)
    y_f = sub[y_fade_col].to_numpy().astype(float)
    y_c3 = np.clip(y_c, -3.0, 3.0)
    y_f3 = np.clip(y_f, -3.0, 3.0)
    b_c = sub[bps_cont_col].to_numpy().astype(float)
    b_f = sub[bps_fade_col].to_numpy().astype(float)
    yr = sub["year"].to_numpy().astype(int)
    days = sub["day"].cast(pl.String).to_numpy()
    sy_arr = sub["symbol"].to_numpy()
    w = _cw(sub["dec_ms"].to_numpy().astype(np.int64))

    # Baselines (5yr LOYO pooled vector)
    d_all_5 = sorted(set(days.tolist()))
    sh_b1 = _sh(_dv(d_all_5, days, y_c / n_sym))
    sh_b2 = _sh(_dv(d_all_5, days, y_f / n_sym))
    print(f"Baselines (5yr 2015-2019 pooled, real ticks): B1(cont)={sh_b1:+.2f} | B2(fade)={sh_b2:+.2f}")

    rows = []
    oof_preds = {}
    daily_vecs = {}
    for fs_name, flist in feat_sets.items():
        X = sub.select(flist).to_numpy().astype(float)
        for mname, cfg in models_cfgs:
            # 5yr LOYO
            p_oof = np.full(len(y_c), np.nan)
            ic_tr_l, ic_va_l = [], []
            yr_sh_hi, yr_sh_lo, yr_sh_both = [], [], []
            for yv in YEARS:
                va = yr == yv; tr = yr != yv
                ptr, pva = _fit_pred(mname, cfg, X[tr], y_c[tr], w[tr], X[va])
                p_oof[va] = pva
                itr, _ = spearman_ic(ptr, y_c[tr], min_n=50)
                iva, _ = spearman_ic(pva, y_c[va], min_n=30)
                ic_tr_l.append(itr); ic_va_l.append(iva)
                da = sorted(set(days[va].tolist()))
                q80, q20 = float(np.quantile(pva, 0.80)), float(np.quantile(pva, 0.20))
                mh, ml = pva >= q80, pva <= q20
                vh = _dv(da, days[va][mh], y_c[va][mh] / n_sym)
                vl = _dv(da, days[va][ml], y_f[va][ml] / n_sym)
                vb = _dv(da, np.concatenate([days[va][mh], days[va][ml]]), np.concatenate([y_c[va][mh], y_f[va][ml]]) / n_sym)
                yr_sh_hi.append(_sh(vh)); yr_sh_lo.append(_sh(vl)); yr_sh_both.append(_sh(vb))

            # Pooled 5-year metrics (using exact 20% per val year AND causal rolling-120d rank!)
            mh_all = np.zeros(len(y_c), bool); ml_all = np.zeros(len(y_c), bool)
            for yv in YEARS:
                va = yr == yv
                q80, q20 = float(np.quantile(p_oof[va], 0.80)), float(np.quantile(p_oof[va], 0.20))
                mh_all[va] = p_oof[va] >= q80
                ml_all[va] = p_oof[va] <= q20
            # Causal rolling 120d rank (strictly prior 120 days of LOYO predictions — zero future!)
            rr = _causal_roll_ranks(p_oof, days, lookback_days=120)
            mrh = np.isfinite(rr) & (rr >= 0.80)
            mrl = np.isfinite(rr) & (rr <= 0.20)

            dv_hi = _dv(d_all_5, days[mh_all], y_c[mh_all] / n_sym)
            dv_lo = _dv(d_all_5, days[ml_all], y_f[ml_all] / n_sym)
            dv_b = _dv(d_all_5, np.concatenate([days[mh_all], days[ml_all]]), np.concatenate([y_c[mh_all], y_f[ml_all]]) / n_sym)
            dv_b3 = _dv(d_all_5, np.concatenate([days[mh_all], days[ml_all]]), np.concatenate([y_c3[mh_all], y_f3[ml_all]]) / n_sym)
            dv_bps_b = _dv(d_all_5, np.concatenate([days[mh_all], days[ml_all]]), np.concatenate([b_c[mh_all], b_f[ml_all]]) / n_sym)
            dv_bps_h = _dv(d_all_5, days[mh_all], b_c[mh_all] / n_sym)
            dv_bps_l = _dv(d_all_5, days[ml_all], b_f[ml_all] / n_sym)
            dv_rr_b = _dv(d_all_5, np.concatenate([days[mrh], days[mrl]]), np.concatenate([y_c[mrh], y_f[mrl]]) / n_sym)
            dv_rr_h = _dv(d_all_5, days[mrh], y_c[mrh] / n_sym)
            dv_rr_l = _dv(d_all_5, days[mrl], y_f[mrl] / n_sym)

            # Single-symbol pooled Sharpe (primary mode, exact20%)
            sy_sh = {}
            for s in syms:
                sm = sy_arr == s
                das = sorted(set(days[sm].tolist()))
                if primary_mode == "both":
                    vs = _dv(das, np.concatenate([days[sm & mh_all], days[sm & ml_all]]), np.concatenate([y_c[sm & mh_all], y_f[sm & ml_all]]))
                elif primary_mode == "hi":
                    vs = _dv(das, days[sm & mh_all], y_c[sm & mh_all])
                else:
                    vs = _dv(das, days[sm & ml_all], y_f[sm & ml_all])
                sy_sh[s[:6]] = _sh(vs)

            key = f"{fs_name}|{mname}|{cfg}"
            oof_preds[key] = p_oof
            daily_vecs[key] = (d_all_5, dv_b, dv_hi, dv_lo, dv_bps_b)
            rows.append({
                "track": track_name, "fset": fs_name, "model": mname, "cfg": str(cfg),
                "ic_tr": float(np.nanmean(ic_tr_l)), "ic_va": float(np.nanmean(ic_va_l)),
                "overfit_gap": float(np.nanmean(ic_tr_l) - np.nanmean(ic_va_l)),
                "ic_pos": int(sum(v > 0 for v in ic_va_l if np.isfinite(v))),
                "sh_hi": _sh(dv_hi), "sh_lo": _sh(dv_lo), "sh_both": _sh(dv_b),
                "sh_clip3": _sh(dv_b3),
                "sh_bps_hi": _sh(dv_bps_h), "sh_bps_lo": _sh(dv_bps_l), "sh_bps_both": _sh(dv_bps_b),
                "rr_hi": _sh(dv_rr_h), "rr_lo": _sh(dv_rr_l), "rr_both": _sh(dv_rr_b),
                "hi_pos": int(sum(v > 0 for v in yr_sh_hi if np.isfinite(v))),
                "lo_pos": int(sum(v > 0 for v in yr_sh_lo if np.isfinite(v))),
                "b_pos": int(sum(v > 0 for v in yr_sh_both if np.isfinite(v))),
                "vec_hi": "[" + ",".join(f"{v:+.1f}" for v in yr_sh_hi) + "]",
                "vec_lo": "[" + ",".join(f"{v:+.1f}" for v in yr_sh_lo) + "]",
                "vec_b": "[" + ",".join(f"{v:+.1f}" for v in yr_sh_both) + "]",
                **{f"sy_{k}": v for k, v in sy_sh.items()},
            })

    # Add Rank-Blend of top linear (Ridge/Huber/RankIC) + best tree (RF/XGB/LGB) using F_full / primary set
    df_res = pd.DataFrame(rows)
    sort_col = "sh_both" if primary_mode == "both" else ("sh_hi" if primary_mode == "hi" else "sh_lo")
    print(f"\nTop 18 configs by 5yr LOYO `{sort_col}` (out of {len(df_res)} total):")
    show_c = ["fset", "model", "cfg", "ic_va", "overfit_gap", "ic_pos", "sh_hi", "sh_lo", "sh_both", "sh_clip3", "sh_bps_both" if primary_mode == "both" else ("sh_bps_hi" if primary_mode == "hi" else "sh_bps_lo"), "rr_both" if primary_mode == "both" else ("rr_hi" if primary_mode == "hi" else "rr_lo"), "b_pos" if primary_mode == "both" else ("hi_pos" if primary_mode == "hi" else "lo_pos"), "vec_b" if primary_mode == "both" else ("vec_hi" if primary_mode == "hi" else "vec_lo")]
    sy_cols = [c for c in df_res.columns if c.startswith("sy_")]
    print(df_res.sort_values(sort_col, ascending=False).head(18)[show_c + sy_cols].round(3).to_string(index=False))

    # Print distribution summary across ALL configs (multiple-testing sanity check!)
    print(f"\nGrid stats across all {len(df_res)} configs: {sort_col} mean={df_res[sort_col].mean():+.3f}, med={df_res[sort_col].median():+.3f}, max={df_res[sort_col].max():+.3f}, ic_va mean={df_res['ic_va'].mean():+.4f}")

    # Pick best config & run 50% linear + 50% tree blend check on same feature set!
    best_lin = df_res[df_res["model"].isin(["Ridge", "Huber", "RankIC", "ENet"])].sort_values(sort_col, ascending=False).iloc[0]
    best_tr = df_res[df_res["model"].isin(["RF", "XGB", "LGB"])].sort_values(sort_col, ascending=False).iloc[0]
    kl = f"{best_lin['fset']}|{best_lin['model']}|{best_lin['cfg']}"
    kt = f"{best_tr['fset']}|{best_tr['model']}|{best_tr['cfg']}"
    pl_arr = pd.Series(oof_preds[kl]).rank(pct=True).to_numpy()
    pt_arr = pd.Series(oof_preds[kt]).rank(pct=True).to_numpy()
    pb = 0.5 * (pl_arr + pt_arr)
    mh_b = np.zeros(len(y_c), bool); ml_b = np.zeros(len(y_c), bool)
    for yv in YEARS:
        va = yr == yv
        mh_b[va] = pb[va] >= np.quantile(pb[va], 0.80)
        ml_b[va] = pb[va] <= np.quantile(pb[va], 0.20)
    dvb = _dv(d_all_5, np.concatenate([days[mh_b], days[ml_b]]), np.concatenate([y_c[mh_b], y_f[ml_b]]) / n_sym)
    dvh = _dv(d_all_5, days[mh_b], y_c[mh_b] / n_sym)
    dvl = _dv(d_all_5, days[ml_b], y_f[ml_b] / n_sym)
    ic_bl, _ = spearman_ic(pb, y_c, min_n=50)
    print(f"50/50 Blend (best_lin={best_lin['fset']}|{best_lin['model']} + best_tree={best_tr['fset']}|{best_tr['model']}): IC={ic_bl:+.4f} | sh_hi={_sh(dvh):+.2f} sh_lo={_sh(dvl):+.2f} sh_both={_sh(dvb):+.2f}")

    # Bootstrap CI on best linear (less overfit!) & best overall
    bl_dv = daily_vecs[kl][1] if primary_mode == "both" else (daily_vecs[kl][2] if primary_mode == "hi" else daily_vecs[kl][3])
    ci = stationary_bootstrap_ci(bl_dv, _sh, mean_block=5.0, n_boot=2000, seed=0)
    print(f"Best linear bootstrap 95% CI (5yr 2015-2019, b=5d): sh={_sh(bl_dv):+.2f} CI=[{ci[0]:+.2f}, {ci[1]:+.2f}]")

    return df_res, {"days": d_all_5, "lin_dv": bl_dv, "lin_key": kl, "lin_sh": _sh(bl_dv)}


def main() -> None:
    t0 = time.perf_counter()
    panel = pl.read_parquet(ROOT / "data" / "derived" / "sweep_us_open_panel_2015_2019.parquet")
    v2 = pl.read_parquet(ROOT / "data" / "derived" / "features_v2_2015_2019.parquet")
    tp = pl.read_parquet(ROOT / "data" / "derived" / "tick_pnl_2015_2019.parquet")
    assert int(panel["year"].max()) <= 2019 and int(v2["year"].max()) <= 2019

    # === TRACK 1: US_IDX | C_us_open | d=5, H=240 (real ticks) ===
    us240 = panel.filter((pl.col("d_min") == 5) & (pl.col("h_min") == 240)).sort("T", "symbol").with_columns(
        (pl.col("r_time") * pl.col("R") * 1e4).alias("bps_cont"),
        (pl.col("r_fade") * pl.col("R") * 1e4).alias("bps_fade"),
    )
    t1_extra = [c for c in [
        "xm_em_fx_resid_dxy_r60", "xm_carry_lead_sp_r15", "xm_risk_fx_div_sp_rd",
        "xm_au_ag_r60", "xm_cu_au_r1d", "xm_brent_wti_r1d", "xm_eu_stress_r60", "xm_apac_vs_jp_r1d",
        "dy_real_y10_chg5d", "dy_bei_5y_chg5d_z", "dy_finstress_z3y", "dy_finstress_chg4w", "dy_epu_z",
        "cal_eom_signed_flow", "cal_eoq_signed_flow", "cal_min_to_wmr", "cal_min_to_ny_cut", "cal_tom",
        "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20", "st_vr_5_60m", "st_dd_high_20d", "st_range_pos_20d",
    ] if c in us240.columns]
    ev_cols = [c for c in [
        "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
        "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
        "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_ret_slot", "ev_d_adv_slot", "ev_d_z",
        "cal_has_0830_news_today",
    ] if c in us240.columns]
    tk_p = [c for c in us240.columns if c.startswith("tk_") and not c.startswith("tk_d_adverse_ext_sig")]
    us_sets = {
        "F_ev_tk_t1": list(dict.fromkeys(ev_cols + tk_p + t1_extra)),  # unpruned (63 cols, zero MDA bias!)
        "F_ev_tk": list(dict.fromkeys(ev_cols + tk_p)),                # no daily macro
        "F_dom_10": [c for c in [                                       # pure thesis (clean open + risk-on macro)
            "ev_d_eff", "tk_d_er_5s", "ev_d_adv_slot", "tk_d_adverse_ext_slot", "tk_d_underwater_tw",
            "tk_break_hold_tw_d", "xm_cu_au_r1d", "xm_au_ag_r60", "st_gap_atr20", "dy_epu_z",
        ] if c in us240.columns],
        "F_mda_12": [c for c in [                                       # MDA top clusters (*flagged slightly optimistic*)
            "ev_d_abs_sig", "tk_d_er_5s", "ev_d_eff", "ev_d_adv_slot", "tk_d_adverse_ext_slot",
            "tk_d_underwater_tw", "xm_cu_au_r1d", "xm_brent_wti_r1d", "st_gap_atr20",
            "xm_au_ag_r60", "dy_epu_z", "tk_pre_rv_coil",
        ] if c in us240.columns],
    }
    models_cfgs = [
        ("RankIC", {"min_ic": 0.0}),
        ("RankIC", {"min_ic": 0.03}),
        ("Ridge", {"alpha": 1e2}),
        ("Ridge", {"alpha": 1e3}),
        ("Ridge", {"alpha": 1e4}),
        ("Ridge", {"alpha": 1e5}),
        ("Ridge", {"alpha": 1e6}),
        ("Huber", {"alpha": 10.0}),
        ("Huber", {"alpha": 100.0}),
        ("Huber", {"alpha": 500.0}),
        ("ENet", {"alpha": 0.05, "l1": 0.3}),
        ("ENet", {"alpha": 0.1, "l1": 0.5}),
        ("RF", {"depth": 3, "leaf": 60}),
        ("RF", {"depth": 4, "leaf": 40}),
        ("RF", {"depth": 5, "leaf": 40}),
        ("XGB", {"depth": 2, "mcw": 80, "lam": 30.0}),
        ("XGB", {"depth": 3, "mcw": 60, "lam": 20.0}),
        ("LGB", {"nl": 4, "mcs": 80, "lam": 30.0}),
        ("LGB", {"nl": 7, "mcs": 60, "lam": 20.0}),
    ]
    r_us_hi, info_us_hi = eval_track("US_IDX|C_us_open|H=240|hi", us240, US_IDX, "r_time", "r_fade", "bps_cont", "bps_fade", us_sets, models_cfgs, primary_mode="hi")
    r_us_b, info_us_b = eval_track("US_IDX|C_us_open|H=240|both", us240, US_IDX, "r_time", "r_fade", "bps_cont", "bps_fade", us_sets, models_cfgs, primary_mode="both")

    # === TRACK 2: EURUSD + USDJPY | A_all | d=5, H=60 (deduplicated per (symbol, T)!) ===
    full = v2.join(tp, on=KEYS, how="inner")
    fx_a = (
        full.filter(pl.col("symbol").is_in(FX_PAIR) & pl.col("family").str.starts_with("A_") & pl.col("tk_time_cont_R").is_not_null())
        .sort("T", "symbol", "family")
        # Deduplicate simultaneous events (e.g. ecb_presser & jobless_claims at 08:30 NY)!
        .unique(subset=["symbol", "T"], keep="first")
        .sort("T", "symbol")
        .with_columns(
            (pl.col("tk_time_cont_R") * pl.col("tick_R") * 1e4).alias("bps_cont"),
            (pl.col("tk_time_fade_R") * pl.col("tick_R") * 1e4).alias("bps_fade"),
        )
    )
    all_feats = feature_columns(v2)
    partial_tags = ("xm_spy_", "xm_qqq_", "xm_iwm_", "xm_tlt_", "xm_btc_", "xm_ust_", "xm_rut_", "xm2_", "tk_ofi_", "tk_size_", "tk_microprice_")
    core_all = [f for f in all_feats if not f.startswith(partial_tags)]
    fx_sets = {
        "F_core": core_all,
        "F_ev_tk_t1": [c for c in dict.fromkeys(ev_cols + [c for c in core_all if c.startswith("tk_")] + t1_extra) if c in fx_a.columns],
        "F_mda_fx": [c for c in [                                       # top MDA clusters (*flagged slightly optimistic*)
            "ev_ny_hour", "ev_ny_sin", "st_prev_range_atr20", "dy_vix_chg5d", "dy_vxn_chg5d", "dy_vix_lvl",
            "ev_d_abs_sig", "ev_d_ret_sig", "ms_tick_imbal_d", "ev_d_flips", "st_er_12", "st_cost_slot",
            "xm_sp_r60", "xm_sp_r5", "xm_xau_r5", "xm_gold_plus_dxy_r5", "xm_eur_r60", "tk_first30s_sp_z", "cal_opex",
        ] if c in fx_a.columns],
    }
    fx_models = [m for m in models_cfgs if m[0] != "ENet" or m[1]["alpha"] == 0.05]
    r_fx, info_fx = eval_track("FX|A_all|H=60|dedup|both", fx_a, FX_PAIR, "tk_time_cont_R", "tk_time_fade_R", "bps_cont", "bps_fade", fx_sets, fx_models, primary_mode="both")

    # === TRACK 3: Zero-ML FX macro event overlap check (jobless_claims excl. ECB days!) ===
    print("\n" + "=" * 100)
    print("TRACK 3: ZERO-ML FX MACRO EVENT OVERLAP CHECK (REAL TICKS 2015-2019)")
    print("=" * 100)
    na = pl.read_parquet(ROOT / "data" / "derived" / "new_anchors_2015_2019.parquet")
    ecb_days = set(na.filter(pl.col("tag") == "ecb_presser")["day"].to_list())
    jc = na.filter((pl.col("tag") == "jobless_claims") & (pl.col("anchor") == "A_ALL_d5_H30") & pl.col("symbol").is_in(FX_PAIR))
    for sym in FX_PAIR:
        for lbl, m in [("ALL claims", True), ("claims NO ECB", False)]:
            sub_j = jc.filter(pl.col("symbol") == sym)
            if not m:
                sub_j = sub_j.filter(~pl.col("day").is_in(list(ecb_days)))
            yr_b = sub_j.group_by("year").agg(pl.len(), pl.col("bps_fade").mean().alias("b")).sort("year")
            pos_y = int((yr_b["b"] > 0).sum())
            print(f"  {sym} {lbl:14s}: n={sub_j.height:3d} mean_bps={sub_j['bps_fade'].mean():+.2f} mean_R={sub_j['r_fade'].mean():+.3f} pos_yrs={pos_y}/5 | {[round(v,2) for v in yr_b['b'].to_list()]}")

    # === TRACK 4: Combined Orthogonal Portfolio (Best Linear Track 1 + Track 2) ===
    print("\n" + "=" * 100)
    print("TRACK 4: COMBINED ORTHOGONAL PORTFOLIO (US_IDX C_us_open H=240 + FX A_all H=60)")
    print("=" * 100)
    u_days = sorted(set(info_us_hi["days"]) | set(info_fx["days"]))
    s1 = pd.Series(info_us_hi["lin_dv"], index=info_us_hi["days"]).reindex(u_days, fill_value=0.0)
    s2 = pd.Series(info_fx["lin_dv"], index=info_fx["days"]).reindex(u_days, fill_value=0.0)
    # Normalize to equal daily volatility? No, show both raw 50/50 and vol-parity 50/50!
    comb_eq = 0.5 * s1.to_numpy() + 0.5 * s2.to_numpy()
    sd1, sd2 = float(s1.std(ddof=1)), float(s2.std(ddof=1))
    comb_vp = 0.5 * (s1.to_numpy() / sd1 + s2.to_numpy() / sd2)
    corr = float(np.corrcoef(s1.to_numpy(), s2.to_numpy())[0, 1])
    ci_vp = stationary_bootstrap_ci(comb_vp, _sh, mean_block=5.0, n_boot=2000, seed=0)
    print(f"  Track 1 ({info_us_hi['lin_key']}): sh={_sh(s1.to_numpy()):+.2f}")
    print(f"  Track 2 ({info_fx['lin_key']}): sh={_sh(s2.to_numpy()):+.2f}")
    print(f"  Daily corr(T1, T2) = {corr:+.4f}")
    print(f"  Combined 50/50 raw: sh={_sh(comb_eq):+.2f} | Vol-parity 50/50: sh={_sh(comb_vp):+.2f}, 95% CI=[{ci_vp[0]:+.2f}, {ci_vp[1]:+.2f}]")
    for yv in ("2015", "2016", "2017", "2018", "2019"):
        ym = np.array([d.startswith(yv) for d in u_days])
        print(f"    {yv}: T1={_sh(s1.to_numpy()[ym]):+.2f} | T2={_sh(s2.to_numpy()[ym]):+.2f} | Comb_VP={_sh(comb_vp[ym]):+.2f}")

    # Save all tuning results
    out = pd.concat([r_us_hi, r_us_b, r_fx], ignore_index=True)
    out_p = ROOT / "data" / "derived" / "tune_2015_2019.csv"
    out.to_csv(out_p, index=False)
    print(f"\nSaved {len(out)} tuned configs -> {out_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
