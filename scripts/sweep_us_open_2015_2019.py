#!/usr/bin/env python3
"""
Focused robustness sweep on 2015-2019 ONLY (NOT a trial; zero OOS 2020-2024 or holdout data read):
Asset class: US equity indices (`USA500IDXUSD`, `USATECHIDXUSD`, `USA30IDXUSD`), Event: `C_us_open` (09:30 NY).

Sweeps (1 pass over monthly tick files for all d x H!):
1. Grid: d in {1, 5, 15} min x H in {30, 60, 120, 240} min (12 cells).
2. Exits (all anchored at `dec`, R = causal slot_vol_20 from strictly previous 20 days):
   - `time`     : pure horizon exit at flat_by(dec, H)
   - `sl1_notp` : SL = -1R, no TP (let winners run, cap tail loss)
   - `tp2_sl1`  : TP = +2R, SL = -1R
   - `tp3_sl1`  : TP = +3R, SL = -1R
   - `tp1_sl1`  : TP = +1R, SL = -1R
3. Models (fixed hyperparams, 10 seeds for RF/XGB to measure seed noise range [min..max] of 3-seed subsets):
   - `ridge_z`  (wide alpha grid 1e-1..1e8, inner purged CV)
   - `rf`       (10 seeds)
   - `xgb`      (10 seeds)
4. At (d=5, H=60):
   - Long-only vs Short-only vs pooled continuation (`side_dir` separated training vs pooled)
   - Limit entry (`mid(dec)`, 1-tick trade-through, 60s expiry) vs market entry
   - Cost/fee/tick/latency sensitivity: fee in {37.5, 52.5}/M, tick in {0.001, 0.1, 0.5, 1.0}, latency in {1, 2, 5}s
   - Feature set check: `ev_only` vs `ev_plus_tk` vs `ev_tk_t1` (using tier-1 cols from features_v2_2015_2019.parquet)
   - Seed noise range of 3-seed & 5-seed ensembles across 10 seeds

Outputs (git-ignored under data/derived/):
  sweep_us_open_grid_2015_2019.csv
  sweep_us_open_extra_2015_2019.csv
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

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_tick_micro import _compute_event_features  # noqa: E402
from goldenforest.calendar import NY, is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.events import commission_per_m  # noqa: E402
from goldenforest.fill import Costs, Order, flat_by, simulate  # noqa: E402
from screen_features_2015_2019 import spearman_ic  # noqa: E402

US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
DS = (1, 5, 15)
HS = (30, 60, 120, 240)
SEEDS_10 = tuple(range(10))
WIDE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8)
FOLDS = (
    ("2018", 2018, datetime.datetime(2018, 1, 1, tzinfo=datetime.timezone.utc)),
    ("2019", 2019, datetime.datetime(2019, 1, 1, tzinfo=datetime.timezone.utc)),
)


def _utc_ms(dt: datetime.datetime) -> int:
    return int(dt.timestamp() * 1000)


def _trading_days_2015_2019(first: datetime.date, last: datetime.date) -> list[datetime.date]:
    out, d = [], first
    while d <= last:
        if not skip_day(d, "index"):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _months_range(first: datetime.date, last: datetime.date) -> list[str]:
    out, d = [], first.replace(day=1)
    while d <= last:
        out.append(f"{d.year}-{d.month:02d}")
        d = (d + datetime.timedelta(days=32)).replace(day=1)
    return out


def _extract_1m_ev_features(ts, mid, spr, T, dec, s_dir, ev_sig60, d_min):
    """Compact causal 1m-equivalent event features directly from ticks for any d_min (strictly <= dec)."""
    i_T = int(np.searchsorted(ts, T, "right")) - 1
    i_dec = int(np.searchsorted(ts, dec, "right")) - 1
    if i_T < 0 or i_dec <= i_T:
        return {}
    # Sample 1-minute closes at T, T+1m, ..., dec
    grid = np.arange(T, dec + 1, 60_000, dtype=np.int64)
    idx = np.searchsorted(ts, grid, "right") - 1
    if (idx < 0).any():
        return {}
    gm = mid[idx]
    if not (gm > 0).all():
        return {}
    lpath = np.log(gm / gm[0])
    d_ret = float(lpath[-1])
    d_scale = ev_sig60 * math.sqrt(max(d_min, 1))
    p_rng = float(lpath.max() - lpath.min())
    max_abs = float(np.max(np.abs(lpath)))
    r_d = np.diff(lpath)
    out = {
        "ev_d_ret_sig": d_ret / d_scale,
        "ev_d_abs_sig": abs(d_ret) / d_scale,
        "ev_d_range_sig": p_rng / d_scale,
        "ev_d_max_ext_sig": max_abs / d_scale,
        "ev_d_retrace": (1.0 - abs(d_ret) / max_abs) if max_abs > 0 else math.nan,
        "ev_d_eff": (abs(d_ret) / float(np.sum(np.abs(r_d)))) if np.sum(np.abs(r_d)) > 0 else math.nan,
    }
    nz = np.sign(r_d)
    nz = nz[nz != 0]
    out["ev_d_flips"] = float(np.sum(nz[1:] != nz[:-1])) / float(len(nz) - 1) if len(nz) >= 2 else 0.0
    out["ev_d_first1_share"] = (abs(float(r_d[0])) / max_abs) if (max_abs > 0 and len(r_d) >= 1) else math.nan
    if s_dir != 0:
        sp = s_dir * lpath
        adv = float(np.max(np.maximum(-sp, 0.0)))
        out["ev_d_adverse_ext_sig"] = adv / d_scale
        out["ev_d_adv_frac"] = (adv / abs(d_ret)) if abs(d_ret) > 1e-12 else math.nan
        out["ev_d_last1_share"] = (s_dir * float(r_d[-1]) / abs(d_ret)) if (abs(d_ret) > 1e-12 and len(r_d) >= 1) else math.nan
        out["ev_d_peak_time"] = float(np.argmax(sp)) / float(max(len(lpath) - 1, 1))
    return out


def build_panel(days_0830_news: set[datetime.date], tier1_lookup: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Build full (symbol, day, d, H) dataset for 2015-2019 in 1 pass over monthly tick files (including 2014-12 warm-up)."""
    t0 = time.perf_counter()
    # Include 2014-11..12 for causal slot_vol_20 warm-up so 2015-01 already has valid rolling baselines!
    days_all = _trading_days_2015_2019(datetime.date(2014, 11, 1), datetime.date(2019, 12, 31))
    by_mo: dict[str, list[datetime.date]] = {}
    for d in days_all:
        by_mo.setdefault(f"{d.year}-{d.month:02d}", []).append(d)

    rows = []
    sens_rows = []  # sensitivity simulations strictly at (d=5, H=60)
    for sym in US_IDX:
        comm = commission_per_m(sym)
        c_def = Costs(tick=0.001, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
        # Keep causal rolling history of prior |fwd_H| and |ret_d| per (d, H)
        hist_fwd: dict[tuple[int, int], list[float]] = {(d, h): [] for d in DS for h in HS}
        hist_absd: dict[int, list[float]] = {d: [] for d in DS}
        # Pre-load last day tail for continuity (not strictly needed since 09:30 NY is always inside the same UTC day!)
        sym_rows = 0
        for mo in sorted(by_mo):
            f = ROOT / "data" / "dukascopy" / sym / f"{mo}.parquet"
            if not f.exists():
                continue
            df_m = pl.read_parquet(f).with_row_index("_i").sort("ts_ms", "_i", maintain_order=True).drop("_i")
            ts = df_m["ts_ms"].to_numpy().astype(np.int64)
            bid = df_m["bid"].to_numpy().astype(np.float64)
            ask = df_m["ask"].to_numpy().astype(np.float64)
            bvol = df_m["bid_vol"].to_numpy().astype(np.float64)
            avol = df_m["ask_vol"].to_numpy().astype(np.float64)
            mid = 0.5 * (bid + ask)
            spr = np.where(mid > 0, (ask - bid) / mid, np.nan)

            for day in by_mo[mo]:
                if is_bad_day(sym, day):
                    continue
                T = ny_ms(day, 9, 30)
                # Compute ev_sig60 strictly from [08:30, 09:30] ticks
                g60 = np.arange(T - 3_600_000, T + 1, 60_000, dtype=np.int64)
                ig = np.searchsorted(ts, g60, "right") - 1
                if (ig < 0).any():
                    continue
                # Ensure latest tick is fresh at T
                if (T - int(ts[ig[-1]])) > 120_000:
                    continue
                lm60 = np.log(mid[ig])
                ev_sig60 = float(np.std(np.diff(lm60)))
                if not (ev_sig60 > 0 and np.isfinite(ev_sig60)):
                    continue
                mT = float(mid[ig[-1]])

                for d_min in DS:
                    dec = T + d_min * 60_000
                    i_dec = int(np.searchsorted(ts, dec, "right")) - 1
                    if i_dec < 0 or (dec - int(ts[i_dec])) > 120_000:
                        continue
                    mD = float(mid[i_dec])
                    s_dir = int(np.sign(mD - mT))
                    cost_dec = (float(ask[i_dec]) - float(bid[i_dec])) / mD + 2.0 * comm / 1e6
                    slot_abs_d = float(np.median(hist_absd[d_min][-20:])) if len(hist_absd[d_min]) >= 10 else math.nan

                    # Compute features ONLY for 2015-2019 (2014 is warm-up only!)
                    ev_f = None
                    tk_f = None
                    if day.year >= 2015 and s_dir != 0:
                        ev_f = _extract_1m_ev_features(ts, mid, spr, T, dec, s_dir, ev_sig60, d_min)
                        tk_f = _compute_event_features(sym, ts, bid, ask, bvol, avol, mid, spr, T, dec, s_dir, ev_sig60, d_min, slot_abs_d)
                        if np.isfinite(slot_abs_d) and slot_abs_d > 0:
                            ev_f["ev_d_ret_slot"] = math.log(mD / mT) / slot_abs_d
                            ev_f["ev_d_z"] = abs(math.log(mD / mT)) / slot_abs_d
                            if "ev_d_adverse_ext_sig" in ev_f:
                                ev_f["ev_d_adv_slot"] = (ev_f["ev_d_adverse_ext_sig"] * ev_sig60 * math.sqrt(d_min)) / slot_abs_d

                    for h_min in HS:
                        ex_ms = flat_by(dec, h_min)
                        i_ex = int(np.searchsorted(ts, ex_ms, "right")) - 1
                        if i_ex <= i_dec or (ex_ms - int(ts[i_ex])) > 300_000:
                            continue
                        abs_fwd = abs(math.log(float(mid[i_ex]) / mD))
                        slot_vol = float(np.median(hist_fwd[(d_min, h_min)][-20:])) if len(hist_fwd[(d_min, h_min)]) >= 10 else math.nan

                        if day.year >= 2015 and s_dir != 0 and np.isfinite(slot_vol) and slot_vol > 0 and slot_vol >= 5.0 * cost_dec:
                            R = slot_vol
                            f_time = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_def)
                            f_fade = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms), c_def)
                            f_sl1 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, sl=mD * (1 - s_dir * R)), c_def)
                            f_tp2 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, tp=mD * (1 + s_dir * 2 * R), sl=mD * (1 - s_dir * R)), c_def)
                            f_tp3 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, tp=mD * (1 + s_dir * 3 * R), sl=mD * (1 - s_dir * R)), c_def)
                            f_tp1 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, tp=mD * (1 + s_dir * R), sl=mD * (1 - s_dir * R)), c_def)
                            if f_time.filled and f_fade.filled:
                                rec = {
                                    "symbol": sym, "day": day, "year": day.year, "T": T, "dec_ms": dec,
                                    "d_min": d_min, "h_min": h_min, "side_dir": s_dir,
                                    "cal_has_0830_news_today": 1.0 if day in days_0830_news else 0.0,
                                    "R": R, "cost_R": cost_dec / R, "exit_ms": ex_ms,
                                    "r_time": f_time.net / R, "r_fade": f_fade.net / R,
                                    "r_sl1_notp": (f_sl1.net / R) if f_sl1.filled else math.nan,
                                    "r_tp2_sl1": (f_tp2.net / R) if f_tp2.filled else math.nan,
                                    "r_tp3_sl1": (f_tp3.net / R) if f_tp3.filled else math.nan,
                                    "r_tp1_sl1": (f_tp1.net / R) if f_tp1.filled else math.nan,
                                }
                                if ev_f:
                                    rec.update(ev_f)
                                if tk_f:
                                    rec.update({k: v for k, v in tk_f.items() if not k.startswith("_") and not k.startswith(("tk_ofi_", "tk_size_", "tk_microprice_"))})
                                rows.append(rec)
                                sym_rows += 1

                                # Cost / tick / latency / limit-entry sensitivity strictly at (d=5, H=60)
                                if d_min == 5 and h_min == 60:
                                    c_fee52 = Costs(tick=0.001, commission_per_m=52.5, latency_ms=1000, stop_latency_ms=1000)
                                    f_f52 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_fee52)
                                    f_l2 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), Costs(tick=0.001, commission_per_m=comm, latency_ms=2000, stop_latency_ms=2000))
                                    f_l5 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), Costs(tick=0.001, commission_per_m=comm, latency_ms=5000, stop_latency_ms=5000))
                                    sr = {
                                        "symbol": sym, "day": day, "year": day.year, "R": R,
                                        "mkt_fee52": f_f52.net / R if f_f52.filled else math.nan,
                                        "mkt_lat2s": f_l2.net / R if f_l2.filled else math.nan,
                                        "mkt_lat5s": f_l5.net / R if f_l5.filled else math.nan,
                                    }
                                    for tk_inc in (0.001, 0.1, 0.5, 1.0):
                                        cc = Costs(tick=tk_inc, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
                                        fl = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, limit=mD, entry_deadline_ms=dec + 60_000), cc)
                                        sr[f"lim60_tk{tk_inc}"] = (fl.net / R) if fl.filled else 0.0
                                        sr[f"lim60_fill_tk{tk_inc}"] = 1.0 if fl.filled else 0.0
                                        ft = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, tp=mD * (1 + s_dir * 2 * R), sl=mD * (1 - s_dir * R)), cc)
                                        sr[f"tp2_tk{tk_inc}"] = (ft.net / R) if ft.filled else math.nan
                                    sens_rows.append(sr)

                        # Update causal rolling history strictly AFTER today's window is evaluated!
                        hist_fwd[(d_min, h_min)].append(abs_fwd)
                    hist_absd[d_min].append(abs(math.log(mD / mT)))
        print(f"Built {sym}: {sym_rows:,} (day,d,H) rows ({time.perf_counter() - t0:.1f}s)", flush=True)

    panel = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col(pl.Float64).fill_nan(None))
    # Attach Tier-1 / calendar context columns (known by 09:35 NY on day; join strictly on (symbol, day)!)
    if tier1_lookup.height > 0:
        panel = panel.join(tier1_lookup, on=["symbol", "day"], how="left")
    sens = pl.DataFrame(sens_rows, infer_schema_length=None).with_columns(pl.col(pl.Float64).fill_nan(None))
    return panel, sens


def _cluster_weights(dec_ms: np.ndarray) -> np.ndarray:
    b = dec_ms // 300_000
    _, inv, cnts = np.unique(b, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def _daily_sharpe(days_all: list, trade_days: np.ndarray, trade_pnl: np.ndarray) -> float:
    if len(days_all) < 20 or len(trade_pnl) == 0:
        return math.nan
    s = pd.Series(trade_pnl).groupby(trade_days).sum()
    v = np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)
    sd = float(v.std())
    return float(v.mean() / sd * math.sqrt(252)) if sd > 0 else math.nan


def _ridge_fit_pred(X_tr, y_tr, w_tr, yr_tr, ex_tr, X_va):
    def fit_p(X):
        p = X.shape[1]
        keep = np.zeros(p, bool); med = np.zeros(p); lo = np.zeros(p); hi = np.zeros(p); mu = np.zeros(p); sd = np.ones(p)
        for j in range(p):
            col = X[:, j]; ok = np.isfinite(col)
            if ok.sum() < max(30, int(0.1 * len(col))): continue
            v = col[ok]
            if np.std(v) <= 1e-12: continue
            keep[j] = True; med[j] = float(np.median(v))
            lo[j], hi[j] = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
            cl = np.clip(np.where(ok, col, med[j]), lo[j], hi[j])
            mu[j] = float(cl.mean()); s = float(cl.std()); sd[j] = s if s > 1e-12 else 1.0
        return keep, med, lo, hi, mu, sd

    def app_p(X, st):
        keep, med, lo, hi, mu, sd = st
        idx = np.flatnonzero(keep)
        out = np.empty((X.shape[0], len(idx)))
        for k, j in enumerate(idx):
            x = np.clip(np.where(np.isfinite(X[:, j]), X[:, j], med[j]), lo[j], hi[j])
            out[:, k] = (x - mu[j]) / sd[j]
        return out

    def fit_r(X, y, w, a):
        ym = float(np.dot(w, y) / w.sum())
        sw = np.sqrt(w)
        Xw, yw = X * sw[:, None], (y - ym) * sw
        A = Xw.T @ Xw
        A[np.diag_indices(X.shape[1])] += a
        return np.linalg.solve(A, Xw.T @ yw), ym

    yc = np.clip(y_tr, -5.0, 5.0)
    ly = int(yr_tr.max())
    cm = _utc_ms(datetime.datetime(ly, 1, 1, tzinfo=datetime.timezone.utc))
    itr, iva = ex_tr < cm, yr_tr == ly
    best_a = 1e6
    if itr.sum() >= 150 and iva.sum() >= 80:
        st0 = fit_p(X_tr[itr]); Xi0 = app_p(X_tr[itr], st0); Xv0 = app_p(X_tr[iva], st0)
        best_ic = -2.0
        for a in WIDE_ALPHAS:
            c, b = fit_r(Xi0, yc[itr], w_tr[itr], a)
            ic, _ = spearman_ic(Xv0 @ c + b, y_tr[iva], min_n=30)
            if np.isfinite(ic) and ic > best_ic:
                best_ic, best_a = ic, a
    st = fit_p(X_tr); Xtr = app_p(X_tr, st); Xva = app_p(X_va, st)
    c, b = fit_r(Xtr, yc, w_tr, best_a)
    return Xtr @ c + b, Xva @ c + b, best_a


def _tree_seed_preds(mod: str, X_tr, y_tr, w_tr, X_va, seeds=SEEDS_10):
    yc = np.clip(y_tr, -5.0, 5.0)
    ptrs, pvas = [], []
    if mod == "rf":
        from sklearn.ensemble import RandomForestRegressor
        med = np.nanmedian(X_tr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xtr_i = np.where(np.isfinite(X_tr), X_tr, med)
        Xva_i = np.where(np.isfinite(X_va), X_va, med)
        for s in seeds:
            m = RandomForestRegressor(n_estimators=150, max_depth=5, min_samples_leaf=40, max_features="sqrt", random_state=s, n_jobs=-1)
            m.fit(Xtr_i, yc, sample_weight=w_tr)
            ptrs.append(m.predict(Xtr_i)); pvas.append(m.predict(Xva_i))
    elif mod == "xgb":
        import xgboost as xgb
        for s in seeds:
            m = xgb.XGBRegressor(n_estimators=120, learning_rate=0.03, max_depth=3, min_child_weight=60,
                                 subsample=0.7, colsample_bytree=0.7, reg_alpha=5.0, reg_lambda=20.0,
                                 random_state=s, n_jobs=4, verbosity=0, tree_method="hist")
            m.fit(X_tr, yc, sample_weight=w_tr)
            ptrs.append(m.predict(X_tr)); pvas.append(m.predict(X_va))
    return np.asarray(ptrs), np.asarray(pvas)


def main() -> None:
    t0 = time.perf_counter()
    # Read 08:30 news days and Tier-1 daily context from features_v2_2015_2019.parquet
    v2 = pl.read_parquet(ROOT / "data" / "derived" / "features_v2_2015_2019.parquet")
    assert int(v2["year"].max()) <= 2019
    c_us = v2.filter((pl.col("family") == "C_us_open") & pl.col("symbol").is_in(US_IDX))
    days_news = set(c_us.filter(pl.col("cal_has_0830_news_today") == 1.0)["day"].unique().to_list())
    t1_cols = [
        "xm_em_fx_resid_dxy_r60", "xm_carry_lead_sp_r15", "xm_au_ag_r60", "xm_cu_au_r1d",
        "xm_brent_wti_r1d", "xm_eu_stress_r60", "xm_apac_vs_jp_r1d",
        "dy_real_y10_chg5d", "dy_bei_5y_chg5d_z", "dy_finstress_z3y", "dy_finstress_chg4w", "dy_epu_z",
        "cal_eom_signed_flow", "cal_eoq_signed_flow", "cal_tom",
        "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20", "st_vr_5_60m", "st_dd_high_20d", "st_range_pos_20d",
    ]
    t1_cols = [c for c in t1_cols if c in c_us.columns]
    t1_lookup = c_us.group_by(["symbol", "day"]).agg([pl.col(c).first() for c in t1_cols])

    panel, sens = build_panel(days_news, t1_lookup)
    panel.write_parquet(ROOT / "data" / "derived" / "sweep_us_open_panel_2015_2019.parquet", compression="zstd")
    sens.write_parquet(ROOT / "data" / "derived" / "sweep_us_open_sens_2015_2019.parquet", compression="zstd")
    print(f"Panel built: {panel.height:,} rows x {panel.width} cols in {time.perf_counter() - t0:.1f}s\n", flush=True)

    ev_cols = [c for c in [
        "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
        "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
        "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_ret_slot", "ev_d_adv_slot", "ev_d_z",
        "cal_has_0830_news_today",
    ] if c in panel.columns]
    tk_cols = [c for c in panel.columns if c.startswith("tk_") and c not in ("tk_d_adverse_ext_sig",)]
    f_ev_tk = list(dict.fromkeys(ev_cols + tk_cols))
    f_ev_tk_t1 = list(dict.fromkeys(f_ev_tk + t1_cols))

    # 1. d x H plateau sweep across 3 models (fixed configs, 10 seeds for rf/xgb)
    grid_rows = []
    extra_rows = []
    for d_min in DS:
        for h_min in HS:
            sub = panel.filter((pl.col("d_min") == d_min) & (pl.col("h_min") == h_min)).sort("T", "symbol")
            if sub.height < 600:
                continue
            y_time = sub["r_time"].to_numpy().astype(np.float64)
            y_sl1 = sub["r_sl1_notp"].to_numpy().astype(np.float64)
            y_tp2 = sub["r_tp2_sl1"].to_numpy().astype(np.float64)
            y_tp3 = sub["r_tp3_sl1"].to_numpy().astype(np.float64)
            y_tp1 = sub["r_tp1_sl1"].to_numpy().astype(np.float64)
            yr = sub["year"].to_numpy().astype(np.int32)
            ex = sub["exit_ms"].to_numpy().astype(np.int64)
            days = sub["day"].cast(pl.String).to_numpy()
            syms = sub["symbol"].to_numpy()
            sdir = sub["side_dir"].to_numpy().astype(np.int8)
            w = _cluster_weights(sub["dec_ms"].to_numpy().astype(np.int64))

            for mod, flist in [("ridge_z", f_ev_tk), ("ridge_z_t1", f_ev_tk_t1), ("rf", f_ev_tk), ("xgb", ev_cols)]:
                X = sub.select(flist).to_numpy().astype(np.float64)
                for fold_name, val_yr, cut_dt in FOLDS:
                    cm = _utc_ms(cut_dt)
                    tr_m, va_m = ex < cm, yr == val_yr
                    if tr_m.sum() < 300 or va_m.sum() < 150:
                        continue
                    d_all = sorted(set(days[va_m].tolist()))
                    seed_sh_range = ""
                    if mod.startswith("ridge_z"):
                        ptr, pva, a = _ridge_fit_pred(X[tr_m], y_time[tr_m], w[tr_m], yr[tr_m], ex[tr_m], X[va_m])
                        info = f"a={a:g}"
                    else:
                        ptrs, pvas = _tree_seed_preds(mod, X[tr_m], y_time[tr_m], w[tr_m], X[va_m], SEEDS_10)
                        ptr, pva = ptrs.mean(axis=0), pvas.mean(axis=0)
                        # Measure 3-seed subset Sharpe dispersion (min..max across 10 rolling triples)
                        sh3 = []
                        for k0 in range(10):
                            idx3 = [(k0 + j) % 10 for j in range(3)]
                            q_k = float(np.quantile(ptrs[idx3].mean(axis=0), 0.80))
                            mk = pvas[idx3].mean(axis=0) >= q_k
                            sh3.append(_daily_sharpe(d_all, days[va_m][mk], y_time[va_m][mk] / 3.0))
                        sh3 = [v for v in sh3 if np.isfinite(v)]
                        seed_sh_range = f"[{min(sh3):+.2f}..{max(sh3):+.2f}]" if sh3 else ""
                        info = "10s"

                    ic, n = spearman_ic(pva, y_time[va_m], min_n=50)
                    q80 = float(np.quantile(ptr, 0.80))
                    m80 = pva >= q80
                    mL, mS = m80 & (sdir[va_m] > 0), m80 & (sdir[va_m] < 0)
                    sh_time = _daily_sharpe(d_all, days[va_m][m80], y_time[va_m][m80] / 3.0)
                    sh_sl1 = _daily_sharpe(d_all, days[va_m][m80], np.nan_to_num(y_sl1[va_m][m80]) / 3.0)
                    sh_tp2 = _daily_sharpe(d_all, days[va_m][m80], np.nan_to_num(y_tp2[va_m][m80]) / 3.0)
                    sh_tp3 = _daily_sharpe(d_all, days[va_m][m80], np.nan_to_num(y_tp3[va_m][m80]) / 3.0)
                    sh_tp1 = _daily_sharpe(d_all, days[va_m][m80], np.nan_to_num(y_tp1[va_m][m80]) / 3.0)
                    # Per-symbol sharpe
                    sym_sh = {}
                    for sy in US_IDX:
                        sv = syms[va_m] == sy
                        sym_sh[sy[:6]] = _daily_sharpe(sorted(set(days[va_m][sv].tolist())), days[va_m][sv & m80], y_time[va_m][sv & m80])
                    grid_rows.append({
                        "d": d_min, "H": h_min, "model": mod, "fold": fold_name, "info": info,
                        "n_val": n, "n_c80": int(m80.sum()), "ic": ic,
                        "meanR_time": float(y_time[va_m][m80].mean()) if m80.any() else math.nan,
                        "sh_time": sh_time, "sh_sl1": sh_sl1, "sh_tp2": sh_tp2, "sh_tp3": sh_tp3, "sh_tp1": sh_tp1,
                        "sh_USA30": sym_sh["USA30I"], "sh_USATEC": sym_sh["USATEC"], "sh_USA500": sym_sh["USA500"],
                        "n_L": int(mL.sum()), "R_L": float(y_time[va_m][mL].mean()) if mL.any() else math.nan,
                        "n_S": int(mS.sum()), "R_S": float(y_time[va_m][mS].mean()) if mS.any() else math.nan,
                        "B1_R": float(y_time[va_m].mean()),
                        "sh3_range": seed_sh_range,
                    })

                    # At (d=5, H=60): evaluate cost / tick / latency / limit entry sensitivity on the EXACT SAME m80 trades!
                    if d_min == 5 and h_min == 60:
                        pick_df = pl.DataFrame({"symbol": syms[va_m][m80], "day": days[va_m][m80]})
                        sd = sens.with_columns(pl.col("day").cast(pl.String)).join(pick_df, on=["symbol", "day"], how="inner")
                        s_days = sd["day"].to_numpy()
                        rec_e = {
                            "model": mod, "fold": fold_name, "n_c80": sd.height,
                            "time_fee37": sh_time,
                            "time_fee52": _daily_sharpe(d_all, s_days, sd["mkt_fee52"].fill_null(0.0).to_numpy() / 3.0),
                            "time_lat2s": _daily_sharpe(d_all, s_days, sd["mkt_lat2s"].fill_null(0.0).to_numpy() / 3.0),
                            "time_lat5s": _daily_sharpe(d_all, s_days, sd["mkt_lat5s"].fill_null(0.0).to_numpy() / 3.0),
                        }
                        for tk_inc in (0.001, 0.1, 0.5, 1.0):
                            rec_e[f"lim60_sh_tk{tk_inc}"] = _daily_sharpe(d_all, s_days, sd[f"lim60_tk{tk_inc}"].fill_null(0.0).to_numpy() / 3.0)
                            rec_e[f"lim60_fill_tk{tk_inc}"] = float(sd[f"lim60_fill_tk{tk_inc}"].mean()) if sd.height else math.nan
                            rec_e[f"tp2_sh_tk{tk_inc}"] = _daily_sharpe(d_all, s_days, sd[f"tp2_tk{tk_inc}"].fill_null(0.0).to_numpy() / 3.0)
                        extra_rows.append(rec_e)

            # Separate LONG-only vs SHORT-only model training strictly at (d=5, H=60)
            if d_min == 5 and h_min == 60:
                print(f"\n=== Separate LONG-only vs SHORT-only training at (d=5, H=60) ===")
                for mod, flist in [("ridge_z_t1", f_ev_tk_t1), ("rf", f_ev_tk), ("xgb", ev_cols)]:
                    X = sub.select(flist).to_numpy().astype(np.float64)
                    for side_lbl, sval in [("LONG_only", 1), ("SHORT_only", -1)]:
                        shs, mrs, ics, ns = [], [], [], []
                        for fold_name, val_yr, cut_dt in FOLDS:
                            cm = _utc_ms(cut_dt)
                            tr_m = (ex < cm) & (sdir == sval)
                            va_m = (yr == val_yr) & (sdir == sval)
                            d_all = sorted(set(days[yr == val_yr].tolist()))
                            if mod.startswith("ridge_z"):
                                ptr, pva, _ = _ridge_fit_pred(X[tr_m], y_time[tr_m], w[tr_m], yr[tr_m], ex[tr_m], X[va_m])
                            else:
                                ptrs, pvas = _tree_seed_preds(mod, X[tr_m], y_time[tr_m], w[tr_m], X[va_m], SEEDS_10)
                                ptr, pva = ptrs.mean(axis=0), pvas.mean(axis=0)
                            ic, _ = spearman_ic(pva, y_time[va_m], min_n=30)
                            q70 = float(np.quantile(ptr, 0.70))
                            mk = pva >= q70
                            shs.append(_daily_sharpe(d_all, days[va_m][mk], y_time[va_m][mk] / 3.0))
                            mrs.append(float(y_time[va_m][mk].mean()) if mk.any() else math.nan)
                            ics.append(ic); ns.append(int(mk.sum()))
                        print(f"  {mod:11s} {side_lbl:10s}: ic=({ics[0]:+.3f},{ics[1]:+.3f}) n=({ns[0]:3d},{ns[1]:3d}) meanR=({mrs[0]:+.3f},{mrs[1]:+.3f}) sh=({shs[0]:+.2f},{shs[1]:+.2f})")

        print(f"Finished d={d_min} ({time.perf_counter() - t0:.1f}s)", flush=True)

    gdf = pd.DataFrame(grid_rows)
    edf = pd.DataFrame(extra_rows)
    out_dir = ROOT / "data" / "derived"
    gdf.to_csv(out_dir / "sweep_us_open_grid_2015_2019.csv", index=False)
    edf.to_csv(out_dir / "sweep_us_open_extra_2015_2019.csv", index=False)

    # Print clean summary averaged over 2018 & 2019
    sm = (
        gdf.groupby(["d", "H", "model"], as_index=False)
        .agg(
            ic_mean=("ic", "mean"),
            R_time=("meanR_time", "mean"),
            sh_time=("sh_time", "mean"),
            sh_sl1=("sh_sl1", "mean"),
            sh_tp2=("sh_tp2", "mean"),
            sh_tp3=("sh_tp3", "mean"),
            sh_tp1=("sh_tp1", "mean"),
            sh_USA30=("sh_USA30", "mean"),
            sh_USATEC=("sh_USATEC", "mean"),
            sh_USA500=("sh_USA500", "mean"),
            R_L=("R_L", "mean"),
            R_S=("R_S", "mean"),
            B1_R=("B1_R", "mean"),
            both_pos=("sh_time", lambda s: int((s > 0).all() and len(s) == 2)),
        )
        .sort_values(["d", "H", "sh_time"], ascending=[True, True, False])
    )
    print("\n=== d x H Plateau Summary (avg 2018 & 2019, real ticks) ===")
    print(sm.round(3).to_string(index=False))

    print("\n=== Sensitivity at (d=5, H=60) ===")
    print(edf.round(3).to_string(index=False))

    print("\n=== 3-seed subset Sharpe ranges at (d=5, H=60) ===")
    print(gdf.query("d == 5 and H == 60")[["model", "fold", "n_c80", "ic", "sh_time", "sh3_range", "sh_USA30", "sh_USATEC", "sh_USA500", "n_L", "R_L", "n_S", "R_S"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
