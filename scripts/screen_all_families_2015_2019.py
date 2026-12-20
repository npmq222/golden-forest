#!/usr/bin/env python3
"""
Step 1: Broad 5-year LOYO screen strictly inside 2015-2019 (zero OOS 2020-2024 or holdout!).
Checks what we had NOT screened yet:
- C_london, C_tokyo, A_claims, A_eia, A_other, A_big (nfp+cpi+fomc+ecb), B_shock, C_us_open
- Both `cont` (q80 continue, q20 fade, q80+q20 two-sided) AND `signed` (pure UP/DOWN direction!)
- Evaluates BOTH US_IDX, DEUIDXEUR, FX_GOLD, EURUSD, USDJPY, XAUUSD
- Uses REAL-TICK PnL when available (tick_pnl_2015_2019.parquet) else causal mid-net proxy (y - cost_entry/slot_vol_20)
- Uses exact top/bottom 20% per val year (diagnostic rank skill free of tr_q80 drift) AND reports 5-year vectors [15..19].

Output: data/derived/screen_all_families_2015_2019.csv
"""

from __future__ import annotations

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

from goldenforest.features import feature_columns  # noqa: E402
from screen_features_2015_2019 import spearman_ic  # noqa: E402

US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
FX_GOLD = ["EURUSD", "USDJPY", "XAUUSD"]
YEARS = (2015, 2016, 2017, 2018, 2019)
KEYS = ["symbol", "family", "event_name", "T", "dec_ms"]


def _daily_sh(days_all: list, td: np.ndarray, tp: np.ndarray) -> float:
    if len(days_all) < 20 or len(tp) == 0:
        return math.nan
    s = pd.Series(tp).groupby(td).sum()
    v = np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _ridge_loyo(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray, X_va: np.ndarray, alpha: float) -> np.ndarray:
    p = X_tr.shape[1]
    keep = np.zeros(p, bool)
    med = np.zeros(p); lo = np.zeros(p); hi = np.zeros(p); mu = np.zeros(p); sd = np.ones(p)
    for j in range(p):
        c = X_tr[:, j]
        ok = np.isfinite(c)
        if ok.sum() < max(30, int(0.15 * len(c))):
            continue
        v = c[ok]
        if np.std(v) <= 1e-12:
            continue
        keep[j] = True
        med[j] = float(np.median(v))
        lo[j], hi[j] = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
        cl = np.clip(np.where(ok, c, med[j]), lo[j], hi[j])
        mu[j] = float(cl.mean())
        s = float(cl.std())
        sd[j] = s if s > 1e-12 else 1.0
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return np.zeros(X_va.shape[0])
    Xtr = np.empty((X_tr.shape[0], len(idx)))
    Xva = np.empty((X_va.shape[0], len(idx)))
    for k, j in enumerate(idx):
        Xtr[:, k] = (np.clip(np.where(np.isfinite(X_tr[:, j]), X_tr[:, j], med[j]), lo[j], hi[j]) - mu[j]) / sd[j]
        Xva[:, k] = (np.clip(np.where(np.isfinite(X_va[:, j]), X_va[:, j], med[j]), lo[j], hi[j]) - mu[j]) / sd[j]
    yc = np.clip(y_tr, -5.0, 5.0)
    ym = float(np.dot(w_tr, yc) / w_tr.sum())
    sw = np.sqrt(w_tr)
    Xw, yw = Xtr * sw[:, None], (yc - ym) * sw
    A = Xw.T @ Xw
    A[np.diag_indices(len(idx))] += alpha
    coef = np.linalg.solve(A, Xw.T @ yw)
    return Xva @ coef + ym


def _cluster_w(dec_ms: np.ndarray) -> np.ndarray:
    b = dec_ms // 300_000
    _, inv, cnts = np.unique(b, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def main() -> None:
    t0 = time.perf_counter()
    df = pl.read_parquet(ROOT / "data" / "derived" / "features_v2_2015_2019.parquet")
    assert int(df["year"].max()) <= 2019
    tp = pl.read_parquet(ROOT / "data" / "derived" / "tick_pnl_2015_2019.parquet")
    full = df.join(tp, on=KEYS, how="left")

    all_feats = feature_columns(df)
    ev_clean = [c for c in [
        "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
        "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
        "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_gap_fill_frac",
        "ev_d_ret_slot", "ev_d_adv_slot", "ev_d_z", "ev_pre_r5_z", "cal_has_0830_news_today",
    ] if c in full.columns]
    tk_cols = [c for c in all_feats if c.startswith("tk_") and not c.startswith(("tk_ofi_", "tk_size_", "tk_microprice_"))]
    partial_tags = ("xm_spy_", "xm_qqq_", "xm_iwm_", "xm_tlt_", "xm_btc_", "xm_ust_", "xm_rut_", "xm2_", "tk_ofi_", "tk_size_", "tk_microprice_")
    core_all = [f for f in all_feats if not f.startswith(partial_tags)]
    core_no_tk = [f for f in core_all if not f.startswith("tk_")]
    t1_extra = [c for c in [
        "xm_em_fx_resid_dxy_r60", "xm_carry_lead_sp_r15", "xm_risk_fx_div_sp_rd",
        "xm_au_ag_r60", "xm_cu_au_r1d", "xm_brent_wti_r1d", "xm_eu_stress_r60", "xm_apac_vs_jp_r1d",
        "dy_real_y10_chg5d", "dy_bei_5y_chg5d_z", "dy_finstress_z3y", "dy_finstress_chg4w", "dy_epu_z",
        "cal_eom_signed_flow", "cal_eoq_signed_flow", "cal_min_to_wmr", "cal_min_to_ny_cut", "cal_tom",
        "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20", "st_vr_5_60m", "st_dd_high_20d", "st_range_pos_20d",
    ] if c in full.columns]
    f_compact = list(dict.fromkeys(ev_clean + tk_cols + t1_extra))

    groups = [
        ("US_IDX", US_IDX, 3, f_compact, core_all),
        ("FX_GOLD", FX_GOLD, 3, f_compact, core_all),
        ("EURUSD", ["EURUSD"], 1, f_compact, core_all),
        ("USDJPY", ["USDJPY"], 1, f_compact, core_all),
        ("XAUUSD", ["XAUUSD"], 1, f_compact, core_all),
        ("DEUIDXEUR", ["DEUIDXEUR"], 1, core_no_tk, core_no_tk),
    ]
    families = [
        ("C_us_open", lambda d: d.filter(pl.col("family") == "C_us_open")),
        ("C_london", lambda d: d.filter(pl.col("family") == "C_london")),
        ("C_tokyo", lambda d: d.filter(pl.col("family") == "C_tokyo")),
        ("B_shock", lambda d: d.filter(pl.col("family") == "B_shock")),
        ("A_all", lambda d: d.filter(pl.col("family").str.starts_with("A_"))),
        ("A_big", lambda d: d.filter(pl.col("family").is_in(["A_nfp", "A_cpi", "A_fomc", "A_ecb"]))),
        ("A_claims", lambda d: d.filter(pl.col("family") == "A_claims")),
        ("A_eia", lambda d: d.filter(pl.col("family") == "A_eia")),
        ("A_other", lambda d: d.filter(pl.col("family") == "A_other")),
    ]

    rows = []
    for gname, syms, n_sym, fc_small, fc_full in groups:
        dg = full.filter(pl.col("symbol").is_in(syms))
        for fname, ffn in families:
            sub = ffn(dg).filter(
                pl.col("slot_vol_20").is_not_null() & (pl.col("slot_vol_20") > 0)
                & pl.col("y_cont_slot").is_not_null() & pl.col("y_raw_slot").is_not_null()
                & (pl.col("side_dir") != 0)
            )
            if sub.height < 400:
                continue
            # Use real-tick PnL if >= 80% covered, else causal mid-net proxy
            has_tk = sub["tk_time_cont_R"].is_not_null().mean() >= 0.80
            if has_tk:
                sub = sub.filter(pl.col("tk_time_cont_R").is_not_null() & pl.col("tk_time_fade_R").is_not_null())
                if sub.height < 400:
                    continue
                y_cont = sub["tk_time_cont_R"].to_numpy().astype(float)
                y_fade = sub["tk_time_fade_R"].to_numpy().astype(float)
                cost_r = sub["tick_cost_R"].to_numpy().astype(float)
                pnl_src = "tick"
            else:
                cost_r = (sub["cost_entry"].fill_null(0.0) / sub["slot_vol_20"]).to_numpy().astype(float)
                y_cont = sub["y_cont_slot"].to_numpy().astype(float) - cost_r
                y_fade = -sub["y_cont_slot"].to_numpy().astype(float) - cost_r
                pnl_src = "mid_net"

            # Pure signed UP/DOWN target (gross for fitting, pays cost_r when traded)
            y_raw = sub["y_raw_slot"].to_numpy().astype(float)
            y_long = np.where(sub["side_dir"].to_numpy() > 0, y_cont, y_fade)
            y_short = np.where(sub["side_dir"].to_numpy() > 0, y_fade, y_cont)

            yr = sub["year"].to_numpy().astype(int)
            days = sub["day"].cast(pl.String).to_numpy()
            w = _cluster_w(sub["dec_ms"].to_numpy().astype(np.int64))

            # Skip if missing any of the 5 years (<40 rows)
            yr_cnts = {y: int((yr == y).sum()) for y in YEARS}
            if sum(v >= 40 for v in yr_cnts.values()) < 4:
                continue

            for sname, flist in [("compact", fc_small), ("full_core", fc_full)]:
                if sname == "full_core" and len(fc_full) == len(fc_small):
                    continue
                X = sub.select(flist).to_numpy().astype(float)
                for mode in ("cont", "signed"):
                    y_fit = y_cont if mode == "cont" else y_raw
                    for alpha in (1e4, 1e6):
                        ics, sh_c, sh_f, sh_b, sh_b1, sh_b2, n_yrs = [], [], [], [], [], [], 0
                        for yv in YEARS:
                            va_m = yr == yv
                            tr_m = yr != yv
                            if va_m.sum() < 40 or tr_m.sum() < 200:
                                ics.append(math.nan); sh_c.append(math.nan); sh_f.append(math.nan); sh_b.append(math.nan)
                                sh_b1.append(math.nan); sh_b2.append(math.nan)
                                continue
                            n_yrs += 1
                            pva = _ridge_loyo(X[tr_m], y_fit[tr_m], w[tr_m], X[va_m], alpha)
                            ic, _ = spearman_ic(pva, y_fit[va_m], min_n=30)
                            ics.append(ic)
                            da = sorted(set(days[va_m].tolist()))
                            q80, q20 = float(np.quantile(pva, 0.80)), float(np.quantile(pva, 0.20))
                            mh, ml = pva >= q80, pva <= q20
                            if mode == "cont":
                                pc = y_cont[va_m][mh] / n_sym
                                pf = y_fade[va_m][ml] / n_sym
                                td_c, td_f = days[va_m][mh], days[va_m][ml]
                                sh_b1.append(_daily_sh(da, days[va_m], y_cont[va_m] / n_sym))
                                sh_b2.append(_daily_sh(da, days[va_m], y_fade[va_m] / n_sym))
                            else:
                                pc = y_long[va_m][mh] / n_sym
                                pf = y_short[va_m][ml] / n_sym
                                td_c, td_f = days[va_m][mh], days[va_m][ml]
                                sh_b1.append(_daily_sh(da, days[va_m], y_long[va_m] / n_sym))
                                sh_b2.append(_daily_sh(da, days[va_m], y_short[va_m] / n_sym))
                            sh_c.append(_daily_sh(da, td_c, pc))
                            sh_f.append(_daily_sh(da, td_f, pf))
                            sh_b.append(_daily_sh(da, np.concatenate([td_c, td_f]), np.concatenate([pc, pf])))
                        if n_yrs < 4:
                            continue
                        def _ms(arr):
                            vv = [x for x in arr if np.isfinite(x)]
                            return float(np.mean(vv)) if vv else math.nan
                        def _ps(arr):
                            return int(sum(1 for x in arr if np.isfinite(x) and x > 0))
                        def _fmt(arr):
                            return "[" + ",".join(f"{x:+.2f}" if np.isfinite(x) else "na" for x in arr) + "]"
                        rows.append({
                            "group": gname, "family": fname, "src": pnl_src, "fset": sname, "mode": mode, "alpha": f"{alpha:g}",
                            "n_rows": sub.height, "n_yrs": n_yrs,
                            "ic_mean": _ms(ics), "ic_pos": _ps(ics),
                            "sh_hi_mean": _ms(sh_c), "sh_hi_pos": _ps(sh_c),
                            "sh_lo_mean": _ms(sh_f), "sh_lo_pos": _ps(sh_f),
                            "sh_both_mean": _ms(sh_b), "sh_both_pos": _ps(sh_b),
                            "b1_or_L_mean": _ms(sh_b1), "b2_or_S_mean": _ms(sh_b2),
                            "sh_hi_vec": _fmt(sh_c), "sh_lo_vec": _fmt(sh_f), "sh_both_vec": _fmt(sh_b),
                            "ic_vec": _fmt(ics),
                        })

    out = pd.DataFrame(rows)
    out_p = ROOT / "data" / "derived" / "screen_all_families_2015_2019.csv"
    out.to_csv(out_p, index=False)
    print(f"Screened {len(out)} configs in {time.perf_counter() - t0:.1f}s -> {out_p}\n")

    print("=== TOP 25 BY 5-YR LOYO `sh_both_mean` (q80+q20 two-sided: cont+fade OR long+short) ===")
    cols = ["group", "family", "src", "fset", "mode", "alpha", "ic_mean", "ic_pos", "sh_both_mean", "sh_both_pos", "sh_hi_mean", "sh_lo_mean", "b1_or_L_mean", "sh_both_vec"]
    print(out.sort_values("sh_both_mean", ascending=False).head(25)[cols].round(3).to_string(index=False))

    print("\n=== TOP 15 `sh_lo_mean` (PURE FADE on cont, OR PURE SHORT on signed) ===")
    cols_lo = ["group", "family", "src", "fset", "mode", "alpha", "ic_mean", "sh_lo_mean", "sh_lo_pos", "b2_or_S_mean", "sh_lo_vec"]
    print(out.sort_values("sh_lo_mean", ascending=False).head(15)[cols_lo].round(3).to_string(index=False))

    print("\n=== TOP 15 `sh_hi_mean` (PURE CONT on cont, OR PURE LONG on signed) ===")
    cols_hi = ["group", "family", "src", "fset", "mode", "alpha", "ic_mean", "sh_hi_mean", "sh_hi_pos", "b1_or_L_mean", "sh_hi_vec"]
    print(out.sort_values("sh_hi_mean", ascending=False).head(15)[cols_hi].round(3).to_string(index=False))

    print("\n=== TOP 15 BY 5-YR `ic_mean` (pure rank skill before side mapping) ===")
    print(out.sort_values("ic_mean", ascending=False).head(15)[["group", "family", "src", "fset", "mode", "alpha", "ic_mean", "ic_pos", "sh_both_mean", "ic_vec"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
