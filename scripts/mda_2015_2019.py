#!/usr/bin/env python3
"""
Step 2: Clustered & Single-Feature Out-of-Fold MDA (day-block permutation) across 5-year LOYO (2015-2019 ONLY).
Uses BOTH Ridge (low-variance linear) and RandomForest (nonlinear, 5 seeds) on the SAME feature set per target!

Targets analyzed:
1. US_IDX  | C_us_open | H=240 (real ticks, sweep panel, cont)
2. US_IDX  | C_us_open | H=120 (real ticks, sweep panel, cont)
3. USDJPY  | A_all     | H=60  (real ticks, tick_pnl, cont)
4. EURUSD  | A_all     | H=60  (real ticks, tick_pnl, cont)
5. FX_GOLD | A_all     | H=60  (real ticks, tick_pnl, cont)
6. XAUUSD  | C_tokyo   | H=60  (mid_net, diagnose why IC=+0.134 5/5!)
7. DEUIDXEUR | C_us_open | H=60 (mid_net, cross-market confirmation!)

Outputs:
  data/derived/mda_clusters_2015_2019.csv
  data/derived/mda_single_2015_2019.csv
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


def _cluster_w(dec_ms: np.ndarray) -> np.ndarray:
    b = dec_ms // 300_000
    _, inv, cnts = np.unique(b, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def _cluster_features_upgma(X: np.ndarray, names: list[str], dist_thr: float = 0.40) -> list[list[int]]:
    """Pure-numpy average-linkage clustering on distance = 1 - |Spearman corr| (same idea as canopy e8)."""
    p = X.shape[1]
    if p <= 1:
        return [[0]] if p == 1 else []
    # Rank transform for fast Spearman (median-imputed)
    R = np.empty_like(X, dtype=np.float64)
    for j in range(p):
        col = X[:, j]
        ok = np.isfinite(col)
        med = float(np.median(col[ok])) if ok.any() else 0.0
        c = np.where(ok, col, med)
        R[:, j] = pd.Series(c).rank(method="average").to_numpy()
    R -= R.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(R, axis=0)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Rn = R / norms
    corr = np.clip(Rn.T @ Rn, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = 1.0 - np.abs(corr)

    # Greedy UPGMA merge
    clusters = [[i] for i in range(p)]
    while len(clusters) > 1:
        k = len(clusters)
        best_d = 2.0
        best_pair = None
        for i in range(k):
            ci = clusters[i]
            for j in range(i + 1, k):
                cj = clusters[j]
                d_ij = float(dist[np.ix_(ci, cj)].mean())
                if d_ij < best_d:
                    best_d = d_ij
                    best_pair = (i, j)
        if best_pair is None or best_d > dist_thr:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)
    return clusters


def _fit_ridge(X_tr, y_tr, w_tr, alpha=1e5):
    p = X_tr.shape[1]
    keep = np.zeros(p, bool)
    med = np.zeros(p); lo = np.zeros(p); hi = np.zeros(p); mu = np.zeros(p); sd = np.ones(p)
    for j in range(p):
        c = X_tr[:, j]; ok = np.isfinite(c)
        if ok.sum() < max(30, int(0.15 * len(c))): continue
        v = c[ok]
        if np.std(v) <= 1e-12: continue
        keep[j] = True; med[j] = float(np.median(v))
        lo[j], hi[j] = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
        cl = np.clip(np.where(ok, c, med[j]), lo[j], hi[j])
        mu[j] = float(cl.mean()); s = float(cl.std()); sd[j] = s if s > 1e-12 else 1.0
    idx = np.flatnonzero(keep)
    Xtr = np.empty((X_tr.shape[0], len(idx)))
    for k, j in enumerate(idx):
        Xtr[:, k] = (np.clip(np.where(np.isfinite(X_tr[:, j]), X_tr[:, j], med[j]), lo[j], hi[j]) - mu[j]) / sd[j]
    yc = np.clip(y_tr, -5.0, 5.0)
    ym = float(np.dot(w_tr, yc) / w_tr.sum())
    sw = np.sqrt(w_tr)
    Xw, yw = Xtr * sw[:, None], (yc - ym) * sw
    A = Xw.T @ Xw
    A[np.diag_indices(len(idx))] += alpha
    coef = np.linalg.solve(A, Xw.T @ yw)
    return (idx, med, lo, hi, mu, sd), coef, ym


def _pred_ridge(X, st, coef, ym):
    idx, med, lo, hi, mu, sd = st
    Xs = np.empty((X.shape[0], len(idx)))
    for k, j in enumerate(idx):
        Xs[:, k] = (np.clip(np.where(np.isfinite(X[:, j]), X[:, j], med[j]), lo[j], hi[j]) - mu[j]) / sd[j]
    return Xs @ coef + ym


def _day_perm_indices(days: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute rows by unique trading days (length-safe cyclic wrap within day-shuffled index array)."""
    u_days = np.unique(days)
    perm_d = rng.permutation(u_days)
    # Build mapping day -> row indices
    d2i: dict[str, list[int]] = {}
    for i, d in enumerate(days):
        d2i.setdefault(d, []).append(i)
    idx_out = np.arange(len(days))
    for d_tgt, d_src in zip(u_days, perm_d):
        ti = d2i[d_tgt]
        si = d2i[d_src]
        for k, pos in enumerate(ti):
            idx_out[pos] = si[k % len(si)]
    return idx_out


def run_mda(tag: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, yr: np.ndarray, days: np.ndarray,
            fnames: list[str], n_perm: int = 15, do_rf: bool = True, ridge_alpha: float = 1e5,
            dist_thr: float = 0.40) -> tuple[list[dict], list[dict]]:
    t0 = time.perf_counter()
    # Filter features with >= 60% coverage & non-constant overall
    ok_cols = []
    for j, nm in enumerate(fnames):
        c = X[:, j]
        ok = np.isfinite(c)
        if ok.mean() >= 0.60 and np.std(c[ok]) > 1e-12:
            ok_cols.append(j)
    X = X[:, ok_cols]
    names = [fnames[j] for j in ok_cols]
    p = len(names)

    clusters = _cluster_features_upgma(X, names, dist_thr=dist_thr)
    # Cluster representative label = shortest or first name
    cl_labels = [f"{names[c[0]]}" + (f"(+{len(c)-1})" if len(c) > 1 else "") for c in clusters]
    print(f"\n=== MDA: {tag} | n={len(y):,}, p={p}, clusters={len(clusters)} ===", flush=True)

    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(42)
    cl_imp_r = np.zeros((len(YEARS), len(clusters)))
    cl_imp_rf = np.zeros((len(YEARS), len(clusters)))
    sg_imp_r = np.zeros((len(YEARS), p))
    sg_imp_rf = np.zeros((len(YEARS), p))
    r_coefs = np.zeros((len(YEARS), p))
    base_ics_r, base_ics_rf = [], []

    for yi, yv in enumerate(YEARS):
        va = yr == yv
        tr = yr != yv
        if va.sum() < 40 or tr.sum() < 200:
            continue
        Xtr, ytr, wtr = X[tr], y[tr], w[tr]
        Xva, yva, dva = X[va], y[va], days[va]

        # Ridge
        st, coef, ym = _fit_ridge(Xtr, ytr, wtr, alpha=ridge_alpha)
        p_base_r = _pred_ridge(Xva, st, coef, ym)
        ic_r, _ = spearman_ic(p_base_r, yva, min_n=30)
        base_ics_r.append(ic_r)
        # Store signed coefficients mapped back to `p`
        idx_kept = st[0]
        for k, j in enumerate(idx_kept):
            r_coefs[yi, j] = coef[k]

        # RF (3 seeds, fast & regularized)
        rf_models = []
        if do_rf:
            med = np.nanmedian(Xtr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Xtr_i = np.where(np.isfinite(Xtr), Xtr, med)
            Xva_i = np.where(np.isfinite(Xva), Xva, med)
            yc = np.clip(ytr, -5.0, 5.0)
            p_rfs = []
            for s in (0, 1, 2):
                m = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=40, max_features="sqrt", random_state=s, n_jobs=1)
                m.fit(Xtr_i, yc, sample_weight=wtr)
                rf_models.append(m)
                p_rfs.append(m.predict(Xva_i))
            ic_rf, _ = spearman_ic(np.mean(p_rfs, axis=0), yva, min_n=30)
            base_ics_rf.append(ic_rf)

        # Pre-generate day-block permutations for fair comparison across all clusters
        perms = [_day_perm_indices(dva, rng) for _ in range(n_perm)]

        # Clustered MDA (Ridge + RF)
        for ci, cidx in enumerate(clusters):
            d_r, d_rf = [], []
            if do_rf:
                X_rep = np.empty((n_perm * len(yva), p), dtype=np.float64)
                for pi, pm in enumerate(perms):
                    s0, s1 = pi * len(yva), (pi + 1) * len(yva)
                    X_rep[s0:s1] = Xva_i
                    X_rep[s0:s1, cidx] = Xva_i[pm][:, cidx]
                pp_all = np.mean([m.predict(X_rep) for m in rf_models], axis=0).reshape(n_perm, len(yva))
                for pi in range(n_perm):
                    icp_rf, _ = spearman_ic(pp_all[pi], yva, min_n=30)
                    if np.isfinite(ic_rf) and np.isfinite(icp_rf):
                        d_rf.append(ic_rf - icp_rf)
            for pm in perms:
                Xp = Xva.copy()
                Xp[:, cidx] = Xva[pm][:, cidx]
                icp_r, _ = spearman_ic(_pred_ridge(Xp, st, coef, ym), yva, min_n=30)
                if np.isfinite(ic_r) and np.isfinite(icp_r):
                    d_r.append(ic_r - icp_r)
            cl_imp_r[yi, ci] = float(np.mean(d_r)) if d_r else 0.0
            cl_imp_rf[yi, ci] = float(np.mean(d_rf)) if d_rf else 0.0

        # Single-feature MDA (Ridge on ALL features, fast!; RF only top 30 by Ridge |coef| or singletons if p > 80)
        perms_sg = perms[: min(8, n_perm)]
        for j in range(p):
            d_r = []
            for pm in perms_sg:
                Xp = Xva.copy()
                Xp[:, j] = Xva[pm, j]
                icp_r, _ = spearman_ic(_pred_ridge(Xp, st, coef, ym), yva, min_n=30)
                if np.isfinite(ic_r) and np.isfinite(icp_r):
                    d_r.append(ic_r - icp_r)
            sg_imp_r[yi, j] = float(np.mean(d_r)) if d_r else 0.0

    # For RF single-feature MDA, only run on features in top-15 RF clusters (saves 5x runtime)
    if do_rf:
        top_cl = np.argsort(cl_imp_rf.mean(axis=0))[::-1][:15]
        rf_sg_feats = sorted(set(j for ci in top_cl for j in clusters[ci]))[:35]
        for yi, yv in enumerate(YEARS):
            va = yr == yv; tr = yr != yv
            if va.sum() < 40 or tr.sum() < 200: continue
            Xtr, ytr, wtr = X[tr], y[tr], w[tr]
            Xva, yva, dva = X[va], y[va], days[va]
            med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
            Xtr_i = np.where(np.isfinite(Xtr), Xtr, med); Xva_i = np.where(np.isfinite(Xva), Xva, med)
            yc = np.clip(ytr, -5.0, 5.0)
            rf_models = [RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=40, max_features="sqrt", random_state=s, n_jobs=1).fit(Xtr_i, yc, sample_weight=wtr) for s in (0, 1, 2)]
            ic_rf, _ = spearman_ic(np.mean([m.predict(Xva_i) for m in rf_models], axis=0), yva, min_n=30)
            perms_sg = [_day_perm_indices(dva, rng) for _ in range(8)]
            for j in rf_sg_feats:
                d_rf = []
                for pm in perms_sg:
                    Xpi = Xva_i.copy(); Xpi[:, j] = Xva_i[pm, j]
                    icp_rf, _ = spearman_ic(np.mean([m.predict(Xpi) for m in rf_models], axis=0), yva, min_n=30)
                    if np.isfinite(ic_rf) and np.isfinite(icp_rf):
                        d_rf.append(ic_rf - icp_rf)
                sg_imp_rf[yi, j] = float(np.mean(d_rf)) if d_rf else 0.0

    # Summaries
    print(f"  Base 5yr LOYO IC: Ridge={np.nanmean(base_ics_r):+.4f} {[round(v,3) for v in base_ics_r]} | "
          f"RF={np.nanmean(base_ics_rf):+.4f} {[round(v,3) for v in base_ics_rf]} ({time.perf_counter()-t0:.1f}s)")

    cl_rows = []
    for ci, cidx in enumerate(clusters):
        mr = float(cl_imp_r[:, ci].mean()); pr = int((cl_imp_r[:, ci] > 0).sum())
        mrf = float(cl_imp_rf[:, ci].mean()); prf = int((cl_imp_rf[:, ci] > 0).sum())
        cl_rows.append({
            "tag": tag, "cluster": cl_labels[ci], "size": len(cidx),
            "members": ";".join(names[j] for j in cidx[:8]),
            "mda_ic_ridge": mr, "pos_r": pr, "mda_ic_rf": mrf, "pos_rf": prf,
            "mda_comb": 0.5 * (mr + mrf) if do_rf else mr,
        })
    cl_rows.sort(key=lambda r: r["mda_ic_ridge"], reverse=True)
    print("  Top 12 CLUSTERS by Ridge MDA ΔIC (also showing RF MDA ΔIC):")
    for r in cl_rows[:12]:
        print(f"    {r['cluster']:34s} (k={r['size']:2d}): Ridge={r['mda_ic_ridge']:+.4f} ({r['pos_r']}/5) | RF={r['mda_ic_rf']:+.4f} ({r['pos_rf']}/5) | {r['members'][:55]}")

    sg_rows = []
    for j in range(p):
        mr = float(sg_imp_r[:, j].mean()); pr = int((sg_imp_r[:, j] > 0).sum())
        mrf = float(sg_imp_rf[:, j].mean()); prf = int((sg_imp_rf[:, j] > 0).sum())
        cmean = float(r_coefs[:, j].mean())
        csign = int(np.sum(np.sign(r_coefs[:, j]) == np.sign(cmean))) if abs(cmean) > 0 else 0
        sg_rows.append({
            "tag": tag, "feature": names[j],
            "mda_ic_ridge": mr, "pos_r": pr, "mda_ic_rf": mrf, "pos_rf": prf,
            "ridge_coef_mean": cmean, "coef_sign_agree": csign,
        })
    sg_rows.sort(key=lambda r: r["mda_ic_ridge"], reverse=True)
    print("  Top 12 SINGLE features by Ridge MDA ΔIC (with sign stability /5):")
    for r in sg_rows[:12]:
        print(f"    {r['feature']:30s}: Ridge_ΔIC={r['mda_ic_ridge']:+.4f} ({r['pos_r']}/5) | RF_ΔIC={r['mda_ic_rf']:+.4f} | coef={r['ridge_coef_mean']:+.5f} ({r['coef_sign_agree']}/5)")
    return cl_rows, sg_rows


def main() -> None:
    df = pl.read_parquet(ROOT / "data" / "derived" / "features_v2_2015_2019.parquet")
    assert int(df["year"].max()) <= 2019
    tp = pl.read_parquet(ROOT / "data" / "derived" / "tick_pnl_2015_2019.parquet")
    panel = pl.read_parquet(ROOT / "data" / "derived" / "sweep_us_open_panel_2015_2019.parquet")
    full = df.join(tp, on=KEYS, how="left")

    all_feats = feature_columns(df)
    partial_tags = ("xm_spy_", "xm_qqq_", "xm_iwm_", "xm_tlt_", "xm_btc_", "xm_ust_", "xm_rut_", "xm2_", "tk_ofi_", "tk_size_", "tk_microprice_")
    core_all = [f for f in all_feats if not f.startswith(partial_tags)]
    core_no_tk = [f for f in core_all if not f.startswith("tk_")]
    t1_extra = [c for c in [
        "xm_em_fx_resid_dxy_r60", "xm_carry_lead_sp_r15", "xm_risk_fx_div_sp_rd",
        "xm_au_ag_r60", "xm_cu_au_r1d", "xm_brent_wti_r1d", "xm_eu_stress_r60", "xm_apac_vs_jp_r1d",
        "dy_real_y10_chg5d", "dy_bei_5y_chg5d_z", "dy_finstress_z3y", "dy_finstress_chg4w", "dy_epu_z",
        "cal_eom_signed_flow", "cal_eoq_signed_flow", "cal_min_to_wmr", "cal_min_to_ny_cut", "cal_tom",
        "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20", "st_vr_5_60m", "st_dd_high_20d", "st_range_pos_20d",
    ] if c in panel.columns]
    ev_cols = [c for c in [
        "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
        "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
        "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_ret_slot", "ev_d_adv_slot", "ev_d_z",
        "cal_has_0830_news_today",
    ] if c in panel.columns]
    tk_p = [c for c in panel.columns if c.startswith("tk_") and not c.startswith("tk_d_adverse_ext_sig")]
    f_us_compact = list(dict.fromkeys(ev_cols + tk_p + t1_extra))

    all_cl, all_sg = [], []

    # 1 & 2. US_IDX | C_us_open | H=240 & H=120 (real ticks from sweep panel!)
    for h_min in (240, 120):
        s = panel.filter((pl.col("d_min") == 5) & (pl.col("h_min") == h_min)).sort("T", "symbol")
        cl, sg = run_mda(
            f"US_IDX|C_us_open|H={h_min}|cont|tick",
            s.select(f_us_compact).to_numpy().astype(float),
            s["r_time"].to_numpy().astype(float),
            _cluster_w(s["dec_ms"].to_numpy().astype(np.int64)),
            s["year"].to_numpy().astype(int),
            s["day"].cast(pl.String).to_numpy(),
            f_us_compact, n_perm=15, do_rf=True, ridge_alpha=1e4,
        )
        all_cl += cl; all_sg += sg

    # 3 & 4 & 5. USDJPY / EURUSD / FX_GOLD | A_all | H=60 (real ticks from tick_pnl!)
    for tag, syms in [("USDJPY|A_all|H=60|cont|tick", ["USDJPY"]),
                      ("EURUSD|A_all|H=60|cont|tick", ["EURUSD"]),
                      ("FX_GOLD|A_all|H=60|cont|tick", FX_GOLD)]:
        s = full.filter(pl.col("symbol").is_in(syms) & pl.col("family").str.starts_with("A_") & pl.col("tk_time_cont_R").is_not_null()).sort("T", "symbol")
        cl, sg = run_mda(
            tag,
            s.select(core_all).to_numpy().astype(float),
            s["tk_time_cont_R"].to_numpy().astype(float),
            _cluster_w(s["dec_ms"].to_numpy().astype(np.int64)),
            s["year"].to_numpy().astype(int),
            s["day"].cast(pl.String).to_numpy(),
            core_all, n_perm=12, do_rf=True, ridge_alpha=1e5, dist_thr=0.45,
        )
        all_cl += cl; all_sg += sg

    # 6. XAUUSD | C_tokyo | signed (DIAGNOSE IC=+0.134 5/5!)
    sx = full.filter((pl.col("symbol") == "XAUUSD") & (pl.col("family") == "C_tokyo") & pl.col("y_raw_slot").is_not_null()).sort("T")
    cl, sg = run_mda(
        "XAUUSD|C_tokyo|H=60|signed|mid",
        sx.select(core_all).to_numpy().astype(float),
        sx["y_raw_slot"].to_numpy().astype(float),
        _cluster_w(sx["dec_ms"].to_numpy().astype(np.int64)),
        sx["year"].to_numpy().astype(int),
        sx["day"].cast(pl.String).to_numpy(),
        core_all, n_perm=12, do_rf=False, ridge_alpha=1e5, dist_thr=0.45,
    )
    all_cl += cl; all_sg += sg

    # 7. DEUIDXEUR | C_us_open | cont (European out-of-sample index confirmation!)
    sd = full.filter((pl.col("symbol") == "DEUIDXEUR") & (pl.col("family") == "C_us_open") & pl.col("y_cont_slot").is_not_null()).sort("T")
    y_de = (sd["y_cont_slot"] - sd["cost_entry"].fill_null(0.0) / sd["slot_vol_20"]).to_numpy().astype(float)
    cl, sg = run_mda(
        "DEUIDXEUR|C_us_open|H=60|cont|mid",
        sd.select(core_no_tk).to_numpy().astype(float),
        y_de,
        _cluster_w(sd["dec_ms"].to_numpy().astype(np.int64)),
        sd["year"].to_numpy().astype(int),
        sd["day"].cast(pl.String).to_numpy(),
        core_no_tk, n_perm=12, do_rf=False, ridge_alpha=1e5, dist_thr=0.45,
    )
    all_cl += cl; all_sg += sg

    out_d = ROOT / "data" / "derived"
    pd.DataFrame(all_cl).to_csv(out_d / "mda_clusters_2015_2019.csv", index=False)
    pd.DataFrame(all_sg).to_csv(out_d / "mda_single_2015_2019.csv", index=False)
    print(f"\nSaved MDA tables -> {out_d}")


if __name__ == "__main__":
    main()
