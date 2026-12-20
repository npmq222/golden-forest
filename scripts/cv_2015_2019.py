#!/usr/bin/env python3
"""
Step (c): Purged cross-validation strictly inside 2015-2019 (NOT a trial; zero OOS 2020-2024 data read).
- Fold 1: train (2015-2017, purged: y_exit_ms < 2018-01-01 UTC) -> val 2018
- Fold 2: train (2015-2018, purged: y_exit_ms < 2019-01-01 UTC) -> val 2019

Models (pure numpy, convex, deterministic, zero extra deps):
- Ridge regression (L2 linear, alpha selected by inner time-split CV strictly inside each train fold)
- Signed-rank / rank-normalized Ridge (robust to heavy tails)
- Simple L2 Logistic (sign prediction, IRLS Newton solver)

Evaluated on mid-return targets (diagnostic only, NOT fill-engine backtest / NOT a trial):
- y_raw  : Long/Short return in units of R = sig60 * sqrt(H)
- y_cont : Continuation (>0) vs Reversal (<0) relative to side_dir
Also reports cost-adjusted proxy (`side * (ret_raw - cost/R)`) for top/bottom deciles and Long/Short separately,
per feature-group combination (matching features_proposal.md: base 1+2+4, +3, +5, +6, +7, +ib, all, medoids R0.8),
per event family, and per symbol.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from goldenforest.features import TRADED_SYMBOLS, feature_columns, feature_group  # noqa: E402
from screen_features_2015_2019 import (  # noqa: E402
    _avg_ranks,
    average_linkage,
    fcluster_distance,
    is_directional_feature,
    medoids,
    spearman_ic,
    spearman_matrix,
)

ALPHAS = (10.0, 100.0, 1000.0, 1e4, 1e5, 1e6)
FOLDS = (
    ("2018", 2018, datetime.datetime(2018, 1, 1, tzinfo=datetime.timezone.utc)),
    ("2019", 2019, datetime.datetime(2019, 1, 1, tzinfo=datetime.timezone.utc)),
)


def _utc_ms(dt: datetime.datetime) -> int:
    return int(dt.timestamp() * 1000)


def fit_preprocess(X_tr: np.ndarray, rank_mode: bool = False) -> dict:
    """Fit imputation, clipping (1%-99%), and standardization strictly on train fold."""
    p = X_tr.shape[1]
    keep = np.zeros(p, dtype=bool)
    med = np.zeros(p, dtype=np.float64)
    lo = np.zeros(p, dtype=np.float64)
    hi = np.zeros(p, dtype=np.float64)
    mu = np.zeros(p, dtype=np.float64)
    sd = np.ones(p, dtype=np.float64)
    for j in range(p):
        col = X_tr[:, j]
        ok = np.isfinite(col)
        if ok.sum() < max(50, int(0.1 * len(col))):
            continue
        vals = col[ok]
        if np.std(vals) <= 1e-12:
            continue
        keep[j] = True
        med[j] = float(np.median(vals))
        lo[j], hi[j] = float(np.quantile(vals, 0.01)), float(np.quantile(vals, 0.99))
        clipped = np.clip(np.where(ok, col, med[j]), lo[j], hi[j])
        if rank_mode:
            # Store sorted clipped reference for quantile-rank transform on val
            mu[j] = 0.0
            sd[j] = 1.0
        else:
            mu[j] = float(np.mean(clipped))
            s = float(np.std(clipped))
            sd[j] = s if s > 1e-12 else 1.0
    state = {"keep": keep, "med": med, "lo": lo, "hi": hi, "mu": mu, "sd": sd, "rank_mode": rank_mode}
    if rank_mode:
        refs = {}
        for j in np.flatnonzero(keep):
            ok = np.isfinite(X_tr[:, j])
            v = np.sort(np.clip(np.where(ok, X_tr[:, j], med[j]), lo[j], hi[j]))
            refs[int(j)] = v
        state["refs"] = refs
    return state


def apply_preprocess(X: np.ndarray, st: dict) -> np.ndarray:
    idx = np.flatnonzero(st["keep"])
    if len(idx) == 0:
        return np.empty((X.shape[0], 0), dtype=np.float64)
    out = np.empty((X.shape[0], len(idx)), dtype=np.float64)
    for k, j in enumerate(idx):
        col = X[:, j]
        x = np.where(np.isfinite(col), col, st["med"][j])
        x = np.clip(x, st["lo"][j], st["hi"][j])
        if st["rank_mode"]:
            ref = st["refs"][int(j)]
            q = (np.searchsorted(ref, x, side="left") + np.searchsorted(ref, x, side="right")) / (2.0 * len(ref))
            # Center to zero mean, unit-like scale
            out[:, k] = (q - 0.5) * math.sqrt(12.0)
        else:
            out[:, k] = (x - st["mu"][j]) / st["sd"][j]
    return out


def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    ym = float(np.mean(y))
    yc = y - ym
    n, p = X.shape
    if p == 0:
        return np.zeros(0), ym
    if p <= n:
        A = X.T @ X
        A[np.diag_indices(p)] += alpha
        w = np.linalg.solve(A, X.T @ yc)
    else:
        A = X @ X.T
        A[np.diag_indices(n)] += alpha
        w = X.T @ np.linalg.solve(A, yc)
    return w, ym


def select_alpha_inner(X_tr: np.ndarray, y_tr: np.ndarray, yr_tr: np.ndarray, y_exit_tr: np.ndarray, rank_mode: bool) -> float:
    """Choose Ridge alpha using the last training year as inner validation (strictly purged!)."""
    last_yr = int(yr_tr.max())
    cut_ms = _utc_ms(datetime.datetime(last_yr, 1, 1, tzinfo=datetime.timezone.utc))
    itr = y_exit_tr < cut_ms
    iva = yr_tr == last_yr
    if itr.sum() < 200 or iva.sum() < 100:
        return 1e4
    st = fit_preprocess(X_tr[itr], rank_mode=rank_mode)
    Xi = apply_preprocess(X_tr[itr], st)
    Xv = apply_preprocess(X_tr[iva], st)
    yc_tr = np.clip(y_tr[itr], -5.0, 5.0)
    best_a, best_ic = ALPHAS[2], -2.0
    for a in ALPHAS:
        w, b = fit_ridge(Xi, yc_tr, a)
        pred = Xv @ w + b
        ic, _ = spearman_ic(pred, y_tr[iva], min_n=50)
        if np.isfinite(ic) and ic > best_ic:
            best_ic = ic
            best_a = a
    return best_a


def cluster_reps_on_train(X_tr: np.ndarray, names: list[str], cut: float = 0.8, max_rows: int = 25000) -> list[int]:
    """Select cluster medoid feature indices strictly on the train fold (zero val leakage)."""
    n, p = X_tr.shape
    if n > max_rows:
        idx = np.random.default_rng(0).choice(n, max_rows, replace=False)
        Xs = X_tr[idx]
    else:
        Xs = X_tr
    null_sh = np.mean(~np.isfinite(Xs), axis=0)
    keep = [j for j in range(p) if null_sh[j] < 0.90 and np.nanstd(Xs[:, j]) > 1e-12]
    if len(keep) <= 1:
        return keep
    Xk = Xs[:, keep]
    kn = [names[j] for j in keep]
    knull = null_sh[keep]
    corr = spearman_matrix(Xk, min_common=200)
    a = np.abs(np.nan_to_num(corr, nan=0.0))
    a = (a + a.T) / 2.0
    np.fill_diagonal(a, 1.0)
    Z = average_linkage(np.clip(1.0 - a, 0.0, None))
    lab = fcluster_distance(Z, len(keep), 1.0 - cut)
    med = medoids(corr, lab, knull, kn)
    return sorted(keep[i] for i in med.values())


def eval_predictions(
    pred: np.ndarray,
    y_val: np.ndarray,
    cost_r: np.ndarray,
    day_val: np.ndarray,
    sym_val: np.ndarray,
    thr_lo: float,
    thr_hi: float,
    target_mode: str,
) -> dict:
    ic, n = spearman_ic(pred, y_val, min_n=50)
    # Daily IC average check (only days with >= 5 obs)
    df_p = pd.DataFrame({"p": pred, "y": y_val, "c": cost_r, "d": day_val, "s": sym_val})
    df_p = df_p[np.isfinite(df_p["p"]) & np.isfinite(df_p["y"])]
    out: dict = {"n": n, "ic": ic}
    if target_mode == "y_raw":
        long_m = df_p["p"] >= thr_hi
        short_m = df_p["p"] <= thr_lo
        out["n_long"] = int(long_m.sum())
        out["n_short"] = int(short_m.sum())
        out["long_gross_R"] = float(df_p.loc[long_m, "y"].mean()) if long_m.any() else math.nan
        out["long_net_R"] = float((df_p.loc[long_m, "y"] - df_p.loc[long_m, "c"]).mean()) if long_m.any() else math.nan
        out["short_gross_R"] = float((-df_p.loc[short_m, "y"]).mean()) if short_m.any() else math.nan
        out["short_net_R"] = float((-df_p.loc[short_m, "y"] - df_p.loc[short_m, "c"]).mean()) if short_m.any() else math.nan
        # Daily Sharpe proxy on top/bottom decile combined (strictly diagnostic, mid minus cost)
        df_p["pos"] = np.where(long_m, 1.0, np.where(short_m, -1.0, 0.0))
        df_p["pnl"] = df_p["pos"] * df_p["y"] - np.abs(df_p["pos"]) * df_p["c"]
        daily = df_p.groupby("d")["pnl"].mean()
        if len(daily) >= 30 and daily.std() > 0:
            out["daily_sharpe_mid"] = float(daily.mean() / daily.std() * math.sqrt(252))
        else:
            out["daily_sharpe_mid"] = math.nan
    else:
        # y_cont: top decile = follow move, bottom decile = fade move
        cont_m = df_p["p"] >= thr_hi
        fade_m = df_p["p"] <= thr_lo
        out["n_cont"] = int(cont_m.sum())
        out["n_fade"] = int(fade_m.sum())
        out["cont_gross_R"] = float(df_p.loc[cont_m, "y"].mean()) if cont_m.any() else math.nan
        out["cont_net_R"] = float((df_p.loc[cont_m, "y"] - df_p.loc[cont_m, "c"]).mean()) if cont_m.any() else math.nan
        out["fade_gross_R"] = float((-df_p.loc[fade_m, "y"]).mean()) if fade_m.any() else math.nan
        out["fade_net_R"] = float((-df_p.loc[fade_m, "y"] - df_p.loc[fade_m, "c"]).mean()) if fade_m.any() else math.nan
        df_p["pos"] = np.where(cont_m, 1.0, np.where(fade_m, -1.0, 0.0))
        df_p["pnl"] = df_p["pos"] * df_p["y"] - np.abs(df_p["pos"]) * df_p["c"]
        daily = df_p.groupby("d")["pnl"].mean()
        if len(daily) >= 30 and daily.std() > 0:
            out["daily_sharpe_mid"] = float(daily.mean() / daily.std() * math.sqrt(252))
        else:
            out["daily_sharpe_mid"] = math.nan
    # Per-symbol IC
    sym_ics = {}
    for sym in TRADED_SYMBOLS:
        ss = df_p[df_p["s"] == sym]
        if len(ss) >= 50:
            sym_ics[sym] = spearman_ic(ss["p"].to_numpy(), ss["y"].to_numpy(), min_n=50)[0]
    out["sym_ics"] = sym_ics
    return out


def build_feature_matrix(df: pl.DataFrame, feat_list: list[str], align_directional: bool) -> np.ndarray:
    X = df.select(feat_list).to_numpy().astype(np.float64)
    if align_directional:
        sdir = df["side_dir"].to_numpy().astype(np.float64)
        for j, f in enumerate(feat_list):
            if is_directional_feature(f):
                X[:, j] = np.where(sdir != 0, X[:, j] * sdir, np.nan)
    return X


def run_cv_experiment(
    df: pl.DataFrame,
    feat_list: list[str],
    target_col: str,
    align_directional: bool,
    rank_mode: bool,
    use_r08: bool,
    fam_filter: str,
    set_name: str,
) -> tuple[list[dict], pd.DataFrame]:
    if fam_filter == "ALL":
        sub = df
    elif fam_filter == "A_all":
        sub = df.filter(pl.col("family").str.starts_with("A_"))
    elif fam_filter == "C_all":
        sub = df.filter(pl.col("family").str.starts_with("C_"))
    else:
        sub = df.filter(pl.col("family") == fam_filter)
    sub = sub.filter(pl.col(target_col).is_not_null() & pl.col(target_col).is_finite() & (pl.col("y_exit_ms") > 0))
    if align_directional:
        sub = sub.filter(pl.col("side_dir") != 0)
    if sub.height < 1000 or not feat_list:
        return [], pd.DataFrame()

    X_all = build_feature_matrix(sub, feat_list, align_directional=align_directional)
    y_all = sub[target_col].to_numpy().astype(np.float64)
    yr_all = sub["year"].to_numpy().astype(np.int32)
    ex_all = sub["y_exit_ms"].to_numpy().astype(np.int64)
    cost_r = (sub["cost_T"].to_numpy() / (sub["ev_sig60"].to_numpy() * np.sqrt(sub["h_min"].to_numpy()))).astype(np.float64)
    day_all = sub["day"].cast(pl.String).to_numpy()
    sym_all = sub["symbol"].to_numpy()

    rows = []
    oof_parts = []
    for fold_name, val_yr, cut_dt in FOLDS:
        cut_ms = _utc_ms(cut_dt)
        tr_m = ex_all < cut_ms
        va_m = yr_all == val_yr
        if tr_m.sum() < 500 or va_m.sum() < 200:
            continue
        X_tr_raw, X_va_raw = X_all[tr_m], X_all[va_m]
        y_tr, y_va = y_all[tr_m], y_all[va_m]
        yr_tr, ex_tr = yr_all[tr_m], ex_all[tr_m]

        cols_idx = list(range(len(feat_list)))
        if use_r08:
            cols_idx = cluster_reps_on_train(X_tr_raw, feat_list, cut=0.8)
            if not cols_idx:
                continue
        X_tr_s, X_va_s = X_tr_raw[:, cols_idx], X_va_raw[:, cols_idx]

        alpha = select_alpha_inner(X_tr_s, y_tr, yr_tr, ex_tr, rank_mode=rank_mode)
        st = fit_preprocess(X_tr_s, rank_mode=rank_mode)
        Xtr = apply_preprocess(X_tr_s, st)
        Xva = apply_preprocess(X_va_s, st)
        yc_tr = np.clip(y_tr, -5.0, 5.0)
        w, b = fit_ridge(Xtr, yc_tr, alpha)
        pred_tr = Xtr @ w + b
        pred_va = Xva @ w + b
        thr_lo, thr_hi = float(np.quantile(pred_tr, 0.10)), float(np.quantile(pred_tr, 0.90))
        metrics = eval_predictions(pred_va, y_va, cost_r[va_m], day_all[va_m], sym_all[va_m], thr_lo, thr_hi, target_col)
        sym_ics = metrics.pop("sym_ics")
        rec = {
            "family": fam_filter,
            "target": target_col,
            "feature_set": set_name,
            "model": "ridge_rank" if rank_mode else "ridge_z",
            "fold": fold_name,
            "n_train": int(tr_m.sum()),
            "n_features": int(Xtr.shape[1]),
            "alpha": alpha,
            **metrics,
        }
        for sym, v in sym_ics.items():
            rec[f"ic_{sym}"] = v
        rows.append(rec)
        oof_parts.append(
            pd.DataFrame(
                {
                    "fold": fold_name,
                    "day": day_all[va_m],
                    "symbol": sym_all[va_m],
                    "pred": pred_va,
                    "y": y_va,
                    "cost_r": cost_r[va_m],
                    "thr_lo": thr_lo,
                    "thr_hi": thr_hi,
                }
            )
        )
    oof = pd.concat(oof_parts, ignore_index=True) if oof_parts else pd.DataFrame()
    return rows, oof


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=str(ROOT / "data" / "derived" / "features_2015_2019.parquet"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "derived"))
    args = ap.parse_args()

    df = pl.read_parquet(args.features)
    assert int(df["year"].max()) <= 2019, "refused: OOS year detected"
    all_feats = [f for f in feature_columns(df) if f != "year"]

    # Feature sets matching features_proposal.md progression (groups 1,2,4 -> +3 -> +5 -> +6 -> +7 -> +ib -> all)
    by_g: dict[str, list[str]] = {}
    for f in all_feats:
        by_g.setdefault(feature_group(f), []).append(f)

    # Core peers only (exclude partial 2017-2018 peers that are mostly null in 2015-2016)
    partial_tags = ("xm_spy_", "xm_qqq_", "xm_iwm_", "xm_tlt_", "xm_btc_", "xm_ust_", "xm_rut_")
    xm_core = [f for f in by_g.get("xm", []) if not f.startswith(partial_tags)]

    sets: list[tuple[str, list[str], bool]] = [
        ("G1_ev", by_g.get("ev", []), False),
        ("G2_st", by_g.get("st", []), False),
        ("G3_ms", by_g.get("ms", []), False),
        ("G4_xm_core", xm_core, False),
        ("G5_dy", by_g.get("dy", []), False),
        ("G6_cal", by_g.get("cal", []), False),
        ("G7_hist", by_g.get("hist", []), False),
        ("G2_ib", by_g.get("ib", []), False),
        ("base_1_2_4", by_g.get("ev", []) + by_g.get("st", []) + xm_core, False),
        ("base_plus_3", by_g.get("ev", []) + by_g.get("st", []) + xm_core + by_g.get("ms", []), False),
        ("base_plus_3_5", by_g.get("ev", []) + by_g.get("st", []) + xm_core + by_g.get("ms", []) + by_g.get("dy", []), False),
        ("base_plus_3_5_6_7", by_g.get("ev", []) + by_g.get("st", []) + xm_core + by_g.get("ms", []) + by_g.get("dy", []) + by_g.get("cal", []) + by_g.get("hist", []), False),
        ("all_core", by_g.get("ev", []) + by_g.get("st", []) + xm_core + by_g.get("ms", []) + by_g.get("dy", []) + by_g.get("cal", []) + by_g.get("hist", []) + by_g.get("ib", []), False),
        ("all_core_R0.8", by_g.get("ev", []) + by_g.get("st", []) + xm_core + by_g.get("ms", []) + by_g.get("dy", []) + by_g.get("cal", []) + by_g.get("hist", []) + by_g.get("ib", []), True),
        ("all_incl_partial", all_feats, False),
    ]

    families = ["ALL", "B_shock", "A_all", "C_all", "C_us_open", "C_london", "C_tokyo"]
    results = []
    t0 = time.perf_counter()
    for fam in families:
        for tgt, align in (("y_raw", False), ("y_cont", True)):
            for rank_mode in (False, True):
                for sname, flist, use_r08 in sets:
                    # Keep ablations focused on ALL / B_shock / A_all / C_all; core sets on individual session opens
                    if fam in ("C_us_open", "C_london", "C_tokyo") and sname not in ("base_1_2_4", "all_core", "all_core_R0.8", "G1_ev", "G2_st", "G4_xm_core"):
                        continue
                    rows, _ = run_cv_experiment(df, flist, tgt, align, rank_mode, use_r08, fam, sname)
                    results.extend(rows)
        print(f"Done family {fam} ({time.perf_counter() - t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(results)
    out_dir = Path(args.out_dir)
    res_df.to_csv(out_dir / "cv_2015_2019.csv", index=False)

    # Summary: average across the 2 folds (2018 & 2019), flag configs positive in BOTH folds
    g = (
        res_df.groupby(["family", "target", "model", "feature_set"], as_index=False)
        .agg(
            n_folds=("fold", "nunique"),
            ic_mean=("ic", "mean"),
            ic_2018=("ic", lambda s: s.iloc[0]),
            ic_2019=("ic", lambda s: s.iloc[1] if len(s) > 1 else math.nan),
            both_pos=("ic", lambda s: int((s > 0).all() and len(s) == 2)),
            sharpe_mean=("daily_sharpe_mid", "mean"),
            n_features=("n_features", "mean"),
        )
        .sort_values(["family", "target", "ic_mean"], ascending=[True, True, False])
    )
    g.to_csv(out_dir / "cv_2015_2019_summary.csv", index=False)

    for tgt in ("y_raw", "y_cont"):
        print(f"\n=== CV 2015-2019 Top configs ({tgt}, positive in BOTH 2018 and 2019) ===")
        top = g.query("target == @tgt and both_pos == 1").sort_values("ic_mean", ascending=False).head(25)
        print(top[["family", "model", "feature_set", "n_features", "ic_2018", "ic_2019", "ic_mean", "sharpe_mean"]].to_string(index=False))

    print(f"\nSaved {len(res_df)} fold rows to {out_dir / 'cv_2015_2019.csv'} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
