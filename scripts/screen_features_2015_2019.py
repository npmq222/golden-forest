#!/usr/bin/env python3
"""
Step (b) on 2015-2019 only (not a trial; zero OOS 2020-2024 data read):
1. Build causal feature matrix + forward mid-return targets for 7 symbols, 2015-2019 (d=5, H=60).
2. Compute Spearman rank IC of every feature (pooled, per family, per symbol, and per year 2015..2019)
   against BOTH:
   - y_raw  : signed forward log return / (sig60 * sqrt(H))  [Long vs Short direction]
   - y_cont : side_dir * y_raw                               [Continuation vs Reversal]
     (tested with raw features for direction-invariant effects AND side_dir-aligned features for directional effects)
3. Report yearly sign stability (out of 5 years) and year-level t-stat (5 annual ICs) + daily cluster check.
4. Cluster correlated features (average linkage on 1 - |Spearman rho|, matching canopy feature_clusters_e8.py)
   at cuts |rho| = 0.95, 0.9, 0.8, 0.7 with medoid representatives.

Outputs (git-ignored under data/derived/):
  features_2015_2019.parquet
  feature_ic_2015_2019.csv
  feature_ic_by_family_2015_2019.csv
  feature_ic_by_symbol_2015_2019.csv
  feature_clusters_2015_2019.csv
  feature_clusters_meta_2015_2019.json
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

from goldenforest.features import (  # noqa: E402
    TRADED_SYMBOLS,
    FeatureConfig,
    attach_targets,
    build_features_dataset,
    feature_columns,
    feature_group,
)

CUTS = (0.95, 0.9, 0.8, 0.7)
YEARS = (2015, 2016, 2017, 2018, 2019)

# Directional prefixes/names where aligning by `side_dir` is meaningful for y_cont
INVARIANT_EXACT = {
    "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace", "ev_d_flips",
    "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig", "ev_d_adv_frac",
    "ev_d_adv_slot", "ev_d_eff", "ev_d_peak_time", "ev_d_gap_fill_frac",
    "ev_d_z", "ev_pre_r5_z",
    "ev_ny_hour", "ev_ny_sin", "ev_ny_cos", "ev_weekday", "ev_min_since_us_open",
    "ev_session_asia", "ev_session_europe", "ev_session_us",
    "st_range_sigma", "st_sigma_ratio", "st_sigma_chg_48", "st_vol_short_12",
    "st_up_var_share_48", "st_sig_ratio_5m_60m", "st_sig_ratio_1h_5d",
    "st_ac1_288", "st_ac1_1440", "st_er_12", "st_er_288", "st_er_1440",
    "st_cost_sig60", "st_cost_slot", "st_asia_range", "st_eur_range", "st_us_open30_range",
    "st_vwap_crossings", "st_prev_range_atr20", "st_vr_5_60m",
    "ms_spr_rel_slot", "ms_spr_rel_d", "ms_ticks_1m_rel_slot", "ms_ticks_5m_rel_slot",
    "ms_ticks_d_rel_slot", "ms_impact_48", "ms_impact_corr_48",
    "tk_d_adverse_ext_sig", "tk_d_adverse_ext_slot", "tk_d_adv_frac", "tk_d_underwater_tw",
    "tk_d_time_to_peak", "tk_d_late_share", "tk_d_rv_expansion", "tk_d_er_5s", "tk_d_r2_lin",
    "tk_d_jump_ratio", "tk_lift_vs_pull_d", "tk_spr_peak_rel_d", "tk_spr_recovery_d",
    "tk_rate_decay_d", "tk_burstiness_d", "tk_max_freeze_rel_d", "tk_pre_spr_ramp",
    "tk_pre_rate_ramp", "tk_pre_rv_coil", "tk_ac1_5s_d", "tk_ac1_5s_pre", "tk_vr_5s_60s",
    "tk_break_hold_tw_d", "tk_fakeout_flag_d", "tk_size_update_share_d",
    "xm_n_peers_shock_5m", "xm_macro_risk_agree_d", "xm_macro_usd_agree_d",
    "xm_corr_sp_1d", "xm_corr_sp_5d", "xm_corr_sp_chg", "xm_beta_sp_5d",
    "xm_corr_dxy_1d", "xm_corr_dxy_5d", "xm_corr_dxy_chg",
    "xm2_sector_disp_rd",
    "ib_dominant_cycle_period", "ib_hurst_coefficient",
}


def is_directional_feature(name: str) -> bool:
    if name in INVARIANT_EXACT or name.startswith(("dy_", "cal_", "hist_")):
        return False
    return True


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)


def spearman_ic(x: np.ndarray, y: np.ndarray, min_n: int = 100) -> tuple[float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < min_n:
        return math.nan, n
    rx = _avg_ranks(x[ok])
    ry = _avg_ranks(y[ok])
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return math.nan, n
    return float(np.corrcoef(rx, ry)[0, 1]), n


def spearman_matrix(X: np.ndarray, min_common: int = 500) -> np.ndarray:
    """Pairwise-complete Spearman correlation matrix of columns of X (NaN for missing)."""
    n, p = X.shape
    R = np.full((n, p), np.nan, dtype=np.float64)
    for j in range(p):
        ok = np.isfinite(X[:, j])
        if ok.sum() >= min_common:
            R[ok, j] = _avg_ranks(X[ok, j])
    # Fast pairwise Pearson on ranked columns (with pandas handles pairwise-complete cleanly)
    corr = pd.DataFrame(R).corr(method="pearson", min_periods=min_common).to_numpy(dtype=np.float64, copy=True)
    np.fill_diagonal(corr, 1.0)
    return corr


def average_linkage(dist: np.ndarray) -> np.ndarray:
    """
    Exact UPGMA (average linkage) agglomerative clustering in pure numpy (equivalent to scipy linkage(method='average')).
    Returns (p-1, 4) linkage matrix [idx1, idx2, dist, size].
    """
    p = dist.shape[0]
    D = dist.copy().astype(np.float64)
    np.fill_diagonal(D, np.inf)
    active = np.ones(2 * p - 1, dtype=bool)
    active[p:] = False
    sizes = np.ones(2 * p - 1, dtype=np.float64)
    # Expand distance matrix to hold merged clusters
    M = np.full((2 * p - 1, 2 * p - 1), np.inf, dtype=np.float64)
    M[:p, :p] = D
    Z = np.zeros((p - 1, 4), dtype=np.float64)
    for step in range(p - 1):
        act_idx = np.flatnonzero(active)
        sub = M[np.ix_(act_idx, act_idx)]
        flat = int(np.argmin(sub))
        ia, ib = divmod(flat, len(act_idx))
        a, b = int(act_idx[ia]), int(act_idx[ib])
        if a > b:
            a, b = b, a
        d_ab = float(M[a, b])
        new_id = p + step
        sa, sb = sizes[a], sizes[b]
        new_sz = sa + sb
        Z[step] = [a, b, d_ab, new_sz]
        sizes[new_id] = new_sz
        # Update distances to remaining active clusters
        others = act_idx[(act_idx != a) & (act_idx != b)]
        if len(others):
            d_new = (sa * M[a, others] + sb * M[b, others]) / new_sz
            M[new_id, others] = d_new
            M[others, new_id] = d_new
        active[a] = False
        active[b] = False
        active[new_id] = True
    return Z


def fcluster_distance(Z: np.ndarray, p: int, thresh: float) -> np.ndarray:
    """Cut linkage Z at distance threshold `thresh` (matching scipy fcluster criterion='distance'), renumbered 1.. in first-member order."""
    parent = list(range(2 * p - 1))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for step in range(p - 1):
        a, b, d, _ = Z[step]
        if d <= thresh + 1e-12:
            ra, rb = find(int(a)), find(int(b))
            new_id = p + step
            parent[ra] = new_id
            parent[rb] = new_id
    out = np.zeros(p, dtype=np.int64)
    seen: dict[int, int] = {}
    for i in range(p):
        r = find(i)
        out[i] = seen.setdefault(r, len(seen) + 1)
    return out


def medoids(corr: np.ndarray, labels: np.ndarray, null_share: np.ndarray, names: list[str]) -> dict[int, int]:
    """Same tie-break as canopy feature_clusters_e8.py: max mean |rho|, min null_share, then name."""
    a = np.abs(np.nan_to_num(corr, nan=0.0))
    out: dict[int, int] = {}
    for k in np.unique(labels):
        m = np.flatnonzero(labels == k)
        score = (a[np.ix_(m, m)].sum(axis=1) - np.diag(a)[m]) / max(len(m) - 1, 1)
        out[int(k)] = int(min(m, key=lambda i: (-score[m == i][0], null_share[i], names[i])))
    return out


def compute_ic_table(
    df: pl.DataFrame,
    feat_names: list[str],
    target_col: str,
    align_directional: bool = False,
) -> pd.DataFrame:
    """Compute pooled IC, per-year ICs (2015..2019), sign stability, and annual t-stat."""
    y = df[target_col].to_numpy().astype(np.float64)
    yrs = df["year"].to_numpy().astype(np.int32)
    sdir = df["side_dir"].to_numpy().astype(np.float64)
    rows = []
    for f in feat_names:
        x_raw = df[f].to_numpy().astype(np.float64)
        null_sh = float(np.mean(~np.isfinite(x_raw)))
        modes = [("raw", x_raw)]
        if align_directional and is_directional_feature(f):
            modes.append(("aligned", np.where(sdir != 0, x_raw * sdir, np.nan)))
        for mode, x in modes:
            ic_all, n_all = spearman_ic(x, y, min_n=200)
            y_ics = []
            for yr in YEARS:
                mask = yrs == yr
                icy, ny = spearman_ic(x[mask], y[mask], min_n=80)
                y_ics.append(icy if ny >= 80 else math.nan)
            valid_y = [v for v in y_ics if np.isfinite(v)]
            mean_y = float(np.mean(valid_y)) if valid_y else math.nan
            std_y = float(np.std(valid_y, ddof=1)) if len(valid_y) >= 2 else math.nan
            t_yr = (mean_y / std_y * math.sqrt(len(valid_y))) if (np.isfinite(std_y) and std_y > 0) else math.nan
            sign_ref = 1 if (np.isfinite(ic_all) and ic_all >= 0) else -1
            same_sign = int(sum(1 for v in valid_y if (v > 0 and sign_ref > 0) or (v < 0 and sign_ref < 0)))
            rows.append(
                {
                    "feature": f"{f}__al" if mode == "aligned" else f,
                    "base_feature": f,
                    "mode": mode,
                    "group": feature_group(f),
                    "target": target_col,
                    "null_share": round(null_sh, 4),
                    "n": n_all,
                    "ic_pooled": ic_all,
                    "ic_2015": y_ics[0],
                    "ic_2016": y_ics[1],
                    "ic_2017": y_ics[2],
                    "ic_2018": y_ics[3],
                    "ic_2019": y_ics[4],
                    "n_years": len(valid_y),
                    "mean_yr_ic": mean_y,
                    "std_yr_ic": std_y,
                    "t_yr": t_yr,
                    "same_sign_yrs": same_sign,
                    "abs_ic": abs(ic_all) if np.isfinite(ic_all) else math.nan,
                }
            )
    return pd.DataFrame(rows)


def compute_grouped_ic(
    df: pl.DataFrame,
    feat_names: list[str],
    group_col: str,
    target_col: str,
    groups: list[str],
    align_directional: bool = False,
) -> pd.DataFrame:
    rows = []
    for g in groups:
        sub = df.filter(pl.col(group_col) == g) if g != "A_all" else df.filter(pl.col("family").str.starts_with("A_"))
        if sub.height < 100:
            continue
        y = sub[target_col].to_numpy().astype(np.float64)
        sdir = sub["side_dir"].to_numpy().astype(np.float64)
        yrs = sub["year"].to_numpy().astype(np.int32)
        for f in feat_names:
            x_raw = sub[f].to_numpy().astype(np.float64)
            use_aligned = align_directional and is_directional_feature(f)
            x = np.where(sdir != 0, x_raw * sdir, np.nan) if use_aligned else x_raw
            ic, n = spearman_ic(x, y, min_n=80)
            y_ics = [spearman_ic(x[yrs == yr], y[yrs == yr], min_n=25)[0] for yr in YEARS]
            vy = [v for v in y_ics if np.isfinite(v)]
            sref = 1 if (np.isfinite(ic) and ic >= 0) else -1
            same = sum(1 for v in vy if (v > 0 and sref > 0) or (v < 0 and sref < 0))
            rows.append(
                {
                    group_col: g,
                    "target": target_col,
                    "feature": f"{f}__al" if use_aligned else f,
                    "group": feature_group(f),
                    "n": n,
                    "ic": ic,
                    "n_years": len(vy),
                    "same_sign_yrs": same,
                    "min_yr_ic": min(vy) if vy else math.nan,
                    "max_yr_ic": max(vy) if vy else math.nan,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", default="2015-01-01")
    ap.add_argument("--last", default="2019-12-31")
    ap.add_argument("--d-min", type=int, default=5)
    ap.add_argument("--h-min", type=int, default=60)
    ap.add_argument("--rebuild", action="store_true", help="rebuild features parquet even if cached")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "derived"))
    args = ap.parse_args()

    first = datetime.date.fromisoformat(args.first)
    last = datetime.date.fromisoformat(args.last)
    if last >= datetime.date(2020, 1, 1):
        sys.exit("refused: screening stays strictly inside 2015-2019 (OOS starts 2020)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feat_path = out_dir / "features_2015_2019.parquet"

    if args.rebuild or not feat_path.exists():
        t0 = time.perf_counter()
        cfg = FeatureConfig(d_min=args.d_min, h_min=args.h_min)
        print(f"Building features for {len(TRADED_SYMBOLS)} symbols, {first}..{last}, d={args.d_min}, H={args.h_min} ...", flush=True)
        df = build_features_dataset(TRADED_SYMBOLS, first, last, cfg=cfg)
        print(f"Built {df.height:,} rows x {df.width} cols in {time.perf_counter() - t0:.1f}s", flush=True)
        t1 = time.perf_counter()
        df = attach_targets(df, h_min=args.h_min)
        df = df.with_columns(pl.col("day").dt.year().cast(pl.Int32).alias("year"))
        # Safety check: no exit touches 2020
        max_ex = int(df["y_exit_ms"].max())
        lim_2020 = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        assert max_ex < lim_2020, f"target exit reached 2020: {max_ex}"
        df.write_parquet(feat_path, compression="zstd")
        print(f"Attached targets and saved {feat_path} in {time.perf_counter() - t1:.1f}s", flush=True)
    else:
        df = pl.read_parquet(feat_path)
        print(f"Loaded cached {feat_path}: {df.height:,} rows x {df.width} cols", flush=True)

    # Convert NaN to null defensively
    feat_names = [f for f in feature_columns(df) if f != "year"]
    print(f"Feature count: {len(feat_names)} across groups:", flush=True)
    gcnt: dict[str, int] = {}
    for f in feat_names:
        gcnt[feature_group(f)] = gcnt.get(feature_group(f), 0) + 1
    print("  ", gcnt, flush=True)

    # Print event counts by family and year
    print("\nEvents by family x year:", flush=True)
    print(df.pivot(on="year", index="family", values="T", aggregate_function="len").sort("family"))

    # 1. Pooled IC tables
    t0 = time.perf_counter()
    ic_raw = compute_ic_table(df, feat_names, "y_raw", align_directional=False)
    ic_cont = compute_ic_table(df, feat_names, "y_cont", align_directional=True)
    ic_all = pd.concat([ic_raw, ic_cont], ignore_index=True)
    ic_all.to_csv(out_dir / "feature_ic_2015_2019.csv", index=False)
    print(f"\nComputed pooled IC tables in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Per-family IC (y_raw and y_cont)
    fam_groups = ["B_shock", "A_all", "A_nfp", "A_cpi", "A_fomc", "A_ecb", "A_eia", "A_claims", "A_other", "C_us_open", "C_london", "C_tokyo"]
    fam_raw = compute_grouped_ic(df, feat_names, "family", "y_raw", fam_groups, align_directional=False)
    fam_cont = compute_grouped_ic(df, feat_names, "family", "y_cont", fam_groups, align_directional=True)
    pd.concat([fam_raw, fam_cont], ignore_index=True).to_csv(out_dir / "feature_ic_by_family_2015_2019.csv", index=False)

    # 3. Per-symbol IC (y_raw and y_cont)
    sym_raw = compute_grouped_ic(df, feat_names, "symbol", "y_raw", TRADED_SYMBOLS, align_directional=False)
    sym_cont = compute_grouped_ic(df, feat_names, "symbol", "y_cont", TRADED_SYMBOLS, align_directional=True)
    pd.concat([sym_raw, sym_cont], ignore_index=True).to_csv(out_dir / "feature_ic_by_symbol_2015_2019.csv", index=False)

    # 4. Hierarchical clustering (unlabelled, 2015-2019, average linkage on 1 - |Spearman rho|)
    t0 = time.perf_counter()
    # Keep features with < 95% null and non-zero std for clustering
    X = df.select(feat_names).to_numpy().astype(np.float64)
    null_share = np.mean(~np.isfinite(X), axis=0)
    keep_idx = [i for i in range(len(feat_names)) if null_share[i] < 0.95 and np.nanstd(X[:, i]) > 0]
    cl_names = [feat_names[i] for i in keep_idx]
    cl_null = null_share[keep_idx]
    X_cl = X[:, keep_idx]
    corr = spearman_matrix(X_cl, min_common=300)
    a = np.abs(np.nan_to_num(corr, nan=0.0))
    a = (a + a.T) / 2.0
    np.fill_diagonal(a, 1.0)
    dist = np.clip(1.0 - a, 0.0, None)
    Z = average_linkage(dist)
    cl_df = pd.DataFrame({"feature": cl_names, "group": [feature_group(f) for f in cl_names], "null_share": cl_null})
    meta_cuts = {}
    for c in CUTS:
        lab = fcluster_distance(Z, len(cl_names), 1.0 - c)
        med = medoids(corr, lab, cl_null, cl_names)
        reps = set(med.values())
        cl_df[f"cluster_{c}"] = lab
        cl_df[f"rep_{c}"] = [i in reps for i in range(len(cl_names))]
        meta_cuts[str(c)] = {
            "n_clusters": int(lab.max()),
            "reps": [cl_names[i] for i in sorted(reps)],
        }
        print(f"Cluster cut |rho|={c}: {int(lab.max())} clusters from {len(cl_names)} features", flush=True)
    cl_df.to_csv(out_dir / "feature_clusters_2015_2019.csv", index=False)
    (out_dir / "feature_clusters_meta_2015_2019.json").write_text(
        json.dumps({"n_rows": int(df.height), "n_features": len(cl_names), "cuts": meta_cuts}, indent=2),
        encoding="utf-8",
    )
    print(f"Clustered in {time.perf_counter() - t0:.1f}s", flush=True)

    # Print top pooled hits (stable sign >= 4/5 years)
    for tgt, sub in (("y_raw", ic_raw), ("y_cont", ic_cont)):
        print(f"\n=== Top 20 pooled IC ({tgt}, >=4/5 years same sign) ===")
        top = (
            sub.query("n_years >= 4 and same_sign_yrs >= 4")
            .sort_values("abs_ic", ascending=False)
            .head(20)
        )
        print(top[["feature", "group", "n", "null_share", "ic_pooled", "ic_2015", "ic_2016", "ic_2017", "ic_2018", "ic_2019", "same_sign_yrs", "t_yr"]].to_string(index=False))

    # Print top per-major-family hits (B_shock, A_all, C_us_open, C_london, C_tokyo)
    for tgt, fdf in (("y_raw", fam_raw), ("y_cont", fam_cont)):
        for fam in ("B_shock", "A_all", "C_us_open", "C_london", "C_tokyo"):
            sub = fdf.query("family == @fam and n_years >= 4 and same_sign_yrs >= 4").copy()
            sub["abs_ic"] = sub["ic"].abs()
            sub = sub.sort_values("abs_ic", ascending=False).head(8)
            if len(sub):
                print(f"\n--- {fam} | {tgt} (top 8, >=4/5 yrs same sign) ---")
                print(sub[["feature", "n", "ic", "same_sign_yrs", "min_yr_ic", "max_yr_ic"]].to_string(index=False))


if __name__ == "__main__":
    main()
