#!/usr/bin/env python3
"""
Logged OOS 2020-2024 Trial Runner for `US_IDX | C_us_open | d=5, H=240 | both (q80 cont + q20 fade) | time exit`
strictly implementing `research/PLAN.md` §4 and §5.1–§5.4.

Candidates (zero MDA peek, unpruned ALL-64 features = 16 ev + 27 tk + 21 t1):
- T00001: ALL-64 | RankIC (min_ic=0.0, 0 hyperparams, seed=[0])
- T00002: ALL-64 | RF (depth=3, leaf=60, n_estimators=150, max_features='sqrt', seeds=[0,1,2,3,4])

Modes:
  --verify-2015-2019   Reads ONLY <= 2019; checks exact parity vs sweep_us_open_panel_2015_2019.parquet
                       and reproduces 2015-2019 LOYO sh_both (+1.58 / +1.84).
  --run-oos [--record] Builds/loads 2015-2024 panel (zero holdout 2025+), runs expanding walk-forward
                       2020-2024 (2019 fold used strictly as causal 120-day rank warm-up),
                       prints full diagnostics, and records to research/trials.jsonl when --record is set.
"""

from __future__ import annotations

import argparse
import datetime
import itertools
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, skip_day  # noqa: E402
from goldenforest.stats import clusters, sign_permutation_p, stationary_bootstrap_ci  # noqa: E402
from goldenforest.trials import record  # noqa: E402
from goldenforest.us_open_panel import (  # noqa: E402
    ALL64_FEATURES,
    TICK_INC_SENS,
    US_IDX,
    build_us_open_panel,
    causal_roll_ranks_oos,
)

YEARS_DEV = (2015, 2016, 2017, 2018, 2019)
YEARS_OOS = (2020, 2021, 2022, 2023, 2024)
SEEDS_RF = [0, 1, 2, 3, 4]


def _utc_ms(dt: datetime.datetime) -> int:
    return int(dt.timestamp() * 1000)


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 30) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _cw(dec_ms: np.ndarray) -> np.ndarray:
    b = dec_ms // 300_000
    _, inv, cnts = np.unique(b, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def _dv(days_all: list[str], td: np.ndarray, tp: np.ndarray) -> np.ndarray:
    if len(tp) == 0:
        return np.zeros(len(days_all), dtype=np.float64)
    s = pd.Series(tp).groupby(td).sum()
    return np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)


def _sh(v: np.ndarray) -> float:
    if len(v) < 20:
        return math.nan
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _max_dd(v: np.ndarray) -> float:
    if len(v) == 0:
        return math.nan
    eq = np.cumsum(v)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    return float(np.min(eq - peak))


def _valid_days(first: datetime.date, last: datetime.date, sym: str | None = None) -> list[str]:
    out = []
    d = first
    while d <= last:
        if not skip_day(d, "index") and (sym is None or not is_bad_day(sym, d)):
            out.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return out


def _prep_fit(X: np.ndarray) -> tuple:
    p = X.shape[1]
    keep = np.zeros(p, dtype=bool)
    med = np.zeros(p)
    lo = np.zeros(p)
    hi = np.zeros(p)
    mu = np.zeros(p)
    sd = np.ones(p)
    for j in range(p):
        c = X[:, j]
        ok = np.isfinite(c)
        if ok.sum() < max(30, int(0.15 * len(c))):
            continue
        v = c[ok]
        if float(np.std(v)) <= 1e-12:
            continue
        keep[j] = True
        med[j] = float(np.median(v))
        lo[j], hi[j] = float(np.quantile(v, 0.01)), float(np.quantile(v, 0.99))
        cl = np.clip(np.where(ok, c, med[j]), lo[j], hi[j])
        mu[j] = float(cl.mean())
        s = float(cl.std())
        sd[j] = s if s > 1e-12 else 1.0
    return (np.flatnonzero(keep), med, lo, hi, mu, sd)


def _prep_app(X: np.ndarray, st: tuple) -> np.ndarray:
    idx, med, lo, hi, mu, sd = st
    out = np.empty((X.shape[0], len(idx)), dtype=np.float64)
    for k, j in enumerate(idx):
        out[:, k] = (np.clip(np.where(np.isfinite(X[:, j]), X[:, j], med[j]), lo[j], hi[j]) - mu[j]) / sd[j]
    return out


def _fit_rankic(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yc = np.clip(ytr, -4.0, 4.0)
    st = _prep_fit(Xtr)
    Xs, Xv = _prep_app(Xtr, st), _prep_app(Xva, st)
    signs = np.zeros(Xs.shape[1], dtype=np.float64)
    for k in range(Xs.shape[1]):
        ic = _spearman(Xs[:, k], yc, min_n=50)
        if np.isfinite(ic) and abs(ic) > 0.0:
            signs[k] = 1.0 if ic > 0 else -1.0
    den = max(float(np.sum(np.abs(signs))), 1.0)
    return (Xs @ signs) / den, (Xv @ signs) / den


def _fit_rf_seeds(Xtr: np.ndarray, ytr: np.ndarray, wtr: np.ndarray, Xva: np.ndarray, seeds: list[int]) -> np.ndarray:
    """Returns per-seed validation predictions array of shape (len(seeds), len(Xva))."""
    yc = np.clip(ytr, -4.0, 4.0)
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xi = np.where(np.isfinite(Xtr), Xtr, med)
    Vi = np.where(np.isfinite(Xva), Xva, med)
    pvas = []
    for s in seeds:
        m = RandomForestRegressor(
            n_estimators=150,
            max_depth=3,
            min_samples_leaf=60,
            max_features="sqrt",
            random_state=s,
            n_jobs=1,
        )
        m.fit(Xi, yc, sample_weight=wtr)
        pvas.append(m.predict(Vi))
    return np.asarray(pvas, dtype=np.float64)


def verify_2015_2019() -> None:
    t0 = time.perf_counter()
    print("=== VERIFY 2015-2019 PARITY (strictly <= 2019) ===", flush=True)
    p_new = build_us_open_panel(
        datetime.date(2015, 1, 1),
        datetime.date(2019, 12, 31),
        d_min=5,
        h_min=240,
        root=ROOT,
        include_sens=False,
    )
    ref_path = ROOT / "data" / "derived" / "sweep_us_open_panel_2015_2019.parquet"
    ref = pl.read_parquet(ref_path).filter((pl.col("d_min") == 5) & (pl.col("h_min") == 240)).sort("T", "symbol")
    print(f"Rows: new={p_new.height:,}, ref={ref.height:,} (built in {time.perf_counter()-t0:.1f}s)")
    if p_new.height != ref.height:
        raise RuntimeError(f"row count mismatch: new={p_new.height} vs ref={ref.height}")

    j = p_new.join(ref, on=["symbol", "day"], how="inner", suffix="_ref")
    if j.height != ref.height:
        raise RuntimeError(f"key join mismatch: joined={j.height} vs ref={ref.height}")

    max_diff_payoff = 0.0
    for c in ("R", "r_time", "r_fade", "side_dir", "cost_R"):
        a = j[c].to_numpy().astype(np.float64)
        b = j[f"{c}_ref"].to_numpy().astype(np.float64)
        d = float(np.nanmax(np.abs(a - b)))
        max_diff_payoff = max(max_diff_payoff, d)
        print(f"  payoff {c:10s}: max|diff|={d:.3e}")

    bad_feats = []
    max_diff_feat = 0.0
    for c in ALL64_FEATURES:
        a = j[c].to_numpy().astype(np.float64)
        b = j[f"{c}_ref"].to_numpy().astype(np.float64)
        na_diff = int(np.sum(np.isnan(a) != np.isnan(b)))
        ok = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else 0.0
        max_diff_feat = max(max_diff_feat, d)
        if na_diff > 0 or d > 1e-6:
            bad_feats.append((c, na_diff, d))
    print(f"  ALL-64 max|diff|={max_diff_feat:.3e}, bad_feats={len(bad_feats)}")
    for c, na_d, d in bad_feats[:10]:
        print(f"    DIFF {c}: na_diff={na_d}, max|diff|={d:.3e}")
    if max_diff_payoff > 1e-9 or bad_feats:
        raise RuntimeError("parity check FAILED — stop before running OOS!")

    # Reproduce 2015-2019 LOYO sh_both (matching tune_2015_2019.py exact20% per val year)
    X = p_new.select(ALL64_FEATURES).to_numpy().astype(np.float64)
    yc = p_new["r_time"].to_numpy().astype(np.float64)
    yf = p_new["r_fade"].to_numpy().astype(np.float64)
    yr = p_new["year"].to_numpy().astype(np.int32)
    days = p_new["day"].cast(pl.String).to_numpy()
    w = _cw(p_new["dec_ms"].to_numpy().astype(np.int64))
    d_all_5 = sorted(set(days.tolist()))

    for lbl in ("RankIC", "RF_d3_l60"):
        p_oof = np.full(len(yc), np.nan)
        ics = []
        for yv in YEARS_DEV:
            va, tr = yr == yv, yr != yv
            if lbl == "RankIC":
                _, pva = _fit_rankic(X[tr], yc[tr], X[va])
            else:
                pva = _fit_rf_seeds(X[tr], yc[tr], w[tr], X[va], SEEDS_RF).mean(axis=0)
            p_oof[va] = pva
            ics.append(_spearman(pva, yc[va]))
        mh = np.zeros(len(yc), bool)
        ml = np.zeros(len(yc), bool)
        for yv in YEARS_DEV:
            va = yr == yv
            mh[va] = p_oof[va] >= np.quantile(p_oof[va], 0.80)
            ml[va] = p_oof[va] <= np.quantile(p_oof[va], 0.20)
        dv_b = _dv(d_all_5, np.concatenate([days[mh], days[ml]]), np.concatenate([yc[mh], yf[ml]]) / 3.0)
        print(f"  2015-2019 LOYO {lbl:10s}: IC={np.nanmean(ics):+.4f} ({sum(v>0 for v in ics)}/5) | sh_both={_sh(dv_b):+.2f}")
    print("PARITY VERIFICATION PASSED.")


def _score_series(
    label: str,
    days_all: list[str],
    days_ev: np.ndarray,
    t_ms: np.ndarray,
    mh: np.ndarray,
    ml: np.ndarray,
    sdir: np.ndarray,
    yc: np.ndarray,
    yf: np.ndarray,
    bc: np.ndarray,
    bf: np.ndarray,
    pred: np.ndarray,
    scale: float,
    compute_boot: bool = True,
) -> dict:
    m_tr = mh | ml
    td = np.concatenate([days_ev[mh], days_ev[ml]])
    tm = np.concatenate([t_ms[mh], t_ms[ml]])
    tr_r = np.concatenate([yc[mh], yf[ml]])
    tr_b = np.concatenate([bc[mh], bf[ml]])
    tr_side = np.concatenate([sdir[mh], -sdir[ml]])

    dv_r = _dv(days_all, td, tr_r / scale)
    dv_b = _dv(days_all, td, tr_b / scale)
    dv_c3 = _dv(days_all, td, np.clip(tr_r, -3.0, 3.0) / scale)
    dv_hi = _dv(days_all, days_ev[mh], yc[mh] / scale)
    dv_lo = _dv(days_all, days_ev[ml], yf[ml] / scale)

    long_m = tr_side > 0
    short_m = tr_side < 0
    c5 = clusters(tm, 300_000) if len(tm) else np.array([], dtype=np.int64)
    c60 = clusters(tm, 3_600_000) if len(tm) else np.array([], dtype=np.int64)
    _, cd = np.unique(td, return_inverse=True) if len(td) else (np.array([]), np.array([], dtype=np.int64))

    yr_shs = {}
    yr_ics = {}
    for yv in YEARS_OOS:
        ys = str(yv)
        ym = np.array([d.startswith(ys) for d in days_all])
        yr_shs[ys] = _sh(dv_r[ym])
        eym = np.array([d.startswith(ys) for d in days_ev])
        yr_ics[ys] = _spearman(pred[eym], yc[eym], min_n=25)

    # Top-3 days excluded check
    dv_ex3 = dv_r.copy()
    if len(dv_ex3) > 25:
        top3 = np.argsort(dv_ex3)[-3:]
        dv_ex3 = np.delete(dv_ex3, top3)

    out = {
        "label": label,
        "n_events": int(len(yc)),
        "n_trades": int(len(tr_r)),
        "n_hi": int(mh.sum()),
        "n_lo": int(ml.sum()),
        "rate_hi_pct": float(100.0 * mh.mean()) if len(mh) else math.nan,
        "rate_lo_pct": float(100.0 * ml.mean()) if len(ml) else math.nan,
        "n_clusters_5m": int(len(np.unique(c5))) if len(c5) else 0,
        "n_clusters_60m": int(len(np.unique(c60))) if len(c60) else 0,
        "n_clusters_day": int(len(np.unique(cd))) if len(cd) else 0,
        "ic_pooled": _spearman(pred, yc, min_n=50),
        "ic_by_year": yr_ics,
        "lift_q80_R": float(yc[mh].mean() - yc.mean()) if mh.any() else math.nan,
        "lift_q20_R": float(yf[ml].mean() - yf.mean()) if ml.any() else math.nan,
        "sh_R": _sh(dv_r),
        "sh_bps": _sh(dv_b),
        "sh_clip3": _sh(dv_c3),
        "sh_hi": _sh(dv_hi),
        "sh_lo": _sh(dv_lo),
        "sh_excl_top3": _sh(dv_ex3),
        "max_dd_R": _max_dd(dv_r),
        "win_rate": float((tr_r > 0).mean()) if len(tr_r) else math.nan,
        "mean_R": float(tr_r.mean()) if len(tr_r) else math.nan,
        "mean_bps": float(tr_b.mean()) if len(tr_b) else math.nan,
        "mean_R_hi": float(yc[mh].mean()) if mh.any() else math.nan,
        "mean_R_lo": float(yf[ml].mean()) if ml.any() else math.nan,
        "long_n": int(long_m.sum()),
        "long_mean_R": float(tr_r[long_m].mean()) if long_m.any() else math.nan,
        "long_mean_bps": float(tr_b[long_m].mean()) if long_m.any() else math.nan,
        "short_n": int(short_m.sum()),
        "short_mean_R": float(tr_r[short_m].mean()) if short_m.any() else math.nan,
        "short_mean_bps": float(tr_b[short_m].mean()) if short_m.any() else math.nan,
        "sh_by_year": yr_shs,
        "pos_yrs": int(sum(1 for v in yr_shs.values() if np.isfinite(v) and v > 0)),
        "gate_pass": bool(np.isfinite(_sh(dv_r)) and _sh(dv_r) > 2.0),
    }
    if compute_boot and len(tr_r) >= 20:
        out["ci95_b1"] = list(stationary_bootstrap_ci(dv_r, _sh, mean_block=1.0, n_boot=5000, seed=0))
        out["ci95_b5"] = list(stationary_bootstrap_ci(dv_r, _sh, mean_block=5.0, n_boot=5000, seed=0))
        out["ci95_b20"] = list(stationary_bootstrap_ci(dv_r, _sh, mean_block=20.0, n_boot=5000, seed=0))
        out["b0_p_5m"] = sign_permutation_p(tr_r, c5, n_perm=10000, seed=0)
        out["b0_p_60m"] = sign_permutation_p(tr_r, c60, n_perm=10000, seed=0)
        out["b0_p_day"] = sign_permutation_p(tr_r, cd, n_perm=10000, seed=0)
    return out


def _print_score_block(name: str, sc: dict) -> None:
    yvec = "[" + ",".join(f"{sc['sh_by_year'][str(y)]:+.2f}" if np.isfinite(sc["sh_by_year"][str(y)]) else "na" for y in YEARS_OOS) + "]"
    ivec = "[" + ",".join(f"{sc['ic_by_year'][str(y)]:+.3f}" if np.isfinite(sc["ic_by_year"][str(y)]) else "na" for y in YEARS_OOS) + "]"
    ci5 = sc.get("ci95_b5", [math.nan, math.nan])
    ci1 = sc.get("ci95_b1", [math.nan, math.nan])
    ci20 = sc.get("ci95_b20", [math.nan, math.nan])
    print(
        f"  {name:14s}: sh_R={sc['sh_R']:+.3f} (GATE>2:{'PASS' if sc['gate_pass'] else 'FAIL'}) | "
        f"sh_bps={sc['sh_bps']:+.3f} sh_clip3={sc['sh_clip3']:+.3f} ex3={sc['sh_excl_top3']:+.3f} | "
        f"hi={sc['sh_hi']:+.2f} lo={sc['sh_lo']:+.2f} dd={sc['max_dd_R']:+.2f}"
    )
    print(
        f"    IC={sc['ic_pooled']:+.4f} {ivec} | lift80={sc['lift_q80_R']:+.3f} lift20={sc['lift_q20_R']:+.3f} | "
        f"n={sc['n_trades']} (hi={sc['n_hi']}/{sc['rate_hi_pct']:.1f}%, lo={sc['n_lo']}/{sc['rate_lo_pct']:.1f}%) "
        f"cl=(5m:{sc['n_clusters_5m']},60m:{sc['n_clusters_60m']},d:{sc['n_clusters_day']})"
    )
    print(
        f"    meanR={sc['mean_R']:+.4f} meanBps={sc['mean_bps']:+.2f} win={sc['win_rate']:.3f} | "
        f"L(n={sc['long_n']},R={sc['long_mean_R']:+.3f},bp={sc['long_mean_bps']:+.1f}) "
        f"S(n={sc['short_n']},R={sc['short_mean_R']:+.3f},bp={sc['short_mean_bps']:+.1f})"
    )
    print(
        f"    yr={yvec} ({sc['pos_yrs']}/5) | "
        f"CI95 b1=[{ci1[0]:+.2f},{ci1[1]:+.2f}] b5=[{ci5[0]:+.2f},{ci5[1]:+.2f}] b20=[{ci20[0]:+.2f},{ci20[1]:+.2f}] | "
        f"B0 p=(5m:{sc.get('b0_p_5m', math.nan):.4f}, 60m:{sc.get('b0_p_60m', math.nan):.4f}, d:{sc.get('b0_p_day', math.nan):.4f})"
    )


def _compute_baselines(panel_oos: pl.DataFrame, days_port: list[str], days_by_sym: dict[str, list[str]]) -> dict:
    days_e = panel_oos["day"].cast(pl.String).to_numpy()
    sym_e = panel_oos["symbol"].to_numpy()
    yc = panel_oos["r_time"].to_numpy().astype(np.float64)
    yf = panel_oos["r_fade"].to_numpy().astype(np.float64)
    yl = panel_oos["r_long"].to_numpy().astype(np.float64)
    ys = panel_oos["r_short"].to_numpy().astype(np.float64)
    bc = panel_oos["bps_cont"].to_numpy().astype(np.float64)
    bf = panel_oos["bps_fade"].to_numpy().astype(np.float64)
    bl = panel_oos["bps_long"].to_numpy().astype(np.float64)
    bs = panel_oos["bps_short"].to_numpy().astype(np.float64)

    res: dict = {"B3_no_event": "N/A (daily US cash open)", "portfolio": {}, "by_symbol": {}}
    for k, arr_r, arr_b in [("B1_cont", yc, bc), ("B2_fade", yf, bf), ("B4_long", yl, bl), ("B4_short", ys, bs)]:
        dv_r = _dv(days_port, days_e, arr_r / 3.0)
        dv_b = _dv(days_port, days_e, arr_b / 3.0)
        res["portfolio"][k] = {"sh_R": _sh(dv_r), "sh_bps": _sh(dv_b), "mean_R": float(arr_r.mean()), "mean_bps": float(arr_b.mean())}
    for s in US_IDX:
        sm = sym_e == s
        res["by_symbol"][s] = {}
        for k, arr_r, arr_b in [("B1_cont", yc, bc), ("B2_fade", yf, bf), ("B4_long", yl, bl), ("B4_short", ys, bs)]:
            dv_r = _dv(days_by_sym[s], days_e[sm], arr_r[sm])
            dv_b = _dv(days_by_sym[s], days_e[sm], arr_b[sm])
            res["by_symbol"][s][k] = {"sh_R": _sh(dv_r), "sh_bps": _sh(dv_b), "mean_R": float(arr_r[sm].mean()), "mean_bps": float(arr_b[sm].mean())}
    return res


def _sens_table(df_oos: pl.DataFrame, mh: np.ndarray, ml: np.ndarray, days_port: list[str]) -> dict:
    days_e = df_oos["day"].cast(pl.String).to_numpy()
    td = np.concatenate([days_e[mh], days_e[ml]])
    out = {}
    for lbl, cc, cf in [
        ("fee52.5", "r_time_fee52", "r_fade_fee52"),
        ("lat2s", "r_time_lat2s", "r_fade_lat2s"),
        ("lat5s", "r_time_lat5s", "r_fade_lat5s"),
    ] + [(f"sl1_tk{t}", f"r_sl1_cont_tk{t}", f"r_sl1_fade_tk{t}") for t in TICK_INC_SENS]:
        if cc not in df_oos.columns:
            continue
        vc = df_oos[cc].to_numpy().astype(np.float64)
        vf = df_oos[cf].to_numpy().astype(np.float64)
        vals = np.concatenate([vc[mh], vf[ml]])
        vals = np.where(np.isfinite(vals), vals, 0.0)
        dv = _dv(days_port, td, vals / 3.0)
        out[lbl] = {"sh_R": _sh(dv), "mean_R": float(vals.mean()) if len(vals) else math.nan}
    return out


def run_oos(do_record: bool) -> None:
    t0 = time.perf_counter()
    cache_p = ROOT / "data" / "derived" / "us_open_panel_2015_2024.parquet"
    if cache_p.exists():
        panel = pl.read_parquet(cache_p)
        print(f"Loaded cached panel: {panel.height:,} x {panel.width} from {cache_p.name}", flush=True)
    else:
        print("Building 2015-2024 US_IDX | C_us_open | d=5, H=240 panel (strictly <= 2024-12-31, zero holdout)...", flush=True)
        panel = build_us_open_panel(
            datetime.date(2015, 1, 1),
            datetime.date(2024, 12, 31),
            d_min=5,
            h_min=240,
            root=ROOT,
            include_sens=True,
        )
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(cache_p, compression="zstd")
        print(f"Saved {panel.height:,} x {panel.width} -> {cache_p.name} in {time.perf_counter()-t0:.1f}s", flush=True)

    assert int(panel["year"].max()) == 2024, "unexpected max year!"
    assert int(panel["year"].min()) == 2015

    # Data quality audit on OOS 2020-2024 before running/recording any trial
    p_oos = panel.filter(pl.col("year") >= 2020).sort("T", "symbol")
    print(f"\n=== PANEL QUALITY (OOS 2020-2024: {p_oos.height:,} rows) ===")
    for sym in US_IDX:
        cnts = p_oos.filter(pl.col("symbol") == sym).group_by("year").len().sort("year")
        print(f"  {sym}: " + ", ".join(f"{r['year']}:{r['len']}" for r in cnts.iter_rows(named=True)))
    high_nulls = []
    for c in ALL64_FEATURES:
        npct = 100.0 * p_oos[c].null_count() / max(p_oos.height, 1)
        if npct > 5.0:
            high_nulls.append((c, npct))
    print(f"  Features with >5% null in 2020-2024: {len(high_nulls)}" + (f" -> {[(c, round(v,1)) for c,v in high_nulls]}" if high_nulls else ""))
    print(f"  Avg cost_R: 2015-2019={panel.filter(pl.col('year')<=2019)['cost_R'].mean():.4f} | 2020-2024={p_oos['cost_R'].mean():.4f}")

    # Arrays over 2015-2024 (2019 fold serves ONLY as causal 120d rank warm-up for 2020-01!)
    p_all = panel.sort("T", "symbol")
    X = p_all.select(ALL64_FEATURES).to_numpy().astype(np.float64)
    yc = p_all["r_time"].to_numpy().astype(np.float64)
    yf = p_all["r_fade"].to_numpy().astype(np.float64)
    bc = p_all["bps_cont"].to_numpy().astype(np.float64)
    bf = p_all["bps_fade"].to_numpy().astype(np.float64)
    yr = p_all["year"].to_numpy().astype(np.int32)
    ex = p_all["exit_ms"].to_numpy().astype(np.int64)
    t_ms = p_all["dec_ms"].to_numpy().astype(np.int64)
    sdir = p_all["side_dir"].to_numpy().astype(np.int8)
    sym_arr = p_all["symbol"].to_numpy()
    days_str = p_all["day"].cast(pl.String).to_numpy()
    w = _cw(t_ms)

    mask_buf = yr >= 2019
    mask_oos = yr >= 2020
    oos_rel = yr[mask_buf] >= 2020  # index inside buffer slice
    days_port = _valid_days(datetime.date(2020, 1, 1), datetime.date(2024, 12, 31), sym=None)
    days_by_sym = {s: _valid_days(datetime.date(2020, 1, 1), datetime.date(2024, 12, 31), sym=s) for s in US_IDX}

    baselines = _compute_baselines(p_all.filter(pl.col("year") >= 2020), days_port, days_by_sym)
    print("\n=== BASELINES CONTEXT (2020-2024, C_us_open d=5 H=240, real ticks) ===")
    print("  Portfolio:", {k: f"shR={v['sh_R']:+.2f}, shB={v['sh_bps']:+.2f}, meanR={v['mean_R']:+.3f}" for k, v in baselines["portfolio"].items()})
    for s in US_IDX:
        print(f"  {s:13s}:", {k: f"shR={v['sh_R']:+.2f}" for k, v in baselines["by_symbol"][s].items()})

    # Run Trial 1 (RankIC) & Trial 2 (RF d=3, leaf=60, 5 seeds)
    oos_trade_frames = []
    for t_lbl, mod_name, seeds, cfg_extra in [
        ("ALL-64 | RankIC (0 HP)", "RankIC", [0], {"min_ic": 0.0}),
        ("ALL-64 | RF (d=3, leaf=60, 5s)", "RF", SEEDS_RF, {"depth": 3, "leaf": 60, "n_estimators": 150, "max_features": "sqrt"}),
    ]:
        print("\n" + "=" * 105)
        print(f"TRIAL CANDIDATE: {t_lbl}")
        print("=" * 105)

        n_s = len(seeds)
        p_buf_seeds = np.full((n_s, int(mask_buf.sum())), np.nan, dtype=np.float64)
        p_froz_seeds = np.full((n_s, int(mask_buf.sum())), np.nan, dtype=np.float64)
        buf_idx = np.flatnonzero(mask_buf)
        pos_map = {int(gi): bi for bi, gi in enumerate(buf_idx)}

        # Frozen 2015-2019 model (trained strictly < 2020-01-01) for 2y (2020-21) & 5y (2020-24) non-retrain check
        cm_2020 = _utc_ms(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc))
        tr_froz = ex < cm_2020
        va_froz = mask_oos
        if mod_name == "RankIC":
            _, pv_f = _fit_rankic(X[tr_froz], yc[tr_froz], X[va_froz])
            pv_f_s = pv_f[None, :]
        else:
            pv_f_s = _fit_rf_seeds(X[tr_froz], yc[tr_froz], w[tr_froz], X[va_froz], seeds)
        for bi, gi in enumerate(np.flatnonzero(va_froz)):
            p_froz_seeds[:, pos_map[int(gi)]] = pv_f_s[:, bi]

        # Expanding walk-forward folds 2019 (warm-up) + 2020..2024 (OOS)
        fold_train_counts = {}
        for yv in (2019, *YEARS_OOS):
            cm = _utc_ms(datetime.datetime(yv, 1, 1, tzinfo=datetime.timezone.utc))
            tr_m = ex < cm
            va_m = yr == yv
            fold_train_counts[str(yv)] = int(tr_m.sum())
            if mod_name == "RankIC":
                _, pv = _fit_rankic(X[tr_m], yc[tr_m], X[va_m])
                pv_s = pv[None, :]
            else:
                pv_s = _fit_rf_seeds(X[tr_m], yc[tr_m], w[tr_m], X[va_m], seeds)
            for bi, gi in enumerate(np.flatnonzero(va_m)):
                p_buf_seeds[:, pos_map[int(gi)]] = pv_s[:, bi]
            # Seed warm-up buffer for frozen check using 2019 expanding fold preds
            if yv == 2019:
                for bi, gi in enumerate(np.flatnonzero(va_m)):
                    p_froz_seeds[:, pos_map[int(gi)]] = pv_s[:, bi]

        p_buf_mean = p_buf_seeds.mean(axis=0)
        rr_buf = causal_roll_ranks_oos(p_buf_mean, days_str[mask_buf], lookback_days=120)
        rr_oos = rr_buf[oos_rel]
        p_oos = p_buf_mean[oos_rel]
        mh_oos = np.isfinite(rr_oos) & (rr_oos >= 0.80)
        ml_oos = np.isfinite(rr_oos) & (rr_oos <= 0.20)

        p_oos_df = p_all.filter(pl.col("year") >= 2020)
        oos_days = days_str[mask_oos]
        oos_t = t_ms[mask_oos]
        oos_sd = sdir[mask_oos]
        oos_yc = yc[mask_oos]
        oos_yf = yf[mask_oos]
        oos_bc = bc[mask_oos]
        oos_bf = bf[mask_oos]
        oos_sym = sym_arr[mask_oos]

        # Score portfolio & each single symbol (GATE: single-symbol sh_R > 2.0)
        sc_port = _score_series("PORTFOLIO", days_port, oos_days, oos_t, mh_oos, ml_oos, oos_sd, oos_yc, oos_yf, oos_bc, oos_bf, p_oos, scale=3.0)
        print("Portfolio (equal 1/3 per symbol):")
        _print_score_block("PORTFOLIO", sc_port)

        sc_syms = {}
        print("Single-symbol (GATE: Sharpe OOS > 2.0):")
        for s in US_IDX:
            sm = oos_sym == s
            sc_s = _score_series(s, days_by_sym[s], oos_days[sm], oos_t[sm], mh_oos[sm], ml_oos[sm], oos_sd[sm], oos_yc[sm], oos_yf[sm], oos_bc[sm], oos_bf[sm], p_oos[sm], scale=1.0)
            sc_syms[s] = sc_s
            _print_score_block(s, sc_s)

        any_gate_pass = any(sc_syms[s]["gate_pass"] for s in US_IDX)

        # Execution sensitivity (portfolio level, same trial)
        sens = _sens_table(p_oos_df, mh_oos, ml_oos, days_port)
        print("Execution sensitivity (Portfolio sh_R / mean_R): " + " | ".join(f"{k}:{v['sh_R']:+.2f}({v['mean_R']:+.3f})" for k, v in sens.items()))

        # Frozen 2015-2019 non-retrain stability diagnostic (2020-21 & 2020-24)
        p_fr_mean = p_froz_seeds.mean(axis=0)
        rr_fr = causal_roll_ranks_oos(p_fr_mean, days_str[mask_buf], lookback_days=120)[oos_rel]
        mh_fr = np.isfinite(rr_fr) & (rr_fr >= 0.80)
        ml_fr = np.isfinite(rr_fr) & (rr_fr <= 0.20)
        dv_fr = _dv(days_port, np.concatenate([oos_days[mh_fr], oos_days[ml_fr]]), np.concatenate([oos_yc[mh_fr], oos_yf[ml_fr]]) / 3.0)
        m2y = np.array([d[:4] in ("2020", "2021") for d in days_port])
        froz_diag = {"sh_R_2020_2021": _sh(dv_fr[m2y]), "sh_R_2020_2024": _sh(dv_fr), "ic_2020_2021": _spearman(p_fr_mean[oos_rel][yr[mask_oos] <= 2021], oos_yc[yr[mask_oos] <= 2021]), "ic_2020_2024": _spearman(p_fr_mean[oos_rel], oos_yc)}
        print(f"Frozen 2015-2019 stability (no retrain): 2020-21 sh_R={froz_diag['sh_R_2020_2021']:+.2f} (IC={froz_diag['ic_2020_2021']:+.4f}) | 2020-24 sh_R={froz_diag['sh_R_2020_2024']:+.2f} (IC={froz_diag['ic_2020_2024']:+.4f})")

        # 3-seed dispersion for RF (C(5,3)=10 combinations)
        seed_disp = {}
        if n_s >= 5:
            ic_3, l80_3, l20_3, shp_3 = [], [], [], []
            shs_3: dict[str, list[float]] = {s: [] for s in US_IDX}
            for comb in itertools.combinations(range(n_s), 3):
                pb3 = p_buf_seeds[list(comb)].mean(axis=0)
                rr3 = causal_roll_ranks_oos(pb3, days_str[mask_buf], lookback_days=120)[oos_rel]
                po3 = pb3[oos_rel]
                mh3 = np.isfinite(rr3) & (rr3 >= 0.80)
                ml3 = np.isfinite(rr3) & (rr3 <= 0.20)
                ic_3.append(_spearman(po3, oos_yc))
                l80_3.append(float(oos_yc[mh3].mean() - oos_yc.mean()) if mh3.any() else math.nan)
                l20_3.append(float(oos_yf[ml3].mean() - oos_yf.mean()) if ml3.any() else math.nan)
                dv3 = _dv(days_port, np.concatenate([oos_days[mh3], oos_days[ml3]]), np.concatenate([oos_yc[mh3], oos_yf[ml3]]) / 3.0)
                shp_3.append(_sh(dv3))
                for s in US_IDX:
                    sm = oos_sym == s
                    dvs3 = _dv(days_by_sym[s], np.concatenate([oos_days[sm & mh3], oos_days[sm & ml3]]), np.concatenate([oos_yc[sm & mh3], oos_yf[sm & ml3]]))
                    shs_3[s].append(_sh(dvs3))
            seed_disp = {
                "ic_3seed_range": [float(np.nanmin(ic_3)), float(np.nanmax(ic_3))],
                "lift_q80_3seed_range": [float(np.nanmin(l80_3)), float(np.nanmax(l80_3))],
                "lift_q20_3seed_range": [float(np.nanmin(l20_3)), float(np.nanmax(l20_3))],
                "port_sh_R_3seed_range": [float(np.nanmin(shp_3)), float(np.nanmax(shp_3))],
                "sym_sh_R_3seed_range": {s: [float(np.nanmin(v)), float(np.nanmax(v))] for s, v in shs_3.items()},
            }
            print(
                f"3-seed dispersion (10 triples): IC=[{seed_disp['ic_3seed_range'][0]:+.4f}..{seed_disp['ic_3seed_range'][1]:+.4f}] | "
                f"lift80=[{seed_disp['lift_q80_3seed_range'][0]:+.3f}..{seed_disp['lift_q80_3seed_range'][1]:+.3f}] | "
                f"port_shR=[{seed_disp['port_sh_R_3seed_range'][0]:+.2f}..{seed_disp['port_sh_R_3seed_range'][1]:+.2f}] | "
                + " ".join(f"{s[:6]}=[{v[0]:+.2f}..{v[1]:+.2f}]" for s, v in seed_disp["sym_sh_R_3seed_range"].items())
            )

        # Collect OOS trade rows
        oos_trade_frames.append(
            p_oos_df.select("symbol", "day", "year", "T", "dec_ms", "side_dir", "R", "cost_R", "r_time", "r_fade", "bps_cont", "bps_fade")
            .with_columns(
                pl.lit(mod_name).alias("model"),
                pl.Series("pred", p_oos),
                pl.Series("roll_rank_120d", rr_oos),
                pl.Series("signal", np.where(mh_oos, 1, np.where(ml_oos, -1, 0)).astype(np.int8)),
                pl.Series("trade_r", np.where(mh_oos, oos_yc, np.where(ml_oos, oos_yf, 0.0))),
                pl.Series("trade_bps", np.where(mh_oos, oos_bc, np.where(ml_oos, oos_bf, 0.0))),
            )
        )

        if do_record:
            cfg_rec = {
                "symbols": US_IDX,
                "family": "C_us_open",
                "d_min": 5,
                "h_min": 240,
                "mode": "both_q80_cont_q20_fade",
                "exit": "time",
                "rank_rule": "causal_rolling_120d_prior_oos",
                "walk_forward": "expanding_annual_2020_2024_purged_2019_warmup",
                "target": "clip(r_time,-4,4)",
                "cluster_weight": "5m_inverse_count",
                "feature_set": "ALL-64 (16 ev + 27 tk + 21 t1)",
                "features": ALL64_FEATURES,
                "model": mod_name,
                "hyperparams": cfg_extra,
                "search_space_size": 1,
                "costs": {"tick": 0.001, "commission_per_m": 37.5, "latency_ms": 1000},
            }
            folds_rec = {
                "train_counts_by_fold": fold_train_counts,
                "portfolio": sc_port,
                "by_symbol": sc_syms,
                "sensitivity": sens,
                "frozen_2015_2019": froz_diag,
                "seed_dispersion": seed_disp,
                "gate_passed_any_symbol": any_gate_pass,
            }
            # PLAN §5.3-§5.4: ONLY record baselines inside trial row if gate (single-symbol Sharpe OOS > 2) passed!
            bl_rec = baselines if any_gate_pass else None
            tid = record(
                family="C_us_open",
                config=cfg_rec,
                folds=folds_rec,
                baselines=bl_rec,
                seeds=seeds,
                note=f"First OOS 2020-2024 trial: ALL-64 {mod_name}, zero MDA peek, causal rolling-120d rank. gate_pass={any_gate_pass}",
            )
            print(f">>> RECORDED {tid} in research/trials.jsonl (baselines_recorded={bl_rec is not None})", flush=True)

    trades_out = ROOT / "data" / "derived" / "trial_us_open_oos_trades_2020_2024.parquet"
    pl.concat(oos_trade_frames).write_parquet(trades_out, compression="zstd")
    print(f"\nSaved OOS trades -> {trades_out} in {time.perf_counter()-t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-2015-2019", action="store_true")
    ap.add_argument("--run-oos", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.verify_2015_2019:
        verify_2015_2019()
    elif args.run_oos:
        run_oos(do_record=args.record)
    else:
        ap.error("Specify --verify-2015-2019 or --run-oos [--record]")


if __name__ == "__main__":
    main()
