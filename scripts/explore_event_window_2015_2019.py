#!/usr/bin/env python3
"""
Phase B Exploration (2015-2019 ONLY; zero OOS 2020-2024, zero holdout 2025+, nothing in trials.jsonl):
Event-Window (Họ B + Họ A, 5m bars, H in {60, 240}m) with compact stationary features (~55-61 cols):
  - Separate US_IDX (USA500, USATECH, USA30) and FX (EURUSD, USDJPY) — NO XAUUSD!
  - Exp B1: Feature ablation (CORE, CORE+EVW, CORE+REG, CORE+SWP, ALL)
  - Exp B2: 7 diverse models (RankIC, Ridge_1e4, RF, ExtraTrees, LGB_Huber, LGB_exit3, MLP_RG)
            + ens_eq (NO CatBoost, NO ens_tmw_wf), roll18m_quarterly vs exp_quarterly, Pooled side_trig
  - Exp B3: Separate Long / Short sanity check vs Pooled
  - Realistic non-overlapping trade simulator (1 position/symbol at a time, busy_until = actual fill.exit_ms)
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
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import skip_day  # noqa: E402
from goldenforest.event_window import (  # noqa: E402
    ASSET_GROUPS,
    SWP_PEERS,
    attach_real_tick_labels,
    build_5m_bars,
    build_event_window_dataset,
    feature_groups,
)
from goldenforest.features import months_between  # noqa: E402

EVAL_YEARS = (2017, 2018, 2019)
SEEDS_MAIN = (0, 1, 2)
SEEDS_LS = (0,)
DIVERSE_MEMBERS = ("Ridge_1e4", "RF", "ExtraTrees", "LGB_Huber", "LGB_exit3", "MLP_RG")
DATA_START = datetime.date(2015, 1, 1)
DATA_END = datetime.date(2019, 12, 31)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 30) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _valid_eval_days(asset_group: str) -> list[str]:
    mkt = "index" if asset_group == "US_IDX" else "fx"
    out = []
    d = datetime.date(2017, 1, 1)
    end = datetime.date(2019, 12, 31)
    while d <= end:
        if not skip_day(d, mkt):
            out.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return out


def _daily_series(days_all: list[str], trade_days: np.ndarray, trade_r: np.ndarray) -> np.ndarray:
    if len(trade_r) == 0:
        return np.zeros(len(days_all), dtype=np.float64)
    s = pd.Series(trade_r).groupby(trade_days).sum()
    return np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)


def _sharpe(v: np.ndarray) -> float:
    if len(v) < 20:
        return math.nan
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _p_sign_perm(daily_r: np.ndarray, n_perm: int = 1000, seed: int = 123) -> float:
    nz = daily_r[daily_r != 0.0]
    if len(nz) < 10:
        return 1.0
    obs = float(nz.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    perm_means = (signs @ nz) / float(len(nz))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def _causal_roll_ranks(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    """Strictly causal percentile rank vs predictions from strictly prior `lookback_days` unique NY dates."""
    u_days = np.unique(days)
    order = np.argsort(days, kind="stable")
    rk = np.full(len(preds), np.nan, dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(u_days)}
    buckets: list[list[int]] = [[] for _ in range(len(u_days))]
    for i in order:
        buckets[day_pos[days[i]]].append(int(i))
    for di in range(len(u_days)):
        lo = max(0, di - lookback_days)
        hist = [preds[k] for b in range(lo, di) for k in buckets[b] if np.isfinite(preds[k])]
        if len(hist) < 50:
            continue
        ha = np.asarray(hist, dtype=np.float64)
        for k in buckets[di]:
            if np.isfinite(preds[k]):
                rk[k] = float(np.mean(ha <= preds[k]))
    return rk


def _cluster_weights(close_ms: np.ndarray) -> np.ndarray:
    b = close_ms // 300_000
    _, inv, cnts = np.unique(b, return_inverse=True, return_counts=True)
    return 1.0 / cnts[inv].astype(np.float64)


def _calibrate_shock_mult(asset_group: str, peer_cache: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, float]:
    """Check trigger frequency ONLY (zero labels/returns touched!) to keep rows in ~20k-55k range."""
    candidates = (4.5, 4.0, 3.5, 5.0, 5.5, 6.0, 3.0)
    chosen_m = 4.5
    chosen_df = None
    best_dist = 1e18
    target_mid = 35_000
    for mult in candidates:
        t0 = time.time()
        df = build_event_window_dataset(
            asset_group, DATA_START, DATA_END,
            warmup_months=1, shock_mult=mult, macro_mult=2.0,
            root=ROOT, peer_cache=peer_cache,
        )
        n = df.height
        print(f"  [freq check] {asset_group} shock_mult={mult:.1f} -> {n:,} rows ({time.time() - t0:.1f}s)", flush=True)
        if 20_000 <= n <= 55_000:
            chosen_m, chosen_df = mult, df
            break
        dist = abs(n - target_mid)
        if dist < best_dist:
            best_dist = dist
            chosen_m, chosen_df = mult, df
        if mult == 4.5 and 10_000 <= n <= 80_000:
            # Acceptable without further tuning
            chosen_m, chosen_df = mult, df
            break
    assert chosen_df is not None
    return chosen_df, chosen_m


def _load_or_build_group(asset_group: str, peer_cache: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, float]:
    cache_p = ROOT / "data" / "derived" / f"evw_{asset_group}_2015_2019.parquet"
    if cache_p.exists():
        df = pl.read_parquet(cache_p)
        assert int(df["year"].max()) <= 2019
        assert int(df["close_ms"].max()) < MAX_2019_END_MS
        print(f"Loaded cached {asset_group}: {df.height:,} rows from {cache_p.name}", flush=True)
        return df, -1.0

    df, mult = _calibrate_shock_mult(asset_group, peer_cache)
    print(f"Labeling {asset_group} ({df.height:,} rows, shock_mult={mult}) with real Dukascopy ticks H=(60, 240)...", flush=True)
    t0 = time.time()
    df = attach_real_tick_labels(df, horizons=(60, 240), root=ROOT)
    assert int(df["year"].max()) <= 2019
    assert int(df["close_ms"].max()) < MAX_2019_END_MS
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cache_p)
    print(f"Saved {asset_group} -> {cache_p.name} ({time.time() - t0:.1f}s)", flush=True)
    return df, mult


def _print_diagnostics(asset_group: str, df: pl.DataFrame) -> None:
    print(f"\n--- Diagnostics: {asset_group} ({df.height:,} rows) ---", flush=True)
    by_sym = df.group_by("symbol").agg(
        pl.len().alias("n"),
        pl.col("trig_ms").n_unique().alias("n_trigs"),
    ).sort("symbol")
    by_yr = df.group_by("year").agg(
        pl.len().alias("n"),
        pl.col("trig_ms").n_unique().alias("n_trigs"),
    ).sort("year")
    print("  By symbol:", by_sym.to_dicts(), flush=True)
    print("  By year:  ", by_yr.to_dicts(), flush=True)

    include_tk5 = asset_group == "FX"
    include_asia_swp = asset_group == "FX"
    fg = feature_groups(include_tk5=include_tk5, include_asia_swp=include_asia_swp)
    for gname, cols in fg.items():
        nulls = [float(df[c].null_count()) / max(df.height, 1) for c in cols]
        print(f"  Nulls {gname:4s} ({len(cols):2d} cols): mean={np.mean(nulls)*100:.2f}%, max={np.max(nulls)*100:.2f}%", flush=True)

    for H in (60, 240):
        nd = int(df[f"no_data_H{H}"].sum())
        sub = df.filter((pl.col(f"no_data_H{H}") == 0) & (pl.col("year").is_in(EVAL_YEARS)))
        # Avg cost in R units (round-trip spread + 2*comm) / (sigma_5m * sqrt(H/5))
        R_arr = sub["sigma_5m"].to_numpy() * math.sqrt(H / 5.0)
        cost_R = float(np.mean(sub["cost_5m"].to_numpy() / np.maximum(R_arr, 1e-12)))
        ral = sub[f"r_al_H{H}"].to_numpy()
        rfade = sub[f"r_fade_H{H}"].to_numpy()
        rl = sub[f"r_long_H{H}"].to_numpy()
        rs = sub[f"r_short_H{H}"].to_numpy()
        print(
            f"  H={H:3d}m | no_data={nd} ({nd/max(df.height,1)*100:.2f}%) | avg_cost_R={cost_R:.4f} | "
            f"2017-19 means: B1_follow={np.nanmean(ral):+.4f} B2_fade={np.nanmean(rfade):+.4f} "
            f"B4_long={np.nanmean(rl):+.4f} B4_short={np.nanmean(rs):+.4f}",
            flush=True,
        )


def _fold_cuts(cadence: str) -> list[tuple[int, int, int]]:
    """Return list of (train_start_ms, cut_ms, eval_end_ms) for 2017-2019 (12 quarterly folds)."""
    cuts = []
    for y in EVAL_YEARS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            if cadence == "exp_quarterly":
                tr_start = _utc_ms(2015, 1, 1)
            elif cadence == "roll18m_quarterly":
                tr_start = cut - 548 * 86_400_000  # ~18 months
            else:
                raise ValueError(f"Unknown cadence {cadence}")
            cuts.append((tr_start, cut, end))
    return cuts


def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median impute + train-fitted z-score clipped to [-5, 5]."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med)
    Xe = np.where(np.isfinite(X_ev), X_ev, med)
    mu = Xt.mean(axis=0)
    sd = Xt.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xtz = np.clip((Xt - mu) / sd, -5.0, 5.0)
    Xez = np.clip((Xe - mu) / sd, -5.0, 5.0)
    return Xt, Xe, Xtz, Xez


def _fit_predict_model(
    model_name: str,
    Xt: np.ndarray,
    Xe: np.ndarray,
    Xtz: np.ndarray,
    Xez: np.ndarray,
    y_tr: np.ndarray,
    y_tb_tr: np.ndarray | None,
    w_tr: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_pred, eval_pred)."""
    if model_name == "RankIC":
        ics = np.array([_spearman(Xtz[:, j], y_tr, min_n=50) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        denom = float(np.sum(np.abs(ics)))
        if denom <= 1e-12:
            return np.zeros(len(Xt)), np.zeros(len(Xe))
        return (Xtz @ ics) / denom, (Xez @ ics) / denom

    if model_name == "Ridge_1e4":
        ws = np.sqrt(w_tr)
        Xw = Xtz * ws[:, None]
        yw = y_tr * ws
        p = Xtz.shape[1]
        A = Xw.T @ Xw + 1e4 * np.eye(p)
        b = Xw.T @ yw
        beta = np.linalg.solve(A, b)
        return Xtz @ beta, Xez @ beta

    if model_name == "RF":
        m = RandomForestRegressor(
            n_estimators=120, max_depth=5, min_samples_leaf=80,
            max_features="sqrt", n_jobs=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)

    if model_name == "ExtraTrees":
        m = ExtraTreesRegressor(
            n_estimators=120, max_depth=5, min_samples_leaf=80,
            max_features="sqrt", n_jobs=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)

    if model_name in ("LGB_Huber", "LGB_exit3"):
        tgt = y_tb_tr if (model_name == "LGB_exit3" and y_tb_tr is not None) else y_tr
        ok_t = np.isfinite(tgt)
        m = lgb.LGBMRegressor(
            objective="huber", n_estimators=200, learning_rate=0.03,
            num_leaves=15, max_depth=4, min_child_samples=100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=10.0, n_jobs=-1, verbose=-1,
            random_state=seed,
        )
        m.fit(Xt[ok_t], tgt[ok_t], sample_weight=w_tr[ok_t])
        return m.predict(Xt), m.predict(Xe)

    if model_name == "MLP_RG":
        qt = QuantileTransformer(n_quantiles=min(500, len(Xt)), output_distribution="normal", random_state=seed)
        Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
        Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
        m = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1.0, early_stopping=True,
            n_iter_no_change=8, max_iter=80, batch_size=256, random_state=seed,
        )
        m.fit(Xq_tr, y_tr)
        return m.predict(Xq_tr), m.predict(Xq_ev)

    raise ValueError(f"Unknown model_name={model_name}")


def _sim_nonoverlap(
    rk: np.ndarray,
    syms: np.ndarray,
    cms: np.ndarray,
    days: np.ndarray,
    years: np.ndarray,
    r_al: np.ndarray,
    ex_al: np.ndarray,
    r_fade: np.ndarray | None,
    ex_fade: np.ndarray | None,
    days_all: list[str],
    mode: str,
) -> dict:
    """Realistic 1-position-per-symbol simulator tracking busy_until[sym] = actual fill.exit_ms."""
    order = np.argsort(cms, kind="stable")
    busy: dict[str, int] = {}
    t_r, t_d, t_s, t_y = [], [], [], []
    for i in order:
        p = rk[i]
        if not np.isfinite(p):
            continue
        sym = str(syms[i])
        t = int(cms[i])
        if t < busy.get(sym, -1):
            continue
        if mode == "q90":
            if p >= 0.90 and np.isfinite(r_al[i]) and ex_al[i] > t:
                t_r.append(float(r_al[i])); t_d.append(str(days[i])); t_s.append(sym); t_y.append(int(years[i]))
                busy[sym] = int(ex_al[i])
        elif mode == "q95":
            if p >= 0.95 and np.isfinite(r_al[i]) and ex_al[i] > t:
                t_r.append(float(r_al[i])); t_d.append(str(days[i])); t_s.append(sym); t_y.append(int(years[i]))
                busy[sym] = int(ex_al[i])
        elif mode == "BOTH":
            if p >= 0.95 and np.isfinite(r_al[i]) and ex_al[i] > t:
                t_r.append(float(r_al[i])); t_d.append(str(days[i])); t_s.append(sym); t_y.append(int(years[i]))
                busy[sym] = int(ex_al[i])
            elif p <= 0.05 and r_fade is not None and ex_fade is not None and np.isfinite(r_fade[i]) and ex_fade[i] > t:
                t_r.append(float(r_fade[i])); t_d.append(str(days[i])); t_s.append(sym); t_y.append(int(years[i]))
                busy[sym] = int(ex_fade[i])
        else:
            raise ValueError(mode)
    if not t_r:
        return {"n": 0, "mean_R": math.nan, "sh": math.nan, "p": 1.0, "yr_sh": [math.nan]*3, "sym_sh": {}}
    ra = np.asarray(t_r, dtype=np.float64)
    da = np.asarray(t_d)
    sa = np.asarray(t_s)
    dv = _daily_series(days_all, da, ra)
    yr_sh = []
    for yr in EVAL_YEARS:
        idx_d = [k for k, d_str in enumerate(days_all) if d_str.startswith(f"{yr}-")]
        yr_sh.append(_sharpe(dv[idx_d]))
    sym_sh = {}
    for s in np.unique(syms):
        m = sa == str(s)
        if m.sum() >= 10:
            sym_sh[str(s)] = _sharpe(_daily_series(days_all, da[m], ra[m]))
        else:
            sym_sh[str(s)] = math.nan
    return {
        "n": len(ra),
        "mean_R": float(ra.mean()),
        "sh": _sharpe(dv),
        "p": _p_sign_perm(dv, n_perm=1000, seed=123),
        "yr_sh": yr_sh,
        "sym_sh": sym_sh,
    }


def _eval_preds(
    preds: np.ndarray,
    gaps: list[float],
    meta: dict,
    days_all: list[str],
    *,
    label_prefix: str,
    do_both: bool,
) -> dict:
    y = meta["y"]
    days = meta["days"]
    years = meta["years"]
    syms = meta["syms"]
    cms = meta["cms"]
    ex_al = meta["ex_al"]
    r_fade = meta["r_fade"]
    ex_fade = meta["ex_fade"]
    ok = np.isfinite(preds) & np.isfinite(y)
    ic = _spearman(preds[ok], y[ok])
    yr_ic = [_spearman(preds[ok & (years == yr)], y[ok & (years == yr)]) for yr in EVAL_YEARS]
    gap = float(np.nanmean(gaps)) if gaps else math.nan

    rk = _causal_roll_ranks(preds, days, lookback_days=120)
    ok_rk = ok & np.isfinite(rk)
    base_R = float(np.mean(y[ok_rk])) if ok_rk.any() else math.nan
    m90 = ok_rk & (rk >= 0.90)
    m95 = ok_rk & (rk >= 0.95)
    r90 = float(np.mean(y[m90])) if m90.any() else math.nan
    r95 = float(np.mean(y[m95])) if m95.any() else math.nan
    l90 = r90 - base_R if np.isfinite(r90) and np.isfinite(base_R) else math.nan
    l95 = r95 - base_R if np.isfinite(r95) and np.isfinite(base_R) else math.nan

    no90 = _sim_nonoverlap(rk, syms, cms, days, years, y, ex_al, None, None, days_all, "q90")
    no95 = _sim_nonoverlap(rk, syms, cms, days, years, y, ex_al, None, None, days_all, "q95")
    nob = _sim_nonoverlap(rk, syms, cms, days, years, y, ex_al, r_fade, ex_fade, days_all, "BOTH") if do_both else {"n": 0, "mean_R": math.nan, "sh": math.nan, "p": math.nan, "yr_sh": [math.nan]*3, "sym_sh": {}}

    return {
        "tag": label_prefix,
        "ic": ic,
        "ic_17": yr_ic[0], "ic_18": yr_ic[1], "ic_19": yr_ic[2],
        "gap": gap,
        "base_R": base_R,
        "raw_l90": l90, "raw_R90": r90,
        "raw_l95": l95, "raw_R95": r95,
        "no90_n": no90["n"], "no90_R": no90["mean_R"], "no90_sh": no90["sh"], "no90_p": no90["p"],
        "no95_n": no95["n"], "no95_R": no95["mean_R"], "no95_sh": no95["sh"], "no95_p": no95["p"],
        "no95_yr": no95["yr_sh"], "no95_sym": no95["sym_sh"],
        "nob_n": nob["n"], "nob_R": nob["mean_R"], "nob_sh": nob["sh"], "nob_p": nob["p"],
        "nob_yr": nob["yr_sh"], "nob_sym": nob["sym_sh"],
    }


def _run_block(
    df: pl.DataFrame,
    asset_group: str,
    H: int,
    direction: str,
    cadence: str,
    feat_cols: list[str],
    models: tuple[str, ...],
    seeds: tuple[int, ...],
    days_all: list[str],
    *,
    exp_name: str,
    feat_set_name: str,
    build_ens: bool = False,
) -> list[dict]:
    """Run purged walk-forward 2017-2019 (12 quarterly folds) for one block."""
    t_blk = time.time()
    sub = df.filter(pl.col(f"no_data_H{H}") == 0).sort("close_ms", "symbol")
    X_all = sub.select(feat_cols).to_numpy().astype(np.float64)
    cms = sub["close_ms"].to_numpy().astype(np.int64)
    days = sub["ny_date"].cast(pl.String).to_numpy()
    years = sub["year"].to_numpy().astype(np.int32)
    syms = sub["symbol"].to_numpy()

    if direction == "Pooled":
        y = sub[f"r_al_H{H}"].to_numpy().astype(np.float64)
        ex = sub[f"exit_ms_al_H{H}"].to_numpy().astype(np.int64)
        y_tb = sub[f"exit3_al_H{H}"].to_numpy().astype(np.float64)
        r_fade = sub[f"r_fade_H{H}"].to_numpy().astype(np.float64)
        ex_fade = sub[f"exit_ms_fade_H{H}"].to_numpy().astype(np.int64)
        do_both = True
    elif direction == "Long":
        y = sub[f"r_long_H{H}"].to_numpy().astype(np.float64)
        ex = sub[f"exit_ms_long_H{H}"].to_numpy().astype(np.int64)
        y_tb = sub[f"exit3_long_H{H}"].to_numpy().astype(np.float64)
        r_fade, ex_fade, do_both = None, None, False
    elif direction == "Short":
        y = sub[f"r_short_H{H}"].to_numpy().astype(np.float64)
        ex = sub[f"exit_ms_short_H{H}"].to_numpy().astype(np.int64)
        y_tb = sub[f"exit3_short_H{H}"].to_numpy().astype(np.float64)
        r_fade, ex_fade, do_both = None, None, False
    else:
        raise ValueError(direction)

    eval_mask = np.isin(years, EVAL_YEARS)
    eval_idx = np.flatnonzero(eval_mask)
    eval_pos = np.full(len(y), -1, dtype=np.int64)
    eval_pos[eval_idx] = np.arange(len(eval_idx))

    meta = {
        "y": y[eval_idx], "days": days[eval_idx], "years": years[eval_idx],
        "syms": syms[eval_idx], "cms": cms[eval_idx], "ex_al": ex[eval_idx],
        "r_fade": r_fade[eval_idx] if r_fade is not None else None,
        "ex_fade": ex_fade[eval_idx] if ex_fade is not None else None,
    }

    cuts = _fold_cuts(cadence)
    preds_map: dict[str, np.ndarray] = {m: np.full(len(eval_idx), np.nan) for m in models}
    z_preds_map: dict[str, np.ndarray] = {m: np.full(len(eval_idx), np.nan) for m in models}
    gaps_map: dict[str, list[float]] = {m: [] for m in models}

    for tr_start, cut, end in cuts:
        tr_m = (cms >= tr_start) & (ex > 0) & (ex < cut) & np.isfinite(y)
        ev_m = (cms >= cut) & (cms < end) & eval_mask
        if tr_m.sum() < 200 or ev_m.sum() == 0:
            continue
        Xt, Xe, Xtz, Xez = _prep_xy(X_all[tr_m], X_all[ev_m])
        y_tr = y[tr_m]
        y_tb_tr = y_tb[tr_m]
        w_tr = _cluster_weights(cms[tr_m])
        ev_p = eval_pos[ev_m]

        for mname in models:
            m_seeds = (0,) if mname in ("RankIC", "Ridge_1e4") else seeds
            tp_acc = np.zeros(len(y_tr), dtype=np.float64)
            ep_acc = np.zeros(len(ev_p), dtype=np.float64)
            for sd in m_seeds:
                tp, ep = _fit_predict_model(mname, Xt, Xe, Xtz, Xez, y_tr, y_tb_tr, w_tr, sd)
                tp_acc += tp
                ep_acc += ep
            tp_acc /= float(len(m_seeds))
            ep_acc /= float(len(m_seeds))
            preds_map[mname][ev_p] = ep_acc
            # Causal fold-level standardization using ONLY train pred std/mean
            mu_p = float(np.nanmean(tp_acc))
            sd_p = float(np.nanstd(tp_acc))
            z_preds_map[mname][ev_p] = (ep_acc - mu_p) / sd_p if sd_p > 1e-12 else 0.0
            ic_tr = _spearman(tp_acc, y_tb_tr if mname == "LGB_exit3" else y_tr)
            ic_ev = _spearman(ep_acc, y[ev_m])
            if np.isfinite(ic_tr) and np.isfinite(ic_ev):
                gaps_map[mname].append(ic_tr - ic_ev)

    rows = []
    for mname in models:
        r = _eval_preds(preds_map[mname], gaps_map[mname], meta, days_all, label_prefix=mname, do_both=do_both)
        r.update({
            "exp": exp_name, "group": asset_group, "H": H, "dir": direction,
            "cadence": cadence, "feat_set": feat_set_name, "n_feat": len(feat_cols), "model": mname,
        })
        rows.append(r)

    if build_ens:
        mems = [m for m in DIVERSE_MEMBERS if m in z_preds_map]
        if len(mems) >= 3:
            mat = np.vstack([z_preds_map[m] for m in mems])
            ens_p = np.nanmean(mat, axis=0)
            r = _eval_preds(ens_p, [], meta, days_all, label_prefix="ens_eq", do_both=do_both)
            r.update({
                "exp": exp_name, "group": asset_group, "H": H, "dir": direction,
                "cadence": cadence, "feat_set": feat_set_name, "n_feat": len(feat_cols), "model": "ens_eq",
            })
            rows.append(r)

    print(
        f"  [{exp_name}] {asset_group:6s} H={H:3d} {direction:6s} {cadence:17s} {feat_set_name:9s} "
        f"({len(feat_cols):2d}f) done in {time.time() - t_blk:.1f}s",
        flush=True,
    )
    for r in rows:
        yrs = f"[{r['ic_17']:+.3f},{r['ic_18']:+.3f},{r['ic_19']:+.3f}]"
        bstr = f" | BOTH: n={r['nob_n']:4d} R={r['nob_R']:+.3f} sh={r['nob_sh']:+.2f} p={r['nob_p']:.3f}" if do_both else ""
        print(
            f"    {r['model']:11s} | IC={r['ic']:+.4f} {yrs} gap={r['gap']:+.3f} | "
            f"raw95 l={r['raw_l95']:+.3f} R={r['raw_R95']:+.3f} | "
            f"NO95: n={r['no95_n']:3d} R={r['no95_R']:+.3f} sh={r['no95_sh']:+.2f} p={r['no95_p']:.3f}{bstr}",
            flush=True,
        )
    return rows


def main() -> None:
    t0 = time.time()
    print("=== PHASE B: EVENT-WINDOW (2015-2019 ONLY, NO OOS/HOLDOUT/TRIALS) ===", flush=True)
    peer_cache: dict[str, pl.DataFrame] = {}
    all_months = months_between(datetime.date(2014, 12, 1), DATA_END)

    # Check if either cache is missing before loading peers
    need_build = any(
        not (ROOT / "data" / "derived" / f"evw_{g}_2015_2019.parquet").exists()
        for g in ("US_IDX", "FX")
    )
    if need_build:
        print(f"Preloading {len(SWP_PEERS)} 5m peer series for 2014-12..2019-12...", flush=True)
        tp = time.time()
        for sym in SWP_PEERS:
            peer_cache[sym] = build_5m_bars(sym, all_months, root=ROOT)
        print(f"Peers loaded in {time.time() - tp:.1f}s", flush=True)

    datasets: dict[str, pl.DataFrame] = {}
    shock_mults: dict[str, float] = {}
    for grp in ("US_IDX", "FX"):
        raw_df, shock_mults[grp] = _load_or_build_group(grp, peer_cache)
        # Clean 15m hot-window decision stride including the 5m post-shock bar: {5, 15, 30, ..., 240}m
        df = raw_df.filter(
            (pl.col("evw_mins_since_trig") == 5) | ((pl.col("evw_mins_since_trig").cast(pl.Int32) % 15) == 0)
        )
        print(f"Strided {grp}: {raw_df.height:,} -> {df.height:,} rows ({{5,15,30,...,240}}m)", flush=True)
        datasets[grp] = df
        _print_diagnostics(grp, datasets[grp])
    peer_cache.clear()
    gc.collect()

    all_rows: list[dict] = []
    for grp in ("US_IDX", "FX"):
        df = datasets[grp]
        include_tk5 = grp == "FX"
        include_asia_swp = grp == "FX"
        fg = feature_groups(include_tk5=include_tk5, include_asia_swp=include_asia_swp)
        days_all = _valid_eval_days(grp)

        ablation_sets = [
            ("CORE", fg["CORE"]),
            ("CORE+EVW", fg["CORE"] + fg["EVW"]),
            ("CORE+REG", fg["CORE"] + fg["REG"]),
            ("CORE+SWP", fg["CORE"] + fg["SWP"]),
            ("ALL", fg["CORE"] + fg["EVW"] + fg["REG"] + fg["SWP"]),
        ]
        all_cols = fg["CORE"] + fg["EVW"] + fg["REG"] + fg["SWP"]

        print(f"\n{'='*110}\nEXP B1: FEATURE ABLATION — {grp} (roll18m_quarterly, Pooled, 2017-2019)\n{'='*110}", flush=True)
        for H in (60, 240):
            for sname, fcols in ablation_sets:
                all_rows.extend(_run_block(
                    df, grp, H, "Pooled", "roll18m_quarterly", fcols,
                    ("Ridge_1e4", "LGB_Huber"), (0,), days_all,
                    exp_name="B1_ablation", feat_set_name=sname, build_ens=False,
                ))

        print(f"\n{'='*110}\nEXP B2: DIVERSE MODELS & CADENCE — {grp} (ALL {len(all_cols)}f, Pooled, 3 seeds)\n{'='*110}", flush=True)
        main_models = ("RankIC", "Ridge_1e4", "RF", "ExtraTrees", "LGB_Huber", "LGB_exit3", "MLP_RG")
        for H in (60, 240):
            for cad in ("roll18m_quarterly", "exp_quarterly"):
                all_rows.extend(_run_block(
                    df, grp, H, "Pooled", cad, all_cols,
                    main_models, SEEDS_MAIN, days_all,
                    exp_name="B2_models", feat_set_name="ALL", build_ens=True,
                ))

        print(f"\n{'='*110}\nEXP B3: SEPARATE LONG / SHORT CHECK — {grp} (ALL {len(all_cols)}f, roll18m_quarterly)\n{'='*110}", flush=True)
        for H in (60, 240):
            for direction in ("Long", "Short"):
                all_rows.extend(_run_block(
                    df, grp, H, direction, "roll18m_quarterly", all_cols,
                    DIVERSE_MEMBERS, SEEDS_LS, days_all,
                    exp_name="B3_long_short", feat_set_name="ALL", build_ens=True,
                ))

    # Flatten nested dicts for CSV
    flat_rows = []
    for r in all_rows:
        rr = dict(r)
        no95_yr = rr.pop("no95_yr")
        no95_sym = rr.pop("no95_sym")
        nob_yr = rr.pop("nob_yr")
        nob_sym = rr.pop("nob_sym")
        rr["no95_yr_sh"] = str([round(x, 3) if np.isfinite(x) else None for x in no95_yr])
        rr["no95_sym_sh"] = str({k: (round(v, 3) if np.isfinite(v) else None) for k, v in no95_sym.items()})
        rr["nob_yr_sh"] = str([round(x, 3) if np.isfinite(x) else None for x in nob_yr])
        rr["nob_sym_sh"] = str({k: (round(v, 3) if np.isfinite(v) else None) for k, v in nob_sym.items()})
        flat_rows.append(rr)

    out_csv = ROOT / "data" / "derived" / "explore_event_window_2015_2019.csv"
    res_df = pd.DataFrame(flat_rows)
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(flat_rows)} rows -> {out_csv} in {time.time() - t0:.1f}s", flush=True)

    for metric, label in (("ic", "TOP 10 BY OOF IC"), ("no95_sh", "TOP 10 BY NO95 SHARPE"), ("nob_sh", "TOP 10 BY BOTH SHARPE")):
        print(f"\n{'='*110}\n{label}\n{'='*110}", flush=True)
        sub_s = res_df[res_df[metric].notna()].sort_values(metric, ascending=False).head(10)
        for _, r in sub_s.iterrows():
            print(
                f"  {r['exp']:13s} | {r['group']:6s} H={int(r['H']):3d} {r['dir']:6s} {r['cadence']:17s} "
                f"{r['feat_set']:9s} {r['model']:11s} | IC={r['ic']:+.4f} [{r['ic_17']:+.3f},{r['ic_18']:+.3f},{r['ic_19']:+.3f}] gap={r['gap']:+.3f} | "
                f"NO95: n={int(r['no95_n']):3d} R={r['no95_R']:+.3f} sh={r['no95_sh']:+.2f} p={r['no95_p']:.3f} yr={r['no95_yr_sh']} sym={r['no95_sym_sh']} | "
                f"BOTH: n={int(r['nob_n']):3d} R={r['nob_R']:+.3f} sh={r['nob_sh']:+.2f} p={r['nob_p']:.3f} yr={r['nob_yr_sh']} sym={r['nob_sym_sh']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
