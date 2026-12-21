#!/usr/bin/env python3
"""
Phase A Benchmark (2015-2019 ONLY; zero OOS 2020-2024, zero holdout 2025+, nothing in trials.jsonl):
Canopy-style comparison of:
  - Exp 1: Sampling & retrain cadence (`exp_annual`, `exp_quarterly`, `roll18m_quarterly`, `roll12m_monthly`)
  - Exp 2: 9 model families / targets (`RankIC`, `Ridge_1e4`, `ENet`, `RF`, `ExtraTrees`,
           `LGB_Huber`, `LGB_exit3`, `CatBoost` [or HistGB fallback], `MLP_RG`)
           + 2 ensembles (`ens_eq`, `ens_tmw_wf`)
           evaluated separately for `Long`, `Short`, and `Pooled side_dir`
  - Exp 3: Breakdown by event family (`A_all`, `B_shock`, `C_us_open`) x asset group (`US_IDX`, `FX`, `XAUUSD`)

Primary metrics (Canopy discipline — signal quality before Sharpe):
  Spearman OOF IC, yearly IC, overfit_gap, causal rolling-120d `lift_q90`, `lift_q95`,
  `mean_R_q90`, `mean_R_q95` (actual net R on real Dukascopy ticks), and reference daily Sharpe.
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
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

try:
    from catboost import CatBoostRegressor

    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, skip_day  # noqa: E402
from goldenforest.events import commission_per_m  # noqa: E402
from goldenforest.features import feature_columns  # noqa: E402
from goldenforest.fill import Costs, Order, flat_by, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms  # noqa: E402

US_IDX = {"USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"}
FX_SYMS = {"EURUSD", "USDJPY"}
PARTIAL_PREFIXES = (
    "xm_spy_", "xm_qqq_", "xm_iwm_", "xm_tlt_", "xm_btc_", "xm_ust_", "xm_rut_",
    "xm2_", "tk_ofi_", "tk_size_", "tk_microprice_",
)
RAW_MACRO_LEVELS = {
    "dy_vix_lvl", "dy_vxn_lvl", "dy_y10_lvl", "dy_y2_lvl", "dy_y3m_lvl",
    "dy_putcall_total", "dy_putcall_eq",
}
SEEDS = (0, 1, 2)
DIVERSE_MEMBERS = ("Ridge_1e4", "RF", "ExtraTrees", "LGB_Huber", "LGB_exit3", "CatBoost", "MLP_RG")
EVAL_START_YR = 2017
EVAL_YEARS = (2017, 2018, 2019)


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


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


def _valid_eval_days() -> list[str]:
    out = []
    d = datetime.date(2017, 1, 1)
    end = datetime.date(2019, 12, 31)
    while d <= end:
        if not skip_day(d, "fx"):
            out.append(d.isoformat())
        d += datetime.timedelta(days=1)
    return out


def _causal_roll_ranks(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    """Strictly causal percentile rank vs predictions from strictly prior `lookback_days` unique days."""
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
        if len(hist) < 30:
            continue
        ha = np.asarray(hist, dtype=np.float64)
        for k in buckets[di]:
            if np.isfinite(preds[k]):
                rk[k] = float(np.mean(ha <= preds[k]))
    return rk


def _build_or_load_dataset() -> pl.DataFrame:
    """Load features_v2 + tick_pnl (deduplicated per (symbol, T)) + exact real-tick exit3/tb labels."""
    keys = ["symbol", "family", "event_name", "T", "dec_ms"]
    v2 = pl.read_parquet(ROOT / "data" / "derived" / "features_v2_2015_2019.parquet")
    tp = pl.read_parquet(ROOT / "data" / "derived" / "tick_pnl_2015_2019.parquet")
    assert int(v2["year"].max()) <= 2019

    # Join and deduplicate simultaneous (symbol, T) with priority A_* (0) > C_us_open (1) > B_shock (2)
    j = (
        v2.join(tp, on=keys, how="inner")
        .with_columns(
            pl.when(pl.col("family").str.starts_with("A_"))
            .then(0)
            .when(pl.col("family") == "C_us_open")
            .then(1)
            .otherwise(2)
            .alias("_prio")
        )
        .sort("symbol", "T", "_prio", "family", "event_name")
        .unique(subset=["symbol", "T"], keep="first", maintain_order=True)
        .drop("_prio")
        .sort("dec_ms", "symbol")
    )
    assert int(j["year"].max()) <= 2019

    # Exact independent Long / Short time-exit returns
    j = j.with_columns(
        pl.when(pl.col("side_dir") > 0).then(pl.col("tk_time_cont_R")).otherwise(pl.col("tk_time_fade_R")).alias("r_long_time"),
        pl.when(pl.col("side_dir") > 0).then(pl.col("tk_time_fade_R")).otherwise(pl.col("tk_time_cont_R")).alias("r_short_time"),
    )

    cache_p = ROOT / "data" / "derived" / "tick_exit3_2015_2019.parquet"
    if cache_p.exists():
        tb = pl.read_parquet(cache_p)
        print(f"Loaded cached exit3 labels: {tb.height:,} rows from {cache_p.name}", flush=True)
    else:
        t0 = time.perf_counter()
        print(f"Building real-tick exit3 (TP=+1.5R, SL=-1.0R, H=60m) labels for {j.height:,} deduplicated events...", flush=True)
        end_ms = exploration_end_ms()
        need = j.select("symbol", "family", "event_name", "T", "dec_ms", "mid_dec", "tick_R", "h_min").with_columns(
            pl.from_epoch("dec_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.strftime("%Y-%m").alias("_mo")
        )
        out_rows = []
        n_nodata = 0
        for sym in sorted(need["symbol"].unique().to_list()):
            comm = commission_per_m(sym)
            tick_inc = 0.00001 if sym == "EURUSD" else 0.001
            costs = Costs(tick=tick_inc, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
            s_sub = need.filter(pl.col("symbol") == sym)
            for mo in sorted(s_sub["_mo"].unique().to_list()):
                f = ROOT / "data" / "dukascopy" / sym / f"{mo}.parquet"
                if not f.exists():
                    continue
                df_m = (
                    pl.read_parquet(f)
                    .filter(pl.col("ts_ms") < end_ms)
                    .with_row_index("_i")
                    .sort("ts_ms", "_i", maintain_order=True)
                    .drop("_i")
                )
                ts = df_m["ts_ms"].to_numpy().astype(np.int64)
                bid = df_m["bid"].to_numpy().astype(np.float64)
                ask = df_m["ask"].to_numpy().astype(np.float64)

                for r in s_sub.filter(pl.col("_mo") == mo).iter_rows(named=True):
                    dec = int(r["dec_ms"])
                    h_m = int(r["h_min"])
                    ex_ms = flat_by(dec, h_m)
                    mD = float(r["mid_dec"])
                    R = float(r["tick_R"])
                    fl = simulate(ts, bid, ask, Order(side=1, decision_ms=dec, exit_ms=ex_ms, tp=mD * (1.0 + 1.5 * R), sl=mD * (1.0 - R)), costs)
                    fs = simulate(ts, bid, ask, Order(side=-1, decision_ms=dec, exit_ms=ex_ms, tp=mD * (1.0 - 1.5 * R), sl=mD * (1.0 + R)), costs)
                    if not (fl.filled and fs.filled):
                        n_nodata += 1
                        continue
                    el = 1 if fl.reason == "tp" else (-1 if fl.reason == "sl" else 0)
                    es = 1 if fs.reason == "tp" else (-1 if fs.reason == "sl" else 0)
                    out_rows.append((r["symbol"], r["family"], r["event_name"], int(r["T"]), dec, ex_ms, fl.net / R, el, fs.net / R, es))
        tb = pl.DataFrame(
            out_rows,
            schema=["symbol", "family", "event_name", "T", "dec_ms", "ex_ms_exact", "r_long_tb", "exit3_long", "r_short_tb", "exit3_short"],
            orient="row",
        )
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        tb.write_parquet(cache_p, compression="zstd")
        nd_pct = 100.0 * n_nodata / max(j.height, 1)
        print(f"Built exit3 labels: {tb.height:,} rows, no_data={n_nodata} ({nd_pct:.2f}%) in {time.perf_counter()-t0:.1f}s", flush=True)
        assert nd_pct < 1.0, f"unexpectedly high no_data: {nd_pct:.2f}%"

    full = j.join(tb, on=keys, how="inner").sort("dec_ms", "symbol")
    # Explicit asset & family indicators
    full = full.with_columns(
        pl.col("symbol").is_in(list(US_IDX)).cast(pl.Float32).alias("ind_is_us_idx"),
        pl.col("symbol").is_in(list(FX_SYMS)).cast(pl.Float32).alias("ind_is_fx"),
        (pl.col("symbol") == "XAUUSD").cast(pl.Float32).alias("ind_is_xau"),
        pl.col("family").str.starts_with("A_").cast(pl.Float32).alias("ind_is_fam_A"),
        (pl.col("family") == "B_shock").cast(pl.Float32).alias("ind_is_fam_B"),
        (pl.col("family") == "C_us_open").cast(pl.Float32).alias("ind_is_fam_C"),
        pl.when(pl.col("family").str.starts_with("A_"))
        .then(pl.lit("A_all"))
        .when(pl.col("family") == "B_shock")
        .then(pl.lit("B_shock"))
        .otherwise(pl.lit("C_us_open"))
        .alias("fam_grp"),
        pl.when(pl.col("symbol").is_in(list(US_IDX)))
        .then(pl.lit("US_IDX"))
        .when(pl.col("symbol").is_in(list(FX_SYMS)))
        .then(pl.lit("FX"))
        .otherwise(pl.lit("XAUUSD"))
        .alias("asset_grp"),
    )
    return full


def _select_stationary_features(df: pl.DataFrame) -> list[str]:
    f_all = feature_columns(df)
    leak_prefixes = ("tick_", "tk_time_", "tk_tp", "r_long_", "r_short_", "exit3_", "ex_ms_", "y_")
    leak_exact = {"fam_grp", "asset_grp", "r_time", "r_fade", "side_dir", "side_init", "year", "day", "T", "dec_ms", "d_min", "h_min"}
    keep = []
    for c in f_all:
        if c in leak_exact or c.startswith(leak_prefixes):
            continue
        if c.startswith(PARTIAL_PREFIXES) or c in RAW_MACRO_LEVELS or c.startswith("ind_"):
            continue
        if df.schema[c] not in (pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.Int8, pl.UInt8):
            continue
        if df[c].is_not_null().sum() >= int(0.50 * df.height):
            keep.append(c)
    inds = ["ind_is_us_idx", "ind_is_fx", "ind_is_xau", "ind_is_fam_A", "ind_is_fam_B", "ind_is_fam_C"]
    out = list(dict.fromkeys(keep + inds))
    # Hard anti-leak assertion
    assert not any(c.startswith(("r_long", "r_short", "exit3_", "tk_time", "tk_tp", "tick_R", "tick_cost", "y_")) for c in out)
    return out


def _make_folds(regime: str) -> list[tuple[str, int | None, int, int]]:
    """
    Returns list of (fold_label, train_start_ms_or_None_for_expanding, train_cut_ms, val_end_ms)
    covering strictly 2017-01-01 .. 2019-12-31.
    """
    folds = []
    if regime == "exp_annual":
        for y in (2017, 2018, 2019):
            folds.append((f"{y}", None, _utc_ms(y, 1, 1), _utc_ms(y + 1, 1, 1)))
    elif regime in ("exp_quarterly", "roll18m_quarterly"):
        for y in (2017, 2018, 2019):
            for q in range(4):
                m0 = q * 3 + 1
                cut = _utc_ms(y, m0, 1)
                ny, nm = (y + 1, 1) if m0 + 3 > 12 else (y, m0 + 3)
                t0 = None if regime == "exp_quarterly" else (cut - 548 * 86_400_000)
                folds.append((f"{y}Q{q+1}", t0, cut, _utc_ms(ny, nm, 1)))
    elif regime in ("roll12m_monthly", "exp_monthly"):
        for y in (2017, 2018, 2019):
            for m in range(1, 13):
                cut = _utc_ms(y, m, 1)
                ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
                t0 = None if regime == "exp_monthly" else (cut - 365 * 86_400_000)
                folds.append((f"{y}-{m:02d}", t0, cut, _utc_ms(ny, nm, 1)))
    else:
        raise ValueError(regime)
    return folds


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
        if ok.sum() < max(50, int(0.15 * len(c))):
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
    out = np.empty((X.shape[0], len(idx)), dtype=np.float32)
    for k, j in enumerate(idx):
        col = X[:, j]
        x = np.clip(np.where(np.isfinite(col), col, med[j]), lo[j], hi[j])
        out[:, k] = ((x - mu[j]) / sd[j]).astype(np.float32)
    return out


def _fit_model_seeds(
    model_name: str,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: np.ndarray,
    *,
    ytr_exit3: np.ndarray | None = None,
    ytr_tb: np.ndarray | None = None,
    seeds: tuple[int, ...] = SEEDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (ptr_seeds, pva_seeds) each shaped (n_seeds_used, n_rows)."""
    yc = np.clip(ytr, -4.0, 4.0).astype(np.float64)

    if model_name == "RankIC":
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st).astype(np.float64), _prep_app(Xva, st).astype(np.float64)
        signs = np.zeros(Xs.shape[1], dtype=np.float64)
        for k in range(Xs.shape[1]):
            ic = _spearman(Xs[:, k], yc, min_n=80)
            if np.isfinite(ic) and abs(ic) > 0.0:
                signs[k] = 1.0 if ic > 0 else -1.0
        den = max(float(np.sum(np.abs(signs))), 1.0)
        return ((Xs @ signs) / den)[None, :], ((Xv @ signs) / den)[None, :]

    if model_name == "Ridge_1e4":
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st).astype(np.float64), _prep_app(Xva, st).astype(np.float64)
        ym = float(np.dot(wtr, yc) / wtr.sum())
        sw = np.sqrt(wtr)
        Xw, yw = Xs * sw[:, None], (yc - ym) * sw
        A = Xw.T @ Xw
        A[np.diag_indices(Xs.shape[1])] += 1e4
        coef = np.linalg.solve(A, Xw.T @ yw)
        return (Xs @ coef + ym)[None, :], (Xv @ coef + ym)[None, :]

    if model_name == "ENet":
        st = _prep_fit(Xtr)
        Xs, Xv = _prep_app(Xtr, st).astype(np.float64), _prep_app(Xva, st).astype(np.float64)
        m = ElasticNet(alpha=0.05, l1_ratio=0.3, max_iter=1500, random_state=0)
        m.fit(Xs, yc, sample_weight=wtr)
        return m.predict(Xs)[None, :], m.predict(Xv)[None, :]

    if model_name in ("RF", "ExtraTrees"):
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(Xtr), Xtr, med)
        Vi = np.where(np.isfinite(Xva), Xva, med)
        ptrs, pvas = [], []
        for s in seeds:
            if model_name == "RF":
                m = RandomForestRegressor(n_estimators=150, max_depth=4, min_samples_leaf=40, max_features="sqrt", random_state=s, n_jobs=1)
            else:
                m = ExtraTreesRegressor(n_estimators=150, max_depth=5, min_samples_leaf=40, max_features="sqrt", random_state=s, n_jobs=1)
            m.fit(Xi, yc, sample_weight=wtr)
            ptrs.append(m.predict(Xi))
            pvas.append(m.predict(Vi))
        return np.asarray(ptrs), np.asarray(pvas)

    if model_name == "LGB_Huber":
        ptrs, pvas = [], []
        for s in seeds:
            m = lgb.LGBMRegressor(
                objective="huber",
                n_estimators=150,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=15,
                min_child_samples=60,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=2.0,
                reg_lambda=30.0,
                random_state=s,
                n_jobs=4,
                verbosity=-1,
            )
            m.fit(Xtr, yc, sample_weight=wtr)
            ptrs.append(m.predict(Xtr))
            pvas.append(m.predict(Xva))
        return np.asarray(ptrs), np.asarray(pvas)

    if model_name == "LGB_exit3":
        assert ytr_exit3 is not None and ytr_tb is not None
        # Map {-1, 0, +1} -> {0, 1, 2}
        y_cls = (ytr_exit3 + 1).astype(np.int32)
        c_means = np.zeros(3, dtype=np.float64)
        for ci in range(3):
            mk = y_cls == ci
            c_means[ci] = float(np.mean(np.clip(ytr_tb[mk], -4.0, 4.0))) if mk.any() else 0.0
        ptrs, pvas = [], []
        for s in seeds:
            m = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=150,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=15,
                min_child_samples=60,
                subsample=0.7,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=2.0,
                reg_lambda=30.0,
                random_state=s,
                n_jobs=4,
                verbosity=-1,
            )
            m.fit(Xtr, y_cls, sample_weight=wtr)
            ptrs.append(m.predict_proba(Xtr) @ c_means)
            pvas.append(m.predict_proba(Xva) @ c_means)
        return np.asarray(ptrs), np.asarray(pvas)

    if model_name == "CatBoost":
        ptrs, pvas = [], []
        for s in seeds:
            if HAS_CATBOOST:
                m = CatBoostRegressor(
                    loss_function="RMSE",
                    depth=4,
                    l2_leaf_reg=15.0,
                    iterations=250,
                    learning_rate=0.03,
                    random_seed=s,
                    thread_count=4,
                    verbose=0,
                )
                m.fit(Xtr, yc, sample_weight=wtr)
            else:
                m = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=150,
                    learning_rate=0.03,
                    max_depth=4,
                    min_samples_leaf=60,
                    l2_regularization=30.0,
                    random_state=s,
                )
                m.fit(Xtr, yc, sample_weight=wtr)
            ptrs.append(m.predict(Xtr))
            pvas.append(m.predict(Xva))
        return np.asarray(ptrs), np.asarray(pvas)

    if model_name == "MLP_RG":
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(Xtr), Xtr, med)
        Vi = np.where(np.isfinite(Xva), Xva, med)
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(300, max(50, len(Xi) // 5)), subsample=10000, random_state=0)
        Xq = np.clip(qt.fit_transform(Xi), -4.0, 4.0)
        Vq = np.clip(qt.transform(Vi), -4.0, 4.0)
        ptrs, pvas = [], []
        for s in seeds:
            m = MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1.0,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=10,
                max_iter=150,
                batch_size=256,
                random_state=s,
            )
            m.fit(Xq, yc)
            ptrs.append(m.predict(Xq))
            pvas.append(m.predict(Vq))
        return np.asarray(ptrs), np.asarray(pvas)

    raise ValueError(model_name)


def _eval_preds(
    exp: str,
    side: str,
    regime: str,
    model: str,
    pred_va: np.ndarray,
    y_va: np.ndarray,
    y_tb_va: np.ndarray | None,
    days_va: np.ndarray,
    yrs_va: np.ndarray,
    days_all: list[str],
    ic_tr_mean: float,
    seed_ic_range: str = "",
) -> dict:
    ic_all = _spearman(pred_va, y_va, min_n=50)
    ic_yrs = [_spearman(pred_va[yrs_va == y], y_va[yrs_va == y], min_n=30) for y in EVAL_YEARS]
    rr = _causal_roll_ranks(pred_va, days_va, lookback_days=120)
    ok = np.isfinite(rr)
    m90 = ok & (rr >= 0.90)
    m95 = ok & (rr >= 0.95)
    base_m = float(y_va[ok].mean()) if ok.any() else math.nan
    mr90 = float(y_va[m90].mean()) if m90.any() else math.nan
    mr95 = float(y_va[m95].mean()) if m95.any() else math.nan
    l90 = (mr90 - base_m) if (np.isfinite(mr90) and np.isfinite(base_m)) else math.nan
    l95 = (mr95 - base_m) if (np.isfinite(mr95) and np.isfinite(base_m)) else math.nan
    sh90 = _sh(_dv(days_all, days_va[m90], y_va[m90]))
    sh95 = _sh(_dv(days_all, days_va[m95], y_va[m95]))
    tb_mr95 = float(y_tb_va[m95].mean()) if (y_tb_va is not None and m95.any()) else math.nan
    tb_ic = _spearman(pred_va, y_tb_va, min_n=50) if y_tb_va is not None else math.nan
    return {
        "exp": exp,
        "side": side,
        "regime": regime,
        "model": model,
        "n_eval": int(ok.sum()),
        "ic_va": ic_all,
        "ic_gap": (ic_tr_mean - ic_all) if np.isfinite(ic_tr_mean) else math.nan,
        "ic_yrs": "[" + ",".join(f"{v:+.3f}" if np.isfinite(v) else "na" for v in ic_yrs) + "]",
        "pos_ic_yrs": int(sum(1 for v in ic_yrs if np.isfinite(v) and v > 0)),
        "base_R": base_m,
        "n_q90": int(m90.sum()),
        "lift_q90": l90,
        "mean_R_q90": mr90,
        "sh_R_q90": sh90,
        "n_q95": int(m95.sum()),
        "lift_q95": l95,
        "mean_R_q95": mr95,
        "sh_R_q95": sh95,
        "tb_ic": tb_ic,
        "tb_mean_R_q95": tb_mr95,
        "seed_ic_range": seed_ic_range,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"CatBoost available: {HAS_CATBOOST}", flush=True)
    df = _build_or_load_dataset()
    fcols = _select_stationary_features(df)
    print(f"Dataset ready: {df.height:,} deduplicated events (2015-2019), {len(fcols)} stationary features", flush=True)
    print("  By fam_grp:", df.group_by("fam_grp").len().sort("fam_grp").to_dicts())
    print("  By asset_grp:", df.group_by("asset_grp").len().sort("asset_grp").to_dicts(), flush=True)

    X = df.select(fcols).to_numpy().astype(np.float32)
    dec_ms = df["dec_ms"].to_numpy().astype(np.int64)
    ex_ms = df["ex_ms_exact"].to_numpy().astype(np.int64)
    yrs = df["year"].to_numpy().astype(np.int32)
    days_str = df["day"].cast(pl.String).to_numpy()
    fam_grp = df["fam_grp"].to_numpy()
    asset_grp = df["asset_grp"].to_numpy()
    w_all = _cw(dec_ms)
    eval_mask = yrs >= EVAL_START_YR
    days_eval = days_str[eval_mask]
    yrs_eval = yrs[eval_mask]
    fam_eval = fam_grp[eval_mask]
    asset_eval = asset_grp[eval_mask]
    days_all = _valid_eval_days()

    targets = {
        "Long": (
            df["r_long_time"].to_numpy().astype(np.float64),
            df["exit3_long"].to_numpy().astype(np.int32),
            df["r_long_tb"].to_numpy().astype(np.float64),
        ),
        "Short": (
            df["r_short_time"].to_numpy().astype(np.float64),
            df["exit3_short"].to_numpy().astype(np.int32),
            df["r_short_tb"].to_numpy().astype(np.float64),
        ),
        "Pooled": (
            df["tk_time_cont_R"].to_numpy().astype(np.float64),
            None,
            None,
        ),
    }

    eval_idx = np.flatnonzero(eval_mask)
    pos_map = {int(gi): ei for ei, gi in enumerate(eval_idx)}
    results: list[dict] = []

    # =========================================================================
    # EXPERIMENT 1: Sampling window & retrain cadence (Long & Short)
    # =========================================================================
    print("\n" + "=" * 115)
    print("EXP 1: SAMPLING WINDOW & RETRAIN CADENCE (2017-2019 common 36m eval, purged)")
    print("=" * 115, flush=True)
    regimes = ("exp_annual", "exp_quarterly", "roll18m_quarterly", "roll12m_monthly")
    exp1_scores: dict[tuple[str, str], float] = {}
    for side in ("Long", "Short"):
        y_time, _, _ = targets[side]
        for reg in regimes:
            folds = _make_folds(reg)
            for mod in ("Ridge_1e4", "LGB_Huber"):
                p_oof = np.full(int(eval_mask.sum()), np.nan, dtype=np.float64)
                ic_trs = []
                for flbl, t_start, cut, v_end in folds:
                    tr_m = (ex_ms < cut) & ((dec_ms >= t_start) if t_start is not None else True)
                    va_m = (dec_ms >= cut) & (dec_ms < v_end)
                    if tr_m.sum() < 200 or va_m.sum() < 10:
                        continue
                    ptrs, pvas = _fit_model_seeds(mod, X[tr_m], y_time[tr_m], w_all[tr_m], X[va_m], seeds=SEEDS)
                    ic_trs.append(_spearman(ptrs.mean(axis=0), y_time[tr_m], min_n=80))
                    pv_m = pvas.mean(axis=0)
                    for k, gi in enumerate(np.flatnonzero(va_m)):
                        p_oof[pos_map[int(gi)]] = pv_m[k]
                row = _eval_preds("Exp1_sampling", side, reg, mod, p_oof, y_time[eval_mask], None, days_eval, yrs_eval, days_all, float(np.nanmean(ic_trs)))
                results.append(row)
                exp1_scores.setdefault((side, reg), 0.0)
                exp1_scores[(side, reg)] += (row["ic_va"] + (row["lift_q95"] if np.isfinite(row["lift_q95"]) else 0.0)) / 2.0
                print(
                    f"  {side:5s} | {reg:18s} | {mod:9s} | IC={row['ic_va']:+.4f} {row['ic_yrs']} gap={row['ic_gap']:+.3f} | "
                    f"q90: lift={row['lift_q90']:+.3f} R={row['mean_R_q90']:+.3f} sh={row['sh_R_q90']:+.2f} | "
                    f"q95: lift={row['lift_q95']:+.3f} R={row['mean_R_q95']:+.3f} sh={row['sh_R_q95']:+.2f} (n={row['n_q95']})",
                    flush=True,
                )

    # Pick winning cadence for Exp 2: best rolling quarterly/monthly (fallback roll18m_quarterly if tied) + exp_quarterly comparison
    best_reg_by_side = {}
    for side in ("Long", "Short"):
        best_reg = max(regimes, key=lambda r: exp1_scores[(side, r)])
        best_reg_by_side[side] = best_reg
        print(f"  >> Exp 1 winner for {side}: {best_reg} (composite score={exp1_scores[(side, best_reg)]:+.4f})", flush=True)

    # =========================================================================
    # EXPERIMENT 2: 9 Model Families / Targets + 2 Ensembles (Long, Short, Pooled)
    # Run on `exp_quarterly` (direct reference) AND `roll12m_quarterly` (or winning rolling cadence)
    # =========================================================================
    print("\n" + "=" * 115)
    print("EXP 2: 9 MODELS / TARGETS + 2 ENSEMBLES (3 seeds [0,1,2], 2017-2019 purged walk-forward)")
    print("=" * 115, flush=True)

    # Keep total runtime fast: compare winning cadence per side against exp_quarterly (use roll12m_monthly ONLY for fast models if it won)
    exp2_regimes = ["exp_quarterly"]
    for side in ("Long", "Short"):
        w_reg = best_reg_by_side[side]
        if w_reg not in exp2_regimes and w_reg != "roll12m_monthly":
            exp2_regimes.append(w_reg)
        elif w_reg == "roll12m_monthly" and "roll18m_quarterly" not in exp2_regimes:
            exp2_regimes.append("roll18m_quarterly")

    saved_ens_oof: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for reg in exp2_regimes:
        folds = _make_folds(reg)
        for side in ("Long", "Short", "Pooled"):
            if side == "Pooled" and reg != "exp_quarterly":
                continue
            y_time, y_ex3, y_tb = targets[side]
            mods_here = ("RankIC", "Ridge_1e4", "ENet", "RF", "ExtraTrees", "LGB_Huber", "LGB_exit3", "CatBoost", "MLP_RG")
            if side == "Pooled":
                mods_here = tuple(m for m in mods_here if m != "LGB_exit3")

            oof_by_mod: dict[str, np.ndarray] = {m: np.full(int(eval_mask.sum()), np.nan, dtype=np.float64) for m in mods_here}
            oof_seeds_by_mod: dict[str, np.ndarray] = {}
            fold_va_pos: list[np.ndarray] = []
            ic_tr_acc: dict[str, list[float]] = {m: [] for m in mods_here}

            for m in mods_here:
                n_s = 1 if m in ("RankIC", "Ridge_1e4", "ENet") else len(SEEDS)
                oof_seeds_by_mod[m] = np.full((n_s, int(eval_mask.sum())), np.nan, dtype=np.float64)

            for fi, (flbl, t_start, cut, v_end) in enumerate(folds):
                tr_m = (ex_ms < cut) & ((dec_ms >= t_start) if t_start is not None else True)
                va_m = (dec_ms >= cut) & (dec_ms < v_end)
                if tr_m.sum() < 200 or va_m.sum() < 10:
                    fold_va_pos.append(np.array([], dtype=np.int32))
                    continue
                v_pos = np.array([pos_map[int(gi)] for gi in np.flatnonzero(va_m)], dtype=np.int32)
                fold_va_pos.append(v_pos)

                for m in mods_here:
                    ptrs, pvas = _fit_model_seeds(
                        m, X[tr_m], y_time[tr_m], w_all[tr_m], X[va_m],
                        ytr_exit3=(y_ex3[tr_m] if m == "LGB_exit3" else None),
                        ytr_tb=(y_tb[tr_m] if m == "LGB_exit3" else None),
                        seeds=SEEDS,
                    )
                    ic_tr_acc[m].append(_spearman(ptrs.mean(axis=0), y_time[tr_m], min_n=80))
                    oof_seeds_by_mod[m][:, v_pos] = pvas
                    oof_by_mod[m][v_pos] = pvas.mean(axis=0)

            print(f"\n--- {side} | {reg} ({len(folds)} folds) ---")
            for m in mods_here:
                s_rng = ""
                if oof_seeds_by_mod[m].shape[0] > 1:
                    s_ics = [_spearman(oof_seeds_by_mod[m][si], y_time[eval_mask], min_n=50) for si in range(oof_seeds_by_mod[m].shape[0])]
                    s_rng = f"[{min(s_ics):+.3f}..{max(s_ics):+.3f}]"
                row = _eval_preds(
                    "Exp2_models", side, reg, m, oof_by_mod[m], y_time[eval_mask],
                    (y_tb[eval_mask] if y_tb is not None else None),
                    days_eval, yrs_eval, days_all, float(np.nanmean(ic_tr_acc[m])), s_rng,
                )
                results.append(row)
                tb_str = f" | TB: ic={row['tb_ic']:+.3f} R95={row['tb_mean_R_q95']:+.3f}" if (m == "LGB_exit3" and y_tb is not None) else ""
                print(
                    f"  {m:11s} | IC={row['ic_va']:+.4f} {s_rng:16s} {row['ic_yrs']} gap={row['ic_gap']:+.3f} | "
                    f"q90: l={row['lift_q90']:+.3f} R={row['mean_R_q90']:+.3f} sh={row['sh_R_q90']:+.2f} | "
                    f"q95: l={row['lift_q95']:+.3f} R={row['mean_R_q95']:+.3f} sh={row['sh_R_q95']:+.2f}{tb_str}",
                    flush=True,
                )

            # Build causal rank matrix across diverse members for ensembles
            div_here = [m for m in DIVERSE_MEMBERS if m in oof_by_mod]
            rk_mat = np.vstack([_causal_roll_ranks(oof_by_mod[m], days_eval, lookback_days=120) for m in div_here])
            p_ens_eq = np.nanmean(rk_mat, axis=0)
            row_eq = _eval_preds("Exp2_ensemble", side, reg, "ens_eq", p_ens_eq, y_time[eval_mask], (y_tb[eval_mask] if y_tb is not None else None), days_eval, yrs_eval, days_all, math.nan)
            results.append(row_eq)

            # Canopy `ens_tmw_wf`: weight m strictly from completed prior folds lift_q90 (equal weight warm-up first 2 folds)
            p_ens_tmw = np.full(int(eval_mask.sum()), np.nan, dtype=np.float64)
            y_ev = y_time[eval_mask]
            for fi, v_pos in enumerate(fold_va_pos):
                if len(v_pos) == 0:
                    continue
                if fi < 2:
                    wt = np.ones(len(div_here), dtype=np.float64) / len(div_here)
                else:
                    prior_idx = np.concatenate([fold_va_pos[k] for k in range(fi) if len(fold_va_pos[k]) > 0])
                    raw_w = np.zeros(len(div_here), dtype=np.float64)
                    for mi in range(len(div_here)):
                        rk_p = rk_mat[mi, prior_idx]
                        ok_p = np.isfinite(rk_p)
                        if ok_p.sum() >= 50:
                            hi_p = ok_p & (rk_p >= 0.90)
                            if hi_p.sum() >= 10:
                                raw_w[mi] = max(float(y_ev[prior_idx][hi_p].mean() - y_ev[prior_idx][ok_p].mean()), 0.0)
                    wt = (raw_w / raw_w.sum()) if raw_w.sum() > 0 else (np.ones(len(div_here)) / len(div_here))
                p_ens_tmw[v_pos] = np.nansum(rk_mat[:, v_pos] * wt[:, None], axis=0) / np.maximum(np.sum(np.isfinite(rk_mat[:, v_pos]) * wt[:, None], axis=0), 1e-12)

            row_tmw = _eval_preds("Exp2_ensemble", side, reg, "ens_tmw_wf", p_ens_tmw, y_ev, (y_tb[eval_mask] if y_tb is not None else None), days_eval, yrs_eval, days_all, math.nan)
            results.append(row_tmw)

            for r_e in (row_eq, row_tmw):
                print(
                    f"  {r_e['model']:11s} | IC={r_e['ic_va']:+.4f} {'':16s} {r_e['ic_yrs']}           | "
                    f"q90: l={r_e['lift_q90']:+.3f} R={r_e['mean_R_q90']:+.3f} sh={r_e['sh_R_q90']:+.2f} | "
                    f"q95: l={r_e['lift_q95']:+.3f} R={r_e['mean_R_q95']:+.3f} sh={r_e['sh_R_q95']:+.2f}",
                    flush=True,
                )
            if side in ("Long", "Short"):
                saved_ens_oof[(side, reg)] = {"ens_eq": p_ens_eq, "ens_tmw_wf": p_ens_tmw, "LGB_Huber": oof_by_mod["LGB_Huber"], "RF": oof_by_mod["RF"], "LGB_exit3": oof_by_mod["LGB_exit3"]}

    # =========================================================================
    # EXPERIMENT 3: Family x Asset Breakdown (using `exp_quarterly` `ens_eq` & `ens_tmw_wf`)
    # =========================================================================
    print("\n" + "=" * 115)
    print("EXP 3: FAMILY x ASSET BREAKDOWN (`ens_eq` & `ens_tmw_wf`, `exp_quarterly`, 2017-2019 real ticks)")
    print("=" * 115, flush=True)
    for side in ("Long", "Short"):
        y_ev = targets[side][0][eval_mask]
        for mod in ("ens_eq", "ens_tmw_wf"):
            p = saved_ens_oof[(side, "exp_quarterly")][mod]
            for grp_col, grp_vals in [("fam_grp", ("A_all", "B_shock", "C_us_open")), ("asset_grp", ("US_IDX", "FX", "XAUUSD"))]:
                arr = fam_eval if grp_col == "fam_grp" else asset_eval
                for gv in grp_vals:
                    gm = arr == gv
                    if gm.sum() < 100:
                        continue
                    row = _eval_preds(f"Exp3_{grp_col}", side, f"exp_q:{gv}", mod, p[gm], y_ev[gm], None, days_eval[gm], yrs_eval[gm], days_all, math.nan)
                    results.append(row)
                    print(
                        f"  {side:5s} | {mod:10s} | {gv:9s} (n={gm.sum():4d}) | IC={row['ic_va']:+.4f} {row['ic_yrs']} | "
                        f"q90: l={row['lift_q90']:+.3f} R={row['mean_R_q90']:+.3f} sh={row['sh_R_q90']:+.2f} | "
                        f"q95: l={row['lift_q95']:+.3f} R={row['mean_R_q95']:+.3f} sh={row['sh_R_q95']:+.2f}",
                        flush=True,
                    )

    out_csv = ROOT / "data" / "derived" / "bench_models_sampling_2015_2019.csv"
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"\nSaved {len(results)} benchmark rows -> {out_csv} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
