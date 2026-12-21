#!/usr/bin/env python3
"""
Multi-Day (`OV`, `H1d`, `H2d`, `H5d`) + Pure Major Macro (`Họ A`) + Canopy-style PyTorch `GRU_seq`
exploration strictly on `2015-2019` (ZERO OOS 2020-2024, ZERO holdout 2025+, NOTHING in trials.jsonl).

- Exp M1: Daily close-of-day (`15:55 NY`), separately for `US_IDX`, `FX`, `XAUUSD` x `OV, H1d, H2d, H5d`
          Models (3 seeds [0,1,2]): RankIC, Ridge_1e4, RF, ExtraTrees, LGB_Huber, MLP_RG, GRU_seq,
                                    ens_no_gru, ens_eq (with GRU)
          Evaluated BOTH swap=0 (futures) AND swap=CFD (conservative), plus no_weekend check on OV/H1d/H2d!
- Exp M2: Pure Major Macro (`Họ A`: fomc, ecb, ecb_presser, nfp, cpi, pce, gdp, retail_sales, ppi)
          First 0-ML real-tick event breakdown, then purged walk-forward ML + GRU_seq (`H1d, H2d, H5d`).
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
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_GROUPS,
    DAILY_TAB_COLS,
    HORIZONS,
    MACRO_EV_COLS,
    MACRO_HORIZONS,
    SEQ_CHANNELS,
    SEQ_LEN,
    XM_PEERS,
    attach_multiday_real_tick_labels,
    build_daily_bars,
    build_daily_panel,
    build_macro_multiday_dataset,
    build_sequence_tensor,
)
from goldenforest.features import months_between  # noqa: E402
from goldenforest.gru_model import CanopyGRU  # noqa: E402

DATA_START = datetime.date(2015, 1, 1)
DATA_END = datetime.date(2019, 12, 31)
EVAL_YEARS = (2017, 2018, 2019)
SEEDS = (0, 1, 2)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

TAB_MODELS_M1 = ("RankIC", "Ridge_1e4", "RF", "ExtraTrees", "LGB_Huber", "MLP_RG")
ALL_MODELS_M1 = (*TAB_MODELS_M1, "GRU_seq")
ENS_NO_GRU_MEMBERS = ("Ridge_1e4", "RF", "ExtraTrees", "LGB_Huber", "MLP_RG")
ENS_EQ_MEMBERS = (*ENS_NO_GRU_MEMBERS, "GRU_seq")

MODELS_M2 = ("RankIC", "Ridge_1e4", "LGB_Huber", "GRU_seq")
ENS_M2_MEMBERS = ("Ridge_1e4", "LGB_Huber", "GRU_seq")


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _valid_eval_days(asset_group: str) -> list[str]:
    mkt = "index" if asset_group == "US_IDX" else "fx"
    out = []
    d = datetime.date(2017, 1, 1)
    while d <= DATA_END:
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


def _fold_cuts() -> list[tuple[int, int, int]]:
    cuts = []
    tr_start = _utc_ms(2015, 1, 1)
    for y in EVAL_YEARS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            cuts.append((tr_start, cut, end))
    return cuts


def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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


def _fit_predict_tab(model_name: str, Xt, Xe, Xtz, Xez, y_tr, w_tr, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if model_name == "RankIC":
        ics = np.array([_spearman(Xtz[:, j], y_tr, min_n=30) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        denom = float(np.sum(np.abs(ics)))
        if denom <= 1e-12:
            return np.zeros(len(Xt)), np.zeros(len(Xe))
        return (Xtz @ ics) / denom, (Xez @ ics) / denom

    if model_name == "Ridge_1e4":
        ws = np.sqrt(w_tr)
        Xw = Xtz * ws[:, None]
        yw = y_tr * ws
        alpha = 1e4 if len(y_tr) > 1500 else 1e3
        beta = np.linalg.solve(Xw.T @ Xw + alpha * np.eye(Xtz.shape[1]), Xw.T @ yw)
        return Xtz @ beta, Xez @ beta

    if model_name == "RF":
        m = RandomForestRegressor(
            n_estimators=150, max_depth=4, min_samples_leaf=max(20, min(60, len(y_tr) // 25)),
            max_features="sqrt", n_jobs=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)

    if model_name == "ExtraTrees":
        m = ExtraTreesRegressor(
            n_estimators=150, max_depth=4, min_samples_leaf=max(20, min(60, len(y_tr) // 25)),
            max_features="sqrt", n_jobs=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)

    if model_name == "LGB_Huber":
        m = lgb.LGBMRegressor(
            objective="huber", n_estimators=150, learning_rate=0.03,
            num_leaves=7, max_depth=3, min_child_samples=max(25, min(60, len(y_tr) // 20)),
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=15.0, n_jobs=-1, verbose=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)

    if model_name == "MLP_RG":
        qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=seed)
        Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
        Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
        m = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
            n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=seed,
        )
        m.fit(Xq_tr, y_tr)
        return m.predict(Xq_tr), m.predict(Xq_ev)

    raise ValueError(model_name)


def _sim_nonoverlap_dir(
    rk: np.ndarray,
    syms: np.ndarray,
    dec_ms: np.ndarray,
    exit_ms: np.ndarray,
    days: np.ndarray,
    years: np.ndarray,
    r_long: np.ndarray,
    r_short: np.ndarray,
    days_all: list[str],
    mode: str,
    wknd_mask: np.ndarray | None = None,
) -> dict:
    """1-position-per-symbol non-overlapping execution tracking actual fill.exit_ms."""
    order = np.argsort(dec_ms, kind="stable")
    busy: dict[str, int] = {}
    t_r, t_d, t_s = [], [], []
    for i in order:
        if wknd_mask is not None and wknd_mask[i]:
            continue
        p = rk[i]
        if not np.isfinite(p):
            continue
        sym = str(syms[i])
        t = int(dec_ms[i])
        if t < busy.get(sym, -1) or exit_ms[i] <= t:
            continue
        if mode == "BOTH_q80":
            if p >= 0.80 and np.isfinite(r_long[i]):
                t_r.append(float(r_long[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
            elif p <= 0.20 and np.isfinite(r_short[i]):
                t_r.append(float(r_short[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
        elif mode == "BOTH_q90":
            if p >= 0.90 and np.isfinite(r_long[i]):
                t_r.append(float(r_long[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
            elif p <= 0.10 and np.isfinite(r_short[i]):
                t_r.append(float(r_short[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
        elif mode == "LONG_q80":
            if p >= 0.80 and np.isfinite(r_long[i]):
                t_r.append(float(r_long[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
        elif mode == "SHORT_q20":
            if p <= 0.20 and np.isfinite(r_short[i]):
                t_r.append(float(r_short[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
        elif mode == "B4_LONG":
            if np.isfinite(r_long[i]):
                t_r.append(float(r_long[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
        elif mode == "B4_SHORT":
            if np.isfinite(r_short[i]):
                t_r.append(float(r_short[i])); t_d.append(str(days[i])); t_s.append(sym); busy[sym] = int(exit_ms[i])
        else:
            raise ValueError(mode)
    if not t_r:
        return {"n": 0, "mean_R": math.nan, "sh": math.nan, "p": 1.0, "yr_sh": [math.nan]*3, "sym_sh": {}}
    ra = np.asarray(t_r, dtype=np.float64)
    da = np.asarray(t_d)
    sa = np.asarray(t_s)
    dv = _daily_series(days_all, da, ra)
    yr_sh = [_sharpe(dv[[k for k, ds in enumerate(days_all) if ds.startswith(f"{yr}-")]]) for yr in EVAL_YEARS]
    sym_sh = {}
    for s in np.unique(syms):
        m = sa == str(s)
        sym_sh[str(s)] = _sharpe(_daily_series(days_all, da[m], ra[m])) if m.sum() >= 5 else math.nan
    return {"n": len(ra), "mean_R": float(ra.mean()), "sh": _sharpe(dv), "p": _p_sign_perm(dv, 1000, 123), "yr_sh": yr_sh, "sym_sh": sym_sh}


def _load_or_build_all():
    peer_cache: dict[str, pl.DataFrame] = {}
    all_months = months_between(datetime.date(2014, 1, 1), DATA_END)
    daily_map: dict[str, pl.DataFrame] = {}
    macro_map: dict[str, pl.DataFrame] = {}

    need_daily = any(not (ROOT / "data" / "derived" / f"daily_panel_{g}_2015_2019.parquet").exists() for g in DAILY_GROUPS)
    if need_daily:
        print(f"Preloading {len(XM_PEERS)} daily peer series (2014-01..2019-12)...", flush=True)
        tp = time.time()
        for sym in XM_PEERS:
            peer_cache[sym] = build_daily_bars(sym, all_months, root=ROOT)
        print(f"Daily peers loaded in {time.time() - tp:.1f}s", flush=True)

    for grp in DAILY_GROUPS:
        dp_p = ROOT / "data" / "derived" / f"daily_panel_{grp}_2015_2019.parquet"
        if dp_p.exists():
            dp = pl.read_parquet(dp_p)
            print(f"Loaded cached {grp} daily: {dp.height:,} rows", flush=True)
        else:
            t0 = time.time()
            dp = build_daily_panel(grp, DATA_START, DATA_END, warmup_months=12, root=ROOT, peer_cache=peer_cache)
            dp = attach_multiday_real_tick_labels(dp, horizons=HORIZONS, root=ROOT, is_macro=False)
            assert int(dp["year"].max()) <= 2019 and int(dp["dec_ms"].max()) < MAX_2019_END_MS
            dp_p.parent.mkdir(parents=True, exist_ok=True)
            dp.write_parquet(dp_p)
            print(f"Built & cached {grp} daily: {dp.height:,} rows ({time.time() - t0:.1f}s)", flush=True)
        daily_map[grp] = dp

        mp_p = ROOT / "data" / "derived" / f"macro_multiday_{grp}_2015_2019.parquet"
        if mp_p.exists():
            mp = pl.read_parquet(mp_p)
            print(f"Loaded cached {grp} macro: {mp.height:,} rows", flush=True)
        else:
            t0 = time.time()
            mp = build_macro_multiday_dataset(grp, dp, DATA_START, DATA_END, root=ROOT)
            mp = attach_multiday_real_tick_labels(mp, horizons=MACRO_HORIZONS, root=ROOT, is_macro=True)
            assert int(mp["year"].max()) <= 2019 and int(mp["dec_ms"].max()) < MAX_2019_END_MS
            mp.write_parquet(mp_p)
            print(f"Built & cached {grp} macro: {mp.height:,} rows ({time.time() - t0:.1f}s)", flush=True)
        macro_map[grp] = mp

    peer_cache.clear()
    gc.collect()
    return daily_map, macro_map


def _print_diagnostics(grp: str, dp: pl.DataFrame, days_all: list[str]) -> None:
    print(f"\n--- Daily Diagnostics: {grp} ({dp.height:,} rows) ---", flush=True)
    for c in ("dy_st_", "reg_", "xm_d_", "cal_d_", "seq_"):
        cols = [x for x in dp.columns if x.startswith(c)]
        if cols:
            ns = [float(dp[x].null_count()) / max(dp.height, 1) for x in cols]
            print(f"  Nulls {c:6s} ({len(cols):2d} cols): mean={np.mean(ns)*100:.2f}%, max={np.max(ns)*100:.2f}%", flush=True)
    sub = dp.filter(pl.col("year").is_in(EVAL_YEARS))
    for H in HORIZONS:
        nd = int(dp[f"no_data_{H}"].sum())
        s = sub.filter(pl.col(f"no_data_{H}") == 0)
        syms = s["symbol"].to_numpy()
        dms = s["dec_ms"].to_numpy().astype(np.int64)
        ems = s[f"exit_ms_{H}"].to_numpy().astype(np.int64)
        dys = s["ny_date"].cast(pl.String).to_numpy()
        yrs = s["year"].to_numpy().astype(np.int32)
        rl0 = s[f"r_long_noswap_{H}"].to_numpy()
        rs0 = s[f"r_short_noswap_{H}"].to_numpy()
        rlc = s[f"r_long_cfd_{H}"].to_numpy()
        rsc = s[f"r_short_cfd_{H}"].to_numpy()
        R_arr = (s["sigma_ov"] if H == "OV" else s["sigma_1d"]).to_numpy() * (
            1.0 if H in ("OV", "H1d") else (math.sqrt(2.0) if H == "H2d" else math.sqrt(5.0))
        )
        cost_R = float(np.nanmean(s["spr"].to_numpy() / np.maximum(R_arr, 1e-12)))
        sw_drag_l = float(np.nanmean(rl0 - rlc))
        sw_drag_s = float(np.nanmean(rs0 - rsc))
        rk0 = np.ones(len(rl0))
        b4l0 = _sim_nonoverlap_dir(rk0, syms, dms, ems, dys, yrs, rl0, rs0, days_all, "B4_LONG")
        b4lc = _sim_nonoverlap_dir(rk0, syms, dms, ems, dys, yrs, rlc, rsc, days_all, "B4_LONG")
        b4s0 = _sim_nonoverlap_dir(rk0, syms, dms, ems, dys, yrs, rl0, rs0, days_all, "B4_SHORT")
        b4sc = _sim_nonoverlap_dir(rk0, syms, dms, ems, dys, yrs, rlc, rsc, days_all, "B4_SHORT")
        print(
            f"  {H:3s} | nd={nd:2d} ({nd/max(dp.height,1)*100:.2f}%) | spr_R={cost_R:.4f} | swap_R(L/S)={sw_drag_l:+.4f}/{sw_drag_s:+.4f} | "
            f"B4L(0/CFD) sh={b4l0['sh']:+.2f}/{b4lc['sh']:+.2f} | B4S(0/CFD) sh={b4s0['sh']:+.2f}/{b4sc['sh']:+.2f}",
            flush=True,
        )


def _run_m1_group(grp: str, dp: pl.DataFrame, days_all: list[str]) -> list[dict]:
    rows = []
    dp_s = dp.sort("dec_ms", "symbol")
    X_seq_all, mask_all = build_sequence_tensor(dp_s, SEQ_CHANNELS, SEQ_LEN)
    X_tab_all = dp_s.select(DAILY_TAB_COLS).to_numpy().astype(np.float64)
    dec_ms = dp_s["dec_ms"].to_numpy().astype(np.int64)
    days = dp_s["ny_date"].cast(pl.String).to_numpy()
    years = dp_s["year"].to_numpy().astype(np.int32)
    syms = dp_s["symbol"].to_numpy()
    eval_mask = np.isin(years, EVAL_YEARS)
    eval_idx = np.flatnonzero(eval_mask)
    eval_pos = np.full(dp_s.height, -1, dtype=np.int64)
    eval_pos[eval_idx] = np.arange(len(eval_idx))
    cuts = _fold_cuts()

    print(f"\n{'='*112}\nEXP M1: DAILY MULTI-DAY ({grp}, {dp_s.height:,} rows, {len(DAILY_TAB_COLS)}f + GRU seq {SEQ_LEN}x{len(SEQ_CHANNELS)})\n{'='*112}", flush=True)
    for H in HORIZONS:
        tb = time.time()
        ok_h = (dp_s[f"no_data_{H}"].to_numpy() == 0)
        ex_ms = dp_s[f"exit_ms_{H}"].to_numpy().astype(np.int64)
        rl0 = dp_s[f"r_long_noswap_{H}"].to_numpy().astype(np.float64)
        rs0 = dp_s[f"r_short_noswap_{H}"].to_numpy().astype(np.float64)
        rlc = dp_s[f"r_long_cfd_{H}"].to_numpy().astype(np.float64)
        rsc = dp_s[f"r_short_cfd_{H}"].to_numpy().astype(np.float64)
        wknd = (dp_s[f"crosses_wknd_{H}"].to_numpy() == 1)
        y_dir = 0.5 * (rl0 - rs0)

        preds_map = {m: np.full(len(eval_idx), np.nan) for m in ALL_MODELS_M1}
        z_map = {m: np.full(len(eval_idx), np.nan) for m in ALL_MODELS_M1}
        gaps_map = {m: [] for m in ALL_MODELS_M1}

        for tr_start, cut, end in cuts:
            tr_m = ok_h & (dec_ms >= tr_start) & (ex_ms > 0) & (ex_ms < cut) & np.isfinite(y_dir)
            ev_m = ok_h & (dec_ms >= cut) & (dec_ms < end) & eval_mask
            if tr_m.sum() < 100 or ev_m.sum() == 0:
                continue
            Xt, Xe, Xtz, Xez = _prep_xy(X_tab_all[tr_m], X_tab_all[ev_m])
            y_tr = y_dir[tr_m]
            # Cluster weight by date
            _, inv, cnts = np.unique(days[tr_m], return_inverse=True, return_counts=True)
            w_tr = 1.0 / cnts[inv].astype(np.float64)
            ev_p = eval_pos[ev_m]

            for mname in TAB_MODELS_M1:
                ms = (0,) if mname in ("RankIC", "Ridge_1e4") else SEEDS
                tp_acc = np.zeros(len(y_tr)); ep_acc = np.zeros(len(ev_p))
                for sd in ms:
                    tp, ep = _fit_predict_tab(mname, Xt, Xe, Xtz, Xez, y_tr, w_tr, sd)
                    tp_acc += tp; ep_acc += ep
                tp_acc /= len(ms); ep_acc /= len(ms)
                preds_map[mname][ev_p] = ep_acc
                mu_p, sd_p = float(np.nanmean(tp_acc)), float(np.nanstd(tp_acc))
                z_map[mname][ev_p] = (ep_acc - mu_p) / sd_p if sd_p > 1e-12 else 0.0
                it, ie = _spearman(tp_acc, y_tr), _spearman(ep_acc, y_dir[ev_m])
                if np.isfinite(it) and np.isfinite(ie):
                    gaps_map[mname].append(it - ie)

            # Canopy-style GRU_seq
            tp_acc = np.zeros(len(y_tr)); ep_acc = np.zeros(len(ev_p))
            for sd in SEEDS:
                gru = CanopyGRU(hidden=32, num_layers=1, dropout=0.25, lr=1e-3, weight_decay=2e-3, max_epochs=30, patience=6, seed=sd)
                tp, ep = gru.fit_predict(
                    X_seq_all[tr_m], mask_all[tr_m], X_tab_all[tr_m], y_tr, w_tr,
                    dec_ms[tr_m], ex_ms[tr_m], X_seq_all[ev_m], mask_all[ev_m], X_tab_all[ev_m],
                )
                tp_acc += tp; ep_acc += ep
            tp_acc /= len(SEEDS); ep_acc /= len(SEEDS)
            preds_map["GRU_seq"][ev_p] = ep_acc
            mu_p, sd_p = float(np.nanmean(tp_acc)), float(np.nanstd(tp_acc))
            z_map["GRU_seq"][ev_p] = (ep_acc - mu_p) / sd_p if sd_p > 1e-12 else 0.0
            it, ie = _spearman(tp_acc, y_tr), _spearman(ep_acc, y_dir[ev_m])
            if np.isfinite(it) and np.isfinite(ie):
                gaps_map["GRU_seq"].append(it - ie)

        # Build ensembles
        preds_map["ens_no_gru"] = np.nanmean(np.vstack([z_map[m] for m in ENS_NO_GRU_MEMBERS]), axis=0)
        preds_map["ens_eq"] = np.nanmean(np.vstack([z_map[m] for m in ENS_EQ_MEMBERS]), axis=0)
        gaps_map["ens_no_gru"] = []
        gaps_map["ens_eq"] = []

        print(f"\n  [{grp} | {H}] done in {time.time() - tb:.1f}s", flush=True)
        ev_y = y_dir[eval_idx]; ev_d = days[eval_idx]; ev_yr = years[eval_idx]
        ev_s = syms[eval_idx]; ev_dm = dec_ms[eval_idx]; ev_em = ex_ms[eval_idx]
        ev_rl0 = rl0[eval_idx]; ev_rs0 = rs0[eval_idx]; ev_rlc = rlc[eval_idx]; ev_rsc = rsc[eval_idx]
        ev_wk = wknd[eval_idx]

        for mname in (*ALL_MODELS_M1, "ens_no_gru", "ens_eq"):
            p = preds_map[mname]
            ic = _spearman(p, ev_y)
            yic = [_spearman(p[ev_yr == yr], ev_y[ev_yr == yr]) for yr in EVAL_YEARS]
            gap = float(np.nanmean(gaps_map[mname])) if gaps_map[mname] else math.nan
            rk = _causal_roll_ranks(p, ev_d, 120)
            b80_0 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rl0, ev_rs0, days_all, "BOTH_q80")
            b80_c = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rlc, ev_rsc, days_all, "BOTH_q80")
            b90_0 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rl0, ev_rs0, days_all, "BOTH_q90")
            b90_c = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rlc, ev_rsc, days_all, "BOTH_q90")
            l80_0 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rl0, ev_rs0, days_all, "LONG_q80")
            l80_c = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rlc, ev_rsc, days_all, "LONG_q80")
            s20_0 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rl0, ev_rs0, days_all, "SHORT_q20")
            s20_c = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rlc, ev_rsc, days_all, "SHORT_q20")
            nw_b80 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_rl0, ev_rs0, days_all, "BOTH_q80", wknd_mask=ev_wk) if H in ("OV", "H1d", "H2d") else b80_0
            print(
                f"    {mname:10s} | IC={ic:+.4f} [{yic[0]:+.3f},{yic[1]:+.3f},{yic[2]:+.3f}] gap={gap:+.3f} | "
                f"B80(0/CFD): n={b80_0['n']:3d} sh={b80_0['sh']:+.2f}/{b80_c['sh']:+.2f} p={b80_0['p']:.3f}/{b80_c['p']:.3f} | "
                f"B90(0/CFD): sh={b90_0['sh']:+.2f}/{b90_c['sh']:+.2f} | L80={l80_0['sh']:+.2f}/{l80_c['sh']:+.2f} S20={s20_0['sh']:+.2f}/{s20_c['sh']:+.2f} | noWk={nw_b80['sh']:+.2f}",
                flush=True,
            )
            rows.append({
                "group": grp, "H": H, "model": mname,
                "ic": ic, "ic_17": yic[0], "ic_18": yic[1], "ic_19": yic[2], "gap": gap,
                "b80_n": b80_0["n"], "b80_R0": b80_0["mean_R"], "b80_sh0": b80_0["sh"], "b80_p0": b80_0["p"],
                "b80_R_cfd": b80_c["mean_R"], "b80_sh_cfd": b80_c["sh"], "b80_p_cfd": b80_c["p"],
                "b80_yr0": str([round(x, 3) if np.isfinite(x) else None for x in b80_0["yr_sh"]]),
                "b80_sym0": str({k: (round(v, 3) if np.isfinite(v) else None) for k, v in b80_0["sym_sh"].items()}),
                "b80_sym_cfd": str({k: (round(v, 3) if np.isfinite(v) else None) for k, v in b80_c["sym_sh"].items()}),
                "b90_n": b90_0["n"], "b90_sh0": b90_0["sh"], "b90_p0": b90_0["p"],
                "b90_sh_cfd": b90_c["sh"], "b90_p_cfd": b90_c["p"],
                "l80_sh0": l80_0["sh"], "l80_sh_cfd": l80_c["sh"],
                "s20_sh0": s20_0["sh"], "s20_sh_cfd": s20_c["sh"],
                "b80_nowk_sh0": nw_b80["sh"],
            })
    return rows


def _run_m2_macro(grp: str, dp: pl.DataFrame, mp: pl.DataFrame, days_all: list[str]) -> list[dict]:
    print(f"\n{'='*112}\nEXP M2: PURE MAJOR MACRO (`Họ A`) — {grp} ({mp.height:,} rows)\n{'='*112}", flush=True)
    # Part 1: 0-ML real-tick breakdown by event name
    print("  [0-ML breakdown, 2015-2019 full sample, real ticks H1d/H2d/H5d follow vs fade]", flush=True)
    for ev_name, g in mp.group_by("event", maintain_order=False):
        s_parts = []
        for H in MACRO_HORIZONS:
            sg = g.filter(pl.col(f"no_data_{H}") == 0)
            if sg.height < 10:
                continue
            ral0 = sg[f"r_al_noswap_{H}"].to_numpy()
            ralc = sg[f"r_al_cfd_{H}"].to_numpy()
            yrs = sg["year"].to_numpy()
            pos_yr = sum(1 for y in range(2015, 2020) if (yrs == y).any() and np.nanmean(ral0[yrs == y]) > 0)
            s_parts.append(f"{H}: n={sg.height} al(0/CFD)={np.nanmean(ral0):+.3f}/{np.nanmean(ralc):+.3f} ({pos_yr}/5+)")
        print(f"    {str(ev_name):14s} | " + " | ".join(s_parts), flush=True)

    # Part 2: Purged walk-forward 2017-2019 ML + GRU_seq
    rows = []
    dp_s = dp.sort("dec_ms", "symbol")
    X_seq_dp, mask_dp = build_sequence_tensor(dp_s, SEQ_CHANNELS, SEQ_LEN)
    # Map (symbol, dec_ms) -> index in dp_s
    dp_idx_map = {(str(s), int(t)): i for i, (s, t) in enumerate(zip(dp_s["symbol"].to_list(), dp_s["dec_ms"].to_list()))}

    mp_s = mp.sort("dec_ms", "symbol")
    seq_indices = [dp_idx_map.get((str(s), int(t)), -1) for s, t in zip(mp_s["symbol"].to_list(), mp_s["daily_dec_ms"].to_list())]
    ok_seq = np.array([i >= 0 for i in seq_indices])
    mp_s = mp_s.filter(pl.Series(ok_seq))
    sidx = np.array([i for i in seq_indices if i >= 0], dtype=np.int64)
    X_seq_m = X_seq_dp[sidx]
    mask_m = mask_dp[sidx]
    feat_cols = [*DAILY_TAB_COLS, *MACRO_EV_COLS]
    X_tab_m = mp_s.select(feat_cols).to_numpy().astype(np.float64)

    dec_ms = mp_s["dec_ms"].to_numpy().astype(np.int64)
    days = mp_s["ny_date"].cast(pl.String).to_numpy()
    years = mp_s["year"].to_numpy().astype(np.int32)
    syms = mp_s["symbol"].to_numpy()
    eval_mask = np.isin(years, EVAL_YEARS)
    eval_idx = np.flatnonzero(eval_mask)
    eval_pos = np.full(mp_s.height, -1, dtype=np.int64)
    eval_pos[eval_idx] = np.arange(len(eval_idx))
    cuts = _fold_cuts()

    for H in MACRO_HORIZONS:
        tb = time.time()
        ok_h = mp_s[f"no_data_{H}"].to_numpy() == 0
        ex_ms = mp_s[f"exit_ms_{H}"].to_numpy().astype(np.int64)
        ral0 = mp_s[f"r_al_noswap_{H}"].to_numpy().astype(np.float64)
        rfa0 = mp_s[f"r_fade_noswap_{H}"].to_numpy().astype(np.float64)
        ralc = mp_s[f"r_al_cfd_{H}"].to_numpy().astype(np.float64)
        rfac = mp_s[f"r_fade_cfd_{H}"].to_numpy().astype(np.float64)

        preds_map = {m: np.full(len(eval_idx), np.nan) for m in MODELS_M2}
        z_map = {m: np.full(len(eval_idx), np.nan) for m in MODELS_M2}
        gaps_map = {m: [] for m in MODELS_M2}

        for tr_start, cut, end in cuts:
            tr_m = ok_h & (dec_ms >= tr_start) & (ex_ms > 0) & (ex_ms < cut) & np.isfinite(ral0)
            ev_m = ok_h & (dec_ms >= cut) & (dec_ms < end) & eval_mask
            if tr_m.sum() < 60 or ev_m.sum() == 0:
                continue
            Xt, Xe, Xtz, Xez = _prep_xy(X_tab_m[tr_m], X_tab_m[ev_m])
            y_tr = ral0[tr_m]
            _, inv, cnts = np.unique(days[tr_m], return_inverse=True, return_counts=True)
            w_tr = 1.0 / cnts[inv].astype(np.float64)
            ev_p = eval_pos[ev_m]

            for mname in ("RankIC", "Ridge_1e4", "LGB_Huber"):
                ms = (0,) if mname in ("RankIC", "Ridge_1e4") else SEEDS
                tp_acc = np.zeros(len(y_tr)); ep_acc = np.zeros(len(ev_p))
                for sd in ms:
                    tp, ep = _fit_predict_tab(mname, Xt, Xe, Xtz, Xez, y_tr, w_tr, sd)
                    tp_acc += tp; ep_acc += ep
                tp_acc /= len(ms); ep_acc /= len(ms)
                preds_map[mname][ev_p] = ep_acc
                mu_p, sd_p = float(np.nanmean(tp_acc)), float(np.nanstd(tp_acc))
                z_map[mname][ev_p] = (ep_acc - mu_p) / sd_p if sd_p > 1e-12 else 0.0
                it, ie = _spearman(tp_acc, y_tr), _spearman(ep_acc, ral0[ev_m])
                if np.isfinite(it) and np.isfinite(ie):
                    gaps_map[mname].append(it - ie)

            tp_acc = np.zeros(len(y_tr)); ep_acc = np.zeros(len(ev_p))
            for sd in SEEDS:
                gru = CanopyGRU(hidden=24, num_layers=1, dropout=0.30, lr=1e-3, weight_decay=3e-3, max_epochs=25, patience=5, seed=sd)
                tp, ep = gru.fit_predict(
                    X_seq_m[tr_m], mask_m[tr_m], X_tab_m[tr_m], y_tr, w_tr,
                    dec_ms[tr_m], ex_ms[tr_m], X_seq_m[ev_m], mask_m[ev_m], X_tab_m[ev_m],
                )
                tp_acc += tp; ep_acc += ep
            tp_acc /= len(SEEDS); ep_acc /= len(SEEDS)
            preds_map["GRU_seq"][ev_p] = ep_acc
            mu_p, sd_p = float(np.nanmean(tp_acc)), float(np.nanstd(tp_acc))
            z_map["GRU_seq"][ev_p] = (ep_acc - mu_p) / sd_p if sd_p > 1e-12 else 0.0
            it, ie = _spearman(tp_acc, y_tr), _spearman(ep_acc, ral0[ev_m])
            if np.isfinite(it) and np.isfinite(ie):
                gaps_map["GRU_seq"].append(it - ie)

        preds_map["ens_eq"] = np.nanmean(np.vstack([z_map[m] for m in ENS_M2_MEMBERS]), axis=0)
        gaps_map["ens_eq"] = []

        ev_y = ral0[eval_idx]; ev_d = days[eval_idx]; ev_yr = years[eval_idx]
        ev_s = syms[eval_idx]; ev_dm = dec_ms[eval_idx]; ev_em = ex_ms[eval_idx]
        ev_rfa0 = rfa0[eval_idx]; ev_ralc = ralc[eval_idx]; ev_rfac = rfac[eval_idx]

        print(f"\n  [MACRO {grp} | {H}] done in {time.time() - tb:.1f}s", flush=True)
        for mname in (*MODELS_M2, "ens_eq"):
            p = preds_map[mname]
            ic = _spearman(p, ev_y)
            yic = [_spearman(p[ev_yr == yr], ev_y[ev_yr == yr]) for yr in EVAL_YEARS]
            gap = float(np.nanmean(gaps_map[mname])) if gaps_map[mname] else math.nan
            rk = _causal_roll_ranks(p, ev_d, 120)
            b80_0 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_y, ev_rfa0, days_all, "BOTH_q80")
            b80_c = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_ralc, ev_rfac, days_all, "BOTH_q80")
            n80_0 = _sim_nonoverlap_dir(rk, ev_s, ev_dm, ev_em, ev_d, ev_yr, ev_y, ev_rfa0, days_all, "LONG_q80")
            print(
                f"    {mname:10s} | IC={ic:+.4f} [{yic[0]:+.3f},{yic[1]:+.3f},{yic[2]:+.3f}] gap={gap:+.3f} | "
                f"NO80_fol sh={n80_0['sh']:+.2f} R={n80_0['mean_R']:+.3f} | "
                f"BOTH80(0/CFD): n={b80_0['n']:3d} sh={b80_0['sh']:+.2f}/{b80_c['sh']:+.2f} p={b80_0['p']:.3f}/{b80_c['p']:.3f}",
                flush=True,
            )
            rows.append({
                "group": grp, "H": H, "model": mname,
                "ic": ic, "ic_17": yic[0], "ic_18": yic[1], "ic_19": yic[2], "gap": gap,
                "n80_fol_n": n80_0["n"], "n80_fol_R0": n80_0["mean_R"], "n80_fol_sh0": n80_0["sh"],
                "b80_n": b80_0["n"], "b80_R0": b80_0["mean_R"], "b80_sh0": b80_0["sh"], "b80_p0": b80_0["p"],
                "b80_R_cfd": b80_c["mean_R"], "b80_sh_cfd": b80_c["sh"], "b80_p_cfd": b80_c["p"],
                "b80_yr0": str([round(x, 3) if np.isfinite(x) else None for x in b80_0["yr_sh"]]),
                "b80_sym0": str({k: (round(v, 3) if np.isfinite(v) else None) for k, v in b80_0["sym_sh"].items()}),
            })
    return rows


def main() -> None:
    t0 = time.time()
    print("=== MULTI-DAY (OV/1d/2d/5d) + MAJOR MACRO + CANOPY GRU (2015-2019 ONLY) ===", flush=True)
    daily_map, macro_map = _load_or_build_all()

    m1_rows: list[dict] = []
    m2_rows: list[dict] = []
    for grp in ("US_IDX", "FX", "XAUUSD"):
        days_all = _valid_eval_days(grp)
        _print_diagnostics(grp, daily_map[grp], days_all)
        m1_rows.extend(_run_m1_group(grp, daily_map[grp], days_all))
        m2_rows.extend(_run_m2_macro(grp, daily_map[grp], macro_map[grp], days_all))

    d1 = pd.DataFrame(m1_rows)
    d2 = pd.DataFrame(m2_rows)
    p1 = ROOT / "data" / "derived" / "explore_multiday_gru_2015_2019.csv"
    p2 = ROOT / "data" / "derived" / "explore_macro_multiday_2015_2019.csv"
    d1.to_csv(p1, index=False)
    d2.to_csv(p2, index=False)
    print(f"\nSaved {len(d1)} M1 rows -> {p1.name}, {len(d2)} M2 rows -> {p2.name} in {time.time() - t0:.1f}s", flush=True)

    for label, col in (("M1 TOP 10 BY IC", "ic"), ("M1 TOP 10 BY BOTH_q80 SHARPE (swap=0)", "b80_sh0"), ("M1 TOP 10 BY BOTH_q80 SHARPE (CFD)", "b80_sh_cfd")):
        print(f"\n{'='*112}\n{label}\n{'='*112}", flush=True)
        for _, r in d1[d1[col].notna()].sort_values(col, ascending=False).head(10).iterrows():
            print(
                f"  {r['group']:6s} {r['H']:3s} {r['model']:10s} | IC={r['ic']:+.4f} [{r['ic_17']:+.3f},{r['ic_18']:+.3f},{r['ic_19']:+.3f}] gap={r['gap']:+.3f} | "
                f"B80(0/CFD): n={int(r['b80_n']):3d} R={r['b80_R0']:+.3f}/{r['b80_R_cfd']:+.3f} sh={r['b80_sh0']:+.2f}/{r['b80_sh_cfd']:+.2f} "
                f"p={r['b80_p0']:.3f}/{r['b80_p_cfd']:.3f} yr={r['b80_yr0']} sym={r['b80_sym0']}",
                flush=True,
            )

    print(f"\n{'='*112}\nM2 MACRO TOP 10 BY BOTH_q80 SHARPE (swap=0)\n{'='*112}", flush=True)
    for _, r in d2[d2["b80_sh0"].notna()].sort_values("b80_sh0", ascending=False).head(10).iterrows():
        print(
            f"  {r['group']:6s} {r['H']:3s} {r['model']:10s} | IC={r['ic']:+.4f} [{r['ic_17']:+.3f},{r['ic_18']:+.3f},{r['ic_19']:+.3f}] gap={r['gap']:+.3f} | "
            f"B80(0/CFD): n={int(r['b80_n']):3d} sh={r['b80_sh0']:+.2f}/{r['b80_sh_cfd']:+.2f} p={r['b80_p0']:.3f}/{r['b80_p_cfd']:.3f} yr={r['b80_yr0']} sym={r['b80_sym0']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
