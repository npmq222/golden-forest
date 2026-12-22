#!/usr/bin/env python3
"""
Explore 5 Brand-New Orthogonal Structural Sleeves (2015-2019 ONLY).
ZERO OOS 2020-2024, ZERO holdout 2025+, NOTHING written to research/trials.jsonl, $0 data cost.

Sleeves:
  N1_PRE_FOMC_DRIFT       : Lucca & Moench 24h pre-FOMC drift (d_prev 14:00 NY -> d_fomc 13:55 NY)
                            on US_IDX (real ticks) & EQ_EX_US (DEUIDXEUR, GBRIDXGBP, JPNIDXJPY)
  N2_CROSS_TZ_LEAD_LAG    : ZERO-SWAP cross-timezone lead-lag:
                            N2a_US_TO_EU (03:05 NY -> 11:30 / 15:55 NY) on EU 4 indices
                            N2b_US_TO_FX_ASIA (18:05 NY -> 03:00 / 08:00 NY) on USDJPY (real ticks) & JPY_4
  N3_CAL_TOM_EOM_REBAL    : N3a_TOM_EQ (last 2 .. first 3 trading days of month) on US_IDX (ticks) & EQ_GLOBAL
                            N3b_EOM_PENSION_REBAL (last 3 trading days of month, MTD equity fade / USD hedge)
  N4_FX_GOTOBI_TOKYO_FIX  : ZERO-SWAP Japanese importer Gotobi (5/10/15/20/25/30 JST, Fri if weekend):
                            N4a_GOTOBI_PRE (18:05 NY -> 09:50 JST) & N4b_GOTOBI_POST (09:55 -> 15:00 JST)
                            on USDJPY (real ticks) & JPY_4
  N5_WEEKLY_CARRY_VRP     : Low-turnover Monday H5d weekly rebalance:
                            N5a_FX_G10_WEEKLY_XS2 (Carry 0-ML & ML across 10 G10 FX)
                            N5b_EQ_VRP_WEEKLY (VRP timing on US_IDX real ticks)

Master Integration (2017-2019 common calendar):
  Loads exact daily returns of proven Core Tick sleeves S1_FX_TICK_H2d (RankIC/MLP_RG) and
  S2_US_MACRO_TICK_H1d (RankIC), prints full correlation matrix & combined causal portfolios
  (EW & InvVol120d, swap 0x/1x/2x, noTop3, yr [17,18,19], p_sign_perm, blkShuf100).
"""

from __future__ import annotations

import datetime
import math
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_TAB_COLS,
    MACRO_EV_COLS,
    MACRO_TYPE_COLS,
    TICK_SIZE,
    _comm_per_m,
    _market_kind,
    _swap_cost_frac,
)
from goldenforest.features import months_between  # noqa: E402
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
DATA_START = datetime.date(2015, 1, 1)
DATA_END = datetime.date(2019, 12, 31)
EVAL_YEARS = (2017, 2018, 2019)
ALL_YEARS = (2015, 2016, 2017, 2018, 2019)
SEEDS = (0, 1, 2)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

US_IDX = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")
EQ_EX_US = ("DEUIDXEUR", "GBRIDXGBP", "JPNIDXJPY")
EU_4 = ("DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR", "FRAIDXEUR")
JPY_4 = ("USDJPY", "EURJPY", "AUDJPY", "GBPJPY")
TICK_SYMS = set(US_IDX) | {"EURUSD", "USDJPY", "XAUUSD"}


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _jst_ms(d: datetime.date, h: int, m: int = 0) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, h, m, tzinfo=TOKYO).timestamp() * 1000)


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _valid_days(start: datetime.date, end: datetime.date, mkt: str = "fx") -> list[datetime.date]:
    out, d = [], start
    while d <= end:
        if not skip_day(d, mkt):
            out.append(d)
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


def _no_top3(v: np.ndarray) -> float:
    if len(v) < 25:
        return math.nan
    return _sharpe(np.delete(v, np.argsort(v)[-3:]))


def _p_sign_perm(dv: np.ndarray, n_perm: int = 1000, seed: int = 123) -> float:
    nz = dv[dv != 0.0]
    if len(nz) < 10:
        return 1.0
    obs = float(nz.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _block_shuffle_p_emp(dv_mat: np.ndarray, weights: np.ndarray, n_shuf: int = 100, block: int = 5, seed: int = 77) -> tuple[float, float, float]:
    T, K = dv_mat.shape
    obs_sh = _sharpe(dv_mat @ weights)
    if not np.isfinite(obs_sh):
        return 1.0, math.nan, math.nan
    rng = np.random.default_rng(seed)
    n_blk = (T + block - 1) // block
    nulls = np.empty(n_shuf, dtype=np.float64)
    for b in range(n_shuf):
        flips = rng.choice(np.array([-1.0, 1.0]), size=(n_blk, K))
        rep = np.repeat(flips, block, axis=0)[:T, :]
        nulls[b] = _sharpe((dv_mat * rep) @ weights)
    return float((np.sum(nulls >= obs_sh) + 1) / (n_shuf + 1)), float(np.nanmean(nulls)), float(np.nanmax(nulls))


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
    tr_start = _utc_ms(2015, 1, 1)
    cuts = []
    for y in EVAL_YEARS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            cuts.append((tr_start, cut, end))
    return cuts


def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med)
    Xe = np.where(np.isfinite(X_ev), X_ev, med)
    mu = Xt.mean(axis=0)
    sd = np.where(Xt.std(axis=0) > 1e-12, Xt.std(axis=0), 1.0)
    return Xt, Xe, np.clip((Xt - mu) / sd, -5.0, 5.0), np.clip((Xe - mu) / sd, -5.0, 5.0)


def _fit_pred(mn: str, Xt, Xe, Xtz, Xez, y_tr, w_tr, seed: int):
    if mn == "RankIC":
        ics = np.array([_spearman(Xtz[:, j], y_tr, min_n=25) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        dn = float(np.sum(np.abs(ics)))
        return ((Xtz @ ics) / dn, (Xez @ ics) / dn) if dn > 1e-12 else (np.zeros(len(Xt)), np.zeros(len(Xe)))
    if mn == "Ridge_1e4":
        ws = np.sqrt(w_tr)
        Xw, yw = Xtz * ws[:, None], y_tr * ws
        alpha = 1e4 if len(y_tr) > 2000 else 1e3
        beta = np.linalg.solve(Xw.T @ Xw + alpha * np.eye(Xtz.shape[1]), Xw.T @ yw)
        return Xtz @ beta, Xez @ beta
    if mn == "LGB_Huber":
        m = lgb.LGBMRegressor(
            objective="huber", n_estimators=150, learning_rate=0.03,
            num_leaves=7, max_depth=3, min_child_samples=max(25, min(80, len(y_tr) // 25)),
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=15.0, n_jobs=-1, verbose=-1, random_state=seed,
        )
        m.fit(Xt, y_tr, sample_weight=w_tr)
        return m.predict(Xt), m.predict(Xe)
    if mn == "MLP_RG":
        qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=seed)
        Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
        Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
        m = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
            n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=seed,
        )
        m.fit(Xq_tr, y_tr)
        return m.predict(Xq_tr), m.predict(Xq_ev)
    raise ValueError(mn)


def _load_m1_arrays(sym: str, months: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load strictly causal 2014-12..2019-12 M1 bid_open/ask_open arrays (holdout refused)."""
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: holdout month")
    lim = min(exploration_end_ms(), MAX_2019_END_MS)
    parts = []
    cols = ["ts_ms", "bid_open", "ask_open"]
    for mo in months:
        ft = ROOT / "data" / "derived" / "m1_ticks" / sym / f"{mo}.parquet"
        fb = ROOT / "data" / "dukascopy_m1" / sym / f"{mo}.parquet"
        if ft.exists():
            parts.append(pl.read_parquet(ft, columns=cols).select(
                pl.col("ts_ms").cast(pl.Int64), pl.col("bid_open").cast(pl.Float64), pl.col("ask_open").cast(pl.Float64)
            ))
        elif fb.exists():
            parts.append(
                pl.read_parquet(fb, columns=[*cols, "bid_vol", "ask_vol"])
                .filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
                .select(pl.col("ts_ms").cast(pl.Int64), pl.col("bid_open").cast(pl.Float64), pl.col("ask_open").cast(pl.Float64))
            )
    df = pl.concat(parts).filter((pl.col("ts_ms") < lim) & (pl.col("bid_open") > 0) & (pl.col("ask_open") > 0)).sort("ts_ms")
    return df["ts_ms"].to_numpy().astype(np.int64), df["bid_open"].to_numpy().astype(np.float64), df["ask_open"].to_numpy().astype(np.float64)


def _fill_m1_window(ts, bo, ao, sym: str, dec_ms: int, ex_ms: int, y3m: float, max_entry_lag: int = 300_000, max_exit_lag: int = 3_600_000):
    """Return dict(ok, r_l0, r_s0, r_l1, r_s1, r_l2, r_s2, e_ms, x_ms, n_nights) using M1 bid/ask."""
    i0 = int(np.searchsorted(ts, dec_ms, side="left"))
    if i0 >= len(ts) or (int(ts[i0]) - dec_ms) > max_entry_lag:
        return None
    i1 = int(np.searchsorted(ts, ex_ms, side="left"))
    if i1 >= len(ts) or (int(ts[i1]) - ex_ms) > max_exit_lag or int(ts[i1]) <= int(ts[i0]):
        return None
    e_ms, x_ms = int(ts[i0]), int(ts[i1])
    eb, ea = float(bo[i0]), float(ao[i0])
    xb, xa = float(bo[i1]), float(ao[i1])
    comm_rt = 2.0 * _comm_per_m(sym) / 1e6
    gl = (xb - ea) / ea - comm_rt
    gs = -(xa - eb) / eb - comm_rt
    ng = rollovers(e_ms, x_ms)
    swl = _swap_cost_frac(sym, 1, ng, y3m, 1.0)
    sws = _swap_cost_frac(sym, -1, ng, y3m, 1.0)
    return {"e_ms": e_ms, "x_ms": x_ms, "n_nights": ng,
            "gl": gl, "gs": gs, "gl1": gl - swl, "gs1": gs - sws, "gl2": gl - 2 * swl, "gs2": gs - 2 * sws}


def _fill_tick_windows_batch(sym: str, windows: list[tuple[int, int, float]]) -> list[dict | None]:
    """Batch exact real-tick `fill.py` execution by month (spill-over 3 days into next month)."""
    lim = min(exploration_end_ms(), MAX_2019_END_MS)
    costs = Costs(tick=TICK_SIZE[sym], commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)
    by_ym: dict[str, list[int]] = {}
    for idx, (dec, ex, _) in enumerate(windows):
        ym = datetime.datetime.fromtimestamp(dec / 1000, tz=datetime.timezone.utc).strftime("%Y-%m")
        by_ym.setdefault(ym, []).append(idx)
    res: list[dict | None] = [None] * len(windows)
    for ym, idxs in by_ym.items():
        if is_holdout_month(ym):
            raise PermissionError(f"holdout month {ym}")
        p = ROOT / "data" / "dukascopy" / sym / f"{ym}.parquet"
        if not p.exists():
            continue
        dfs = [pl.read_parquet(p, columns=["ts_ms", "bid", "ask"])]
        y, m = int(ym[:4]), int(ym[5:7])
        nxt = f"{y+1}-01" if m == 12 else f"{y}-{m+1:02d}"
        if not is_holdout_month(nxt):
            pn = ROOT / "data" / "dukascopy" / sym / f"{nxt}.parquet"
            if pn.exists():
                end_n = _utc_ms(int(nxt[:4]), int(nxt[5:7]), 6)
                tn = pl.read_parquet(pn, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= end_n)
                if tn.height > 0:
                    dfs.append(tn)
        tk = pl.concat(dfs).filter(pl.col("ts_ms") < lim).sort("ts_ms")
        ts = tk["ts_ms"].to_numpy().astype(np.int64)
        bid = tk["bid"].to_numpy().astype(np.float64)
        ask = tk["ask"].to_numpy().astype(np.float64)
        for idx in idxs:
            dec, ex, y3m = windows[idx]
            i0 = int(np.searchsorted(ts, dec, "left"))
            i1 = int(np.searchsorted(ts, ex + 600_000, "right"))
            fl = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=1, decision_ms=dec, exit_ms=ex), costs)
            fs = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=-1, decision_ms=dec, exit_ms=ex), costs)
            if fl.filled and fs.filled:
                ng = rollovers(fl.entry_ms, fl.exit_ms)
                swl = _swap_cost_frac(sym, 1, ng, y3m, 1.0)
                sws = _swap_cost_frac(sym, -1, ng, y3m, 1.0)
                res[idx] = {
                    "e_ms": fl.entry_ms, "x_ms": max(fl.exit_ms, fs.exit_ms), "n_nights": ng,
                    "gl": fl.net, "gs": fs.net,
                    "gl1": fl.net - swl, "gs1": fs.net - sws,
                    "gl2": fl.net - 2 * swl, "gs2": fs.net - 2 * sws,
                }
    return res


def _y3m_lookup() -> tuple[np.ndarray, np.ndarray]:
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").sort("available_ms").filter(
        pl.col("available_ms") < MAX_2019_END_MS
    )
    return tr["available_ms"].to_numpy().astype(np.int64), tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)


def _get_y3m(tav, ty3, dec_ms: int) -> float:
    i = int(np.searchsorted(tav, dec_ms, "right")) - 1
    return float(ty3[i]) if i >= 0 else 1.0


def _fmt_0ml(label: str, df_ev: pl.DataFrame, days_5y: list[str], days_3y: list[str], r_cols: tuple[str, str, str], sign: int = 1) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate a deterministic 0-ML rule (non-overlapping 1 pos/sym) on 2015-2019 & 2017-2019."""
    c0, c1, c2 = r_cols
    d = df_ev.sort("dec_ms", "symbol")
    syms = d["symbol"].to_numpy()
    dms = d["dec_ms"].to_numpy().astype(np.int64)
    ems = d["exit_ms"].to_numpy().astype(np.int64)
    dys = d["ny_date"].cast(pl.String).to_numpy()
    yrs = d["year"].to_numpy().astype(np.int32)
    r0 = sign * d[c0].to_numpy().astype(np.float64)
    r1 = sign * d[c1].to_numpy().astype(np.float64)
    r2 = sign * d[c2].to_numpy().astype(np.float64)

    def _sim(dlist, yr_filter=None):
        busy: dict[str, int] = {}
        td, tr0, tr1, tr2 = [], [], [], []
        for i in range(len(dms)):
            if yr_filter is not None and yrs[i] not in yr_filter:
                continue
            s = str(syms[i])
            if dms[i] < busy.get(s, -1) or ems[i] <= dms[i] or not np.isfinite(r0[i]):
                continue
            td.append(str(dys[i])); tr0.append(float(r0[i])); tr1.append(float(r1[i])); tr2.append(float(r2[i]))
            busy[s] = int(ems[i])
        da = np.asarray(td)
        return (
            _daily_series(dlist, da, np.asarray(tr0)),
            _daily_series(dlist, da, np.asarray(tr1)),
            _daily_series(dlist, da, np.asarray(tr2)),
            np.asarray(tr0),
        )

    dv5_0, dv5_1, dv5_2, ra5 = _sim(days_5y, None)
    dv3_0, dv3_1, dv3_2, ra3 = _sim(days_3y, set(EVAL_YEARS))
    yr5 = [_sharpe(dv5_0[[k for k, ds in enumerate(days_5y) if ds.startswith(f"{y}-")]]) for y in ALL_YEARS]
    pos5 = sum(1 for x in yr5 if np.isfinite(x) and x > 0)
    sh5_0, sh5_1, sh5_2 = _sharpe(dv5_0), _sharpe(dv5_1), _sharpe(dv5_2)
    sh3_0, sh3_1, sh3_2 = _sharpe(dv3_0), _sharpe(dv3_1), _sharpe(dv3_2)
    p5 = _p_sign_perm(dv5_0, 1000, 123)
    p3 = _p_sign_perm(dv3_0, 1000, 123)
    nt3 = _no_top3(dv3_0)
    mR = float(ra5.mean()) if len(ra5) else math.nan
    print(
        f"  {label:30s} | 5y(15-19): n={len(ra5):4d} R={mR:+.3f} sh={sh5_0:+.2f}/{sh5_1:+.2f}/{sh5_2:+.2f} p={p5:.3f} ({pos5}/5+) "
        f"[{','.join(f'{x:+.2f}' if np.isfinite(x) else 'nan' for x in yr5)}] | "
        f"3y(17-19): n={len(ra3):4d} sh={sh3_0:+.2f}/{sh3_1:+.2f}/{sh3_2:+.2f} p={p3:.3f} noT3={nt3:+.2f}",
        flush=True,
    )
    row = {
        "sleeve": label, "kind": "0ML", "n_5y": len(ra5), "mean_R_5y": mR,
        "sh5_0x": sh5_0, "sh5_1x": sh5_1, "sh5_2x": sh5_2, "p5_0x": p5, "pos_yr5": pos5,
        "n_3y": len(ra3), "sh3_0x": sh3_0, "sh3_1x": sh3_1, "sh3_2x": sh3_2, "p3_0x": p3, "noTop3_3y": nt3,
    }
    return row, {"0x": dv3_0, "1x": dv3_1, "2x": dv3_2}


def _eval_ml(label: str, df: pl.DataFrame, feat_cols: list[str], days_3y: list[str], models: tuple[str, ...] = ("RankIC", "Ridge_1e4"), r_pair_prefix: tuple[str, str] = ("r_l", "r_s"), use_b80: bool = True) -> tuple[list[dict], dict[str, dict[str, np.ndarray]]]:
    d = df.sort("dec_ms", "symbol")
    X_all = d.select(feat_cols).to_numpy().astype(np.float64)
    dms = d["dec_ms"].to_numpy().astype(np.int64)
    ems = d["exit_ms"].to_numpy().astype(np.int64)
    dys = d["ny_date"].cast(pl.String).to_numpy()
    yrs = d["year"].to_numpy().astype(np.int32)
    syms = d["symbol"].to_numpy()
    pl0, ps0 = r_pair_prefix
    rl0, rs0 = d[f"{pl0}0"].to_numpy(), d[f"{ps0}0"].to_numpy()
    rl1, rs1 = d[f"{pl0}1"].to_numpy(), d[f"{ps0}1"].to_numpy()
    rl2, rs2 = d[f"{pl0}2"].to_numpy(), d[f"{ps0}2"].to_numpy()
    y_all = 0.5 * (rl0 - rs0)

    ev_mask = np.isin(yrs, EVAL_YEARS)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(y_all), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    preds_map = {m: np.full(len(ev_idx), np.nan) for m in models}
    gaps_map = {m: [] for m in models}

    for tr_s, cut, end in _fold_cuts():
        tr_m = (dms >= tr_s) & (ems > 0) & (ems < cut) & np.isfinite(y_all)
        ev_m = (dms >= cut) & (dms < end) & ev_mask
        if tr_m.sum() < 40 or ev_m.sum() == 0:
            continue
        Xt, Xe, Xtz, Xez = _prep_xy(X_all[tr_m], X_all[ev_m])
        y_tr = y_all[tr_m]
        _, inv, cnts = np.unique(dys[tr_m], return_inverse=True, return_counts=True)
        w_tr = 1.0 / cnts[inv].astype(np.float64)
        ep_idx = ev_pos[ev_m]
        for mn in models:
            ms = (0,) if mn in ("RankIC", "Ridge_1e4") else SEEDS
            ta, ea = np.zeros(len(y_tr)), np.zeros(len(ep_idx))
            for sd in ms:
                tp, ep = _fit_pred(mn, Xt, Xe, Xtz, Xez, y_tr, w_tr, sd)
                ta += tp; ea += ep
            ta /= len(ms); ea /= len(ms)
            preds_map[mn][ep_idx] = ea
            it, ie = _spearman(ta, y_tr, 20), _spearman(ea, y_all[ev_m], 20)
            if np.isfinite(it) and np.isfinite(ie):
                gaps_map[mn].append(it - ie)

    rows, dvs = [], {}
    ev_y, ev_d, ev_yr = y_all[ev_idx], dys[ev_idx], yrs[ev_idx]
    ev_s, ev_dm, ev_em = syms[ev_idx], dms[ev_idx], ems[ev_idx]
    for mn in models:
        p = preds_map[mn]
        ic = _spearman(p, ev_y, 20)
        yic = [_spearman(p[ev_yr == y], ev_y[ev_yr == y], 15) for y in EVAL_YEARS]
        gap = float(np.nanmean(gaps_map[mn])) if gaps_map[mn] else math.nan
        rk = _causal_roll_ranks(p, ev_d, 120) if use_b80 else None
        dvs[mn] = {}
        shs, ps, nt = {}, {}, 0
        for tag, (rp, rn) in (("0x", (rl0[ev_idx], rs0[ev_idx])), ("1x", (rl1[ev_idx], rs1[ev_idx])), ("2x", (rl2[ev_idx], rs2[ev_idx]))):
            busy: dict[str, int] = {}
            td, tr = [], []
            for i in range(len(ev_dm)):
                s = str(ev_s[i])
                if ev_dm[i] < busy.get(s, -1) or ev_em[i] <= ev_dm[i]:
                    continue
                if use_b80:
                    if not np.isfinite(rk[i]):
                        continue
                    if rk[i] >= 0.80 and np.isfinite(rp[i]):
                        td.append(str(ev_d[i])); tr.append(float(rp[i])); busy[s] = int(ev_em[i])
                    elif rk[i] <= 0.20 and np.isfinite(rn[i]):
                        td.append(str(ev_d[i])); tr.append(float(rn[i])); busy[s] = int(ev_em[i])
                else:
                    if not np.isfinite(p[i]):
                        continue
                    if p[i] > 0 and np.isfinite(rp[i]):
                        td.append(str(ev_d[i])); tr.append(float(rp[i])); busy[s] = int(ev_em[i])
                    elif p[i] < 0 and np.isfinite(rn[i]):
                        td.append(str(ev_d[i])); tr.append(float(rn[i])); busy[s] = int(ev_em[i])
            dv = _daily_series(days_3y, np.asarray(td), np.asarray(tr))
            dvs[mn][tag] = dv
            shs[tag] = _sharpe(dv)
            ps[tag] = _p_sign_perm(dv, 1000, 123)
            if tag == "0x":
                nt = len(tr)
        nt3 = _no_top3(dvs[mn]["0x"])
        yr3 = [_sharpe(dvs[mn]["0x"][[k for k, ds in enumerate(days_3y) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
        print(
            f"  {label+'|'+mn:30s} | IC={ic:+.4f} [{yic[0]:+.2f},{yic[1]:+.2f},{yic[2]:+.2f}] gap={gap:+.2f} | "
            f"3y: n={nt:4d} sh={shs['0x']:+.2f}/{shs['1x']:+.2f}/{shs['2x']:+.2f} p={ps['0x']:.3f} noT3={nt3:+.2f} "
            f"yr=[{yr3[0]:+.2f},{yr3[1]:+.2f},{yr3[2]:+.2f}]",
            flush=True,
        )
        rows.append({
            "sleeve": f"{label}|{mn}", "kind": "ML", "n_5y": None, "mean_R_5y": None,
            "sh5_0x": None, "sh5_1x": None, "sh5_2x": None, "p5_0x": None, "pos_yr5": None,
            "n_3y": nt, "sh3_0x": shs["0x"], "sh3_1x": shs["1x"], "sh3_2x": shs["2x"], "p3_0x": ps["0x"], "noTop3_3y": nt3,
            "ic_3y": ic,
        })
    return rows, dvs


def _is_gotobi_jst(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.day in (5, 10, 15, 20, 25, 30):
        return True
    if d.weekday() == 4:  # Friday captures Saturday/Sunday Gotobi settlement
        for off in (1, 2):
            nxt = d + datetime.timedelta(days=off)
            if nxt.day in (5, 10, 15, 20, 25, 30):
                return True
    return False


def _load_core_daily_series(days_3y: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Recompute exact 2017-2019 daily return series of proven S1_FX_TICK_H2d & S2_US_MACRO_TICK_H1d."""
    d_dir = ROOT / "data" / "derived"
    out = {}

    # S1_FX_TICK_H2d (RankIC & MLP_RG)
    fx = pl.read_parquet(d_dir / "daily_panel_FX_2015_2019.parquet").filter(pl.col("no_data_H2d") == 0).sort("dec_ms", "symbol")
    for H in ("H2d",):
        fx = fx.with_columns(
            (2.0 * pl.col(f"r_long_cfd_{H}") - pl.col(f"r_long_noswap_{H}")).alias(f"r_long_cfd2_{H}"),
            (2.0 * pl.col(f"r_short_cfd_{H}") - pl.col(f"r_short_noswap_{H}")).alias(f"r_short_cfd2_{H}"),
        )
    fx = fx.rename({
        "exit_ms_H2d": "exit_ms",
        "r_long_noswap_H2d": "r_l0", "r_short_noswap_H2d": "r_s0",
        "r_long_cfd_H2d": "r_l1", "r_short_cfd_H2d": "r_s1",
        "r_long_cfd2_H2d": "r_l2", "r_short_cfd2_H2d": "r_s2",
    })
    _, dvs_s1 = _eval_ml("CORE_S1_FX_TICK_H2d", fx, DAILY_TAB_COLS, days_3y, models=("RankIC", "MLP_RG"))
    out["S1_FX_TICK_H2d|RankIC"] = dvs_s1["RankIC"]
    out["S1_FX_TICK_H2d|MLP_RG"] = dvs_s1["MLP_RG"]

    # S2_US_MACRO_TICK_H1d (RankIC)
    mac = pl.read_parquet(d_dir / "macro_multiday_US_IDX_2015_2019.parquet").filter(pl.col("no_data_H1d") == 0).sort("dec_ms", "symbol")
    mac = mac.with_columns(
        (2.0 * pl.col("r_al_cfd_H1d") - pl.col("r_al_noswap_H1d")).alias("r_al_cfd2_H1d"),
        (2.0 * pl.col("r_fade_cfd_H1d") - pl.col("r_fade_noswap_H1d")).alias("r_fade_cfd2_H1d"),
    )
    for col in MACRO_TYPE_COLS:
        if col not in mac.columns:
            mac = mac.with_columns((pl.col("event") == col[len("ev_is_"):]).cast(pl.Float64).alias(col))
    mac = mac.rename({
        "exit_ms_H1d": "exit_ms",
        "r_al_noswap_H1d": "r_l0", "r_fade_noswap_H1d": "r_s0",
        "r_al_cfd_H1d": "r_l1", "r_fade_cfd_H1d": "r_s1",
        "r_al_cfd2_H1d": "r_l2", "r_fade_cfd2_H1d": "r_s2",
    })
    _, dvs_s2 = _eval_ml("CORE_S2_US_MAC_TICK_H1d", mac, [*DAILY_TAB_COLS, *MACRO_EV_COLS, *MACRO_TYPE_COLS], days_3y, models=("RankIC",))
    out["S2_US_MACRO_TICK_H1d|RankIC"] = dvs_s2["RankIC"]
    return out


def _eval_port(pname: str, keys: list[str], dv_all: dict[str, dict[str, np.ndarray]], days_3y: list[str]) -> None:
    print(f"\n{'='*110}\n{pname}: {keys}\n{'='*110}", flush=True)
    m0 = np.column_stack([dv_all[k]["0x"] for k in keys])
    corr = np.corrcoef(m0.T)
    print("  [Corr matrix 2017-2019, swap=0x]", flush=True)
    print("  " + " " * 28 + " ".join(f"{k[:7]:>7s}" for k in keys), flush=True)
    for i, k in enumerate(keys):
        print(f"  {k:28s} " + " ".join(f"{corr[i, j]:+7.2f}" for j in range(len(keys))), flush=True)

    for wmode in ("EW", "InvVol120d"):
        for tag in ("0x", "1x", "2x"):
            mt = np.column_stack([dv_all[k][tag] for k in keys])
            T, K = mt.shape
            if wmode == "EW":
                p = mt.mean(axis=1)
                wv = np.ones(K) / K
            else:
                p = np.zeros(T)
                for t in range(T):
                    if t < 30:
                        wt = np.ones(K) / K
                    else:
                        sds = np.std(mt[max(0, t - 120):t], axis=0, ddof=1)
                        inv = np.where(sds > 1e-8, 1.0 / sds, 0.0)
                        wt = inv / inv.sum() if inv.sum() > 0 else np.ones(K) / K
                    p[t] = float(np.dot(mt[t], wt))
                wv = np.ones(K) / K
            sh = _sharpe(p)
            nt3 = _no_top3(p)
            pm = _p_sign_perm(p, 1000, 123)
            yr = [_sharpe(p[[k for k, ds in enumerate(days_3y) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
            p_emp, n_mu, n_max = _block_shuffle_p_emp(mt, wv, 100, 5, 77)
            print(
                f"  {wmode:10s} swap={tag} | sh={sh:+.2f} | noTop3={nt3:+.2f} | yr=[{yr[0]:+.2f},{yr[1]:+.2f},{yr[2]:+.2f}] | "
                f"p_sign={pm:.3f} | blkShuf100: p_emp={p_emp:.4f} null={n_mu:+.2f} max={n_max:+.2f}",
                flush=True,
            )


def main() -> None:
    t0 = time.time()
    print("=== EXPLORING 5 NEW ORTHOGONAL STRUCTURAL SLEEVES (2015-2019 ONLY) ===", flush=True)
    tav, ty3 = _y3m_lookup()
    all_months = months_between(datetime.date(2014, 12, 1), DATA_END)
    days_5y_dt = _valid_days(DATA_START, DATA_END, "fx")
    days_5y = [d.isoformat() for d in days_5y_dt]
    days_3y = [d.isoformat() for d in days_5y_dt if d.year >= 2017]
    idx_days_dt = _valid_days(DATA_START, DATA_END, "index")

    # Preload M1 arrays only for symbols we need intraday windows on
    need_m1 = sorted(set((*US_IDX, *EQ_EX_US, *EU_4, *JPY_4)))
    print(f"Loading M1 bid/ask arrays for {len(need_m1)} symbols (2014-12..2019-12)...", flush=True)
    m1_cache = {s: _load_m1_arrays(s, all_months) for s in need_m1}

    # Load cached daily panels for joining prior completed features (ZERO lookahead!)
    d_dir = ROOT / "data" / "derived"
    dp_us = pl.read_parquet(d_dir / "daily_panel_US_IDX_2015_2019.parquet")
    dp_fx10 = pl.read_parquet(d_dir / "port_daily_FX_G10_2015_2019.parquet")
    dp_eq8 = pl.read_parquet(d_dir / "port_daily_EQ_GLOBAL_2015_2019.parquet")
    sp_rth = dp_us.filter(pl.col("symbol") == "USA500IDXUSD").sort("ny_date").select("ny_date", pl.col("dec_ms").alias("sp_dec_ms"), "rth_ret", "r_1d", "close")

    # Build lookup of daily sig1d and tabular features per symbol
    dp_all_lookup = pl.concat([
        dp_eq8.select("symbol", "ny_date", "dec_ms", "sigma_1d", *DAILY_TAB_COLS),
        dp_fx10.select("symbol", "ny_date", "dec_ms", "sigma_1d", *DAILY_TAB_COLS),
    ]).unique(subset=["symbol", "ny_date"], keep="first").sort("symbol", "dec_ms")

    def _prior_feat_map(sym: str):
        sub = dp_all_lookup.filter(pl.col("symbol") == sym).sort("dec_ms")
        return sub["dec_ms"].to_numpy().astype(np.int64), sub["sigma_1d"].to_numpy().astype(np.float64), sub.select(DAILY_TAB_COLS).to_numpy().astype(np.float64)

    pfeat_cache = {s: _prior_feat_map(s) for s in need_m1}

    def _get_prior(sym: str, T_ms: int):
        dms, s1s, fmat = pfeat_cache[sym]
        j = int(np.searchsorted(dms, T_ms, side="left")) - 1
        if j < 0 or not (np.isfinite(s1s[j]) and s1s[j] > 0):
            return None, None
        return float(s1s[j]), fmat[j]

    all_rows: list[dict] = []
    dv_all: dict[str, dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------------
    # N1: PRE-FOMC DRIFT (d_prev 14:00 NY -> d_fomc 13:55 NY)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\nN1: PRE-FOMC 24H DRIFT (Lucca & Moench, 2015-2019)\n{'='*110}", flush=True)
    ev_fomc = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("scheduled") == True) & (pl.col("window_min") == 0) & (pl.col("event") == "fomc")  # noqa: E712
    )
    fomc_dates = sorted({datetime.date.fromisoformat(x) for x in ev_fomc["date"].to_list() if 2015 <= int(x[:4]) <= 2019})
    idx_pos = {d: i for i, d in enumerate(idx_days_dt)}
    for gname, syms in (("N1_PRE_FOMC_US_TICK", US_IDX), ("N1_PRE_FOMC_EX_US", EQ_EX_US)):
        recs = []
        for sym in syms:
            wins = []
            meta = []
            for d_f in fomc_dates:
                if d_f not in idx_pos or idx_pos[d_f] == 0 or is_bad_day(sym, d_f):
                    continue
                d_prev = idx_days_dt[idx_pos[d_f] - 1]
                dec = ny_ms(d_prev, 14, 0)
                ex = ny_ms(d_f, 13, 55)
                sig1, fv = _get_prior(sym, dec)
                if sig1 is None:
                    continue
                wins.append((dec, ex, _get_y3m(tav, ty3, dec)))
                meta.append((d_f, dec, ex, sig1, fv))
            fills = _fill_tick_windows_batch(sym, wins) if sym in TICK_SYMS else [_fill_m1_window(*m1_cache[sym], sym, w[0], w[1], w[2]) for w in wins]
            for (d_f, dec, ex, sig1, fv), fl in zip(meta, fills):
                if fl is None:
                    continue
                rec = {"symbol": sym, "ny_date": d_f, "year": d_f.year, "dec_ms": dec, "exit_ms": fl["x_ms"],
                       "r_l0": fl["gl"] / sig1, "r_s0": fl["gs"] / sig1,
                       "r_l1": fl["gl1"] / sig1, "r_s1": fl["gs1"] / sig1,
                       "r_l2": fl["gl2"] / sig1, "r_s2": fl["gs2"] / sig1}
                for c, val in zip(DAILY_TAB_COLS, fv):
                    rec[c] = float(val)
                recs.append(rec)
        df_n1 = pl.DataFrame(recs)
        nd_pct = 100.0 * (1.0 - df_n1.height / max(len(fomc_dates) * len(syms), 1))
        print(f"  {gname}: {df_n1.height} events ({len(fomc_dates)} FOMC dates, miss={nd_pct:.1f}%)", flush=True)
        r0, dv0 = _fmt_0ml(f"{gname}_LONG", df_n1, days_5y, days_3y, ("r_l0", "r_l1", "r_l2"), sign=1)
        all_rows.append(r0); dv_all[f"{gname}_LONG"] = dv0

    # ------------------------------------------------------------------
    # N2: CROSS-TIMEZONE LEAD-LAG (ZERO SWAP!)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\nN2: CROSS-TIMEZONE LEAD-LAG (ZERO 17:00 NY ROLLOVER = 0 SWAP!)\n{'='*110}", flush=True)
    sp_dates = sp_rth["ny_date"].to_list()
    sp_ret_map = dict(zip(sp_dates, sp_rth["rth_ret"].to_list()))
    sp_1d_map = dict(zip(sp_dates, sp_rth["r_1d"].to_list()))

    # N2a: US_TO_EU (03:05 NY -> 11:30 NY & 15:55 NY)
    for ex_h, ex_m, htag in ((11, 30, "1130"), (15, 55, "1555")):
        recs = []
        for sym in EU_4:
            ts, bo, ao = m1_cache[sym]
            for i in range(1, len(idx_days_dt)):
                d_prev, d = idx_days_dt[i - 1], idx_days_dt[i]
                if d.year < 2015 or is_bad_day(sym, d):
                    continue
                spr = sp_ret_map.get(d_prev)
                if spr is None or not np.isfinite(spr) or spr == 0.0:
                    continue
                dec = ny_ms(d, 3, 5)
                ex = ny_ms(d, ex_h, ex_m)
                sig1, fv = _get_prior(sym, dec)
                if sig1 is None:
                    continue
                fl = _fill_m1_window(ts, bo, ao, sym, dec, ex, 0.0, max_entry_lag=600_000, max_exit_lag=1_800_000)
                if fl is None:
                    continue
                R = sig1 * math.sqrt((ex_h * 60 + ex_m - 185) / 840.0)
                # 02:00..03:05 open shock
                i_op = int(np.searchsorted(ts, ny_ms(d, 2, 0), "left"))
                i_dc = int(np.searchsorted(ts, dec, "right")) - 1
                eu_op = math.log(((bo[i_dc] + ao[i_dc]) / 2.0) / ((bo[i_op] + ao[i_op]) / 2.0)) / max(R, 1e-8) if (0 <= i_op <= i_dc < len(ts)) else 0.0
                sgn = 1 if spr > 0 else -1
                rec = {"symbol": sym, "ny_date": d, "year": d.year, "dec_ms": dec, "exit_ms": fl["x_ms"],
                       "r_l0": fl["gl"] / R, "r_s0": fl["gs"] / R,
                       "r_l1": fl["gl1"] / R, "r_s1": fl["gs1"] / R,
                       "r_l2": fl["gl2"] / R, "r_s2": fl["gs2"] / R,
                       "r_fol0": (fl["gl"] if sgn > 0 else fl["gs"]) / R,
                       "r_fol1": (fl["gl1"] if sgn > 0 else fl["gs1"]) / R,
                       "r_fol2": (fl["gl2"] if sgn > 0 else fl["gs2"]) / R,
                       "r_fade0": (fl["gs"] if sgn > 0 else fl["gl"]) / R,
                       "r_fade1": (fl["gs1"] if sgn > 0 else fl["gl1"]) / R,
                       "r_fade2": (fl["gs2"] if sgn > 0 else fl["gl2"]) / R,
                       "sp_rth_z": float(np.clip(spr / max(sig1, 1e-6), -5, 5)),
                       "eu_open_z": float(np.clip(eu_op, -5, 5))}
                for c, val in zip(DAILY_TAB_COLS, fv):
                    rec[c] = float(val)
                recs.append(rec)
        df_n2a = pl.DataFrame(recs)
        nm = f"N2a_US_TO_EU_{htag}"
        r0, dv0 = _fmt_0ml(f"{nm}_FOL", df_n2a, days_5y, days_3y, ("r_fol0", "r_fol1", "r_fol2"), sign=1)
        rf, dvf = _fmt_0ml(f"{nm}_FADE", df_n2a, days_5y, days_3y, ("r_fade0", "r_fade1", "r_fade2"), sign=1)
        all_rows.extend([r0, rf]); dv_all[f"{nm}_FOL"] = dv0; dv_all[f"{nm}_FADE"] = dvf
        rm, dvm = _eval_ml(nm, df_n2a, [*DAILY_TAB_COLS, "sp_rth_z", "eu_open_z"], days_3y, models=("RankIC", "Ridge_1e4", "LGB_Huber"))
        all_rows.extend(rm)
        for k, v in dvm.items():
            dv_all[f"{nm}|{k}"] = v

    # N2b: US_TO_FX_ASIA (18:05 NY -> 03:00 NY & 08:00 NY, ZERO SWAP!)
    for ex_h, ex_m, htag in ((3, 0, "0300"), (8, 0, "0800")):
        recs = []
        for sym in JPY_4:
            wins, meta = [], []
            for i in range(len(days_5y_dt) - 1):
                d, d_nxt = days_5y_dt[i], days_5y_dt[i + 1]
                if d.weekday() >= 4 or is_bad_day(sym, d):  # skip Friday 18:05 (closed)
                    continue
                spr = sp_ret_map.get(d)
                if spr is None or not np.isfinite(spr) or spr == 0.0:
                    continue
                dec = ny_ms(d, 18, 5)
                ex = ny_ms(d + datetime.timedelta(days=1), ex_h, ex_m)
                sig1, fv = _get_prior(sym, dec)
                if sig1 is None:
                    continue
                wins.append((dec, ex, 0.0))
                meta.append((d, dec, ex, sig1, fv, spr))
            fills = _fill_tick_windows_batch(sym, wins) if sym in TICK_SYMS else [_fill_m1_window(*m1_cache[sym], sym, w[0], w[1], 0.0, 600_000, 1_800_000) for w in wins]
            for (d, dec, ex, sig1, fv, spr), fl in zip(meta, fills):
                if fl is None:
                    continue
                R = sig1 * math.sqrt(((ex_h + 24) * 60 + ex_m - 1085) / 1440.0)
                sgn = 1 if spr > 0 else -1
                rec = {"symbol": sym, "ny_date": d, "year": d.year, "dec_ms": dec, "exit_ms": fl["x_ms"],
                       "r_l0": fl["gl"] / R, "r_s0": fl["gs"] / R,
                       "r_l1": fl["gl1"] / R, "r_s1": fl["gs1"] / R,
                       "r_l2": fl["gl2"] / R, "r_s2": fl["gs2"] / R,
                       "r_fol0": (fl["gl"] if sgn > 0 else fl["gs"]) / R,
                       "r_fol1": (fl["gl1"] if sgn > 0 else fl["gs1"]) / R,
                       "r_fol2": (fl["gl2"] if sgn > 0 else fl["gs2"]) / R,
                       "r_fade0": (fl["gs"] if sgn > 0 else fl["gl"]) / R,
                       "r_fade1": (fl["gs1"] if sgn > 0 else fl["gl1"]) / R,
                       "r_fade2": (fl["gs2"] if sgn > 0 else fl["gl2"]) / R,
                       "sp_rth_z": float(np.clip(spr / 0.008, -5, 5))}
                for c, val in zip(DAILY_TAB_COLS, fv):
                    rec[c] = float(val)
                recs.append(rec)
        df_n2b = pl.DataFrame(recs)
        nm = f"N2b_US_FX_ASIA_{htag}"
        r0, dv0 = _fmt_0ml(f"{nm}_FOL", df_n2b, days_5y, days_3y, ("r_fol0", "r_fol1", "r_fol2"), sign=1)
        rf, dvf = _fmt_0ml(f"{nm}_FADE", df_n2b, days_5y, days_3y, ("r_fade0", "r_fade1", "r_fade2"), sign=1)
        all_rows.extend([r0, rf]); dv_all[f"{nm}_FOL"] = dv0; dv_all[f"{nm}_FADE"] = dvf
        rm, dvm = _eval_ml(nm, df_n2b, [*DAILY_TAB_COLS, "sp_rth_z"], days_3y, models=("RankIC", "Ridge_1e4", "LGB_Huber"))
        all_rows.extend(rm)
        for k, v in dvm.items():
            dv_all[f"{nm}|{k}"] = v

    # ------------------------------------------------------------------
    # N3: CALENDAR TOM EQUITY + EOM PENSION REBALANCING
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\nN3: TURN-OF-MONTH (TOM) & END-OF-MONTH PENSION REBALANCING (2015-2019)\n{'='*110}", flush=True)
    # Build deterministic trading-day-of-month index on NYSE calendar
    by_ym_d: dict[tuple[int, int], list[datetime.date]] = {}
    for d in idx_days_dt:
        by_ym_d.setdefault((d.year, d.month), []).append(d)
    tom_dates = set()
    eom3_dates = set()
    for ym, dlist in by_ym_d.items():
        tom_dates.update(dlist[-2:])
        tom_dates.update(dlist[:3])
        eom3_dates.update(dlist[-3:])

    # N3a: TOM US_IDX (real ticks, H1d from cached daily_panel_US_IDX)
    dp_us_tom = dp_us.filter((pl.col("no_data_H1d") == 0) & pl.col("ny_date").is_in(list(tom_dates))).with_columns(
        (2.0 * pl.col("r_long_cfd_H1d") - pl.col("r_long_noswap_H1d")).alias("r_l2"),
        pl.col("exit_ms_H1d").alias("exit_ms"),
        pl.col("r_long_noswap_H1d").alias("r_l0"),
        pl.col("r_long_cfd_H1d").alias("r_l1"),
    )
    r_tom_us, dv_tom_us = _fmt_0ml("N3a_TOM_US_TICK_H1d_L", dp_us_tom, days_5y, days_3y, ("r_l0", "r_l1", "r_l2"), sign=1)
    all_rows.append(r_tom_us); dv_all["N3a_TOM_US_TICK_H1d_L"] = dv_tom_us

    dp_eq_tom = dp_eq8.filter((pl.col("no_data_H1d") == 0) & pl.col("ny_date").is_in(list(tom_dates))).with_columns(
        pl.col("exit_ms_H1d").alias("exit_ms"),
        pl.col("r_long_noswap_H1d").alias("r_l0"),
        pl.col("r_long_cfd_H1d").alias("r_l1"),
        pl.col("r_long_cfd2_H1d").alias("r_l2"),
    )
    r_tom_eq, dv_tom_eq = _fmt_0ml("N3a_TOM_EQ8_H1d_L", dp_eq_tom, days_5y, days_3y, ("r_l0", "r_l1", "r_l2"), sign=1)
    all_rows.append(r_tom_eq); dv_all["N3a_TOM_EQ8_H1d_L"] = dv_tom_eq

    # N3b: EOM Pension Rebalancing — strictly causal MTD SP500 return
    sp_mtd = (
        sp_rth.sort("ny_date")
        .with_columns(pl.col("ny_date").dt.strftime("%Y-%m").alias("_ym"))
        .with_columns(pl.col("close").first().over("_ym").alias("_m_first"))
        .with_columns((pl.col("close") / pl.col("_m_first")).log().alias("sp_mtd_ret"))
    )
    mtd_map = dict(zip(sp_mtd["ny_date"].to_list(), sp_mtd["sp_mtd_ret"].to_list()))

    eom_us = dp_us.filter((pl.col("no_data_H1d") == 0) & pl.col("ny_date").is_in(list(eom3_dates))).to_dicts()
    recs_eom_us = []
    for rw in eom_us:
        mret = mtd_map.get(rw["ny_date"], 0.0)
        if not np.isfinite(mret) or mret == 0.0:
            continue
        sgn = -1 if mret > 0 else 1  # Fade MTD equity move (pension rebalancing)
        rl0, rs0 = rw["r_long_noswap_H1d"], rw["r_short_noswap_H1d"]
        rl1, rs1 = rw["r_long_cfd_H1d"], rw["r_short_cfd_H1d"]
        rl2, rs2 = 2.0 * rl1 - rl0, 2.0 * rs1 - rs0
        recs_eom_us.append({
            "symbol": rw["symbol"], "ny_date": rw["ny_date"], "year": rw["year"],
            "dec_ms": rw["dec_ms"], "exit_ms": rw["exit_ms_H1d"],
            "rf0": rl0 if sgn > 0 else rs0, "rf1": rl1 if sgn > 0 else rs1, "rf2": rl2 if sgn > 0 else rs2,
        })
    r_eu, dv_eu = _fmt_0ml("N3b_EOM_US_FADE_H1d", pl.DataFrame(recs_eom_us), days_5y, days_3y, ("rf0", "rf1", "rf2"), sign=1)
    all_rows.append(r_eu); dv_all["N3b_EOM_US_FADE_H1d"] = dv_eu

    # EOM FX USD hedging flow: if US equities outperformed MTD (mret > 0), foreign investors sell USD -> short USD vs quote-USD pairs (long EUR/GBP/AUD/NZD)
    eom_fx = dp_fx10.filter((pl.col("no_data_H1d") == 0) & pl.col("ny_date").is_in(list(eom3_dates))).to_dicts()
    recs_eom_fx = []
    for rw in eom_fx:
        sym = rw["symbol"]
        if sym in ("EURJPY", "GBPJPY", "AUDJPY"):
            continue
        mret = mtd_map.get(rw["ny_date"], 0.0)
        if not np.isfinite(mret) or mret == 0.0:
            continue
        # Sell USD when US equities up: Long EURUSD/GBPUSD/AUDUSD/NZDUSD, Short USDJPY/USDCAD/USDCHF
        usd_base = sym in ("USDJPY", "USDCAD", "USDCHF")
        sgn = (-1 if usd_base else 1) if mret > 0 else (1 if usd_base else -1)
        rl0, rs0 = rw["r_long_noswap_H1d"], rw["r_short_noswap_H1d"]
        rl1, rs1 = rw["r_long_cfd_H1d"], rw["r_short_cfd_H1d"]
        rl2, rs2 = rw["r_long_cfd2_H1d"], rw["r_short_cfd2_H1d"]
        recs_eom_fx.append({
            "symbol": sym, "ny_date": rw["ny_date"], "year": rw["year"],
            "dec_ms": rw["dec_ms"], "exit_ms": rw["exit_ms_H1d"],
            "rf0": rl0 if sgn > 0 else rs0, "rf1": rl1 if sgn > 0 else rs1, "rf2": rl2 if sgn > 0 else rs2,
        })
    r_efx, dv_efx = _fmt_0ml("N3b_EOM_FX_USDHEDGE_H1d", pl.DataFrame(recs_eom_fx), days_5y, days_3y, ("rf0", "rf1", "rf2"), sign=1)
    all_rows.append(r_efx); dv_all["N3b_EOM_FX_USDHEDGE_H1d"] = dv_efx

    # ------------------------------------------------------------------
    # N4: JAPANESE GOTOBI TOKYO 09:55 JST FIXING (ZERO SWAP!)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\nN4: FX GOTOBI TOKYO 09:55 JST FIXING (ZERO 17:00 NY ROLLOVER = 0 SWAP!)\n{'='*110}", flush=True)
    jst_days = [d for d in (DATA_START + datetime.timedelta(days=k) for k in range((DATA_END - DATA_START).days + 1)) if d.weekday() < 5]
    for gname, syms in (("N4_USDJPY_TICK", ("USDJPY",)), ("N4_JPY4", JPY_4)):
        recs_pre, recs_post = [], []
        for sym in syms:
            w_pre, m_pre, w_post, m_post = [], [], [], []
            for d_jst in jst_days:
                if is_bad_day(sym, d_jst) or skip_day(d_jst, "fx"):
                    continue
                is_g = _is_gotobi_jst(d_jst)
                # Entry strictly after 17:00 NY rollover: 18:05 NY of (d_jst - 1) = 07:05 or 08:05 JST on d_jst
                dec_pre = ny_ms(d_jst - datetime.timedelta(days=1), 18, 5)
                ex_pre = _jst_ms(d_jst, 9, 50)
                dec_post = _jst_ms(d_jst, 9, 55)
                ex_post = _jst_ms(d_jst, 15, 0)
                sig1, _ = _get_prior(sym, dec_pre)
                if sig1 is None:
                    continue
                w_pre.append((dec_pre, ex_pre, 0.0)); m_pre.append((d_jst, dec_pre, ex_pre, sig1, is_g))
                w_post.append((dec_post, ex_post, 0.0)); m_post.append((d_jst, dec_post, ex_post, sig1, is_g))
            f_pre = _fill_tick_windows_batch(sym, w_pre) if sym in TICK_SYMS else [_fill_m1_window(*m1_cache[sym], sym, w[0], w[1], 0.0, 600_000, 1_800_000) for w in w_pre]
            f_post = _fill_tick_windows_batch(sym, w_post) if sym in TICK_SYMS else [_fill_m1_window(*m1_cache[sym], sym, w[0], w[1], 0.0, 600_000, 1_800_000) for w in w_post]
            for (d_jst, dec, ex, sig1, is_g), fl in zip(m_pre, f_pre):
                if fl is None:
                    continue
                R = sig1 * math.sqrt(2.5 / 24.0)
                recs_pre.append({"symbol": sym, "ny_date": d_jst, "year": d_jst.year, "dec_ms": dec, "exit_ms": fl["x_ms"],
                                 "is_g": is_g, "r0": fl["gl"] / R, "r1": fl["gl1"] / R, "r2": fl["gl2"] / R})
            for (d_jst, dec, ex, sig1, is_g), fl in zip(m_post, f_post):
                if fl is None:
                    continue
                R = sig1 * math.sqrt(5.0 / 24.0)
                recs_post.append({"symbol": sym, "ny_date": d_jst, "year": d_jst.year, "dec_ms": dec, "exit_ms": fl["x_ms"],
                                  "is_g": is_g, "r0": fl["gs"] / R, "r1": fl["gs1"] / R, "r2": fl["gs2"] / R})
        dp_pre = pl.DataFrame(recs_pre)
        dp_post = pl.DataFrame(recs_post)
        r1, d1 = _fmt_0ml(f"{gname}_PRE_GOTOBI_L", dp_pre.filter(pl.col("is_g")), days_5y, days_3y, ("r0", "r1", "r2"), sign=1)
        _fmt_0ml(f"{gname}_PRE_OTHER_L", dp_pre.filter(~pl.col("is_g")), days_5y, days_3y, ("r0", "r1", "r2"), sign=1)
        r2, d2 = _fmt_0ml(f"{gname}_POST_GOTOBI_S", dp_post.filter(pl.col("is_g")), days_5y, days_3y, ("r0", "r1", "r2"), sign=1)
        _fmt_0ml(f"{gname}_POST_OTHER_S", dp_post.filter(~pl.col("is_g")), days_5y, days_3y, ("r0", "r1", "r2"), sign=1)
        all_rows.extend([r1, r2])
        dv_all[f"{gname}_PRE_GOTOBI_L"] = d1
        dv_all[f"{gname}_POST_GOTOBI_S"] = d2

    # ------------------------------------------------------------------
    # N5: WEEKLY CARRY / VRP REBALANCE (MONDAYS H5d)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\nN5: LOW-TURNOVER WEEKLY (MONDAY H5d) CARRY & VRP TIMING (2015-2019)\n{'='*110}", flush=True)
    # N5a: FX_G10 weekly Carry 0-ML XS2 & ML XS2
    fx_mon = dp_fx10.filter(
        (pl.col("no_data_H5d") == 0) & (pl.col("ny_date").dt.weekday() == 1)
    ).sort("dec_ms", "symbol")
    dms_m = fx_mon["dec_ms"].to_numpy().astype(np.int64)
    syms_m = fx_mon["symbol"].to_list()
    carry = np.array([
        (_get_y3m(tav, ty3, int(dms_m[i])) if syms_m[i] in ("USDJPY", "USDCAD", "USDCHF")
         else (-_get_y3m(tav, ty3, int(dms_m[i])) if syms_m[i] in ("EURUSD", "GBPUSD", "AUDUSD", "NZDUSD") else 0.0))
        for i in range(len(syms_m))
    ], dtype=np.float64)
    fx_mon = fx_mon.with_columns(pl.Series("carry_proxy", carry))
    # 0-ML Carry XS2 (Long top-2 carry, Short bottom-2 carry)
    for tag, rlc, rsc in (("0x", "r_long_noswap_H5d", "r_short_noswap_H5d"), ("1x", "r_long_cfd_H5d", "r_short_cfd_H5d"), ("2x", "r_long_cfd2_H5d", "r_short_cfd2_H5d")):
        if tag == "0x":
            dv_c = {}
        td, tr = [], []
        for d_val, grp in fx_mon.group_by("ny_date", maintain_order=False):
            if grp.height < 6:
                continue
            g = grp.sort("carry_proxy")
            bots = g.head(2)
            tops = g.tail(2)
            ds = d_val[0].isoformat() if isinstance(d_val, tuple) else d_val.isoformat()
            for v in tops[rlc].to_list():
                if np.isfinite(v): td.append(ds); tr.append(float(v))
            for v in bots[rsc].to_list():
                if np.isfinite(v): td.append(ds); tr.append(float(v))
        dv_c[tag] = _daily_series(days_3y, np.asarray([x for x in td if x >= "2017"]), np.asarray([v for x, v in zip(td, tr) if x >= "2017"]))
        if tag == "0x":
            dv5_c = _daily_series(days_5y, np.asarray(td), np.asarray(tr))
    print(
        f"  {'N5a_FX10_WEEKLY_CARRY_XS2':30s} | 5y sh0={_sharpe(dv5_c):+.2f} | "
        f"3y sh(0/1/2x)={_sharpe(dv_c['0x']):+.2f}/{_sharpe(dv_c['1x']):+.2f}/{_sharpe(dv_c['2x']):+.2f} p={_p_sign_perm(dv_c['0x']):.3f} noT3={_no_top3(dv_c['0x']):+.2f}",
        flush=True,
    )
    dv_all["N5a_FX10_WEEKLY_CARRY_XS2"] = dv_c

    # N5a ML weekly on FX_G10 (RankIC, Ridge_1e4, LGB_Huber, MLP_RG -> B80)
    fx_mon_ml = fx_mon.rename({
        "exit_ms_H5d": "exit_ms",
        "r_long_noswap_H5d": "r_l0", "r_short_noswap_H5d": "r_s0",
        "r_long_cfd_H5d": "r_l1", "r_short_cfd_H5d": "r_s1",
        "r_long_cfd2_H5d": "r_l2", "r_short_cfd2_H5d": "r_s2",
    })
    rm_n5a, dv_n5a = _eval_ml("N5a_FX10_WK_H5d", fx_mon_ml, [*DAILY_TAB_COLS, "carry_proxy"], days_3y, models=("RankIC", "Ridge_1e4", "LGB_Huber", "MLP_RG"))
    all_rows.extend(rm_n5a)
    for k, v in dv_n5a.items():
        dv_all[f"N5a_FX10_WK_H5d|{k}"] = v

    # N5b: US_IDX weekly Monday H5d VRP timing (real ticks)
    us_mon = dp_us.filter((pl.col("no_data_H5d") == 0) & (pl.col("ny_date").dt.weekday() == 1)).with_columns(
        (2.0 * pl.col("r_long_cfd_H5d") - pl.col("r_long_noswap_H5d")).alias("r_l2"),
        (2.0 * pl.col("r_short_cfd_H5d") - pl.col("r_short_noswap_H5d")).alias("r_s2"),
        pl.col("exit_ms_H5d").alias("exit_ms"),
        pl.col("r_long_noswap_H5d").alias("r_l0"),
        pl.col("r_long_cfd_H5d").alias("r_l1"),
        pl.col("r_short_noswap_H5d").alias("r_s0"),
        pl.col("r_short_cfd_H5d").alias("r_s1"),
    )
    r_b4, _ = _fmt_0ml("N5b_US_WK_B4_LONG", us_mon, days_5y, days_3y, ("r_l0", "r_l1", "r_l2"), sign=1)
    r_vrp, dv_vrp = _fmt_0ml("N5b_US_WK_VRP_POS_L", us_mon.filter(pl.col("reg_vrp_vix_rv20") > 0), days_5y, days_3y, ("r_l0", "r_l1", "r_l2"), sign=1)
    all_rows.extend([r_b4, r_vrp]); dv_all["N5b_US_WK_VRP_POS_L"] = dv_vrp

    # ------------------------------------------------------------------
    # MASTER INTEGRATION WITH CORE S1 & S2 (2017-2019 COMMON CALENDAR)
    # ------------------------------------------------------------------
    print(f"\n{'='*110}\nLOADING CORE TICK SLEEVES (S1_FX_TICK_H2d & S2_US_MACRO_TICK_H1d) FOR INTEGRATION\n{'='*110}", flush=True)
    core_dvs = _load_core_daily_series(days_3y)
    dv_all.update(core_dvs)

    # Full correlation matrix of key orthogonal candidates
    cand_keys = [
        "S1_FX_TICK_H2d|RankIC",
        "S1_FX_TICK_H2d|MLP_RG",
        "S2_US_MACRO_TICK_H1d|RankIC",
        "N1_PRE_FOMC_US_TICK_LONG",
        "N2a_US_TO_EU_1130_FOL",
        "N2b_US_FX_ASIA_0300_FOL",
        "N3a_TOM_US_TICK_H1d_L",
        "N3b_EOM_FX_USDHEDGE_H1d",
        "N4_USDJPY_TICK_PRE_GOTOBI_L",
        "N4_USDJPY_TICK_POST_GOTOBI_S",
        "N5a_FX10_WEEKLY_CARRY_XS2",
        "N5b_US_WK_VRP_POS_L",
    ]
    print(f"\n{'='*110}\nFULL CORRELATION MATRIX (2017-2019, swap=0x)\n{'='*110}", flush=True)
    mat_c = np.column_stack([dv_all[k]["0x"] for k in cand_keys])
    corr = np.corrcoef(mat_c.T)
    print("  " + " " * 29 + " ".join(f"{k[:6]:>6s}" for k in cand_keys), flush=True)
    for i, k in enumerate(cand_keys):
        print(f"  {k:29s} " + " ".join(f"{corr[i, j]:+6.2f}" if np.isfinite(corr[i, j]) else "   nan" for j in range(len(cand_keys))), flush=True)

    # Strictly transparent portfolio evaluations (NO in-sample weight fitting!)
    _eval_port("PORT 1: PURE 2 CORE TICK (S1 RankIC + S2 RankIC)", ["S1_FX_TICK_H2d|RankIC", "S2_US_MACRO_TICK_H1d|RankIC"], dv_all, days_3y)
    _eval_port("PORT 2: PURE 2 CORE TICK (S1 MLP_RG + S2 RankIC)", ["S1_FX_TICK_H2d|MLP_RG", "S2_US_MACRO_TICK_H1d|RankIC"], dv_all, days_3y)
    _eval_port(
        "PORT 3: PURE 0-ML STRUCTURAL (PRE-FOMC + TOM + GOTOBI_PRE + GOTOBI_POST)",
        ["N1_PRE_FOMC_US_TICK_LONG", "N3a_TOM_US_TICK_H1d_L", "N4_USDJPY_TICK_PRE_GOTOBI_L", "N4_USDJPY_TICK_POST_GOTOBI_S"],
        dv_all, days_3y,
    )
    # Pick top 3 positive 3y-0x structural sleeves to inspect diversification vs Core — transparently labeled!
    struct_pool = [
        "N1_PRE_FOMC_US_TICK_LONG", "N1_PRE_FOMC_EX_US_LONG",
        "N2a_US_TO_EU_1130_FOL", "N2a_US_TO_EU_1130_FADE", "N2a_US_TO_EU_1555_FOL", "N2a_US_TO_EU_1555_FADE",
        "N2b_US_FX_ASIA_0300_FOL", "N2b_US_FX_ASIA_0300_FADE", "N2b_US_FX_ASIA_0800_FOL", "N2b_US_FX_ASIA_0800_FADE",
        "N3a_TOM_US_TICK_H1d_L", "N3b_EOM_US_FADE_H1d", "N3b_EOM_FX_USDHEDGE_H1d",
        "N4_USDJPY_TICK_PRE_GOTOBI_L", "N4_USDJPY_TICK_POST_GOTOBI_S",
        "N4_JPY4_PRE_GOTOBI_L", "N4_JPY4_POST_GOTOBI_S",
        "N5a_FX10_WEEKLY_CARRY_XS2", "N5b_US_WK_VRP_POS_L",
    ]
    _eval_port(
        "PORT 4: CORE (S1+S2) + ALL 4 CALENDAR/FIXING (N1+N3a+N4pre+N4post)",
        ["S1_FX_TICK_H2d|RankIC", "S2_US_MACRO_TICK_H1d|RankIC", "N1_PRE_FOMC_US_TICK_LONG", "N3a_TOM_US_TICK_H1d_L", "N4_USDJPY_TICK_PRE_GOTOBI_L", "N4_USDJPY_TICK_POST_GOTOBI_S"],
        dv_all, days_3y,
    )
    _eval_port(
        "PORT 5: 3 PROVEN REAL-TICK (S1 RankIC + S2 RankIC + N4_USDJPY_POST_GOTOBI_S)",
        ["S1_FX_TICK_H2d|RankIC", "S2_US_MACRO_TICK_H1d|RankIC", "N4_USDJPY_TICK_POST_GOTOBI_S"],
        dv_all, days_3y,
    )
    _eval_port(
        "PORT 6: 3 PROVEN REAL-TICK (S1 MLP_RG + S2 RankIC + N4_USDJPY_POST_GOTOBI_S)",
        ["S1_FX_TICK_H2d|MLP_RG", "S2_US_MACRO_TICK_H1d|RankIC", "N4_USDJPY_TICK_POST_GOTOBI_S"],
        dv_all, days_3y,
    )
    _eval_port(
        "PORT 7: 4 REAL-TICK (S1 MLP_RG + S2 RankIC + N4_GOTOBI_PRE + N4_GOTOBI_POST)",
        ["S1_FX_TICK_H2d|MLP_RG", "S2_US_MACRO_TICK_H1d|RankIC", "N4_USDJPY_TICK_PRE_GOTOBI_L", "N4_USDJPY_TICK_POST_GOTOBI_S"],
        dv_all, days_3y,
    )

    out_csv = ROOT / "data" / "derived" / "explore_new_orthogonal_sleeves_2015_2019.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {len(all_rows)} rows -> {out_csv.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
