#!/usr/bin/env python3
"""
Barrier-Hitting Probability / First-Passage Time (FPT) & Non-Directional ML Suite (2015-2019 ONLY).
ZERO reads of OOS 2020-2024, ZERO reads of holdout 2025+, ZERO writes to research/trials.jsonl, $0 data cost.

All 4 Parts executed on exact Dukascopy real bid/ask ticks (`goldenforest.fill.simulate`):
  Part 1: Intraday Barrier-Hitting Probability Surface & Calibration (6 tick symbols, H=2h & H=4h, 4 slots/day)
          Targets: hit_any_{0.5,1.0,1.5,2.0}, hit_up_1.0, hit_dn_1.0, first_up_1.0, exh_0.5_1.5
          Metrics: Base Rate, AUC, Brier Score, Brier Skill Score (BSS), 5-bin ECE
  Part 2: Strategy 1 — Passive Limit Exhaustion / Selective Market-Making (L=0.50 & 0.75 sig_H, TP->p0, SL=L+1.0)
          Exact 1-tick trade-through fills + conservative tick-size sensitivity (0.5 pip / 0.5 pt)
  Part 3: Strategy 2 — Conditional Breakout vs Fakeout at Barrier Touch (P(cont to ±1.75σ | touched ±0.75σ))
  Part 4: Strategy 3 — Non-Directional Barrier/Risk ML on our 2 Proven 10-Year Core Sleeves:
          (a) N4_USDJPY_TICK_POST_GOTOBI_S (2015-2019, 325 days): P_adv, P_fav, skip/scale/dynamic TP
          (b) S1_FX_TICK_H2d | MLP_SW (EURUSD/USDJPY, 2017-2019): P_tail_mae (>1.25R) risk scaling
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_TAB_COLS,
    TICK_SIZE,
    _comm_per_m,
    _next_valid_day,
    _swap_cost_frac,
)
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
ALL_YEARS = (2015, 2016, 2017, 2018, 2019)
EVAL_YEARS = (2017, 2018, 2019)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

FX_SYMS = ("EURUSD", "USDJPY")
IDX_SYMS = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")
GOLD_SYMS = ("XAUUSD",)
ALL_SYMS = (*FX_SYMS, *GOLD_SYMS, *IDX_SYMS)
GRP_OF = {**{s: "FX" for s in FX_SYMS}, **{s: "XAUUSD" for s in GOLD_SYMS}, **{s: "US_IDX" for s in IDX_SYMS}}
MKT_OF = {**{s: "fx" for s in (*FX_SYMS, *GOLD_SYMS)}, **{s: "index" for s in IDX_SYMS}}
DHRS_OF = {**{s: 24.0 for s in (*FX_SYMS, *GOLD_SYMS)}, **{s: 14.0 for s in IDX_SYMS}}
TK_SENS = {"EURUSD": 0.00005, "USDJPY": 0.005, "XAUUSD": 0.05, "USA500IDXUSD": 0.5, "USATECHIDXUSD": 0.5, "USA30IDXUSD": 0.5}

DAILY_SUB_COLS = [
    "dy_st_vol_ratio_5_20d", "dy_st_vol_ratio_20_60d", "dy_st_er_10d", "dy_st_ac1_20d", "dy_st_range_pos_20d",
    "reg_vix_pct252", "reg_vix_chg5d", "reg_vrp_vix_rv20",
    "cal_d_dow_sin", "cal_d_dow_cos", "cal_d_had_major_macro_today", "cal_d_has_major_macro_next1d",
]
LIVE_COLS = [
    "pre_ret_30m_z", "pre_ret_2h_z", "pre_range_2h_z", "pre_rv_30m_rel", "pre_spr_rel",
    "pre_tick_rate_rel", "pre_clv_2h", "slot_hr", "has_macro_in_H", "mins_to_macro_in_H",
]
BAR_FEATS = DAILY_SUB_COLS + LIVE_COLS
SLOTS_HM = ((3, 0), (8, 0), (9, 30), (12, 0))
MULTS = (0.5, 1.0, 1.5, 2.0)


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _jst_ms(d: datetime.date, h: int, m: int = 0) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, h, m, tzinfo=TOKYO).timestamp() * 1000)


def _valid_days(start: datetime.date, end: datetime.date, mkt: str = "fx") -> list[str]:
    out, d = [], start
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


def _load_month_ticks(sym: str, ym: str, spill_days: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if is_holdout_month(ym):
        raise PermissionError(f"holdout month {ym}")
    lim = min(exploration_end_ms(), MAX_2019_END_MS)
    p = ROOT / "data" / "dukascopy" / sym / f"{ym}.parquet"
    if not p.exists():
        return None
    dfs = [pl.read_parquet(p, columns=["ts_ms", "bid", "ask"])]
    if spill_days > 0:
        y, m = int(ym[:4]), int(ym[5:7])
        nxt = f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"
        if not is_holdout_month(nxt):
            pn = ROOT / "data" / "dukascopy" / sym / f"{nxt}.parquet"
            if pn.exists():
                end_n = _utc_ms(int(nxt[:4]), int(nxt[5:7]), min(28, 1 + spill_days))
                tn = pl.read_parquet(pn, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= end_n)
                if tn.height > 0:
                    dfs.append(tn)
    tk = pl.concat(dfs).filter(pl.col("ts_ms") < lim).sort("ts_ms")
    if tk.height == 0:
        return None
    return tk["ts_ms"].to_numpy().astype(np.int64), tk["bid"].to_numpy().astype(np.float64), tk["ask"].to_numpy().astype(np.float64)


def _load_macro_ts() -> np.ndarray:
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("scheduled") == True) & (pl.col("window_min") == 0)  # noqa: E712
        & (pl.col("date") >= "2015-01-01") & (pl.col("date") <= "2019-12-31")
        & (pl.col("ts_ms") < MAX_2019_END_MS)
    )
    return np.sort(ev["ts_ms"].to_numpy().astype(np.int64))


def _load_daily_lut() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    d_dir = ROOT / "data" / "derived"
    parts = [
        pl.read_parquet(d_dir / "daily_panel_FX_2015_2019.parquet").select("symbol", "dec_ms", "sigma_1d", *DAILY_SUB_COLS),
        pl.read_parquet(d_dir / "daily_panel_US_IDX_2015_2019.parquet").select("symbol", "dec_ms", "sigma_1d", *DAILY_SUB_COLS),
        pl.read_parquet(d_dir / "daily_panel_XAUUSD_2015_2019.parquet").select("symbol", "dec_ms", "sigma_1d", *DAILY_SUB_COLS),
    ]
    df = pl.concat(parts).sort("symbol", "dec_ms")
    lut = {}
    for s in ALL_SYMS:
        sub = df.filter(pl.col("symbol") == s).sort("dec_ms")
        lut[s] = (
            sub["dec_ms"].to_numpy().astype(np.int64),
            sub["sigma_1d"].to_numpy().astype(np.float64),
            sub.select(DAILY_SUB_COLS).to_numpy().astype(np.float64),
        )
    return lut


def _live_features(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray, dec: int, ex: int, sig_h: float, slot_hr: float, macro_ts: np.ndarray) -> dict | None:
    i_dec = int(np.searchsorted(ts, dec, "right")) - 1
    if i_dec < 5 or (dec - int(ts[i_dec])) > 300_000:
        return None
    p0 = 0.5 * (float(bid[i_dec]) + float(ask[i_dec]))
    if not (np.isfinite(p0) and p0 > 0):
        return None
    i_2h = int(np.searchsorted(ts, dec - 120 * 60_000, "left"))
    i_30m = int(np.searchsorted(ts, dec - 30 * 60_000, "left"))
    i_15m = int(np.searchsorted(ts, dec - 15 * 60_000, "left"))
    i_5m = int(np.searchsorted(ts, dec - 5 * 60_000, "left"))
    if i_dec - i_2h < 10:
        return None

    m_2h = 0.5 * (bid[i_2h : i_dec + 1] + ask[i_2h : i_dec + 1])
    p_2h = float(m_2h[0])
    p_30m = float(0.5 * (bid[i_30m] + ask[i_30m])) if i_30m <= i_dec else p0
    hi_2h, lo_2h = float(m_2h.max()), float(m_2h.min())
    rng_2h = max(hi_2h - lo_2h, 1e-12)
    clv_2h = (p0 - lo_2h) / rng_2h

    # Sample 1m-spaced mids over last 30m for realized vol (fast vectorized searchsorted)
    grid_1m = dec - np.arange(30, -1, -1, dtype=np.int64) * 60_000
    idx_1m = np.clip(np.searchsorted(ts, grid_1m, "right") - 1, 0, i_dec)
    m_1m = 0.5 * (bid[idx_1m] + ask[idx_1m])
    ok_1m = m_1m > 0
    if ok_1m.sum() >= 5:
        r_1m = np.diff(np.log(m_1m[ok_1m]))
        rv_30m_rel = float(np.sqrt(np.sum(r_1m ** 2)) / max(sig_h, 1e-8))
    else:
        rv_30m_rel = 0.0

    spr_5m = float(np.median((ask[i_5m : i_dec + 1] - bid[i_5m : i_dec + 1]) / p0)) if i_5m <= i_dec else float((ask[i_dec] - bid[i_dec]) / p0)
    tk_15 = max(1, i_dec - i_15m + 1)
    tk_2h_avg15 = max(1.0, (i_dec - i_2h + 1) / 8.0)

    # Scheduled macro event inside (dec, ex]
    im0 = int(np.searchsorted(macro_ts, dec, "right"))
    has_mac = 1.0 if (im0 < len(macro_ts) and int(macro_ts[im0]) <= ex) else 0.0
    mins_mac = min(240.0, max(0.0, (int(macro_ts[im0]) - dec) / 60_000.0)) if has_mac > 0 else 240.0

    return {
        "p0": p0,
        "pre_ret_30m_z": float(np.clip(math.log(p0 / max(p_30m, 1e-12)) / max(sig_h, 1e-8), -5, 5)),
        "pre_ret_2h_z": float(np.clip(math.log(p0 / max(p_2h, 1e-12)) / max(sig_h, 1e-8), -5, 5)),
        "pre_range_2h_z": float(np.clip((hi_2h - lo_2h) / p0 / max(sig_h, 1e-8), 0, 10)),
        "pre_rv_30m_rel": float(np.clip(rv_30m_rel, 0, 5)),
        "pre_spr_rel": float(np.clip(spr_5m / max(sig_h, 1e-8), 0, 2)),
        "pre_tick_rate_rel": float(np.clip(math.log(tk_15 / tk_2h_avg15), -4, 4)),
        "pre_clv_2h": float(np.clip(clv_2h, 0, 1)),
        "slot_hr": float(slot_hr),
        "has_macro_in_H": has_mac,
        "mins_to_macro_in_H": mins_mac,
    }


def _barrier_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return (base_rate, auc, brier, bss, ece_5bin)."""
    ok = np.isfinite(y_true) & np.isfinite(p_pred)
    y = y_true[ok].astype(int)
    p = np.clip(p_pred[ok], 1e-6, 1.0 - 1e-6)
    if len(y) < 30 or len(np.unique(y)) < 2:
        return math.nan, math.nan, math.nan, math.nan, math.nan
    br = float(y.mean())
    bs_base = br * (1.0 - br)
    bs = float(brier_score_loss(y, p))
    bss = (1.0 - bs / bs_base) if bs_base > 0 else math.nan
    auc = float(roc_auc_score(y, p))
    # 5-quantile ECE
    qs = np.quantile(p, np.linspace(0, 1, 6))
    ece = 0.0
    for k in range(5):
        m = (p >= qs[k]) & (p <= qs[k + 1] if k == 4 else p < qs[k + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return br, auc, bs, bss, ece


def _fold_cuts_q(eval_years=EVAL_YEARS) -> list[tuple[int, int, int]]:
    tr_s = _utc_ms(2015, 1, 1)
    cuts = []
    for y in eval_years:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            cuts.append((tr_s, cut, end))
    return cuts


def _wf_prob(df: pl.DataFrame, fcols: list[str], y_col: str, exit_col: str = "exit_ms", model: str = "LGB") -> tuple[np.ndarray, np.ndarray]:
    """Expanding quarterly purged WF probability prediction on EVAL_YEARS (2017-2019)."""
    X = df.select(fcols).to_numpy().astype(np.float64)
    y = df[y_col].to_numpy().astype(np.float64)
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df[exit_col].to_numpy().astype(np.int64)
    yrs = df["year"].to_numpy().astype(np.int32)
    ev_mask = np.isin(yrs, EVAL_YEARS)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(df), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    preds = np.full(len(ev_idx), np.nan, dtype=np.float64)

    for tr_s, cut, end in _fold_cuts_q():
        tm = (dms >= tr_s) & (ems > 0) & (ems < cut) & np.isfinite(y)
        em = (dms >= cut) & (dms < end) & ev_mask
        if tm.sum() < 50 or em.sum() == 0:
            continue
        yt = y[tm].astype(int)
        if len(np.unique(yt)) < 2:
            preds[ev_pos[em]] = float(yt.mean())
            continue
        med = np.nanmedian(X[tm], axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xt = np.where(np.isfinite(X[tm]), X[tm], med)
        Xe = np.where(np.isfinite(X[em]), X[em], med)
        if model == "Logit":
            mu = Xt.mean(axis=0)
            sd = np.where(Xt.std(axis=0) > 1e-12, Xt.std(axis=0), 1.0)
            clf = LogisticRegression(C=0.1, max_iter=500).fit(np.clip((Xt - mu) / sd, -5, 5), yt)
            preds[ev_pos[em]] = clf.predict_proba(np.clip((Xe - mu) / sd, -5, 5))[:, 1]
        else:
            clf = lgb.LGBMClassifier(
                objective="binary", n_estimators=120, learning_rate=0.03,
                num_leaves=7, max_depth=3, min_child_samples=max(25, min(80, len(yt) // 25)),
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_alpha=1.0, reg_lambda=10.0, n_jobs=-1, verbose=-1, random_state=0,
            ).fit(Xt, yt)
            preds[ev_pos[em]] = clf.predict_proba(Xe)[:, 1]
    return preds, ev_idx


def _causal_roll_ranks(arr: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    u_days = np.unique(days)
    order = np.argsort(days, kind="stable")
    rk = np.full(len(arr), np.nan, dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(u_days)}
    buckets: list[list[int]] = [[] for _ in range(len(u_days))]
    for i in order:
        buckets[day_pos[days[i]]].append(int(i))
    for di in range(len(u_days)):
        lo = max(0, di - lookback_days)
        hist = [arr[k] for b in range(lo, di) for k in buckets[b] if np.isfinite(arr[k])]
        if len(hist) < 30:
            continue
        ha = np.asarray(hist, dtype=np.float64)
        for k in buckets[di]:
            if np.isfinite(arr[k]):
                rk[k] = float(np.mean(ha <= arr[k]))
    return rk


# ---------------------------------------------------------------------------
# Builders for Part 1/2 (barrier_grid), Part 3 (touch_grid), Part 4a (gotobi_risk)
# ---------------------------------------------------------------------------
def build_or_load_datasets() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    d_dir = ROOT / "data" / "derived"
    p_bar = d_dir / "barrier_grid_2015_2019.parquet"
    p_tch = d_dir / "touch_grid_2015_2019.parquet"
    p_got = d_dir / "gotobi_risk_2015_2019.parquet"
    if p_bar.exists() and p_tch.exists() and p_got.exists():
        print("  [Cache HIT] barrier_grid / touch_grid / gotobi_risk (2015-2019)", flush=True)
        return pl.read_parquet(p_bar), pl.read_parquet(p_tch), pl.read_parquet(p_got)

    t0 = time.time()
    print("  Building barrier_grid, touch_grid & gotobi_risk from exact real ticks (2015-2019)...", flush=True)
    macro_ts = _load_macro_ts()
    lut = _load_daily_lut()
    months = [f"{y}-{m:02d}" for y in ALL_YEARS for m in range(1, 13)]

    bar_recs, tch_recs, got_recs = [], [], []
    for sym in ALL_SYMS:
        t_sym = time.time()
        grp = GRP_OF[sym]
        mkt = MKT_OF[sym]
        dhrs = DHRS_OF[sym]
        tk_def = TICK_SIZE[sym]
        tk_s = TK_SENS[sym]
        costs = Costs(tick=tk_def, commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)
        costs_s = Costs(tick=tk_s, commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)
        dms_lut, s1_lut, fm_lut = lut[sym]

        for ym in months:
            tk = _load_month_ticks(sym, ym, spill_days=1)
            if tk is None:
                continue
            ts, bid, ask = tk
            y, m = int(ym[:4]), int(ym[5:7])
            d = datetime.date(y, m, 1)
            while d.month == m:
                if not skip_day(d, mkt) and not is_bad_day(sym, d):
                    # ------- PART 1 & 2: BARRIER GRID (4 slots x 2 horizons) -------
                    for sh, sm in SLOTS_HM:
                        dec = ny_ms(d, sh, sm)
                        j = int(np.searchsorted(dms_lut, dec, "left")) - 1
                        if j < 0 or not (np.isfinite(s1_lut[j]) and s1_lut[j] > 0):
                            continue
                        sig1 = float(s1_lut[j])
                        fv = fm_lut[j]
                        for H_min in (120, 240):
                            ex = min(dec + H_min * 60_000, ny_ms(d, 15, 55))
                            if ex - dec < 60 * 60_000:
                                continue
                            h_hrs = (ex - dec) / 3_600_000.0
                            sig_h = sig1 * math.sqrt(h_hrs / dhrs)
                            lf = _live_features(ts, bid, ask, dec, ex, sig_h, sh + sm / 60.0, macro_ts)
                            if lf is None:
                                continue
                            p0 = lf.pop("p0")
                            i0 = int(np.searchsorted(ts, dec + 1000, "left"))
                            i1 = int(np.searchsorted(ts, ex, "right"))
                            if i1 - i0 < 5:
                                continue
                            assert rollovers(dec, ex) == 0
                            t_f, b_f, a_f = ts[i0:i1], bid[i0:i1], ask[i0:i1]
                            rec = {
                                "symbol": sym, "group": grp, "ny_date": d, "year": d.year,
                                "dec_ms": dec, "exit_ms": ex, "H_min": H_min, "sig_h": sig_h,
                                **lf,
                            }
                            for c, v in zip(DAILY_SUB_COLS, fv):
                                rec[c] = float(v)
                            for mult in MULTS:
                                up_px = p0 * (1.0 + mult * sig_h) + tk_def
                                dn_px = p0 * (1.0 - mult * sig_h) - tk_def
                                mu = b_f >= up_px
                                md = a_f <= dn_px
                                hu = int(mu.any())
                                hd = int(md.any())
                                mt_s = str(mult).replace(".", "")
                                rec[f"hit_up_{mt_s}"] = hu
                                rec[f"hit_dn_{mt_s}"] = hd
                                rec[f"hit_any_{mt_s}"] = int(hu or hd)
                                if hu and hd:
                                    rec[f"first_up_{mt_s}"] = 1.0 if int(mu.argmax()) < int(md.argmax()) else 0.0
                                elif hu:
                                    rec[f"first_up_{mt_s}"] = 1.0
                                elif hd:
                                    rec[f"first_up_{mt_s}"] = 0.0
                                else:
                                    rec[f"first_up_{mt_s}"] = math.nan
                            rec["exh_05_15"] = int(rec["hit_any_05"] == 1 and rec["hit_any_15"] == 0)
                            rec["exh_up_05_15"] = int(rec["hit_up_05"] == 1 and rec["hit_up_15"] == 0)
                            rec["exh_dn_05_15"] = int(rec["hit_dn_05"] == 1 and rec["hit_dn_15"] == 0)

                            # Exact fill.py Passive Limit returns (Buy @ p0*(1-L*sig_h), Sell @ p0*(1+L*sig_h))
                            dl = dec + (ex - dec) // 2
                            i_ex = int(np.searchsorted(ts, ex + 600_000, "right"))
                            i_d0 = int(np.searchsorted(ts, dec, "left"))
                            ts_s, bd_s, ak_s = ts[i_d0:i_ex], bid[i_d0:i_ex], ask[i_d0:i_ex]
                            for L, ltag in ((0.50, "L50"), (0.75, "L75")):
                                # Buy limit
                                lb = Order(side=1, decision_ms=dec, exit_ms=ex, limit=p0 * (1.0 - L * sig_h), entry_deadline_ms=dl, tp=p0, sl=p0 * (1.0 - (L + 1.0) * sig_h))
                                fb = simulate(ts_s, bd_s, ak_s, lb, costs)
                                if fb.filled:
                                    assert rollovers(fb.entry_ms, fb.exit_ms) == 0
                                rec[f"{ltag}_b_fill"] = int(fb.filled)
                                rec[f"{ltag}_b_ret"] = float(fb.net / sig_h) if fb.filled else 0.0
                                rec[f"{ltag}_b_bps"] = float(fb.net * 1e4) if fb.filled else 0.0
                                # Sell limit
                                ls = Order(side=-1, decision_ms=dec, exit_ms=ex, limit=p0 * (1.0 + L * sig_h), entry_deadline_ms=dl, tp=p0, sl=p0 * (1.0 + (L + 1.0) * sig_h))
                                fs = simulate(ts_s, bd_s, ak_s, ls, costs)
                                if fs.filled:
                                    assert rollovers(fs.entry_ms, fs.exit_ms) == 0
                                rec[f"{ltag}_s_fill"] = int(fs.filled)
                                rec[f"{ltag}_s_ret"] = float(fs.net / sig_h) if fs.filled else 0.0
                                rec[f"{ltag}_s_bps"] = float(fs.net * 1e4) if fs.filled else 0.0
                                if L == 0.50:
                                    fbs = simulate(ts_s, bd_s, ak_s, lb, costs_s)
                                    fss = simulate(ts_s, bd_s, ak_s, ls, costs_s)
                                    rec["L50s_b_fill"] = int(fbs.filled)
                                    rec["L50s_b_ret"] = float(fbs.net / sig_h) if fbs.filled else 0.0
                                    rec["L50s_s_fill"] = int(fss.filled)
                                    rec["L50s_s_ret"] = float(fss.net / sig_h) if fss.filled else 0.0
                            bar_recs.append(rec)

                    # ------- PART 3: BARRIER TOUCH (±0.75 * sig_4h from session open) -------
                    op_h, op_m = (9, 30) if sym in IDX_SYMS else (3, 0)
                    t_op = ny_ms(d, op_h, op_m)
                    t_end_scan = ny_ms(d, 14, 0)
                    j_op = int(np.searchsorted(dms_lut, t_op, "left")) - 1
                    if j_op >= 0 and np.isfinite(s1_lut[j_op]) and s1_lut[j_op] > 0:
                        sig1_o = float(s1_lut[j_op])
                        sig4 = sig1_o * math.sqrt(4.0 / dhrs)
                        i_op = int(np.searchsorted(ts, t_op, "right")) - 1
                        if i_op >= 0 and (t_op - int(ts[i_op])) <= 300_000:
                            p_op = 0.5 * (float(bid[i_op]) + float(ask[i_op]))
                            i_sc0 = int(np.searchsorted(ts, t_op + 60_000, "left"))
                            i_sc1 = int(np.searchsorted(ts, t_end_scan, "right"))
                            if i_sc1 > i_sc0 and p_op > 0:
                                mids_sc = 0.5 * (bid[i_sc0:i_sc1] + ask[i_sc0:i_sc1])
                                m_up = mids_sc >= p_op * (1.0 + 0.75 * sig4)
                                m_dn = mids_sc <= p_op * (1.0 - 0.75 * sig4)
                                iu = int(m_up.argmax()) if m_up.any() else len(mids_sc)
                                idn = int(m_dn.argmax()) if m_dn.any() else len(mids_sc)
                                hit_i = min(iu, idn)
                                if hit_i < len(mids_sc):
                                    s_touch = 1 if iu < idn else -1
                                    t_touch = int(ts[i_sc0 + hit_i])
                                    ex_t = min(t_touch + 180 * 60_000, ny_ms(d, 15, 55))
                                    if ex_t - t_touch >= 30 * 60_000:
                                        lf_t = _live_features(ts, bid, ask, t_touch, ex_t, sig4, (t_touch - t_op) / 3_600_000.0, macro_ts)
                                        if lf_t is not None:
                                            p_tc = lf_t.pop("p0")
                                            i_t0 = int(np.searchsorted(ts, t_touch, "left"))
                                            i_t1 = int(np.searchsorted(ts, ex_t + 600_000, "right"))
                                            ts_t, bd_t, ak_t = ts[i_t0:i_t1], bid[i_t0:i_t1], ask[i_t0:i_t1]
                                            # Continuation (TP +1.0*sig4, SL -0.75*sig4) & Fade (TP +0.75*sig4, SL -1.0*sig4)
                                            oc = Order(side=s_touch, decision_ms=t_touch, exit_ms=ex_t, tp=p_tc * (1.0 + s_touch * 1.0 * sig4), sl=p_tc * (1.0 - s_touch * 0.75 * sig4))
                                            of = Order(side=-s_touch, decision_ms=t_touch, exit_ms=ex_t, tp=p_tc * (1.0 - s_touch * 0.75 * sig4), sl=p_tc * (1.0 + s_touch * 1.0 * sig4))
                                            oct_ = Order(side=s_touch, decision_ms=t_touch, exit_ms=ex_t)
                                            oft_ = Order(side=-s_touch, decision_ms=t_touch, exit_ms=ex_t)
                                            fc, ff = simulate(ts_t, bd_t, ak_t, oc, costs), simulate(ts_t, bd_t, ak_t, of, costs)
                                            fct, fft = simulate(ts_t, bd_t, ak_t, oct_, costs), simulate(ts_t, bd_t, ak_t, oft_, costs)
                                            if fc.filled and ff.filled and fct.filled and fft.filled:
                                                assert rollovers(fc.entry_ms, fc.exit_ms) == 0 and rollovers(ff.entry_ms, ff.exit_ms) == 0
                                                mins_op = max(1.0, (t_touch - t_op) / 60_000.0)
                                                trec = {
                                                    "symbol": sym, "group": grp, "ny_date": d, "year": d.year,
                                                    "dec_ms": t_touch, "exit_ms": max(fc.exit_ms, ff.exit_ms), "s_touch": s_touch,
                                                    "mins_since_open": mins_op, "touch_speed": float(np.clip(0.75 / math.sqrt(mins_op / 240.0), 0, 10)),
                                                    "y_cont_tp": int(fc.reason == "tp"),
                                                    "cont_ret": float(fc.net / sig4), "fade_ret": float(ff.net / sig4),
                                                    "cont_t_ret": float(fct.net / sig4), "fade_t_ret": float(fft.net / sig4),
                                                    "cont_bps": float(fc.net * 1e4), "fade_bps": float(ff.net * 1e4),
                                                    **lf_t,
                                                }
                                                for c, v in zip(DAILY_SUB_COLS, fm_lut[j_op]):
                                                    trec[c] = float(v)
                                                tch_recs.append(trec)

                    # ------- PART 4a: USDJPY GOTOBI RISK/BARRIER DATASET (2015-2019) -------
                    if sym == "USDJPY":
                        is_g = False
                        if d.weekday() < 5:
                            if d.day in (5, 10, 15, 20, 25, 30):
                                is_g = True
                            elif d.weekday() == 4:
                                for off in (1, 2):
                                    if (d + datetime.timedelta(days=off)).day in (5, 10, 15, 20, 25, 30):
                                        is_g = True
                        if is_g:
                            dec_g = _jst_ms(d, 9, 55)
                            ex_g = _jst_ms(d, 15, 0)
                            jg = int(np.searchsorted(dms_lut, dec_g, "left")) - 1
                            if jg >= 0 and np.isfinite(s1_lut[jg]) and s1_lut[jg] > 0:
                                sig_g = float(s1_lut[jg]) * math.sqrt(5.0 / 24.0)
                                lf_g = _live_features(ts, bid, ask, dec_g, ex_g, sig_g, 9.92, macro_ts)
                                if lf_g is not None:
                                    p0g = lf_g.pop("p0")
                                    ig0 = int(np.searchsorted(ts, dec_g, "left"))
                                    ig1 = int(np.searchsorted(ts, ex_g + 600_000, "right"))
                                    ig_in = int(np.searchsorted(ts, dec_g + 1000, "left"))
                                    ig_ex = int(np.searchsorted(ts, ex_g, "right"))
                                    if ig_ex > ig_in and ig1 > ig0:
                                        assert rollovers(dec_g, ex_g) == 0
                                        f_base = simulate(ts[ig0:ig1], bid[ig0:ig1], ask[ig0:ig1], Order(side=-1, decision_ms=dec_g, exit_ms=ex_g), costs)
                                        if f_base.filled:
                                            grec = {
                                                "symbol": sym, "ny_date": d, "year": d.year,
                                                "dec_ms": dec_g, "exit_ms": f_base.exit_ms,
                                                "is_eom_got": 1.0 if d.day >= 25 else 0.0,
                                                "hit_adv_10": int((ask[ig_in:ig_ex] >= p0g * (1.0 + 1.0 * sig_g)).any()),
                                                "hit_fav_10": int((bid[ig_in:ig_ex] <= p0g * (1.0 - 1.0 * sig_g)).any()),
                                                "r_time": float(f_base.net / sig_g), "bps_time": float(f_base.net * 1e4),
                                                **lf_g,
                                            }
                                            for tp_m, ttag in ((0.8, "tp08"), (1.2, "tp12"), (1.8, "tp18")):
                                                ft = simulate(ts[ig0:ig1], bid[ig0:ig1], ask[ig0:ig1], Order(side=-1, decision_ms=dec_g, exit_ms=ex_g, tp=p0g * (1.0 - tp_m * sig_g), sl=p0g * (1.0 + 1.5 * sig_g)), costs)
                                                grec[f"r_{ttag}_sl15"] = float(ft.net / sig_g) if ft.filled else math.nan
                                                ftn = simulate(ts[ig0:ig1], bid[ig0:ig1], ask[ig0:ig1], Order(side=-1, decision_ms=dec_g, exit_ms=ex_g, tp=p0g * (1.0 - tp_m * sig_g)), costs)
                                                grec[f"r_{ttag}_nosl"] = float(ftn.net / sig_g) if ftn.filled else math.nan
                                            for c, v in zip(DAILY_SUB_COLS, fm_lut[jg]):
                                                grec[c] = float(v)
                                            got_recs.append(grec)
                d += datetime.timedelta(days=1)
        print(f"    Scanned {sym:14s} in {time.time() - t_sym:.1f}s", flush=True)

    df_b = pl.DataFrame(bar_recs).sort("dec_ms", "symbol", "H_min")
    df_t = pl.DataFrame(tch_recs).sort("dec_ms", "symbol")
    df_g = pl.DataFrame(got_recs).sort("dec_ms")
    df_b.write_parquet(p_bar); df_t.write_parquet(p_tch); df_g.write_parquet(p_got)
    print(f"  Saved barrier={df_b.shape}, touch={df_t.shape}, gotobi={df_g.shape} in {time.time() - t0:.1f}s", flush=True)
    return df_b, df_t, df_g


def main() -> None:
    t0 = time.time()
    print("=== BARRIER-HITTING PROBABILITY & NON-DIRECTIONAL ML SUITE (2015-2019 ONLY) ===", flush=True)
    df_b, df_t, df_g = build_or_load_datasets()
    days_3y_fx = _valid_days(datetime.date(2017, 1, 1), datetime.date(2019, 12, 31), "fx")
    days_3y_ix = _valid_days(datetime.date(2017, 1, 1), datetime.date(2019, 12, 31), "index")
    csv_rows: list[dict] = []

    # -----------------------------------------------------------------------
    # PART 1: CALIBRATION & SKILL OF P(HIT ±mult·σ IN x HOURS) (2017-2019 WF)
    # -----------------------------------------------------------------------
    print(f"\n{'='*128}\nPART 1: BARRIER-HITTING PROBABILITY CALIBRATION & SKILL (2017-2019 WF, BSS>0 = beats base rate!)\n{'='*128}", flush=True)
    prob_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    idx_cache: dict[tuple[str, int], np.ndarray] = {}
    targets = ["hit_any_05", "hit_any_10", "hit_any_15", "hit_any_20", "hit_up_10", "hit_dn_10", "first_up_10", "exh_05_15", "hit_up_05", "hit_dn_05", "hit_up_15", "hit_dn_15"]
    show_targets = {"hit_any_05", "hit_any_10", "hit_any_15", "hit_any_20", "hit_up_10", "hit_dn_10", "first_up_10", "exh_05_15"}

    for grp in ("FX", "US_IDX", "XAUUSD"):
        for H_min in (120, 240):
            sub = df_b.filter((pl.col("group") == grp) & (pl.col("H_min") == H_min)).sort("dec_ms", "symbol")
            if sub.height < 400:
                continue
            print(f"\n  --- Group={grp:6s} | H={H_min//60}h | rows={sub.height:,} ---", flush=True)
            pc: dict[str, np.ndarray] = {}
            ev_idx_ref = None
            for tg in targets:
                for mn in ("LGB", "Logit"):
                    if mn == "Logit" and tg not in show_targets:
                        continue
                    pr, eidx = _wf_prob(sub, BAR_FEATS, tg, "exit_ms", model=mn)
                    ev_idx_ref = eidx
                    if mn == "LGB":
                        pc[tg] = pr
                    if tg in show_targets:
                        yt = sub[tg].to_numpy()[eidx]
                        br, auc, bs, bss, ece = _barrier_metrics(yt, pr)
                        if mn == "LGB" or bss > 0.01:
                            print(f"    {tg:12s} | {mn:5s} | base={br:.3f} | AUC={auc:.3f} | Brier={bs:.4f} | BSS={bss:+.4f} | ECE={ece:.4f}", flush=True)
                            csv_rows.append({"part": "P1_CAL", "group": grp, "H": H_min, "name": f"{tg}|{mn}", "base": br, "auc": auc, "bss": bss, "ece": ece})
            prob_cache[(grp, H_min)] = pc
            idx_cache[(grp, H_min)] = ev_idx_ref

    # -----------------------------------------------------------------------
    # PART 2: STRATEGY 1 — PASSIVE LIMIT EXHAUSTION / SELECTIVE MM (0 SWAP!)
    # -----------------------------------------------------------------------
    print(f"\n{'='*128}\nPART 2: STRATEGY 1 — PASSIVE LIMIT EXHAUSTION (exact fill.py 1-tick trade-through, 0 swap, 2017-2019)\n{'='*128}", flush=True)
    for grp in ("FX", "US_IDX", "XAUUSD"):
        d_ev = days_3y_ix if grp == "US_IDX" else days_3y_fx
        for H_min in (120, 240):
            if (grp, H_min) not in prob_cache:
                continue
            sub = df_b.filter((pl.col("group") == grp) & (pl.col("H_min") == H_min)).sort("dec_ms", "symbol")
            pc = prob_cache[(grp, H_min)]
            eidx = idx_cache[(grp, H_min)]
            ev_s = sub["symbol"].to_numpy()[eidx]
            ev_d = sub["ny_date"].cast(pl.String).to_numpy()[eidx]
            ev_dm = sub["dec_ms"].to_numpy().astype(np.int64)[eidx]
            ev_em = sub["exit_ms"].to_numpy().astype(np.int64)[eidx]

            p_exh = pc["exh_05_15"]
            p_blow = pc["hit_any_15"]
            p_exh_dn = pc["hit_dn_05"] * (1.0 - pc["hit_dn_15"])
            p_exh_up = pc["hit_up_05"] * (1.0 - pc["hit_up_15"])
            rk_exh = _causal_roll_ranks(p_exh, ev_d, 120)
            rk_blow = _causal_roll_ranks(p_blow, ev_d, 120)

            for ltag in ("L50", "L75"):
                bf = sub[f"{ltag}_b_fill"].to_numpy()[eidx]
                br = sub[f"{ltag}_b_ret"].to_numpy()[eidx]
                bb = sub[f"{ltag}_b_bps"].to_numpy()[eidx]
                sf = sub[f"{ltag}_s_fill"].to_numpy()[eidx]
                sr = sub[f"{ltag}_s_ret"].to_numpy()[eidx]
                sb = sub[f"{ltag}_s_bps"].to_numpy()[eidx]
                bfs = sub["L50s_b_fill"].to_numpy()[eidx] if ltag == "L50" else bf
                brs = sub["L50s_b_ret"].to_numpy()[eidx] if ltag == "L50" else br
                sfs = sub["L50s_s_fill"].to_numpy()[eidx] if ltag == "L50" else sf
                srs = sub["L50s_s_ret"].to_numpy()[eidx] if ltag == "L50" else sr

                for rname in ("B_UNCOND_BOTH", "ML_EXH_TOP30", "ML_LOW_BLOW30", "ML_ASYM_TOP30"):
                    busy: dict[str, int] = {}
                    td, tr, tb, tr_sens = [], [], [], []
                    n_ord, n_fill = 0, 0
                    for i in range(len(ev_dm)):
                        s = str(ev_s[i])
                        if ev_dm[i] < busy.get(s, -1):
                            continue
                        do_b, do_s = False, False
                        if rname == "B_UNCOND_BOTH":
                            do_b = do_s = True
                        elif rname == "ML_EXH_TOP30":
                            if np.isfinite(rk_exh[i]) and rk_exh[i] >= 0.70:
                                do_b = do_s = True
                        elif rname == "ML_LOW_BLOW30":
                            if np.isfinite(rk_blow[i]) and rk_blow[i] <= 0.30:
                                do_b = do_s = True
                        elif rname == "ML_ASYM_TOP30":
                            if np.isfinite(rk_exh[i]) and rk_exh[i] >= 0.70 and np.isfinite(p_exh_dn[i]) and np.isfinite(p_exh_up[i]):
                                if p_exh_dn[i] >= p_exh_up[i]:
                                    do_b = True
                                else:
                                    do_s = True
                        if not (do_b or do_s):
                            continue
                        wt = 0.5 if (do_b and do_s) else 1.0
                        filled_any = False
                        if do_b:
                            n_ord += 1
                            if bf[i]:
                                n_fill += 1; filled_any = True
                                td.append(str(ev_d[i])); tr.append(float(br[i] * wt)); tb.append(float(bb[i]))
                                tr_sens.append(float(brs[i] * wt) if bfs[i] else 0.0)
                        if do_s:
                            n_ord += 1
                            if sf[i]:
                                n_fill += 1; filled_any = True
                                td.append(str(ev_d[i])); tr.append(float(sr[i] * wt)); tb.append(float(sb[i]))
                                tr_sens.append(float(srs[i] * wt) if sfs[i] else 0.0)
                        if filled_any:
                            busy[s] = int(ev_em[i])
                    dv = _daily_series(d_ev, np.asarray(td), np.asarray(tr, dtype=np.float64))
                    dvs = _daily_series(d_ev, np.asarray(td), np.asarray(tr_sens, dtype=np.float64))
                    sh, shs, p3, nt3 = _sharpe(dv), _sharpe(dvs), _p_sign_perm(dv, 1000, 123), _no_top3(dv)
                    yrs = [_sharpe(dv[[k for k, ds in enumerate(d_ev) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
                    fr = 100.0 * n_fill / max(n_ord, 1)
                    mbps = float(np.mean(tb)) if tb else math.nan
                    win = float(100.0 * np.mean(np.asarray(tb) > 0)) if tb else math.nan
                    print(
                        f"  {grp:6s} H{H_min//60}h {ltag} {rname:14s} | ord={n_ord:4d} fill={fr:4.1f}% bps={mbps:+5.2f} w={win:4.1f}% "
                        f"sh={sh:+.2f}(tkS:{shs:+.2f}) p={p3:.3f} nT3={nt3:+.2f} yr=[{yrs[0]:+.1f},{yrs[1]:+.1f},{yrs[2]:+.1f}]",
                        flush=True,
                    )
                    csv_rows.append({"part": "P2_LIM", "group": grp, "H": H_min, "name": f"{ltag}|{rname}", "n_ord": n_ord, "fill_pct": fr, "bps": mbps, "sh": sh, "sh_tks": shs, "p": p3})

    # -----------------------------------------------------------------------
    # PART 3: STRATEGY 2 — BREAKOUT VS FAKEOUT AT BARRIER TOUCH (0 SWAP!)
    # -----------------------------------------------------------------------
    print(f"\n{'='*128}\nPART 3: STRATEGY 2 — CONDITIONAL BREAKOUT vs FAKEOUT AT ±0.75σ TOUCH (exact fill.py, 0 swap, 2017-2019)\n{'='*128}", flush=True)
    t_feats = DAILY_SUB_COLS + [c for c in LIVE_COLS if c != "slot_hr"] + ["mins_since_open", "touch_speed"]
    for grp in ("FX", "US_IDX", "XAUUSD"):
        d_ev = days_3y_ix if grp == "US_IDX" else days_3y_fx
        sub = df_t.filter(pl.col("group") == grp).sort("dec_ms", "symbol")
        if sub.height < 200:
            continue
        pr, eidx = _wf_prob(sub, t_feats, "y_cont_tp", "exit_ms", model="Logit")
        yt = sub["y_cont_tp"].to_numpy()[eidx]
        br, auc, bs, bss, ece = _barrier_metrics(yt, pr)
        print(f"\n  --- Group={grp:6s} | rows={sub.height:,} | y_cont_tp base={br:.3f} AUC={auc:.3f} BSS={bss:+.4f} ECE={ece:.4f} ---", flush=True)

        ev_d = sub["ny_date"].cast(pl.String).to_numpy()[eidx]
        rk = _causal_roll_ranks(pr, ev_d, 120)
        c_ret = sub["cont_ret"].to_numpy()[eidx]
        f_ret = sub["fade_ret"].to_numpy()[eidx]
        c_tr = sub["cont_t_ret"].to_numpy()[eidx]
        f_tr = sub["fade_t_ret"].to_numpy()[eidx]
        c_bps = sub["cont_bps"].to_numpy()[eidx]
        f_bps = sub["fade_bps"].to_numpy()[eidx]

        for nm, arr, ba, mask in (
            ("B_TOUCH_CONT_TP", c_ret, c_bps, np.ones(len(yt), bool)),
            ("B_TOUCH_FADE_TP", f_ret, f_bps, np.ones(len(yt), bool)),
            ("B_TOUCH_CONT_TIME", c_tr, c_bps, np.ones(len(yt), bool)),
            ("B_TOUCH_FADE_TIME", f_tr, f_bps, np.ones(len(yt), bool)),
            ("ML_TOUCH_BOTH_TP", np.where(rk >= 0.80, c_ret, f_ret), np.where(rk >= 0.80, c_bps, f_bps), np.isfinite(rk) & ((rk >= 0.80) | (rk <= 0.20))),
        ):
            dv = _daily_series(d_ev, ev_d[mask], arr[mask])
            sh, p3, nt3 = _sharpe(dv), _p_sign_perm(dv, 1000, 123), _no_top3(dv)
            yrs = [_sharpe(dv[[k for k, ds in enumerate(d_ev) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
            mbps = float(np.mean(ba[mask])) if mask.any() else math.nan
            print(f"    {nm:20s} | n={int(mask.sum()):4d} bps={mbps:+5.2f} sh={sh:+.2f} p={p3:.3f} nT3={nt3:+.2f} yr=[{yrs[0]:+.1f},{yrs[1]:+.1f},{yrs[2]:+.1f}]", flush=True)
            csv_rows.append({"part": "P3_TOUCH", "group": grp, "H": 180, "name": nm, "auc": auc, "bss": bss, "bps": mbps, "sh": sh, "p": p3})

    # -----------------------------------------------------------------------
    # PART 4: NON-DIRECTIONAL BARRIER/RISK ML ON PROVEN CORE SLEEVES (2015-2019)
    # -----------------------------------------------------------------------
    print(f"\n{'='*128}\nPART 4a: BARRIER / RISK ML ON N4_USDJPY_TICK_POST_GOTOBI_S (2017-2019 WF, 0 swap)\n{'='*128}", flush=True)
    g_feats = DAILY_SUB_COLS + [c for c in LIVE_COLS if c not in ("slot_hr",)] + ["is_eom_got"]
    p_adv, eg_idx = _wf_prob(df_g, g_feats, "hit_adv_10", "exit_ms", model="Logit")
    p_fav, _ = _wf_prob(df_g, g_feats, "hit_fav_10", "exit_ms", model="Logit")
    for tg, pr in (("hit_adv_10", p_adv), ("hit_fav_10", p_fav)):
        br, auc, bs, bss, ece = _barrier_metrics(df_g[tg].to_numpy()[eg_idx], pr)
        print(f"  Cal {tg:10s}: base={br:.3f} AUC={auc:.3f} Brier={bs:.4f} BSS={bss:+.4f} ECE={ece:.4f}", flush=True)

    gd = df_g["ny_date"].cast(pl.String).to_numpy()[eg_idx]
    gr_t = df_g["r_time"].to_numpy()[eg_idx]
    gr_08 = df_g["r_tp08_sl15"].to_numpy()[eg_idx]
    gr_12 = df_g["r_tp12_sl15"].to_numpy()[eg_idx]
    gr_18 = df_g["r_tp18_sl15"].to_numpy()[eg_idx]
    rk_adv = _causal_roll_ranks(p_adv, gd, 120)
    w_risk = np.where(np.isfinite(p_adv), np.clip(1.5 - 2.0 * p_adv, 0.25, 1.5), 1.0)
    w_risk = w_risk / float(np.mean(w_risk))

    for nm, rr in (
        ("G_BASE_TIME", gr_t),
        ("G_SKIP_TOP25_ADV", np.where(np.isfinite(rk_adv) & (rk_adv >= 0.75), 0.0, gr_t)),
        ("G_RISK_SCALE_PADV", gr_t * w_risk),
        ("G_TP08_SL15", np.nan_to_num(gr_08, nan=0.0)),
        ("G_TP12_SL15", np.nan_to_num(gr_12, nan=0.0)),
        ("G_TP18_SL15", np.nan_to_num(gr_18, nan=0.0)),
        ("G_DYN_TP_BY_PFAV", np.where(np.isfinite(p_fav) & (p_fav >= 0.45), np.nan_to_num(gr_18, nan=0.0), np.nan_to_num(gr_08, nan=0.0))),
    ):
        dv = _daily_series(days_3y_fx, gd, rr)
        sh, p3, nt3 = _sharpe(dv), _p_sign_perm(dv, 1000, 123), _no_top3(dv)
        yrs = [_sharpe(dv[[k for k, ds in enumerate(days_3y_fx) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
        print(f"  {nm:22s} | n={int(np.sum(rr!=0)):3d} sh={sh:+.2f} p={p3:.3f} nT3={nt3:+.2f} yr=[{yrs[0]:+.2f},{yrs[1]:+.2f},{yrs[2]:+.2f}]", flush=True)
        csv_rows.append({"part": "P4a_GOT", "group": "USDJPY", "H": 300, "name": nm, "sh": sh, "p": p3})

    print(f"\n{'='*128}\nPART 4b: TAIL-MAE RISK ML ON S1_FX_TICK_H2d | MLP_SW (2017-2019 WF, 0x / cfd_1x)\n{'='*128}", flush=True)
    d_dir = ROOT / "data" / "derived"
    fx = pl.read_parquet(d_dir / "daily_panel_FX_2015_2019.parquet").filter(pl.col("no_data_H2d") == 0).sort("dec_ms", "symbol")
    lbl1 = pl.read_parquet(d_dir / "tick_path_labels_S1_2015_2019.parquet").sort("dec_ms", "symbol")
    df1 = pl.concat([fx, lbl1.drop(["symbol", "dec_ms"])], how="horizontal").filter(pl.col("time_l0").is_finite() & pl.col("time_s0").is_finite())
    max_mae = np.maximum(np.nan_to_num(df1["mae_l_R"].to_numpy().copy(), nan=0.0), np.nan_to_num(df1["mae_s_R"].to_numpy().copy(), nan=0.0))
    df1 = df1.with_columns(pl.Series("y_tail_mae125", (max_mae > 1.25).astype(int)))

    p_tail, e1_idx = _wf_prob(df1, DAILY_TAB_COLS, "y_tail_mae125", "exit_ms_H2d", model="Logit")
    br, auc, bs, bss, ece = _barrier_metrics(df1["y_tail_mae125"].to_numpy()[e1_idx], p_tail)
    print(f"  Cal y_tail_mae125: base={br:.3f} AUC={auc:.3f} Brier={bs:.4f} BSS={bss:+.4f} ECE={ece:.4f}", flush=True)

    # Rebuild S1 MLP_RG predictions on EVAL_YEARS
    X1 = df1.select(DAILY_TAB_COLS).to_numpy().astype(np.float64)
    y1 = 0.5 * (df1["time_l0"].to_numpy() - df1["time_s0"].to_numpy())
    dm1 = df1["dec_ms"].to_numpy().astype(np.int64)
    em1 = df1["exit_ms_H2d"].to_numpy().astype(np.int64)
    dy1 = df1["ny_date"].cast(pl.String).to_numpy()
    sy1 = df1["symbol"].to_numpy()
    yr1 = df1["year"].to_numpy().astype(np.int32)
    ev_m1 = np.isin(yr1, EVAL_YEARS)
    ev_pos1 = np.full(len(df1), -1, dtype=np.int64); ev_pos1[e1_idx] = np.arange(len(e1_idx))
    p_mlp = np.full(len(e1_idx), np.nan)
    for tr_s, cut, end in _fold_cuts_q():
        tm = (dm1 >= tr_s) & (em1 > 0) & (em1 < cut) & np.isfinite(y1)
        em = (dm1 >= cut) & (dm1 < end) & ev_m1
        if tm.sum() < 40 or em.sum() == 0: continue
        med = np.nanmedian(X1[tm], axis=0); med = np.where(np.isfinite(med), med, 0.0)
        Xt = np.where(np.isfinite(X1[tm]), X1[tm], med); Xe = np.where(np.isfinite(X1[em]), X1[em], med)
        acc = np.zeros(em.sum())
        for sd in (0, 1, 2):
            qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=sd)
            m = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True, n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt)//8)), random_state=sd).fit(np.clip(qt.fit_transform(Xt), -5, 5), y1[tm])
            acc += m.predict(np.clip(qt.transform(Xe), -5, 5))
        p_mlp[ev_pos1[em]] = acc / 3.0

    sw_diff = np.nan_to_num(df1["sw_l_R"].to_numpy()[e1_idx].copy(), nan=0.0) - np.nan_to_num(df1["sw_s_R"].to_numpy()[e1_idx].copy(), nan=0.0)
    sc_s1 = p_mlp - 0.5 * sw_diff
    d_e1, dm_e1, em_e1, sy_e1 = dy1[e1_idx], dm1[e1_idx], em1[e1_idx], sy1[e1_idx]
    rk_s1 = _causal_roll_ranks(sc_s1, d_e1, 120)
    rk_tail = _causal_roll_ranks(p_tail, d_e1, 120)

    for nm, mode in (("S1_SW_BASE", "base"), ("S1_SW_SKIP_TOP25_TAIL", "skip"), ("S1_SW_INV_TAIL_SCALE", "scale")):
        shs = {}
        for tag, lc, sc_c in (("0x", "time_l0", "time_s0"), ("1x", "time_l1", "time_s1")):
            rl, rs = df1[lc].to_numpy()[e1_idx], df1[sc_c].to_numpy()[e1_idx]
            busy: dict[str, int] = {}
            td, tr = [], []
            for i in range(len(dm_e1)):
                s = str(sy_e1[i])
                if dm_e1[i] < busy.get(s, -1) or em_e1[i] <= dm_e1[i] or not np.isfinite(rk_s1[i]):
                    continue
                side = 1 if rk_s1[i] >= 0.80 else (-1 if rk_s1[i] <= 0.20 else 0)
                if side == 0:
                    continue
                if mode == "skip" and np.isfinite(rk_tail[i]) and rk_tail[i] >= 0.75:
                    continue
                wt = 1.0
                if mode == "scale" and np.isfinite(p_tail[i]):
                    wt = float(np.clip(1.3 - 1.5 * p_tail[i], 0.3, 1.3))
                ret = rl[i] if side > 0 else rs[i]
                if not np.isfinite(ret):
                    continue
                busy[s] = int(em_e1[i])
                td.append(str(d_e1[i])); tr.append(float(ret * wt))
            dv = _daily_series(days_3y_fx, np.asarray(td), np.asarray(tr))
            shs[tag] = (_sharpe(dv), _p_sign_perm(dv, 1000, 123), _no_top3(dv))
        print(f"  {nm:24s} | 0x sh={shs['0x'][0]:+.2f} p={shs['0x'][1]:.3f} nT3={shs['0x'][2]:+.2f} | 1x sh={shs['1x'][0]:+.2f} p={shs['1x'][1]:.3f}", flush=True)
        csv_rows.append({"part": "P4b_S1", "group": "FX2", "H": 2880, "name": nm, "sh": shs["0x"][0], "sh_1x": shs["1x"][0], "p": shs["0x"][1]})

    out_csv = d_dir / "explore_barrier_prob_2015_2019.csv"
    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {len(csv_rows)} rows -> {out_csv.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
