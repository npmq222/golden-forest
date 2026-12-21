"""
Strictly causal reusable panel builder for `US_IDX | C_us_open | d=5, H=240`
(`ALL-64` features = 16 `ev` + 27 `tk` + 21 `t1`) with real-tick `fill.py` execution
and holdout seal guards (`research/PLAN.md` §4–§5).

Self-contained under `src/` (never imports from `scripts/`).
Refuses any `last >= 2025-01-01` or holdout month (`is_holdout_month`).
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.calendar import is_bad_day, ny_ms, skip_day
from goldenforest.events import commission_per_m
from goldenforest.factors import attach_composite_factors
from goldenforest.features import (
    FeatureConfig,
    _event_1m_features,
    attach_calendar_and_history,
    load_minute_bars,
    months_between,
)
from goldenforest.fill import Costs, Order, flat_by, simulate
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]
US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
GRID_MS = 5_000
TICK_INC_SENS = (0.001, 0.1, 0.5, 1.0)

EV_16 = [
    "ev_d_ret_sig", "ev_d_abs_sig", "ev_d_range_sig", "ev_d_max_ext_sig", "ev_d_retrace",
    "ev_d_flips", "ev_d_first1_share", "ev_d_last1_share", "ev_d_adverse_ext_sig",
    "ev_d_adv_frac", "ev_d_eff", "ev_d_peak_time", "ev_d_ret_slot", "ev_d_adv_slot", "ev_d_z",
    "cal_has_0830_news_today",
]
TK_27 = [
    "tk_d_adverse_ext_slot", "tk_d_adv_frac", "tk_d_underwater_tw", "tk_d_time_to_peak",
    "tk_d_late_share", "tk_d_drift_tstat", "tk_d_rv_expansion", "tk_d_er_5s", "tk_d_jump_ratio",
    "tk_ac1_5s_d", "tk_d_r2_lin", "tk_tick_imbal_d", "tk_run_len_asym_d", "tk_quote_dir_imbal_d",
    "tk_spr_peak_rel_d", "tk_spr_recovery_d", "tk_pre_spr_ramp", "tk_rate_decay_d",
    "tk_burstiness_d", "tk_max_freeze_rel_d", "tk_pre_rate_ramp", "tk_pre_rv_coil",
    "tk_ac1_5s_pre", "tk_break_hold_tw_d", "tk_fakeout_flag_d", "tk_lift_vs_pull_d", "tk_vr_5s_60s",
]
T1_21 = [
    "xm_em_fx_resid_dxy_r60", "xm_carry_lead_sp_r15", "xm_au_ag_r60", "xm_cu_au_r1d",
    "xm_brent_wti_r1d", "xm_eu_stress_r60", "xm_apac_vs_jp_r1d",
    "dy_real_y10_chg5d", "dy_bei_5y_chg5d_z", "dy_finstress_z3y", "dy_finstress_chg4w", "dy_epu_z",
    "cal_eom_signed_flow", "cal_eoq_signed_flow", "cal_tom",
    "st_gap_atr20", "st_prev_clv", "st_prev_range_atr20", "st_vr_5_60m", "st_dd_high_20d", "st_range_pos_20d",
]
ALL64_FEATURES = EV_16 + TK_27 + T1_21


def _trading_days(first: datetime.date, last: datetime.date) -> list[datetime.date]:
    out, d = [], first
    while d <= last:
        if not skip_day(d, "index"):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _grid_log_mids(ts: np.ndarray, mid: np.ndarray, t_start: int, t_end: int, step_ms: int = GRID_MS) -> np.ndarray:
    grid = np.arange(t_start, t_end + 1, step_ms, dtype=np.int64)
    idx = np.searchsorted(ts, grid, side="right") - 1
    out = np.full(len(grid), np.nan, dtype=np.float64)
    ok = idx >= 0
    out[ok] = np.log(mid[idx[ok]])
    return out


def _tw_mean(ts: np.ndarray, vals: np.ndarray, t_start: int, t_end: int) -> float:
    if len(ts) == 0 or t_end <= t_start:
        return math.nan
    ends = np.empty_like(ts)
    ends[:-1] = np.minimum(ts[1:], t_end)
    ends[-1] = t_end
    starts = np.maximum(ts, t_start)
    w = np.maximum(ends - starts, 0).astype(np.float64)
    ok = (w > 0) & np.isfinite(vals)
    ws = float(w[ok].sum())
    return float(np.dot(w[ok], vals[ok]) / ws) if ws > 0 else math.nan


def _run_len_asym(sgn: np.ndarray) -> float:
    nz = sgn[sgn != 0]
    if len(nz) < 4:
        return math.nan
    changes = np.flatnonzero(nz[1:] != nz[:-1]) + 1
    starts = np.concatenate([[0], changes])
    ends = np.concatenate([changes, [len(nz)]])
    lens = (ends - starts).astype(np.float64)
    vals = nz[starts]
    pos = lens[vals > 0]
    neg = lens[vals < 0]
    if len(pos) == 0 or len(neg) == 0:
        return math.nan
    mp, mn = float(pos.mean()), float(neg.mean())
    return (mp - mn) / (mp + mn) if (mp + mn) > 0 else math.nan


def _r2_linear(y: np.ndarray) -> float:
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return math.nan
    yv = y[ok]
    yv = yv - yv.mean()
    sst = float(np.dot(yv, yv))
    if sst <= 0:
        return math.nan
    x = np.arange(len(y), dtype=np.float64)[ok]
    x = x - x.mean()
    sxx = float(np.dot(x, x))
    if sxx <= 0:
        return math.nan
    r = float(np.dot(x, yv)) / math.sqrt(sxx * sst)
    return float(np.clip(r * r, 0.0, 1.0))


def _extract_1m_ev_features(
    ts: np.ndarray,
    mid: np.ndarray,
    T: int,
    dec: int,
    s_dir: int,
    ev_sig60: float,
    d_min: int,
) -> dict[str, float]:
    """Exact port from `scripts/sweep_us_open_2015_2019.py` (strictly ticks <= dec)."""
    i_T = int(np.searchsorted(ts, T, "right")) - 1
    i_dec = int(np.searchsorted(ts, dec, "right")) - 1
    if i_T < 0 or i_dec <= i_T:
        return {}
    grid = np.arange(T, dec + 1, 60_000, dtype=np.int64)
    idx = np.searchsorted(ts, grid, "right") - 1
    if (idx < 0).any():
        return {}
    gm = mid[idx]
    if not (gm > 0).all():
        return {}
    lpath = np.log(gm / gm[0])
    d_ret = float(lpath[-1])
    d_scale = ev_sig60 * math.sqrt(max(d_min, 1))
    p_rng = float(lpath.max() - lpath.min())
    max_abs = float(np.max(np.abs(lpath)))
    r_d = np.diff(lpath)
    out = {
        "ev_d_ret_sig": d_ret / d_scale,
        "ev_d_abs_sig": abs(d_ret) / d_scale,
        "ev_d_range_sig": p_rng / d_scale,
        "ev_d_max_ext_sig": max_abs / d_scale,
        "ev_d_retrace": (1.0 - abs(d_ret) / max_abs) if max_abs > 0 else math.nan,
        "ev_d_eff": (abs(d_ret) / float(np.sum(np.abs(r_d)))) if np.sum(np.abs(r_d)) > 0 else math.nan,
    }
    nz = np.sign(r_d)
    nz = nz[nz != 0]
    out["ev_d_flips"] = float(np.sum(nz[1:] != nz[:-1])) / float(len(nz) - 1) if len(nz) >= 2 else 0.0
    out["ev_d_first1_share"] = (abs(float(r_d[0])) / max_abs) if (max_abs > 0 and len(r_d) >= 1) else math.nan
    if s_dir != 0:
        sp = s_dir * lpath
        adv = float(np.max(np.maximum(-sp, 0.0)))
        out["ev_d_adverse_ext_sig"] = adv / d_scale
        out["ev_d_adv_frac"] = (adv / abs(d_ret)) if abs(d_ret) > 1e-12 else math.nan
        out["ev_d_last1_share"] = (s_dir * float(r_d[-1]) / abs(d_ret)) if (abs(d_ret) > 1e-12 and len(r_d) >= 1) else math.nan
        out["ev_d_peak_time"] = float(np.argmax(sp)) / float(max(len(lpath) - 1, 1))
    return out


def _compute_tk_event_features(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    mid: np.ndarray,
    spr: np.ndarray,
    T: int,
    dec: int,
    s_dir: int,
    ev_sig60: float,
    d_min: int,
    slot_abs_d_20: float,
) -> dict[str, float]:
    """Exact port of volume-free `tk_*` features from `scripts/build_tick_micro.py` for US indices."""
    rec: dict[str, float] = {}
    i_T = int(np.searchsorted(ts, T, "right")) - 1
    i_dec = int(np.searchsorted(ts, dec, "right")) - 1
    a_60 = int(np.searchsorted(ts, T - 3_600_000, "left"))
    a_30 = int(np.searchsorted(ts, T - 1_800_000, "left"))
    a_5 = int(np.searchsorted(ts, T - 300_000, "left"))
    if i_T < 5 or i_dec <= i_T or (T - int(ts[i_T])) > 120_000 or (dec - int(ts[i_dec])) > 120_000:
        return rec
    if (i_T - a_30) < 10:
        return rec

    mT = float(mid[i_T])
    mD = float(mid[i_dec])
    if not (mT > 0 and mD > 0):
        return rec
    d_ret = math.log(mD / mT)
    R_d = ev_sig60 * math.sqrt(max(d_min, 1)) if (np.isfinite(ev_sig60) and ev_sig60 > 0) else math.nan

    r_lo, r_hi = i_T + 1, i_dec + 1
    n_d = r_hi - r_lo
    if n_d < 3:
        return rec
    ts_d = ts[r_lo:r_hi]
    m_d = mid[r_lo:r_hi]
    b_d = bid[r_lo:r_hi]
    a_d = ask[r_lo:r_hi]
    spr_d = spr[r_lo:r_hi]
    path = np.log(m_d / mT)

    # 1. Tick-level adverse excursion & underwater time-weight
    if s_dir != 0:
        sp = s_dir * path
        adv = float(np.max(np.maximum(-sp, 0.0)))
        if np.isfinite(slot_abs_d_20) and slot_abs_d_20 > 0:
            rec["tk_d_adverse_ext_slot"] = adv / slot_abs_d_20
        if abs(d_ret) > 1e-12:
            rec["tk_d_adv_frac"] = adv / abs(d_ret)
        ends = np.empty_like(ts_d)
        ends[:-1] = ts_d[1:]
        ends[-1] = dec
        w = np.maximum(ends - ts_d, 0).astype(np.float64)
        ws = float(w.sum())
        if ws > 0:
            rec["tk_d_underwater_tw"] = float(w[sp < 0].sum() / ws)
        ipk = int(np.argmax(sp))
        rec["tk_d_time_to_peak"] = float(ts_d[ipk] - T) / float(max(dec - T, 1))
        t_60pct = T + int(0.6 * (dec - T))
        i_60p = int(np.searchsorted(ts, t_60pct, "right")) - 1
        if i_60p >= i_T and abs(d_ret) > 1e-12:
            late_r = s_dir * math.log(mD / float(mid[i_60p]))
            rec["tk_d_late_share"] = late_r / abs(d_ret)

    # 2. Uniform 5s grid inside (T, dec]
    lm_d5 = _grid_log_mids(ts[a_30:r_hi], mid[a_30:r_hi], T, dec, GRID_MS)
    if np.isfinite(lm_d5).all() and len(lm_d5) >= 6:
        r5s = np.diff(lm_d5)
        rv2 = float(np.sum(r5s * r5s))
        rv = math.sqrt(rv2)
        if rv > 0:
            rec["tk_d_drift_tstat"] = d_ret / rv
            if np.isfinite(R_d) and R_d > 0:
                rec["tk_d_rv_expansion"] = rv / R_d
            s_abs = float(np.sum(np.abs(r5s)))
            if s_abs > 0:
                rec["tk_d_er_5s"] = abs(d_ret) / s_abs
            if len(r5s) >= 3:
                bv = (math.pi / 2.0) * (len(r5s) / (len(r5s) - 1.0)) * float(np.sum(np.abs(r5s[1:]) * np.abs(r5s[:-1])))
                rec["tk_d_jump_ratio"] = max(0.0, rv2 - bv) / rv2
                if np.std(r5s[:-1]) > 0 and np.std(r5s[1:]) > 0:
                    rec["tk_ac1_5s_d"] = float(np.corrcoef(r5s[:-1], r5s[1:])[0, 1])
        rec["tk_d_r2_lin"] = _r2_linear(lm_d5 - lm_d5[0])

    # 3. Tick-rule imbalance & run-length asymmetry
    dm = m_d - mid[r_lo - 1 : r_hi - 1]
    sgn_m = np.sign(dm)
    n_chg_m = int(np.sum(sgn_m != 0))
    if n_chg_m >= 2:
        rec["tk_tick_imbal_d"] = float(np.sum(sgn_m)) / float(n_chg_m)
        rec["tk_run_len_asym_d"] = _run_len_asym(sgn_m)

    # 4. Quote-side update asymmetry (lift vs pull)
    db = b_d - bid[r_lo - 1 : r_hi - 1]
    da = a_d - ask[r_lo - 1 : r_hi - 1]
    up_ask = int(np.sum((da > 0) & (db == 0)))
    up_bid = int(np.sum((db > 0) & (da == 0)))
    dn_bid = int(np.sum((db < 0) & (da == 0)))
    dn_ask = int(np.sum((da < 0) & (db == 0)))
    both_up = int(np.sum((db > 0) & (da > 0)))
    both_dn = int(np.sum((db < 0) & (da < 0)))
    n_q = up_ask + up_bid + dn_bid + dn_ask + both_up + both_dn
    if n_q >= 2:
        rec["tk_quote_dir_imbal_d"] = float((up_bid + up_ask + both_up) - (dn_bid + dn_ask + both_dn)) / float(n_q)
    n_1s = up_ask + up_bid + dn_bid + dn_ask
    if n_1s >= 2 and s_dir != 0:
        rec["tk_lift_vs_pull_d"] = float(s_dir * ((up_bid - up_ask) - (dn_ask - dn_bid))) / float(n_1s)

    # 5. Spread dynamics, arrival rate decay, burstiness, freeze
    spr_pre = _tw_mean(ts[a_30 : i_T + 1], spr[a_30 : i_T + 1], T - 1_800_000, T)
    spr_last60 = _tw_mean(ts[r_lo:r_hi], spr_d, max(T, dec - 60_000), dec)
    if np.isfinite(spr_pre) and spr_pre > 0:
        spr_p98 = float(np.quantile(spr_d, 0.98))
        rec["tk_spr_peak_rel_d"] = spr_p98 / spr_pre
        if spr_p98 > 0 and np.isfinite(spr_last60):
            rec["tk_spr_recovery_d"] = spr_last60 / spr_p98
        spr_p5 = _tw_mean(ts[a_5 : i_T + 1], spr[a_5 : i_T + 1], T - 300_000, T)
        spr_p25 = _tw_mean(ts[a_30:a_5], spr[a_30:a_5], T - 1_800_000, T - 300_000)
        if np.isfinite(spr_p5) and np.isfinite(spr_p25) and spr_p25 > 0:
            rec["tk_pre_spr_ramp"] = spr_p5 / spr_p25

    n_first60 = int(np.searchsorted(ts_d, T + 60_000, "right"))
    n_last60 = n_d - int(np.searchsorted(ts_d, dec - 60_000, "left"))
    rec["tk_rate_decay_d"] = math.log(max(n_last60, 1) / max(n_first60, 1))
    dt_d = np.diff(ts_d).astype(np.float64)
    dt_pre = np.diff(ts[a_30 : i_T + 1]).astype(np.float64)
    if len(dt_d) >= 5:
        mu_dt, sd_dt = float(dt_d.mean()), float(dt_d.std())
        if (mu_dt + sd_dt) > 0:
            rec["tk_burstiness_d"] = (sd_dt - mu_dt) / (sd_dt + mu_dt)
        if len(dt_pre) >= 5:
            med_pre = float(np.median(dt_pre))
            if med_pre > 0:
                rec["tk_max_freeze_rel_d"] = math.log(max(float(dt_d.max()), 1.0) / med_pre)

    r_p5 = float(i_T + 1 - a_5) / 5.0
    r_p25 = float(a_5 - a_30) / 25.0
    if r_p25 > 0:
        rec["tk_pre_rate_ramp"] = r_p5 / r_p25

    lm_pre5 = _grid_log_mids(ts[a_60 : i_T + 1], mid[a_60 : i_T + 1], T - 3_600_000, T, GRID_MS)
    if np.isfinite(lm_pre5).sum() >= 600:
        r5p = np.diff(lm_pre5)
        ok = np.isfinite(r5p)
        if ok.sum() >= 400:
            r_last5 = r5p[-60:]
            r_prev25 = r5p[-360:-60]
            if np.isfinite(r_last5).sum() >= 40 and np.isfinite(r_prev25).sum() >= 200:
                rv_l = float(np.std(r_last5[np.isfinite(r_last5)]))
                rv_p = float(np.std(r_prev25[np.isfinite(r_prev25)]))
                if rv_p > 0:
                    rec["tk_pre_rv_coil"] = rv_l / rv_p
            r30 = r5p[-360:]
            ok30 = np.isfinite(r30[:-1]) & np.isfinite(r30[1:])
            if ok30.sum() >= 100 and np.std(r30[:-1][ok30]) > 0 and np.std(r30[1:][ok30]) > 0:
                rec["tk_ac1_5s_pre"] = float(np.corrcoef(r30[:-1][ok30], r30[1:][ok30])[0, 1])
            if np.isfinite(lm_pre5).all():
                v5 = float(np.var(r5p))
                lm60 = lm_pre5[::12]
                if len(lm60) >= 30 and v5 > 0:
                    rec["tk_vr_5s_60s"] = float(np.var(np.diff(lm60))) / (12.0 * v5)

    # 6. Range break-hold & fakeout vs pre-event [T-30m, T]
    m_pre30 = mid[a_30 : i_T + 1]
    h30, l30 = float(m_pre30.max()), float(m_pre30.min())
    if s_dir != 0 and h30 > l30:
        b_flag = np.where(m_d > h30, 1.0, np.where(m_d < l30, -1.0, 0.0))
        ends = np.empty_like(ts_d)
        ends[:-1] = ts_d[1:]
        ends[-1] = dec
        w = np.maximum(ends - ts_d, 0).astype(np.float64)
        ws = float(w.sum())
        if ws > 0:
            rec["tk_break_hold_tw_d"] = float(s_dir * np.dot(w, b_flag) / ws)
        broke_s = bool((s_dir > 0 and m_d.max() > h30) or (s_dir < 0 and m_d.min() < l30))
        rec["tk_fakeout_flag_d"] = 1.0 if (broke_s and (l30 <= mD <= h30)) else 0.0

    return rec


def _days_with_0830_news(cal_events: pl.DataFrame) -> set[datetime.date]:
    """Deterministic set of NY dates with a scheduled macro release in [08:30, 09:30) NY."""
    from goldenforest.calendar import NY

    sched = cal_events.filter((pl.col("window_min") == 0) & (pl.col("scheduled") == True))  # noqa: E712
    out: set[datetime.date] = set()
    for t in sched["ts_ms"].to_list():
        dt = datetime.datetime.fromtimestamp(int(t) / 1000.0, NY)
        tod = dt.hour * 60 + dt.minute
        if 8 * 60 + 30 <= tod < 9 * 60 + 30:
            out.add(dt.date())
    return out


def _build_t1_and_news_lookup(
    first: datetime.date,
    last: datetime.date,
    d_min: int,
    h_min: int,
    root: Path,
) -> tuple[pl.DataFrame, set[datetime.date]]:
    """Build exact 21 Tier-1 context cols + deterministic 08:30 NY news dates using causal `features` & `factors`."""
    if last >= datetime.date(2025, 1, 1):
        raise PermissionError("refused: last date reaches the holdout")
    mos = months_between(first - datetime.timedelta(days=70), last)
    if any(is_holdout_month(m) for m in mos):
        raise PermissionError("refused: months reach the holdout")
    cal_events = pl.read_csv(root / "research" / "calendar" / "events.csv", infer_schema_length=10000)
    days_0830 = _days_with_0830_news(cal_events)
    cfg = FeatureConfig(d_min=d_min, h_min=h_min)
    days = _trading_days(first, last)
    end_ms = exploration_end_ms()

    parts = []
    for sym in US_IDX:
        m = load_minute_bars(sym, mos, root=root)
        if m.height == 0:
            continue
        rows = []
        for d in days:
            if is_bad_day(sym, d):
                continue
            T = ny_ms(d, 9, 30)
            dec = T + d_min * 60_000
            if dec >= end_ms:
                continue
            rows.append((sym, "C_us_open", "us_open", d, T, dec, d_min, 0, 1))
        if not rows:
            continue
        ev = pl.DataFrame(
            rows,
            schema=["symbol", "family", "event_name", "day", "T", "dec_ms", "d_min", "side_init", "is_scheduled"],
            orient="row",
        ).sort("T")
        ev = _event_1m_features(sym, ev, m, cfg)
        if ev.height == 0:
            continue
        ev = attach_calendar_and_history(ev, cal_events, m, cfg)
        parts.append(ev)

    if not parts:
        return pl.DataFrame(schema={"symbol": pl.String, "day": pl.Date}), days_0830
    all_ev = pl.concat(parts, how="diagonal_relaxed")
    all_ev = attach_composite_factors(all_ev, first=first, last=last, d_min=d_min, warmup_days=70, root=root)
    keep = ["symbol", "day", *T1_21]
    keep = [c for c in keep if c in all_ev.columns]
    return all_ev.select(keep).unique(subset=["symbol", "day"], keep="first"), days_0830


def build_us_open_panel(
    first: datetime.date,
    last: datetime.date,
    d_min: int = 5,
    h_min: int = 240,
    root: Path = ROOT,
    include_sens: bool = True,
) -> pl.DataFrame:
    """
    Build leak-proof `US_IDX | C_us_open | d=d_min, H=h_min` panel with ALL-64 features
    and real-tick `fill.py` payoffs (`r_time`, `r_fade`, `r_long`, `r_short`, bps, optional sensitivities).
    """
    if last >= datetime.date(2025, 1, 1):
        raise PermissionError("refused: last date reaches the holdout")
    warmup_start = datetime.date(2014, 11, 1) if first == datetime.date(2015, 1, 1) else first - datetime.timedelta(days=65)
    mos_all = months_between(warmup_start, last)
    if any(is_holdout_month(m) for m in mos_all):
        raise PermissionError("refused: months reach the holdout")
    end_ms = exploration_end_ms()

    days_all = _trading_days(warmup_start, last)
    by_mo: dict[str, list[datetime.date]] = {}
    for d in days_all:
        by_mo.setdefault(f"{d.year}-{d.month:02d}", []).append(d)

    rows = []
    for sym in US_IDX:
        comm = commission_per_m(sym)
        c_def = Costs(tick=0.001, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
        c_fee52 = Costs(tick=0.001, commission_per_m=52.5, latency_ms=1000, stop_latency_ms=1000)
        c_lat2 = Costs(tick=0.001, commission_per_m=comm, latency_ms=2000, stop_latency_ms=2000)
        c_lat5 = Costs(tick=0.001, commission_per_m=comm, latency_ms=5000, stop_latency_ms=5000)
        hist_fwd: list[float] = []
        hist_absd: list[float] = []

        for mo in sorted(by_mo):
            f = root / "data" / "dukascopy" / sym / f"{mo}.parquet"
            if not f.exists():
                continue
            df_m = (
                pl.read_parquet(f)
                .filter(pl.col("ts_ms") < end_ms)
                .with_row_index("_i")
                .sort("ts_ms", "_i", maintain_order=True)
                .drop("_i")
            )
            if df_m.height == 0:
                continue
            ts = df_m["ts_ms"].to_numpy().astype(np.int64)
            bid = df_m["bid"].to_numpy().astype(np.float64)
            ask = df_m["ask"].to_numpy().astype(np.float64)
            mid = 0.5 * (bid + ask)
            spr = np.where(mid > 0, (ask - bid) / mid, np.nan)

            for day in by_mo[mo]:
                if is_bad_day(sym, day):
                    continue
                T = ny_ms(day, 9, 30)
                g60 = np.arange(T - 3_600_000, T + 1, 60_000, dtype=np.int64)
                ig = np.searchsorted(ts, g60, "right") - 1
                if (ig < 0).any() or (T - int(ts[ig[-1]])) > 120_000:
                    continue
                ev_sig60 = float(np.std(np.diff(np.log(mid[ig]))))
                if not (ev_sig60 > 0 and np.isfinite(ev_sig60)):
                    continue
                mT = float(mid[ig[-1]])
                dec = T + d_min * 60_000
                i_dec = int(np.searchsorted(ts, dec, "right")) - 1
                if i_dec < 0 or (dec - int(ts[i_dec])) > 120_000:
                    continue
                mD = float(mid[i_dec])
                s_dir = int(np.sign(mD - mT))
                cost_dec = (float(ask[i_dec]) - float(bid[i_dec])) / mD + 2.0 * comm / 1e6
                slot_abs_d = float(np.median(hist_absd[-20:])) if len(hist_absd) >= 10 else math.nan

                ex_ms = flat_by(dec, h_min)
                i_ex = int(np.searchsorted(ts, ex_ms, "right")) - 1
                if i_ex <= i_dec or (ex_ms - int(ts[i_ex])) > 300_000:
                    hist_absd.append(abs(math.log(mD / mT)))
                    continue
                abs_fwd = abs(math.log(float(mid[i_ex]) / mD))
                slot_vol = float(np.median(hist_fwd[-20:])) if len(hist_fwd) >= 10 else math.nan

                if day >= first and s_dir != 0 and np.isfinite(slot_vol) and slot_vol > 0 and slot_vol >= 5.0 * cost_dec:
                    R = slot_vol
                    f_time = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_def)
                    f_fade = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms), c_def)
                    if f_time.filled and f_fade.filled:
                        f_long = f_time if s_dir > 0 else f_fade
                        f_short = f_fade if s_dir > 0 else f_time
                        rec: dict = {
                            "symbol": sym, "day": day, "year": day.year, "T": T, "dec_ms": dec,
                            "d_min": d_min, "h_min": h_min, "side_dir": s_dir,
                            "R": R, "cost_R": cost_dec / R, "exit_ms": ex_ms,
                            "r_time": f_time.net / R, "r_fade": f_fade.net / R,
                            "bps_cont": f_time.net * 1e4, "bps_fade": f_fade.net * 1e4,
                            "r_long": f_long.net / R, "r_short": f_short.net / R,
                            "bps_long": f_long.net * 1e4, "bps_short": f_short.net * 1e4,
                        }
                        ev_f = _extract_1m_ev_features(ts, mid, T, dec, s_dir, ev_sig60, d_min)
                        tk_f = _compute_tk_event_features(ts, bid, ask, mid, spr, T, dec, s_dir, ev_sig60, d_min, slot_abs_d)
                        if np.isfinite(slot_abs_d) and slot_abs_d > 0:
                            ev_f["ev_d_ret_slot"] = math.log(mD / mT) / slot_abs_d
                            ev_f["ev_d_z"] = abs(math.log(mD / mT)) / slot_abs_d
                            if "ev_d_adverse_ext_sig" in ev_f:
                                ev_f["ev_d_adv_slot"] = (ev_f["ev_d_adverse_ext_sig"] * ev_sig60 * math.sqrt(d_min)) / slot_abs_d
                        rec.update(ev_f)
                        rec.update(tk_f)

                        if include_sens:
                            ff = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_fee52)
                            fff = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms), c_fee52)
                            fl2 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_lat2)
                            fl2f = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms), c_lat2)
                            fl5 = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_lat5)
                            fl5f = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms), c_lat5)
                            rec["r_time_fee52"] = ff.net / R if ff.filled else math.nan
                            rec["r_fade_fee52"] = fff.net / R if fff.filled else math.nan
                            rec["r_time_lat2s"] = fl2.net / R if fl2.filled else math.nan
                            rec["r_fade_lat2s"] = fl2f.net / R if fl2f.filled else math.nan
                            rec["r_time_lat5s"] = fl5.net / R if fl5.filled else math.nan
                            rec["r_fade_lat5s"] = fl5f.net / R if fl5f.filled else math.nan
                            for tk_inc in TICK_INC_SENS:
                                cc = Costs(tick=tk_inc, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
                                fsc = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms, sl=mD * (1.0 - s_dir * R)), cc)
                                fsf = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms, sl=mD * (1.0 + s_dir * R)), cc)
                                rec[f"r_sl1_cont_tk{tk_inc}"] = fsc.net / R if fsc.filled else math.nan
                                rec[f"r_sl1_fade_tk{tk_inc}"] = fsf.net / R if fsf.filled else math.nan
                        rows.append(rec)

                # Update strictly AFTER evaluating today!
                hist_fwd.append(abs_fwd)
                hist_absd.append(abs(math.log(mD / mT)))

    panel = pl.DataFrame(rows, infer_schema_length=None).with_columns(pl.col(pl.Float64).fill_nan(None))
    t1_lookup, days_0830 = _build_t1_and_news_lookup(first, last, d_min, h_min, root=root)
    if t1_lookup.height > 0:
        panel = panel.join(t1_lookup, on=["symbol", "day"], how="left")
    panel = panel.with_columns(
        pl.col("day").is_in(list(days_0830)).cast(pl.Float64).alias("cal_has_0830_news_today")
    )

    missing = [c for c in ALL64_FEATURES if c not in panel.columns]
    if missing:
        raise RuntimeError(f"missing ALL64_FEATURES columns: {missing}")

    float_cols = [c for c, t in panel.schema.items() if t in (pl.Float64, pl.Float32)]
    panel = panel.with_columns([
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
        for c in float_cols
    ])
    return panel.sort("T", "symbol")


def causal_roll_ranks_oos(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    """
    Strictly causal percentile rank of each row vs predictions from strictly prior
    `lookback_days` unique trading days. Returns NaN when fewer than 30 prior obs exist.
    """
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
