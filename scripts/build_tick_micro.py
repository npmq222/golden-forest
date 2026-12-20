#!/usr/bin/env python3
"""
1-pass causal tick-level microstructure feature builder (2015-2019 only; refuses >= 2020).

Reads raw Dukascopy ticks from `data/dukascopy/SYMBOL/YYYY-MM.parquet` for the 6 symbols with 2015-2019 ticks
(USA500IDXUSD, USATECHIDXUSD, USA30IDXUSD, XAUUSD, EURUSD, USDJPY; DEUIDXEUR has no raw ticks in 2015-2019).
Keeps a 2-hour tail from the previous month so events on day 1 of a month have full pre-event history.

Strict causality:
- Pre-event window: ticks with `ts_ms <= T` (and `[T-60m, T]`, `[T-30m, T]`, `[T-5m, T]`).
- Reaction window: ticks with `T < ts_ms <= dec_ms`.
- Volume-based features (`tk_ofi_l1_d`, `tk_ofi_size_only_d`, `tk_microprice_disp_late`) are computed ONLY for
  FX/gold (set to null for US indices where Dukascopy quote volumes are symbolic).

Outputs: data/derived/tick_features_2015_2019.parquet (keyed by symbol, family, event_name, T, dec_ms).
"""

from __future__ import annotations

import argparse
import datetime
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.seal import exploration_end_ms  # noqa: E402

TICK_SYMBOLS = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "XAUUSD", "EURUSD", "USDJPY"]
REAL_VOL_SYMBOLS = {"EURUSD", "USDJPY", "XAUUSD"}  # US index volumes are symbolic (features_proposal.md §4)
GRID_MS = 5_000


def _grid_log_mids(ts: np.ndarray, mid: np.ndarray, t_start: int, t_end: int, step_ms: int = GRID_MS) -> np.ndarray:
    """Right-continuous last-known log(mid) on uniform grid [t_start, t_start+step, ..., t_end], strictly causal."""
    grid = np.arange(t_start, t_end + 1, step_ms, dtype=np.int64)
    idx = np.searchsorted(ts, grid, side="right") - 1
    out = np.full(len(grid), np.nan, dtype=np.float64)
    ok = idx >= 0
    out[ok] = np.log(mid[idx[ok]])
    return out


def _tw_mean(ts: np.ndarray, vals: np.ndarray, t_start: int, t_end: int) -> float:
    """Time-weighted mean of piecewise-constant `vals` over [t_start, t_end] using strictly ticks <= t_end."""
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
    """(mean_pos_run - mean_neg_run) / (mean_pos_run + mean_neg_run) on nonzero signs."""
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


def _compute_event_features(
    sym: str,
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    bvol: np.ndarray,
    avol: np.ndarray,
    mid: np.ndarray,
    spr: np.ndarray,
    T: int,
    dec: int,
    s_dir: int,
    ev_sig60: float,
    d_min: int,
    slot_abs_d_20: float,
) -> dict:
    rec: dict[str, float] = {}
    has_real_vol = sym in REAL_VOL_SYMBOLS

    # Index slices (strict causality: pre <= T; reaction (T, dec])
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

    # Reaction slice (T, dec]
    r_lo = i_T + 1
    r_hi = i_dec + 1
    n_d = r_hi - r_lo
    if n_d < 3:
        return rec
    ts_d = ts[r_lo:r_hi]
    m_d = mid[r_lo:r_hi]
    b_d = bid[r_lo:r_hi]
    a_d = ask[r_lo:r_hi]
    spr_d = spr[r_lo:r_hi]
    path = np.log(m_d / mT)

    # First-30s return (for cross-index lead-lag)
    i_30s = int(np.searchsorted(ts, T + 30_000, "right")) - 1
    if i_30s >= i_T:
        rec["_r30s"] = math.log(float(mid[i_30s]) / mT)

    # 1. Tick-level adverse excursion & underwater time-weight
    if s_dir != 0:
        sp = s_dir * path
        adv = float(np.max(np.maximum(-sp, 0.0)))
        if np.isfinite(R_d) and R_d > 0:
            rec["tk_d_adverse_ext_sig"] = adv / R_d
        if np.isfinite(slot_abs_d_20) and slot_abs_d_20 > 0:
            rec["tk_d_adverse_ext_slot"] = adv / slot_abs_d_20
        if abs(d_ret) > 1e-12:
            rec["tk_d_adv_frac"] = adv / abs(d_ret)
        # Underwater time-weighted fraction
        ends = np.empty_like(ts_d)
        ends[:-1] = ts_d[1:]
        ends[-1] = dec
        w = np.maximum(ends - ts_d, 0).astype(np.float64)
        ws = float(w.sum())
        if ws > 0:
            rec["tk_d_underwater_tw"] = float(w[sp < 0].sum() / ws)
        # Time to peak & late share
        ipk = int(np.argmax(sp))
        rec["tk_d_time_to_peak"] = float(ts_d[ipk] - T) / float(max(dec - T, 1))
        t_60pct = T + int(0.6 * (dec - T))
        i_60p = int(np.searchsorted(ts, t_60pct, "right")) - 1
        if i_60p >= i_T and abs(d_ret) > 1e-12:
            late_r = s_dir * math.log(mD / float(mid[i_60p]))
            rec["tk_d_late_share"] = late_r / abs(d_ret)

    # 2. Uniform 5s grid inside (T, dec] (avoids bid-ask bounce)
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
        if len(r5s) >= 1 and rv > 0:
            rec["_sig5s_d"] = rv / math.sqrt(len(r5s))

    # 3. Tick-rule imbalance & run-length asymmetry (zero volume needed)
    m_prev = mid[r_lo - 1 : r_hi - 1]
    dm = m_d - m_prev
    sgn_m = np.sign(dm)
    n_chg_m = int(np.sum(sgn_m != 0))
    if n_chg_m >= 2:
        rec["tk_tick_imbal_d"] = float(np.sum(sgn_m)) / float(n_chg_m)
        rec["tk_run_len_asym_d"] = _run_len_asym(sgn_m)

    # 4. Quote-side update asymmetry (lift vs pull — ZERO volume needed!)
    b_prev = bid[r_lo - 1 : r_hi - 1]
    a_prev = ask[r_lo - 1 : r_hi - 1]
    db = b_d - b_prev
    da = a_d - a_prev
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

    # 5. Volume-based OFI & microprice (FX & gold ONLY; skip US indices!)
    if has_real_vol:
        bv_d, av_d = bvol[r_lo:r_hi], avol[r_lo:r_hi]
        bv_p, av_p = bvol[r_lo - 1 : r_hi - 1], avol[r_lo - 1 : r_hi - 1]
        e = (
            np.where(b_d >= b_prev, bv_d, 0.0)
            - np.where(b_d <= b_prev, bv_p, 0.0)
            - np.where(a_d <= a_prev, av_d, 0.0)
            + np.where(a_d >= a_prev, av_p, 0.0)
        )
        vtot = float(np.sum(bv_d + av_d))
        if vtot > 0:
            rec["tk_ofi_l1_d"] = float(np.sum(e)) / vtot
        sz_only = (db == 0) & (da == 0)
        rec["tk_size_update_share_d"] = float(np.mean(sz_only))
        if sz_only.any():
            vtot_s = float(np.sum(bv_d[sz_only] + av_d[sz_only]))
            if vtot_s > 0:
                rec["tk_ofi_size_only_d"] = float(np.sum(e[sz_only])) / vtot_s
        # Microprice displacement in last 60s [dec-60s, dec]
        i_l60 = int(np.searchsorted(ts, dec - 60_000, "left"))
        if i_dec >= i_l60:
            bl, al = bid[i_l60:r_hi], ask[i_l60:r_hi]
            bvl, avl = bvol[i_l60:r_hi], avol[i_l60:r_hi]
            sl = al - bl
            vsum = bvl + avl
            ok = (sl > 0) & (vsum > 0)
            if ok.any():
                mp = (bvl[ok] * al[ok] + avl[ok] * bl[ok]) / vsum[ok]
                disp = (mp - (al[ok] + bl[ok]) / 2.0) / sl[ok]
                rec["tk_microprice_disp_late"] = _tw_mean(ts[i_l60:r_hi][ok], disp, dec - 60_000, dec)

    # 6. Spread dynamics, arrival rate decay, burstiness, freeze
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

    # Pre-event rate ramp & RV coil ([T-5m, T) vs [T-30m, T-5m))
    r_p5 = float(i_T + 1 - a_5) / 5.0
    r_p25 = float(a_5 - a_30) / 25.0
    if r_p25 > 0:
        rec["tk_pre_rate_ramp"] = r_p5 / r_p25

    # Pre-event 5s grid: rv_coil, ac1_5s_pre, vr_5s_60s, sig5s_pre (for cross-index normalization)
    lm_pre5 = _grid_log_mids(ts[a_60 : i_T + 1], mid[a_60 : i_T + 1], T - 3_600_000, T, GRID_MS)
    if np.isfinite(lm_pre5).sum() >= 600:
        r5p = np.diff(lm_pre5)
        ok = np.isfinite(r5p)
        if ok.sum() >= 400:
            s5_all = float(np.std(r5p[ok]))
            if s5_all > 0:
                rec["_sig5s_pre"] = s5_all
            # last 5m (60 bins) vs prior 25m (300 bins)
            r_last5 = r5p[-60:]
            r_prev25 = r5p[-360:-60]
            if np.isfinite(r_last5).sum() >= 40 and np.isfinite(r_prev25).sum() >= 200:
                rv_l = float(np.std(r_last5[np.isfinite(r_last5)]))
                rv_p = float(np.std(r_prev25[np.isfinite(r_prev25)]))
                if rv_p > 0:
                    rec["tk_pre_rv_coil"] = rv_l / rv_p
            # ac1_5s on [T-30m, T]
            r30 = r5p[-360:]
            ok30 = np.isfinite(r30[:-1]) & np.isfinite(r30[1:])
            if ok30.sum() >= 100 and np.std(r30[:-1][ok30]) > 0 and np.std(r30[1:][ok30]) > 0:
                rec["tk_ac1_5s_pre"] = float(np.corrcoef(r30[:-1][ok30], r30[1:][ok30])[0, 1])
            # VR(5s -> 60s) on [T-60m, T]
            if np.isfinite(lm_pre5).all():
                v5 = float(np.var(r5p))
                lm60 = lm_pre5[::12]
                if len(lm60) >= 30 and v5 > 0:
                    rec["tk_vr_5s_60s"] = float(np.var(np.diff(lm60))) / (12.0 * v5)

    # 7. Range break-hold & fakeout vs pre-event [T-30m, T]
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
        inside_end = l30 <= mD <= h30
        rec["tk_fakeout_flag_d"] = 1.0 if (broke_s and inside_end) else 0.0

    return rec


def process_symbol(sym: str, ev_sym: pl.DataFrame, root: Path) -> pl.DataFrame:
    t0 = time.perf_counter()
    ev_sym = ev_sym.sort("T").with_columns(
        pl.from_epoch("T", time_unit="ms").dt.replace_time_zone("UTC").dt.strftime("%Y-%m").alias("_mo")
    )
    mos = sorted(ev_sym["_mo"].unique().to_list())
    tail_ms = 2 * 3600_000
    prev_mo_loaded = None
    tail = None
    rows = []

    for mo in mos:
        y, mm = map(int, mo.split("-"))
        if y >= 2020:
            raise PermissionError("refused: tick micro builder stays strictly inside 2015-2019")
        cur_f = root / "data" / "dukascopy" / sym / f"{mo}.parquet"
        if not cur_f.exists():
            continue
        # Load previous month tail if not already contiguous
        py, pm = (y - 1, 12) if mm == 1 else (y, mm - 1)
        prev_mo = f"{py:04d}-{pm:02d}"
        if prev_mo_loaded != prev_mo:
            prev_f = root / "data" / "dukascopy" / sym / f"{prev_mo}.parquet"
            if prev_f.exists():
                t_cut = int(datetime.datetime(y, mm, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000) - tail_ms
                pt = pl.scan_parquet(prev_f).filter(pl.col("ts_ms") >= t_cut).collect()
                pt = pt.with_row_index("_i").sort("ts_ms", "_i", maintain_order=True).drop("_i")
                tail = pt
            else:
                tail = None

        df_m = pl.read_parquet(cur_f)
        df_m = df_m.filter(pl.col("ts_ms") < exploration_end_ms())
        df_m = df_m.with_row_index("_i").sort("ts_ms", "_i", maintain_order=True).drop("_i")
        if tail is not None and tail.height > 0:
            df_all = pl.concat([tail, df_m])
        else:
            df_all = df_m

        # Keep 2h tail for next month
        if df_m.height > 0:
            end_cut = int(df_m["ts_ms"][-1]) - tail_ms
            tail = df_m.filter(pl.col("ts_ms") >= end_cut)
            prev_mo_loaded = mo

        ts = df_all["ts_ms"].to_numpy().astype(np.int64)
        bid = df_all["bid"].to_numpy().astype(np.float64)
        ask = df_all["ask"].to_numpy().astype(np.float64)
        bvol = df_all["bid_vol"].to_numpy().astype(np.float64)
        avol = df_all["ask_vol"].to_numpy().astype(np.float64)
        mid = (bid + ask) / 2.0
        spr = np.where(mid > 0, (ask - bid) / mid, np.nan)

        sub = ev_sym.filter(pl.col("_mo") == mo)
        for r in sub.iter_rows(named=True):
            feats = _compute_event_features(
                sym, ts, bid, ask, bvol, avol, mid, spr,
                T=int(r["T"]), dec=int(r["dec_ms"]), s_dir=int(r["side_dir"]),
                ev_sig60=float(r["ev_sig60"]) if r["ev_sig60"] is not None else math.nan,
                d_min=int(r["d_min"]),
                slot_abs_d_20=float(r["slot_abs_d_20"]) if ("slot_abs_d_20" in r and r["slot_abs_d_20"] is not None) else math.nan,
            )
            base = {
                "symbol": r["symbol"],
                "family": r["family"],
                "event_name": r["event_name"],
                "T": int(r["T"]),
                "dec_ms": int(r["dec_ms"]),
            }
            base.update(feats)
            rows.append(base)
    out = pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
    print(f"{sym}: {out.height:,} events, {out.width} cols in {time.perf_counter() - t0:.1f}s", flush=True)
    return out


def add_cross_30s_lead(df: pl.DataFrame) -> pl.DataFrame:
    """Add normalized 30s opening peer alignment (SP & NQ) using strictly pre-event 5s sigma."""
    if df.height == 0 or "_r30s" not in df.columns or "_sig5s_pre" not in df.columns:
        return df
    z_df = df.with_columns(
        pl.when(pl.col("_sig5s_pre") > 0)
        .then(pl.col("_r30s") / (pl.col("_sig5s_pre") * math.sqrt(6.0)))
        .otherwise(None)
        .alias("_z30")
    )
    sp30 = z_df.filter(pl.col("symbol") == "USA500IDXUSD").group_by("T").agg(pl.col("_z30").first().alias("tk_first30s_sp_z"))
    nq30 = z_df.filter(pl.col("symbol") == "USATECHIDXUSD").group_by("T").agg(pl.col("_z30").first().alias("tk_first30s_nq_z"))
    out = z_df.join(sp30, on="T", how="left").join(nq30, on="T", how="left").with_columns(
        (pl.col("tk_first30s_nq_z") - pl.col("tk_first30s_sp_z")).alias("tk_lead_nq_minus_sp_30s")
    )
    return out.drop([c for c in ("_r30s", "_sig5s_pre", "_sig5s_d", "_z30") if c in out.columns])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", default=str(ROOT / "data" / "derived" / "features_2015_2019.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data" / "derived" / "tick_features_2015_2019.parquet"))
    args = ap.parse_args()

    ev = pl.read_parquet(args.events)
    if int(ev["year"].max()) >= 2020:
        sys.exit("refused: events contain >= 2020 rows")
    cols = [c for c in ("symbol", "family", "event_name", "T", "dec_ms", "d_min", "side_dir", "ev_sig60", "slot_abs_d_20") if c in ev.columns]
    ev_min = ev.select(cols).filter(pl.col("symbol").is_in(TICK_SYMBOLS))

    parts = []
    for sym in TICK_SYMBOLS:
        parts.append(process_symbol(sym, ev_min.filter(pl.col("symbol") == sym), ROOT))
    out = pl.concat(parts, how="diagonal_relaxed")
    out = add_cross_30s_lead(out)
    out = out.with_columns(pl.col(pl.Float64).fill_nan(None))
    float_cols = [c for c, t in out.schema.items() if t == pl.Float64]
    out = out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in float_cols])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out, compression="zstd")
    print(f"Saved {out.height:,} rows x {out.width} cols -> {args.out}")


if __name__ == "__main__":
    main()
