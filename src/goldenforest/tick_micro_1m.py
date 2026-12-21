"""
Strictly causal, vectorized raw-tick 1-minute microstructure module (`tk1_*`) for FX/gold.

Timestamp & boundary contract:
- Raw Dukascopy ticks have schema: `ts_ms (Int64), bid (Float64), ask (Float64), bid_vol (Float32), ask_vol (Float32)`.
- Minute bucket matches `goldenforest.features_1m`:
    `slot_ms = (ts_ms // 60_000) * 60_000`, `close_ms = slot_ms + 60_000`.
- A minute bar is usable at decision time `dec_ms` if and only if `close_ms <= dec_ms`.
- Cross-month lagged diffs use `prev_tick` carry-over (ignored if gap > 60_000 ms).
- All loaders refuse holdout months (`is_holdout_month`) and cut rows at `close_ms <= exploration_end_ms()`.
- All multi-minute rollups use `rolling_*_by("close_ms", window_size=f"{n * 60_000}i")` — never row shifts across gaps.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]
BAR_MS = 60_000
MAX_DIFF_GAP_MS = 60_000
BURST_DT_MS = 250

PrevTick = tuple[int, float, float, float, float]

RAW_TICK_STATS_SCHEMA: dict[str, pl.DataType] = {
    "close_ms": pl.Int64,
    "_n_ticks": pl.Int64,
    "_ofi_sum": pl.Float64,
    "_vtot_sum": pl.Float64,
    "_ofi_sz_sum": pl.Float64,
    "_vtot_sz_sum": pl.Float64,
    "_n_sz_only": pl.Int64,
    "_q_up": pl.Int64,
    "_q_dn": pl.Int64,
    "_q_lp_num": pl.Int64,
    "_q_1s": pl.Int64,
    "_sgn_sum": pl.Float64,
    "_n_m_chg": pl.Int64,
    "_n_m_up": pl.Int64,
    "_pos_ticks": pl.Int64,
    "_neg_ticks": pl.Int64,
    "_pos_runs": pl.Int64,
    "_neg_runs": pl.Int64,
    "_mp_tw_num": pl.Float64,
    "_mp_tw_den": pl.Float64,
    "_mp_last": pl.Float64,
    "_mp_early_num": pl.Float64,
    "_mp_early_den": pl.Float64,
    "_mp_late_num": pl.Float64,
    "_mp_late_den": pl.Float64,
    "_rv_tick_sq": pl.Float64,
    "_abs_dm_tick": pl.Float64,
    "_rv_5s_sq": pl.Float64,
    "_abs_5s": pl.Float64,
    "_n_5s_steps": pl.Int64,
    "_ret_late15": pl.Float64,
    "_spr_tw_num": pl.Float64,
    "_spr_tw_den": pl.Float64,
    "_spr_max": pl.Float64,
    "_spr_min": pl.Float64,
    "_spr_last": pl.Float64,
    "_dt_sum": pl.Float64,
    "_dt_sq_sum": pl.Float64,
    "_dt_cnt": pl.Int64,
    "_dt_max": pl.Float64,
    "_n_burst250": pl.Int64,
    "_n_late15": pl.Int64,
    "_n_early45": pl.Int64,
}


def _empty_raw_stats() -> pl.DataFrame:
    return pl.DataFrame(schema=RAW_TICK_STATS_SCHEMA)


def aggregate_tick_chunk_1m(
    df_ticks: pl.DataFrame,
    prev_tick: PrevTick | None = None,
) -> tuple[pl.DataFrame, PrevTick | None]:
    """
    Aggregate one chronologically sorted chunk of raw Dukascopy ticks into per-minute
    raw microstructure sufficient statistics using pure vectorized NumPy/Polars O(N).

    If `prev_tick = (ts_ms, bid, ask, bid_vol, ask_vol)` is provided, it is prepended
    strictly to compute lagged diffs for the first tick of the chunk and sliced off
    before aggregating. Returns `(stats_df, last_valid_tick)`.
    """
    if df_ticks.height == 0:
        return _empty_raw_stats(), prev_tick

    clean = (
        df_ticks.select(
            pl.col("ts_ms").cast(pl.Int64),
            pl.col("bid").cast(pl.Float64),
            pl.col("ask").cast(pl.Float64),
            pl.col("bid_vol").cast(pl.Float64),
            pl.col("ask_vol").cast(pl.Float64),
        )
        .filter(
            (pl.col("bid") > 0.0)
            & (pl.col("ask") > 0.0)
            & (pl.col("ask") >= pl.col("bid"))
            & pl.col("bid").is_finite()
            & pl.col("ask").is_finite()
        )
        .with_row_index("_i")
        .sort("ts_ms", "_i", maintain_order=True)
        .drop("_i")
    )
    if clean.height == 0:
        return _empty_raw_stats(), prev_tick

    ts_c = clean["ts_ms"].to_numpy()
    bid_c = clean["bid"].to_numpy()
    ask_c = clean["ask"].to_numpy()
    bvol_c = np.nan_to_num(clean["bid_vol"].to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    avol_c = np.nan_to_num(clean["ask_vol"].to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    bvol_c = np.maximum(bvol_c, 0.0)
    avol_c = np.maximum(avol_c, 0.0)

    last_valid: PrevTick = (
        int(ts_c[-1]),
        float(bid_c[-1]),
        float(ask_c[-1]),
        float(bvol_c[-1]),
        float(avol_c[-1]),
    )

    has_prev = prev_tick is not None
    if has_prev:
        pt, pb, pa, pbv, pav = prev_tick  # type: ignore[misc]
        ts_f = np.concatenate(([np.int64(pt)], ts_c))
        bid_f = np.concatenate(([float(pb)], bid_c))
        ask_f = np.concatenate(([float(pa)], ask_c))
        bvol_f = np.concatenate(([max(float(pbv), 0.0)], bvol_c))
        avol_f = np.concatenate(([max(float(pav), 0.0)], avol_c))
        sl = slice(1, None)
    else:
        ts_f, bid_f, ask_f, bvol_f, avol_f = ts_c, bid_c, ask_c, bvol_c, avol_c
        sl = slice(0, None)

    mid_f = 0.5 * (bid_f + ask_f)
    log_mid_f = np.log(mid_f)
    slot_f = (ts_f // BAR_MS) * BAR_MS

    # Previous tick arrays aligned to chunk rows (sliced off row 0 when prev_tick given)
    n_f = len(ts_f)
    n = len(ts_c)
    if n_f > 1:
        p_ts_f = np.empty_like(ts_f)
        p_bid_f = np.empty_like(bid_f)
        p_ask_f = np.empty_like(ask_f)
        p_bvol_f = np.empty_like(bvol_f)
        p_avol_f = np.empty_like(avol_f)
        p_mid_f = np.empty_like(mid_f)
        p_lm_f = np.empty_like(log_mid_f)
        p_slot_f = np.empty_like(slot_f)
        p_ts_f[0], p_ts_f[1:] = ts_f[0] - (MAX_DIFF_GAP_MS + 1), ts_f[:-1]
        p_bid_f[0], p_bid_f[1:] = bid_f[0], bid_f[:-1]
        p_ask_f[0], p_ask_f[1:] = ask_f[0], ask_f[:-1]
        p_bvol_f[0], p_bvol_f[1:] = bvol_f[0], bvol_f[:-1]
        p_avol_f[0], p_avol_f[1:] = avol_f[0], avol_f[:-1]
        p_mid_f[0], p_mid_f[1:] = mid_f[0], mid_f[:-1]
        p_lm_f[0], p_lm_f[1:] = log_mid_f[0], log_mid_f[:-1]
        p_slot_f[0], p_slot_f[1:] = -1, slot_f[:-1]
    else:
        p_ts_f = np.array([ts_f[0] - (MAX_DIFF_GAP_MS + 1)], dtype=np.int64)
        p_bid_f = bid_f.copy()
        p_ask_f = ask_f.copy()
        p_bvol_f = bvol_f.copy()
        p_avol_f = avol_f.copy()
        p_mid_f = mid_f.copy()
        p_lm_f = log_mid_f.copy()
        p_slot_f = np.array([-1], dtype=np.int64)

    ts = ts_c
    bid = bid_c
    ask = ask_c
    bvol = bvol_c
    avol = avol_c
    mid = mid_f[sl]
    log_mid = log_mid_f[sl]
    slot_ms = slot_f[sl]
    spr_abs = ask - bid
    spr = spr_abs / mid

    p_ts = p_ts_f[sl]
    p_bid = p_bid_f[sl]
    p_ask = p_ask_f[sl]
    p_bvol = p_bvol_f[sl]
    p_avol = p_avol_f[sl]
    p_mid = p_mid_f[sl]
    p_lm = p_lm_f[sl]
    p_slot = p_slot_f[sl]

    dt_prev = ts - p_ts
    diff_ok = (dt_prev >= 0) & (dt_prev <= MAX_DIFF_GAP_MS)
    if not has_prev:
        diff_ok[0] = False

    db = bid - p_bid
    da = ask - p_ask
    dm = mid - p_mid
    dlm = log_mid - p_lm

    # Group index per minute bucket (slot_ms is already sorted ascending)
    u_slots, inv = np.unique(slot_ms, return_inverse=True)
    n_slots = len(u_slots)
    close_ms = u_slots + BAR_MS

    # 1. Quote-OFI L1 (Cont-Kukanov-Stoikov)
    e_ofi = np.where(
        diff_ok,
        np.where(bid >= p_bid, bvol, 0.0)
        - np.where(bid <= p_bid, p_bvol, 0.0)
        - np.where(ask <= p_ask, avol, 0.0)
        + np.where(ask >= p_ask, p_avol, 0.0),
        0.0,
    )
    vtot = np.where(diff_ok, bvol + avol, 0.0)
    sz_only = diff_ok & (db == 0.0) & (da == 0.0)
    ofi_sz = np.where(sz_only, e_ofi, 0.0)
    vtot_sz = np.where(sz_only, bvol + avol, 0.0)

    n_ticks = np.bincount(inv, minlength=n_slots).astype(np.int64)
    ofi_sum = np.bincount(inv, weights=e_ofi, minlength=n_slots)
    vtot_sum = np.bincount(inv, weights=vtot, minlength=n_slots)
    ofi_sz_sum = np.bincount(inv, weights=ofi_sz, minlength=n_slots)
    vtot_sz_sum = np.bincount(inv, weights=vtot_sz, minlength=n_slots)
    n_sz_only = np.bincount(inv, weights=sz_only.astype(np.int64), minlength=n_slots).astype(np.int64)

    # 2. Quote-side update asymmetry (lift vs pull)
    up_bid = diff_ok & (db > 0.0) & (da == 0.0)
    up_ask = diff_ok & (da > 0.0) & (db == 0.0)
    dn_bid = diff_ok & (db < 0.0) & (da == 0.0)
    dn_ask = diff_ok & (da < 0.0) & (db == 0.0)
    both_up = diff_ok & (db > 0.0) & (da > 0.0)
    both_dn = diff_ok & (db < 0.0) & (da < 0.0)

    q_up_arr = (up_bid | up_ask | both_up).astype(np.int64)
    q_dn_arr = (dn_bid | dn_ask | both_dn).astype(np.int64)
    q_lp_arr = (up_bid.astype(np.int64) - up_ask.astype(np.int64)) - (dn_ask.astype(np.int64) - dn_bid.astype(np.int64))
    q_1s_arr = (up_bid | up_ask | dn_bid | dn_ask).astype(np.int64)

    q_up = np.bincount(inv, weights=q_up_arr, minlength=n_slots).astype(np.int64)
    q_dn = np.bincount(inv, weights=q_dn_arr, minlength=n_slots).astype(np.int64)
    q_lp_num = np.bincount(inv, weights=q_lp_arr, minlength=n_slots).astype(np.int64)
    q_1s = np.bincount(inv, weights=q_1s_arr, minlength=n_slots).astype(np.int64)

    # 3. Tick-rule direction & exact intra-minute run counts
    sgn_m = np.where(diff_ok, np.sign(dm), 0.0)
    sgn_sum = np.bincount(inv, weights=sgn_m, minlength=n_slots)
    n_m_chg = np.bincount(inv, weights=(sgn_m != 0.0).astype(np.int64), minlength=n_slots).astype(np.int64)
    n_m_up = np.bincount(inv, weights=(sgn_m > 0.0).astype(np.int64), minlength=n_slots).astype(np.int64)

    pos_ticks = np.zeros(n_slots, dtype=np.int64)
    neg_ticks = np.zeros(n_slots, dtype=np.int64)
    pos_runs = np.zeros(n_slots, dtype=np.int64)
    neg_runs = np.zeros(n_slots, dtype=np.int64)
    nz_idx = np.flatnonzero(sgn_m != 0.0)
    if len(nz_idx) > 0:
        nz_inv = inv[nz_idx]
        nz_slots = slot_ms[nz_idx]
        nz_s = sgn_m[nz_idx]
        new_run = np.ones(len(nz_s), dtype=bool)
        if len(nz_s) > 1:
            new_run[1:] = (nz_s[1:] != nz_s[:-1]) | (nz_slots[1:] != nz_slots[:-1])
        pos_m = nz_s > 0.0
        neg_m = nz_s < 0.0
        pos_ticks = np.bincount(nz_inv, weights=pos_m.astype(np.int64), minlength=n_slots).astype(np.int64)
        neg_ticks = np.bincount(nz_inv, weights=neg_m.astype(np.int64), minlength=n_slots).astype(np.int64)
        pos_runs = np.bincount(nz_inv, weights=(new_run & pos_m).astype(np.int64), minlength=n_slots).astype(np.int64)
        neg_runs = np.bincount(nz_inv, weights=(new_run & neg_m).astype(np.int64), minlength=n_slots).astype(np.int64)

    # 4. Exact resting time-weights inside each minute [slot_ms, slot_ms + 60_000]
    end_ts = np.empty_like(ts)
    if n > 1:
        same_next = slot_ms[:-1] == slot_ms[1:]
        end_ts[:-1] = np.where(same_next, ts[1:], slot_ms[:-1] + BAR_MS)
    end_ts[-1] = slot_ms[-1] + BAR_MS
    w_ms = np.maximum(end_ts - ts, 0).astype(np.float64)
    split_45 = slot_ms + 45_000
    w_early = np.maximum(np.minimum(end_ts, split_45) - ts, 0).astype(np.float64)
    w_late = np.maximum(end_ts - np.maximum(ts, split_45), 0).astype(np.float64)

    # Microprice displacement: (microprice - mid) / (ask - bid) == 0.5 * (bv - av) / (bv + av)
    vsum = bvol + avol
    mp_ok = (spr_abs > 0.0) & (vsum > 0.0)
    disp_safe = np.where(mp_ok, 0.5 * (bvol - avol) / np.where(mp_ok, vsum, 1.0), 0.0)
    w_mp = np.where(mp_ok, w_ms, 0.0)
    w_mp_e = np.where(mp_ok, w_early, 0.0)
    w_mp_l = np.where(mp_ok, w_late, 0.0)

    mp_tw_num = np.bincount(inv, weights=w_mp * disp_safe, minlength=n_slots)
    mp_tw_den = np.bincount(inv, weights=w_mp, minlength=n_slots)
    mp_early_num = np.bincount(inv, weights=w_mp_e * disp_safe, minlength=n_slots)
    mp_early_den = np.bincount(inv, weights=w_mp_e, minlength=n_slots)
    mp_late_num = np.bincount(inv, weights=w_mp_l * disp_safe, minlength=n_slots)
    mp_late_den = np.bincount(inv, weights=w_mp_l, minlength=n_slots)

    mp_last = np.full(n_slots, np.nan, dtype=np.float64)
    if mp_ok.any():
        mp_last[inv[mp_ok]] = disp_safe[mp_ok]

    # 5. Intra-minute RV, 5s sub-bar RV, and late-15s return
    same_min = (slot_ms == p_slot) & (dt_prev >= 0)
    if not has_prev:
        same_min[0] = False

    rv_tick_sq = np.bincount(inv, weights=np.where(same_min, dlm * dlm, 0.0), minlength=n_slots)
    abs_dm_tick = np.bincount(inv, weights=np.where(same_min, np.abs(dlm), 0.0), minlength=n_slots)

    bin5 = slot_ms + ((ts - slot_ms) // 5_000) * 5_000
    is_last_bin = np.ones(n, dtype=bool)
    if n > 1:
        is_last_bin[:-1] = bin5[1:] != bin5[:-1]
    b_slot = slot_ms[is_last_bin]
    b_inv = inv[is_last_bin]
    b_lm = log_mid[is_last_bin]
    rv_5s_sq = np.zeros(n_slots, dtype=np.float64)
    abs_5s = np.zeros(n_slots, dtype=np.float64)
    n_5s_steps = np.zeros(n_slots, dtype=np.int64)
    if len(b_lm) >= 2:
        step_ok = b_slot[1:] == b_slot[:-1]
        if step_ok.any():
            r5 = b_lm[1:][step_ok] - b_lm[:-1][step_ok]
            r5_inv = b_inv[1:][step_ok]
            rv_5s_sq = np.bincount(r5_inv, weights=r5 * r5, minlength=n_slots)
            abs_5s = np.bincount(r5_inv, weights=np.abs(r5), minlength=n_slots)
            n_5s_steps = np.bincount(r5_inv, minlength=n_slots).astype(np.int64)

    # Late-15s return: close log_mid minus last log_mid strictly before slot_ms + 45_000
    lm_close = np.empty(n_slots, dtype=np.float64)
    lm_close[inv] = log_mid
    early_m = ts < split_45
    lm_early = np.full(n_slots, np.nan, dtype=np.float64)
    if early_m.any():
        lm_early[inv[early_m]] = log_mid[early_m]
    ret_late15 = np.where(np.isfinite(lm_early), lm_close - lm_early, np.nan)

    # 6. Spread dynamics & quote burstiness / inter-arrival stats
    spr_tw_num = np.bincount(inv, weights=w_ms * spr, minlength=n_slots)
    spr_tw_den = np.bincount(inv, weights=w_ms, minlength=n_slots)
    spr_max = np.full(n_slots, -np.inf, dtype=np.float64)
    spr_min = np.full(n_slots, np.inf, dtype=np.float64)
    np.maximum.at(spr_max, inv, spr)
    np.minimum.at(spr_min, inv, spr)
    spr_max[~np.isfinite(spr_max)] = np.nan
    spr_min[~np.isfinite(spr_min)] = np.nan
    spr_last = np.empty(n_slots, dtype=np.float64)
    spr_last[inv] = spr

    dt_in_f = np.where(same_min, dt_prev.astype(np.float64), 0.0)
    dt_sum = np.bincount(inv, weights=dt_in_f, minlength=n_slots)
    dt_sq_sum = np.bincount(inv, weights=dt_in_f * dt_in_f, minlength=n_slots)
    dt_cnt = np.bincount(inv, weights=same_min.astype(np.int64), minlength=n_slots).astype(np.int64)
    dt_max = np.full(n_slots, -1.0, dtype=np.float64)
    if same_min.any():
        np.maximum.at(dt_max, inv[same_min], dt_prev[same_min].astype(np.float64))
    dt_max[dt_max < 0.0] = np.nan
    n_burst250 = np.bincount(inv, weights=(same_min & (dt_prev <= BURST_DT_MS)).astype(np.int64), minlength=n_slots).astype(np.int64)
    n_late15 = np.bincount(inv, weights=(~early_m).astype(np.int64), minlength=n_slots).astype(np.int64)
    n_early45 = np.bincount(inv, weights=early_m.astype(np.int64), minlength=n_slots).astype(np.int64)

    out = pl.DataFrame(
        {
            "close_ms": close_ms.astype(np.int64),
            "_n_ticks": n_ticks,
            "_ofi_sum": ofi_sum,
            "_vtot_sum": vtot_sum,
            "_ofi_sz_sum": ofi_sz_sum,
            "_vtot_sz_sum": vtot_sz_sum,
            "_n_sz_only": n_sz_only,
            "_q_up": q_up,
            "_q_dn": q_dn,
            "_q_lp_num": q_lp_num,
            "_q_1s": q_1s,
            "_sgn_sum": sgn_sum,
            "_n_m_chg": n_m_chg,
            "_n_m_up": n_m_up,
            "_pos_ticks": pos_ticks,
            "_neg_ticks": neg_ticks,
            "_pos_runs": pos_runs,
            "_neg_runs": neg_runs,
            "_mp_tw_num": mp_tw_num,
            "_mp_tw_den": mp_tw_den,
            "_mp_last": mp_last,
            "_mp_early_num": mp_early_num,
            "_mp_early_den": mp_early_den,
            "_mp_late_num": mp_late_num,
            "_mp_late_den": mp_late_den,
            "_rv_tick_sq": rv_tick_sq,
            "_abs_dm_tick": abs_dm_tick,
            "_rv_5s_sq": rv_5s_sq,
            "_abs_5s": abs_5s,
            "_n_5s_steps": n_5s_steps,
            "_ret_late15": ret_late15,
            "_spr_tw_num": spr_tw_num,
            "_spr_tw_den": spr_tw_den,
            "_spr_max": spr_max,
            "_spr_min": spr_min,
            "_spr_last": spr_last,
            "_dt_sum": dt_sum,
            "_dt_sq_sum": dt_sq_sum,
            "_dt_cnt": dt_cnt,
            "_dt_max": dt_max,
            "_n_burst250": n_burst250,
            "_n_late15": n_late15,
            "_n_early45": n_early45,
        }
    )
    return out, last_valid


def build_or_load_tick_micro_1m(
    symbol: str,
    months: list[str],
    root: Path = ROOT,
    cache_path: Path | None = None,
) -> pl.DataFrame:
    """
    Scan raw Dukascopy tick parquet files for `months` (strictly refusing holdout months)
    and aggregate per-minute raw microstructure stats. Reads/writes zstd parquet cache if given.
    """
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    end_ms = exploration_end_ms()
    if cache_path is not None and cache_path.exists():
        return pl.read_parquet(cache_path).filter(pl.col("close_ms") <= end_ms).sort("close_ms")

    parts: list[pl.DataFrame] = []
    prev_tick: PrevTick | None = None
    tick_dir = root / "data" / "dukascopy" / symbol
    for mo in sorted(months):
        f = tick_dir / f"{mo}.parquet"
        if not f.exists():
            continue
        df_m = pl.read_parquet(f)
        stats_m, prev_tick = aggregate_tick_chunk_1m(df_m, prev_tick=prev_tick)
        if stats_m.height > 0:
            parts.append(stats_m)

    if not parts:
        return _empty_raw_stats()
    res = (
        pl.concat(parts)
        .filter(pl.col("close_ms") <= end_ms)
        .sort("close_ms")
        .unique(subset=["close_ms"], keep="last", maintain_order=True)
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        res.write_parquet(cache_path, compression="zstd")
    return res


def _safe_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.is_finite() & (den != 0.0) & num.is_finite()).then(num / den).otherwise(None)


def _safe_pos_div(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den.is_finite() & (den > 0.0) & num.is_finite()).then(num / den).otherwise(None)


def build_tk1_features(df_base: pl.DataFrame, df_tick_stats: pl.DataFrame) -> pl.DataFrame:
    """
    Join raw per-minute tick stats onto `df_base` (must contain `close_ms`, `close`, `_sigma_1m`,
    and optionally `st1_mom_5`, `st1_mom_15`) and build strictly causal scale-free `tk1_*` features.
    """
    if df_base.height == 0:
        return df_base
    raw_cols = [c for c in RAW_TICK_STATS_SCHEMA if c != "close_ms"]
    df = df_base.sort("close_ms").join(
        df_tick_stats.sort("close_ms").select("close_ms", *raw_cols),
        on="close_ms",
        how="left",
    ).sort("close_ms")

    first = pl.col("close_ms").first()

    def full(n: int) -> pl.Expr:
        return (pl.col("close_ms") - first) >= (n - 1) * BAR_MS

    def rsum(col_name: str, n: int) -> pl.Expr:
        return pl.col(col_name).rolling_sum_by("close_ms", window_size=f"{n * BAR_MS}i")

    def rmean_expr(expr: pl.Expr, n: int) -> pl.Expr:
        return expr.rolling_mean_by("close_ms", window_size=f"{n * BAR_MS}i")

    def rstd_expr(expr: pl.Expr, n: int) -> pl.Expr:
        return expr.rolling_std_by("close_ms", window_size=f"{n * BAR_MS}i")

    def run_asym(pt: pl.Expr, nt: pl.Expr, pr: pl.Expr, nr: pl.Expr) -> pl.Expr:
        mp = pl.when(pr > 0).then(pt / pr).otherwise(None)
        mn = pl.when(nr > 0).then(nt / nr).otherwise(None)
        return _safe_pos_div(mp - mn, mp + mn)

    def burstiness(ds: pl.Expr, dsq: pl.Expr, dc: pl.Expr) -> pl.Expr:
        mu = pl.when(dc >= 2).then(ds / dc).otherwise(None)
        var = pl.when(dc >= 2).then((dsq / dc - mu * mu).clip(lower_bound=0.0)).otherwise(None)
        sd = var.sqrt()
        return _safe_pos_div(sd - mu, sd + mu).clip(-1.0, 1.0)

    prev_sigma = pl.col("_sigma_1m").shift(1)
    prev_close = pl.col("close").shift(1)
    dt_bar = pl.col("close_ms") - pl.col("close_ms").shift(1)
    r_1m = pl.when((dt_bar == BAR_MS) & (pl.col("close") > 0) & (prev_close > 0)).then(
        (pl.col("close") / prev_close).log()
    ).otherwise(None)
    r_1m_sig = _safe_pos_div(r_1m, prev_sigma)

    ofi_1m = _safe_pos_div(pl.col("_ofi_sum"), pl.col("_vtot_sum"))
    ofi_5m = pl.when(full(5)).then(_safe_pos_div(rsum("_ofi_sum", 5), rsum("_vtot_sum", 5))).otherwise(None)
    ofi_15m = pl.when(full(15)).then(_safe_pos_div(rsum("_ofi_sum", 15), rsum("_vtot_sum", 15))).otherwise(None)
    ofi_60m = pl.when(full(60)).then(_safe_pos_div(rsum("_ofi_sum", 60), rsum("_vtot_sum", 60))).otherwise(None)

    mp_early = _safe_pos_div(pl.col("_mp_early_num"), pl.col("_mp_early_den"))
    mp_late = _safe_pos_div(pl.col("_mp_late_num"), pl.col("_mp_late_den"))
    spr_tw_1m = _safe_pos_div(pl.col("_spr_tw_num"), pl.col("_spr_tw_den"))
    mu_dt_1m = _safe_pos_div(pl.col("_dt_sum"), pl.col("_dt_cnt").cast(pl.Float64))
    rv_5s_1m = pl.when(pl.col("_n_5s_steps") >= 1).then(pl.col("_rv_5s_sq").sqrt()).otherwise(None)

    # First materialize intermediate columns needed for lagged rolling stats
    df = df.with_columns(
        ofi_1m.alias("tk1_ofi_l1_1m"),
        ofi_5m.alias("tk1_ofi_l1_5m"),
        ofi_15m.alias("tk1_ofi_l1_15m"),
        ofi_60m.alias("tk1_ofi_l1_60m"),
        r_1m.alias("_tk_r1m"),
        r_1m_sig.alias("_tk_r1m_sig"),
        spr_tw_1m.alias("_tk_spr_tw_1m"),
        mu_dt_1m.alias("_tk_mu_dt_1m"),
        rv_5s_1m.alias("_tk_rv5s_1m"),
        mp_early.alias("_tk_mp_early"),
        mp_late.alias("_tk_mp_late"),
    )

    # True OFI Kyle's lambda (60m rolling covariance / variance with shared validity mask)
    x_raw = pl.col("tk1_ofi_l1_1m")
    y_raw = pl.col("_tk_r1m_sig")
    xy_ok = x_raw.is_not_null() & y_raw.is_not_null() & x_raw.is_finite() & y_raw.is_finite()
    x = pl.when(xy_ok).then(x_raw).otherwise(None)
    y = pl.when(xy_ok).then(y_raw).otherwise(None)
    cnt_xy = xy_ok.cast(pl.Int64).rolling_sum_by("close_ms", window_size=f"{60 * BAR_MS}i")
    mx = rmean_expr(x, 60)
    my = rmean_expr(y, 60)
    cov_xy = rmean_expr(x * y, 60) - mx * my
    vx = rmean_expr(x * x, 60) - mx * mx
    vy = rmean_expr(y * y, 60) - my * my

    # Absorption divergence: z_ofi - st1_mom (strictly lagged causal rolling std)
    std_ofi_5 = rstd_expr(pl.col("tk1_ofi_l1_5m"), 60).shift(1)
    std_ofi_15 = rstd_expr(pl.col("tk1_ofi_l1_15m"), 60).shift(1)
    z_ofi_5 = _safe_pos_div(pl.col("tk1_ofi_l1_5m"), std_ofi_5)
    z_ofi_15 = _safe_pos_div(pl.col("tk1_ofi_l1_15m"), std_ofi_15)
    div_5 = (z_ofi_5 - pl.col("st1_mom_5")) if "st1_mom_5" in df.columns else pl.lit(None, dtype=pl.Float64)
    div_15 = (z_ofi_15 - pl.col("st1_mom_15")) if "st1_mom_15" in df.columns else pl.lit(None, dtype=pl.Float64)

    prev_spr_tw_15 = rmean_expr(pl.col("_tk_spr_tw_1m"), 15).shift(1)
    prev_mu_dt_15 = rmean_expr(pl.col("_tk_mu_dt_1m"), 15).shift(1)

    rv5s_rel_1m = _safe_pos_div(pl.col("_tk_rv5s_1m"), prev_sigma)
    rv5s_15m_sum = rsum("_rv_5s_sq", 15)
    n5s_15m_sum = rsum("_n_5s_steps", 15)
    rv5s_rel_15m = pl.when(full(15) & (n5s_15m_sum >= 5)).then(
        _safe_pos_div((rv5s_15m_sum / 15.0).sqrt(), prev_sigma)
    ).otherwise(None)

    tk_exprs: list[pl.Expr] = [
        # OFI L1
        _safe_pos_div(pl.col("_ofi_sz_sum"), pl.col("_vtot_sz_sum")).alias("tk1_ofi_sz_1m"),
        pl.when(full(5)).then(_safe_pos_div(rsum("_ofi_sz_sum", 5), rsum("_vtot_sz_sum", 5))).alias("tk1_ofi_sz_5m"),
        pl.when(full(15)).then(_safe_pos_div(rsum("_ofi_sz_sum", 15), rsum("_vtot_sz_sum", 15))).alias("tk1_ofi_sz_15m"),
        _safe_pos_div(pl.col("_n_sz_only").cast(pl.Float64), pl.col("_n_ticks").cast(pl.Float64)).alias("tk1_sz_upd_share_1m"),
        pl.when(full(15)).then(_safe_pos_div(rsum("_n_sz_only", 15).cast(pl.Float64), rsum("_n_ticks", 15).cast(pl.Float64))).alias("tk1_sz_upd_share_15m"),
        # Quote lift vs pull & direction
        _safe_pos_div((pl.col("_q_up") - pl.col("_q_dn")).cast(pl.Float64), (pl.col("_q_up") + pl.col("_q_dn")).cast(pl.Float64)).alias("tk1_qdir_1m"),
        pl.when(full(5)).then(_safe_pos_div((rsum("_q_up", 5) - rsum("_q_dn", 5)).cast(pl.Float64), (rsum("_q_up", 5) + rsum("_q_dn", 5)).cast(pl.Float64))).alias("tk1_qdir_5m"),
        pl.when(full(15)).then(_safe_pos_div((rsum("_q_up", 15) - rsum("_q_dn", 15)).cast(pl.Float64), (rsum("_q_up", 15) + rsum("_q_dn", 15)).cast(pl.Float64))).alias("tk1_qdir_15m"),
        _safe_pos_div(pl.col("_q_lp_num").cast(pl.Float64), pl.col("_q_1s").cast(pl.Float64)).alias("tk1_lift_pull_1m"),
        pl.when(full(5)).then(_safe_pos_div(rsum("_q_lp_num", 5).cast(pl.Float64), rsum("_q_1s", 5).cast(pl.Float64))).alias("tk1_lift_pull_5m"),
        pl.when(full(15)).then(_safe_pos_div(rsum("_q_lp_num", 15).cast(pl.Float64), rsum("_q_1s", 15).cast(pl.Float64))).alias("tk1_lift_pull_15m"),
        # Tick-rule & exact run-length asymmetry
        _safe_pos_div(pl.col("_sgn_sum"), pl.col("_n_m_chg").cast(pl.Float64)).alias("tk1_tick_imbal_1m"),
        pl.when(full(5)).then(_safe_pos_div(rsum("_sgn_sum", 5), rsum("_n_m_chg", 5).cast(pl.Float64))).alias("tk1_tick_imbal_5m"),
        pl.when(full(15)).then(_safe_pos_div(rsum("_sgn_sum", 15), rsum("_n_m_chg", 15).cast(pl.Float64))).alias("tk1_tick_imbal_15m"),
        _safe_pos_div(pl.col("_n_m_up").cast(pl.Float64), pl.col("_n_m_chg").cast(pl.Float64)).clip(0.0, 1.0).alias("tk1_up_share_1m"),
        run_asym(
            pl.col("_pos_ticks").cast(pl.Float64),
            pl.col("_neg_ticks").cast(pl.Float64),
            pl.col("_pos_runs").cast(pl.Float64),
            pl.col("_neg_runs").cast(pl.Float64),
        ).alias("tk1_run_asym_1m"),
        pl.when(full(5)).then(
            run_asym(
                rsum("_pos_ticks", 5).cast(pl.Float64),
                rsum("_neg_ticks", 5).cast(pl.Float64),
                rsum("_pos_runs", 5).cast(pl.Float64),
                rsum("_neg_runs", 5).cast(pl.Float64),
            )
        ).alias("tk1_run_asym_5m"),
        pl.when(full(15)).then(
            run_asym(
                rsum("_pos_ticks", 15).cast(pl.Float64),
                rsum("_neg_ticks", 15).cast(pl.Float64),
                rsum("_pos_runs", 15).cast(pl.Float64),
                rsum("_neg_runs", 15).cast(pl.Float64),
            )
        ).alias("tk1_run_asym_15m"),
        # Microprice displacement
        _safe_pos_div(pl.col("_mp_tw_num"), pl.col("_mp_tw_den")).alias("tk1_mp_disp_tw_1m"),
        pl.col("_mp_last").alias("tk1_mp_disp_last_1m"),
        (pl.col("_tk_mp_late") - pl.col("_tk_mp_early")).alias("tk1_mp_disp_late_shift_1m"),
        pl.when(full(5)).then(_safe_pos_div(rsum("_mp_tw_num", 5), rsum("_mp_tw_den", 5))).alias("tk1_mp_disp_tw_5m"),
        pl.when(full(15)).then(_safe_pos_div(rsum("_mp_tw_num", 15), rsum("_mp_tw_den", 15))).alias("tk1_mp_disp_tw_15m"),
        # Intra-minute RV, noise ratio, smoothness & late push
        rv5s_rel_1m.alias("tk1_rv5s_rel_1m"),
        rv5s_rel_15m.alias("tk1_rv5s_rel_15m"),
        pl.when((pl.col("_rv_5s_sq") > 0.0) & (pl.col("_n_5s_steps") >= 2)).then(
            (pl.col("_rv_tick_sq") / pl.col("_rv_5s_sq")).sqrt().clip(0.0, 10.0)
        ).alias("tk1_noise_ratio_1m"),
        _safe_pos_div(pl.col("_tk_r1m").abs(), pl.col("_abs_5s")).clip(0.0, 1.0).alias("tk1_intra_er_1m"),
        _safe_pos_div(pl.col("_ret_late15"), prev_sigma).alias("tk1_ret_late15_sig"),
        # Spread dynamics & quote burstiness
        _safe_pos_div(pl.col("_spr_max"), pl.col("_tk_spr_tw_1m")).alias("tk1_spr_peak_rel_1m"),
        _safe_pos_div(pl.col("_spr_last"), pl.col("_spr_max")).alias("tk1_spr_recover_1m"),
        _safe_pos_div(pl.col("_tk_spr_tw_1m"), prev_spr_tw_15).alias("tk1_spr_tw_rel_15m"),
        burstiness(pl.col("_dt_sum"), pl.col("_dt_sq_sum"), pl.col("_dt_cnt").cast(pl.Float64)).alias("tk1_burstiness_1m"),
        pl.when(full(5)).then(
            burstiness(rsum("_dt_sum", 5), rsum("_dt_sq_sum", 5), rsum("_dt_cnt", 5).cast(pl.Float64))
        ).alias("tk1_burstiness_5m"),
        _safe_pos_div(pl.col("_n_burst250").cast(pl.Float64), pl.col("_dt_cnt").cast(pl.Float64)).clip(0.0, 1.0).alias("tk1_burst250_share_1m"),
        pl.when(full(15)).then(
            _safe_pos_div(rsum("_n_burst250", 15).cast(pl.Float64), rsum("_dt_cnt", 15).cast(pl.Float64)).clip(0.0, 1.0)
        ).alias("tk1_burst250_share_15m"),
        pl.when(pl.col("_n_ticks") >= 2).then(
            ((pl.col("_n_late15").cast(pl.Float64) + 1.0) / (pl.col("_n_early45").cast(pl.Float64) / 3.0 + 1.0)).log()
        ).alias("tk1_late_rate_accel_1m"),
        pl.when(pl.col("_dt_max").is_finite() & prev_mu_dt_15.is_finite() & (prev_mu_dt_15 > 0.0)).then(
            (pl.col("_dt_max").clip(lower_bound=1.0) / prev_mu_dt_15.clip(lower_bound=1.0)).log()
        ).alias("tk1_max_freeze_rel_1m"),
        # True OFI Kyle's lambda & absorption divergence
        pl.when(full(60) & (cnt_xy >= 20) & (vx > 1e-12)).then(_safe_div(cov_xy, vx)).alias("tk1_ofi_impact_60m"),
        pl.when(full(60) & (cnt_xy >= 20) & (vx > 1e-12) & (vy > 1e-12)).then(
            (cov_xy / (vx * vy).sqrt()).clip(-1.0, 1.0)
        ).alias("tk1_ofi_impact_corr_60m"),
        div_5.alias("tk1_ofi_price_div_5m"),
        div_15.alias("tk1_ofi_price_div_15m"),
    ]

    df = df.with_columns(*tk_exprs)

    # Drop raw/temp helper columns and clean/cast tk1_* to Float32 (no inf)
    drop_cols = [c for c in df.columns if c in raw_cols or c.startswith("_tk_")]
    tk_cols = [c for c in df.columns if c.startswith("tk1_")]
    clean_exprs = [
        pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).cast(pl.Float32).alias(c)
        for c in tk_cols
    ]
    return df.drop(drop_cols).with_columns(clean_exprs)


def tk1_feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("tk1_")]
