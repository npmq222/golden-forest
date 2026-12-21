from __future__ import annotations

import datetime
import math

import numpy as np
import polars as pl
import pytest

from goldenforest.calendar import ny_ms
from goldenforest.event_window import (
    BAR5_COLS,
    EVW_COLS,
    IB5_COLS,
    REG_COLS,
    SWP_COLS,
    TK5_COLS,
    attach_cross_market_5m,
    attach_real_tick_labels,
    attach_regime_features,
    build_5m_bars,
    build_5m_bars_from_m1,
    build_core_bar5_and_ib5,
    build_event_window_dataset,
    build_regime_table,
    build_sp_daily_close,
    compute_event_window_features,
    compute_session_sweep_features,
    feature_groups,
)


def _synth_m1(n_days: int = 35, seed: int = 42, start_date: datetime.date = datetime.date(2018, 1, 2)) -> pl.DataFrame:
    """Create continuous synthetic 1m bars across weekdays with a deliberate big shock on day 30."""
    rng = np.random.default_rng(seed)
    rows_ts = []
    d = start_date
    days_added = 0
    while days_added < n_days:
        if d.weekday() < 5:
            t0 = ny_ms(d, 0, 0)
            # Emit 1m bars from 00:00..23:55 NY every 5 minutes (5 bars per 5m slot not needed; emit 1m for 5m agg)
            # Emit every 1m for 00:00..15:59 and every 5m for 18:00..23:55 (covers Asia/London/NY fast)
            for m in range(0, 16 * 60):
                rows_ts.append(t0 + m * 60_000)
            for m in range(18 * 60, 24 * 60, 5):
                rows_ts.append(t0 + m * 60_000)
            days_added += 1
        d += datetime.timedelta(days=1)
    ts = np.asarray(rows_ts, dtype=np.int64)
    ts.sort()
    rets = rng.normal(0.0, 0.00025, size=len(ts))
    # Inject strong shocks on days 28-33 around 08:35 and 10:00 NY
    target_dates = []
    dd = start_date
    while len(target_dates) < n_days:
        if dd.weekday() < 5:
            target_dates.append(dd)
        dd += datetime.timedelta(days=1)
    for k in range(25, n_days):
        sh_t = ny_ms(target_dates[k], 8, 35)
        idx = int(np.searchsorted(ts, sh_t, "left"))
        if 0 <= idx < len(rets):
            rets[idx] = 0.006 if (k % 2 == 0) else -0.006
        sh_t2 = ny_ms(target_dates[k], 10, 15)
        idx2 = int(np.searchsorted(ts, sh_t2, "left"))
        if 0 <= idx2 < len(rets):
            rets[idx2] = -0.005 if (k % 2 == 0) else 0.005
    close = 100.0 * np.exp(np.cumsum(rets))
    op = np.roll(close, 1)
    op[0] = 100.0
    spread_half = np.abs(rng.normal(0.0001, 0.00002, size=len(ts)))
    high = np.maximum(op, close) * (1.0 + spread_half)
    low = np.minimum(op, close) * (1.0 - spread_half)
    return pl.DataFrame({
        "ts_ms": ts,
        "close_ms": ts + 60_000,
        "open": op,
        "high": high,
        "low": low,
        "close": close,
        "spr": np.full(len(ts), 0.00005),
        "ticks": rng.integers(5, 30, size=len(ts)).astype(np.float64),
        "bid_vol": rng.uniform(1.0, 5.0, size=len(ts)),
        "ask_vol": rng.uniform(1.0, 5.0, size=len(ts)),
    })


def _synth_daily(start_date: datetime.date = datetime.date(2017, 1, 2), n_days: int = 450, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = []
    d = start_date
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += datetime.timedelta(days=1)
    avail = [ny_ms(x + datetime.timedelta(days=1), 18, 0) for x in dates]
    vix = pl.DataFrame({
        "date": dates,
        "close": 15.0 + np.cumsum(rng.normal(0, 0.3, len(dates))).clip(-5, 25),
        "available_ms": avail,
    })
    vxn = pl.DataFrame({
        "date": dates,
        "close": 19.0 + np.cumsum(rng.normal(0, 0.4, len(dates))).clip(-6, 30),
        "available_ms": avail,
    })
    tr = pl.DataFrame({
        "date": dates,
        "y10": 2.5 + np.cumsum(rng.normal(0, 0.03, len(dates))),
        "available_ms": avail,
    })
    wk_dates = dates[::5]
    wk_avail = [ny_ms(x + datetime.timedelta(days=4), 18, 0) for x in wk_dates]
    cot = pl.DataFrame({
        "date": wk_dates,
        "oi": np.full(len(wk_dates), 100000, dtype=np.int64),
        "nc_long": rng.integers(30000, 60000, len(wk_dates)).astype(np.int64),
        "nc_short": rng.integers(25000, 55000, len(wk_dates)).astype(np.int64),
        "market": ["es"] * len(wk_dates),
        "available_ms": wk_avail,
    })
    fred = {
        "epu": pl.DataFrame({"avail_ms": avail, "dy_epu_z": rng.normal(0, 1, len(dates))}),
        "real": pl.DataFrame({"avail_ms": avail, "dy_real_y10_chg5d": rng.normal(0, 0.05, len(dates))}),
        "nfci": pl.DataFrame({"avail_ms": wk_avail, "_nfci_c": rng.normal(0, 0.2, len(wk_dates))}),
        "stlf": pl.DataFrame({"avail_ms": wk_avail, "_stlf_c": rng.normal(0, 0.2, len(wk_dates))}),
    }
    return vix, vxn, tr, cot, fred


def _build_full_synth(m1: pl.DataFrame, peer_m1: pl.DataFrame, daily_tuple, macro_ev: pl.DataFrame) -> pl.DataFrame:
    vix, vxn, tr, cot, fred = daily_tuple
    b5 = build_5m_bars_from_m1("USA500IDXUSD", m1)
    pb5 = build_5m_bars_from_m1("USATECHIDXUSD", peer_m1)
    sp_daily = build_sp_daily_close(b5)
    reg = build_regime_table("USA500IDXUSD", sp_daily, vix, vxn, tr, cot, fred)
    df = compute_event_window_features(b5, macro_ev, shock_mult=3.0, macro_mult=2.0)
    df = build_core_bar5_and_ib5(df, macro_ev, include_interbar=True)
    df = attach_regime_features(df, reg)
    df = compute_session_sweep_features(df)
    peers = {
        "USATECHIDXUSD": pb5,
        "USA30IDXUSD": b5,
        "DEUIDXEUR": pb5,
        "USA500IDXUSD": b5,
        "COPPERCMDUSD": pb5,
        "XAUUSD": b5,
    }
    df = attach_cross_market_5m(df, peers)
    return df.sort("close_ms")


def test_future_mutation_bit_identical():
    m1 = _synth_m1(n_days=35, seed=11)
    pm1 = _synth_m1(n_days=35, seed=19)
    daily = _synth_daily(n_days=330, seed=5)
    # Place macro event at day 29 08:30 NY
    ev_day = datetime.date(2018, 2, 12)
    macro_ev = pl.DataFrame({
        "ts_ms": [ny_ms(ev_day, 8, 30)],
        "ny_date": [ev_day],
        "ny_hm": ["08:30"],
    })
    t_cut = ny_ms(datetime.date(2018, 2, 13), 11, 30)

    base = _build_full_synth(m1, pm1, daily, macro_ev)

    # Mutate all 1m bars and daily rows strictly AFTER t_cut
    def _mut(d: pl.DataFrame) -> pl.DataFrame:
        return d.with_columns([
            pl.when(pl.col("close_ms") > t_cut).then(pl.col(c) * 1.5 + 10.0).otherwise(pl.col(c)).alias(c)
            for c in ("open", "high", "low", "close")
        ] + [
            pl.when(pl.col("close_ms") > t_cut).then(pl.col("ticks") * 3.0).otherwise(pl.col("ticks")).alias("ticks")
        ])

    vix, vxn, tr, cot, fred = daily
    vix_m = vix.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("close") * 2.0 + 5.0).otherwise(pl.col("close")).alias("close"))
    vxn_m = vxn.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("close") * 2.0 + 5.0).otherwise(pl.col("close")).alias("close"))
    tr_m = tr.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("y10") + 3.0).otherwise(pl.col("y10")).alias("y10"))
    cot_m = cot.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("nc_long") + 50000).otherwise(pl.col("nc_long")).alias("nc_long"))
    fred_m = {
        "epu": fred["epu"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("dy_epu_z") + 4.0).otherwise(pl.col("dy_epu_z")).alias("dy_epu_z")),
        "real": fred["real"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("dy_real_y10_chg5d") + 1.0).otherwise(pl.col("dy_real_y10_chg5d")).alias("dy_real_y10_chg5d")),
        "nfci": fred["nfci"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("_nfci_c") + 2.0).otherwise(pl.col("_nfci_c")).alias("_nfci_c")),
        "stlf": fred["stlf"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("_stlf_c") - 2.0).otherwise(pl.col("_stlf_c")).alias("_stlf_c")),
    }
    mut = _build_full_synth(_mut(m1), _mut(pm1), (vix_m, vxn_m, tr_m, cot_m, fred_m), macro_ev)

    a = base.filter(pl.col("close_ms") <= t_cut)
    b = mut.filter(pl.col("close_ms") <= t_cut)
    assert a.height == b.height and a.height > 100
    all_feat = EVW_COLS + REG_COLS + SWP_COLS + BAR5_COLS + IB5_COLS
    for c in all_feat:
        xa = a[c].to_numpy().astype(np.float64)
        xb = b[c].to_numpy().astype(np.float64)
        na = ~np.isfinite(xa)
        nb = ~np.isfinite(xb)
        assert np.array_equal(na, nb), f"Null mask mismatch on {c}"
        ok = ~na
        if ok.any():
            diff = float(np.max(np.abs(xa[ok] - xb[ok])))
            assert diff == 0.0, f"Future leak detected on {c}: max|diff|={diff}"


def test_holdout_refusal():
    with pytest.raises(PermissionError):
        build_5m_bars("USA500IDXUSD", ["2025-01"])
    with pytest.raises(PermissionError):
        build_event_window_dataset("US_IDX", datetime.date(2025, 1, 1), datetime.date(2025, 1, 10))
    holdout_df = pl.DataFrame({
        "symbol": ["USA500IDXUSD"],
        "close_ms": [ny_ms(datetime.date(2025, 1, 2), 10, 0)],
        "close": [5000.0],
        "sigma_5m": [0.001],
        "side_trig": [1],
    })
    with pytest.raises(PermissionError):
        attach_real_tick_labels(holdout_df)


def test_invariants_and_stationarity():
    m1 = _synth_m1(n_days=35, seed=11)
    pm1 = _synth_m1(n_days=35, seed=19)
    daily = _synth_daily(n_days=330, seed=5)
    macro_ev = pl.DataFrame({"ts_ms": [], "ny_date": [], "ny_hm": []}, schema={"ts_ms": pl.Int64, "ny_date": pl.Date, "ny_hm": pl.String})
    df = _build_full_synth(m1, pm1, daily, macro_ev)

    g_no = feature_groups(include_tk5=False)
    g_tk = feature_groups(include_tk5=True)
    g_no_asia = feature_groups(include_tk5=False, include_asia_swp=False)
    flat_no = [c for v in g_no.values() for c in v]
    flat_tk = [c for v in g_tk.values() for c in v]
    flat_no_asia = [c for v in g_no_asia.values() for c in v]
    assert len(flat_no) == len(set(flat_no)), "Duplicate cols in feature_groups(False)"
    assert len(flat_tk) == len(set(flat_tk)), "Duplicate cols in feature_groups(True)"
    assert set(flat_tk) - set(flat_no) == set(TK5_COLS)
    assert set(flat_no) - set(flat_no_asia) == {"swp_dist_asia_hi", "swp_dist_asia_lo"}

    # Zero raw level columns
    for c in flat_tk:
        assert not c.endswith("_lvl"), f"Raw level col forbidden: {c}"

    active = df.filter(pl.col("side_trig") != 0)
    assert active.height > 0, "Expected active hot-window rows in synthetic data"
    ms_vals = active["evw_mins_since_trig"].to_numpy()
    assert np.all((ms_vals >= 5.0) & (ms_vals <= 240.0))

    for c in flat_no:
        arr = df[c].to_numpy().astype(np.float64)
        assert not np.any(np.isinf(arr)), f"Inf found in {c}"
