"""Unit tests for causal raw-tick 1-minute microstructure module (`goldenforest.tick_micro_1m`)."""

from __future__ import annotations

import datetime
import math

import numpy as np
import polars as pl
import pytest

from goldenforest.tick_micro_1m import (
    aggregate_tick_chunk_1m,
    build_or_load_tick_micro_1m,
    build_tk1_features,
    tk1_feature_columns,
)


def _synth_ticks(n_min: int = 300, ticks_per_min: int = 12, seed: int = 7, base: float = 1.12) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate synthetic raw ticks and matching minute close/sigma/mom base frame."""
    rng = np.random.default_rng(seed)
    t0 = int(datetime.datetime(2019, 3, 4, 13, 0, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    ts_list, bid_list, ask_list, bv_list, av_list = [], [], [], [], []
    base_rows = []
    mid = base
    for m in range(n_min):
        slot = t0 + m * 60_000
        offs = np.sort(rng.integers(0, 60_000, size=ticks_per_min))
        for off in offs:
            mid *= math.exp(float(rng.normal(0.0, 0.00008)))
            spr = float(rng.uniform(0.00005, 0.00018))
            b = mid - 0.5 * spr
            a = mid + 0.5 * spr
            ts_list.append(slot + int(off))
            bid_list.append(b)
            ask_list.append(a)
            bv_list.append(float(rng.uniform(0.5, 5.0)))
            av_list.append(float(rng.uniform(0.5, 5.0)))
        base_rows.append((slot + 60_000, mid, 0.00015))
    df_ticks = pl.DataFrame(
        {
            "ts_ms": pl.Series(ts_list, dtype=pl.Int64),
            "bid": pl.Series(bid_list, dtype=pl.Float64),
            "ask": pl.Series(ask_list, dtype=pl.Float64),
            "bid_vol": pl.Series(bv_list, dtype=pl.Float32),
            "ask_vol": pl.Series(av_list, dtype=pl.Float32),
        }
    )
    df_base = pl.DataFrame(
        {
            "close_ms": pl.Series([r[0] for r in base_rows], dtype=pl.Int64),
            "close": pl.Series([r[1] for r in base_rows], dtype=pl.Float64),
            "_sigma_1m": pl.Series([r[2] for r in base_rows], dtype=pl.Float64),
            "st1_mom_5": pl.Series(rng.normal(0.0, 1.0, size=n_min), dtype=pl.Float32),
            "st1_mom_15": pl.Series(rng.normal(0.0, 1.0, size=n_min), dtype=pl.Float32),
        }
    )
    return df_ticks, df_base


def test_tick_micro_chunk_analytical_math() -> None:
    # Minute 0: [0, 60_000), Minute 1: [60_000, 120_000)
    t0 = 1_551_704_400_000  # exact multiple of 60_000
    assert t0 % 60_000 == 0
    rows = [
        # m0: 5 ticks
        # 0: initial tick (no diff) -> b=1.0000, a=1.0002, bv=2, av=1
        (t0 + 1_000, 1.0000, 1.0002, 2.0, 1.0),
        # 1: size-only update (dt=200ms <= 250ms burst): bv 2->4 (+2), av 1->3 (-2) => ofi=0, sz_only=1
        (t0 + 1_200, 1.0000, 1.0002, 4.0, 3.0),
        # 2: bid up, ask flat (up_bid, +1 lift, mid up): b 1.0000->1.0001, bv=3, a=1.0002, av=2
        #    ofi = +3 - 0 - 2 + 3 = +4
        (t0 + 6_000, 1.0001, 1.0002, 3.0, 2.0),
        # 3: both up (mid up, run continues +): b 1.0001->1.0002, bv=5, a 1.0002->1.0004, av=1
        #    ofi = +5 - 0 - 0 + 2 = +7
        (t0 + 20_000, 1.0002, 1.0004, 5.0, 1.0),
        # 4: ask down, bid flat (dn_ask, -1 pull, mid down, run -): b=1.0002, bv=2, a 1.0004->1.0003, av=4
        #    ofi = +2 - 5 - 4 + 0 = -7
        (t0 + 50_000, 1.0002, 1.0003, 2.0, 4.0),
        # m1: 1 tick across minute boundary (dt = 15s <= 60s):
        # 5: bid down, ask flat (dn_bid, +1 pull? wait: q_lp = (up_bid - up_ask) - (dn_ask - dn_bid) = +1)
        #    b 1.0002->1.0000, bv=6, a=1.0003, av=1
        #    ofi = 0 - 2 - 1 + 4 = +1
        (t0 + 65_000, 1.0000, 1.0003, 6.0, 1.0),
    ]
    df_t = pl.DataFrame(
        {
            "ts_ms": pl.Series([r[0] for r in rows], dtype=pl.Int64),
            "bid": pl.Series([r[1] for r in rows], dtype=pl.Float64),
            "ask": pl.Series([r[2] for r in rows], dtype=pl.Float64),
            "bid_vol": pl.Series([r[3] for r in rows], dtype=pl.Float32),
            "ask_vol": pl.Series([r[4] for r in rows], dtype=pl.Float32),
        }
    )
    stats, last = aggregate_tick_chunk_1m(df_t)
    assert stats.height == 2
    assert last == (t0 + 65_000, 1.0000, 1.0003, 6.0, 1.0)

    m0 = stats.row(0, named=True)
    assert m0["close_ms"] == t0 + 60_000
    assert m0["_n_ticks"] == 5
    assert math.isclose(m0["_ofi_sum"], 0.0 + 4.0 + 7.0 - 7.0, abs_tol=1e-9)
    assert math.isclose(m0["_ofi_sz_sum"], 0.0, abs_tol=1e-9)
    assert m0["_n_sz_only"] == 1
    assert m0["_q_up"] == 2  # tick 2 (up_bid) + tick 3 (both_up)
    assert m0["_q_dn"] == 1  # tick 4 (dn_ask)
    assert m0["_q_lp_num"] == 0  # up_bid(+1) - dn_ask(+1) = 0
    assert m0["_q_1s"] == 2
    assert m0["_pos_ticks"] == 2 and m0["_pos_runs"] == 1
    assert m0["_neg_ticks"] == 1 and m0["_neg_runs"] == 1
    assert m0["_n_burst250"] == 1

    # Time-weighted microprice displacement over [t0+1s, t0+60s] (total 59_000 ms)
    # tick0 [1000, 1200]: w=200,  disp=0.5*(2-1)/3 = +1/6
    # tick1 [1200, 6000]: w=4800, disp=0.5*(4-3)/7 = +1/14
    # tick2 [6000, 20000]: w=14000, disp=0.5*(3-2)/5 = +1/10
    # tick3 [20000, 50000]: w=30000, disp=0.5*(5-1)/6 = +1/3
    # tick4 [50000, 60000]: w=10000, disp=0.5*(2-4)/6 = -1/6
    exp_num = 200 * (1 / 6) + 4800 * (1 / 14) + 14000 * (1 / 10) + 30000 * (1 / 3) + 10000 * (-1 / 6)
    assert math.isclose(m0["_mp_tw_den"], 59_000.0, abs_tol=1e-9)
    assert math.isclose(m0["_mp_tw_num"], exp_num, rel_tol=1e-7, abs_tol=1e-9)
    assert math.isclose(m0["_mp_last"], -1.0 / 6.0, rel_tol=1e-7, abs_tol=1e-9)

    # 5s sub-bar bins in m0: bin 0s -> tick1(mid=1.0001), bin 5s -> tick2(mid=1.00015), bin 20s -> tick3(mid=1.0003), bin 50s -> tick4(mid=1.00025)
    mids = [1.0001, 1.00015, 1.0003, 1.00025]
    lm = np.log(mids)
    exp_rv5 = float(np.sum(np.diff(lm) ** 2))
    assert math.isclose(m0["_rv_5s_sq"], exp_rv5, rel_tol=1e-12, abs_tol=1e-15)
    assert m0["_n_5s_steps"] == 3

    m1 = stats.row(1, named=True)
    assert math.isclose(m1["_ofi_sum"], 1.0, abs_tol=1e-9)
    assert m1["_q_dn"] == 1
    assert m1["_q_lp_num"] == 1  # dn_bid adds +1 in (up_bid - up_ask) - (dn_ask - dn_bid)


def test_tick_micro_month_boundary_exact() -> None:
    df_t, _ = _synth_ticks(n_min=40, ticks_per_min=10, seed=11)
    t_split = int(df_t["ts_ms"][0] // 60_000) * 60_000 + 17 * 60_000
    c1 = df_t.filter(pl.col("ts_ms") < t_split)
    c2 = df_t.filter(pl.col("ts_ms") >= t_split)

    full_stats, full_last = aggregate_tick_chunk_1m(df_t)
    s1, prev1 = aggregate_tick_chunk_1m(c1, prev_tick=None)
    s2, last2 = aggregate_tick_chunk_1m(c2, prev_tick=prev1)
    split_stats = pl.concat([s1, s2]).sort("close_ms")

    assert last2 == full_last
    assert split_stats.shape == full_stats.shape
    for col in full_stats.columns:
        a = full_stats[col].to_numpy().astype(np.float64)
        b = split_stats[col].to_numpy().astype(np.float64)
        na_a, na_b = np.isnan(a), np.isnan(b)
        assert np.array_equal(na_a, na_b), f"null mismatch on {col}"
        ok = ~na_a
        if ok.any():
            assert np.allclose(a[ok], b[ok], rtol=0.0, atol=0.0), f"boundary mismatch on {col}"


def test_tk1_features_causal_future_mutation() -> None:
    df_t, df_base = _synth_ticks(n_min=200, ticks_per_min=12, seed=23)
    cut_idx = 120
    t_cut_close = int(df_base["close_ms"][cut_idx])

    # Mutate all ticks with ts_ms >= t_cut_close and all base rows with close_ms > t_cut_close
    df_t_mut = df_t.with_columns(
        pl.when(pl.col("ts_ms") >= t_cut_close).then(pl.col("bid") * 1.4 + 0.2).otherwise(pl.col("bid")).alias("bid"),
        pl.when(pl.col("ts_ms") >= t_cut_close).then(pl.col("ask") * 1.4 + 0.25).otherwise(pl.col("ask")).alias("ask"),
        pl.when(pl.col("ts_ms") >= t_cut_close).then(pl.col("bid_vol") * 25.0).otherwise(pl.col("bid_vol")).alias("bid_vol"),
        pl.when(pl.col("ts_ms") >= t_cut_close).then(pl.col("ask_vol") * 0.1).otherwise(pl.col("ask_vol")).alias("ask_vol"),
    )
    df_base_mut = df_base.with_columns(
        pl.when(pl.col("close_ms") > t_cut_close).then(pl.col("close") * 1.8).otherwise(pl.col("close")).alias("close"),
        pl.when(pl.col("close_ms") > t_cut_close).then(pl.col("_sigma_1m") * 9.0).otherwise(pl.col("_sigma_1m")).alias("_sigma_1m"),
        pl.when(pl.col("close_ms") > t_cut_close).then(pl.lit(50.0, dtype=pl.Float32)).otherwise(pl.col("st1_mom_5")).alias("st1_mom_5"),
        pl.when(pl.col("close_ms") > t_cut_close).then(pl.lit(-50.0, dtype=pl.Float32)).otherwise(pl.col("st1_mom_15")).alias("st1_mom_15"),
    )

    s1, _ = aggregate_tick_chunk_1m(df_t)
    s2, _ = aggregate_tick_chunk_1m(df_t_mut)
    f1 = build_tk1_features(df_base, s1).filter(pl.col("close_ms") <= t_cut_close)
    f2 = build_tk1_features(df_base_mut, s2).filter(pl.col("close_ms") <= t_cut_close)

    assert f1.height == f2.height == cut_idx + 1
    tk_cols = tk1_feature_columns(f1)
    assert len(tk_cols) >= 30
    for col in tk_cols:
        a = f1[col].to_numpy().astype(np.float64)
        b = f2[col].to_numpy().astype(np.float64)
        na_a, na_b = np.isnan(a), np.isnan(b)
        assert np.array_equal(na_a, na_b), f"null mask mismatch on {col}"
        ok = ~na_a
        if ok.any():
            assert np.allclose(a[ok], b[ok], rtol=0.0, atol=0.0), f"causal leak on {col}"


def test_tk1_holdout_refused_and_bounds() -> None:
    with pytest.raises(PermissionError):
        build_or_load_tick_micro_1m("EURUSD", ["2025-01"])

    df_t, df_base = _synth_ticks(n_min=150, ticks_per_min=12, seed=31)
    stats, _ = aggregate_tick_chunk_1m(df_t)
    f = build_tk1_features(df_base, stats)
    for col in tk1_feature_columns(f):
        arr = f[col].to_numpy().astype(np.float64)
        assert (np.isfinite(arr) | np.isnan(arr)).all(), f"inf detected in {col}"
        ok = np.isfinite(arr)
        if not ok.any():
            continue
        if col == "tk1_ofi_impact_corr_60m":
            assert (np.abs(arr[ok]) <= 1.0 + 1e-6).all()
        if col == "tk1_up_share_1m":
            assert ((arr[ok] >= -1e-6) & (arr[ok] <= 1.0 + 1e-6)).all()
        if col in ("tk1_burstiness_1m", "tk1_burstiness_5m"):
            assert ((arr[ok] >= -1.0 - 1e-6) & (arr[ok] <= 1.0 + 1e-6)).all()
