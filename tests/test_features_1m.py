"""Unit tests for causal 1-minute feature pipeline (`goldenforest.features_1m`)."""

from __future__ import annotations

import datetime
import math

import numpy as np
import polars as pl
import pytest

from goldenforest.features_1m import (
    attach_1m_context,
    build_1m_symbol_features,
    feature_columns_1m,
    load_m1_ohlc,
)


def _synth_m1(n_bars: int = 1200, seed: int = 0, base: float = 100.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = int(datetime.datetime(2019, 3, 4, 8, 0, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    ts = t0 + np.arange(n_bars, dtype=np.int64) * 60_000
    r = rng.normal(0.0, 0.0005, size=n_bars)
    close = base * np.exp(np.cumsum(r))
    open_ = np.concatenate([[base], close[:-1]])
    hi = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.0002, size=n_bars)))
    lo = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.0002, size=n_bars)))
    spr = np.full(n_bars, 0.0002)
    return pl.DataFrame({
        "ts_ms": ts,
        "close_ms": ts + 60_000,
        "open": open_,
        "high": hi,
        "low": lo,
        "close": close,
        "spr": spr,
        "ticks": rng.integers(10, 120, size=n_bars).astype(np.float64),
        "bid_vol": rng.uniform(1.0, 10.0, size=n_bars),
        "ask_vol": rng.uniform(1.0, 10.0, size=n_bars),
        "bid_range": hi - lo,
        "ask_range": (hi - lo) * rng.uniform(0.8, 1.2, size=n_bars),
    })


def test_1m_features_causal_future_mutation() -> None:
    m1 = _synth_m1(n_bars=1200, seed=1, base=2800.0)
    p1 = _synth_m1(n_bars=1200, seed=2, base=2800.0)
    t_cut = int(m1["close_ms"][800])

    peer_ok = p1.select(
        "close_ms",
        pl.lit(0.5, dtype=pl.Float32).alias("xm1_sp_r1"),
        pl.lit(0.3, dtype=pl.Float32).alias("xm1_sp_r5"),
        pl.lit(-0.2, dtype=pl.Float32).alias("xm1_sp_r15"),
        pl.lit(0.1, dtype=pl.Float32).alias("xm1_nq_minus_sp_r1"),
        pl.lit(0.1, dtype=pl.Float32).alias("xm1_nq_minus_sp_r5"),
        pl.lit(0.1, dtype=pl.Float32).alias("xm1_nq_minus_sp_r15"),
    )
    peer_mut = peer_ok.with_columns(
        pl.when(pl.col("close_ms") > t_cut).then(pl.lit(99.0, dtype=pl.Float32)).otherwise(pl.col("xm1_sp_r1")).alias("xm1_sp_r1"),
        pl.when(pl.col("close_ms") > t_cut).then(pl.lit(-99.0, dtype=pl.Float32)).otherwise(pl.col("xm1_nq_minus_sp_r5")).alias("xm1_nq_minus_sp_r5"),
    )

    m1_mut = m1.with_columns(
        pl.when(pl.col("close_ms") > t_cut).then(pl.col("open") * 1.9 + 100.0).otherwise(pl.col("open")).alias("open"),
        pl.when(pl.col("close_ms") > t_cut).then(pl.col("high") * 1.9 + 105.0).otherwise(pl.col("high")).alias("high"),
        pl.when(pl.col("close_ms") > t_cut).then(pl.col("low") * 1.9 + 95.0).otherwise(pl.col("low")).alias("low"),
        pl.when(pl.col("close_ms") > t_cut).then(pl.col("close") * 1.9 + 100.0).otherwise(pl.col("close")).alias("close"),
        pl.when(pl.col("close_ms") > t_cut).then(pl.col("spr") * 10.0).otherwise(pl.col("spr")).alias("spr"),
        pl.when(pl.col("close_ms") > t_cut).then(pl.col("ticks") * 50.0).otherwise(pl.col("ticks")).alias("ticks"),
    )

    cal = pl.DataFrame({
        "ts_ms": [t_cut - 10 * 60_000, t_cut + 15 * 60_000],
        "window_min": [0, 0],
        "scheduled": [True, True],
    })
    daily = {
        "vix": pl.DataFrame({"available_ms": [t_cut - 86_400_000, t_cut + 10 * 60_000], "dy_vix_lvl": [15.0, 99.0], "dy_vix_chg5d": [1.0, 50.0]}),
    }

    f1 = attach_1m_context(build_1m_symbol_features("USA500IDXUSD", m1), "USA500IDXUSD", peer_ok, cal, daily).filter(pl.col("close_ms") <= t_cut)
    f2 = attach_1m_context(build_1m_symbol_features("USA500IDXUSD", m1_mut), "USA500IDXUSD", peer_mut, cal, daily).filter(pl.col("close_ms") <= t_cut)

    assert f1.height == f2.height == 801
    for col in feature_columns_1m(f1):
        a = f1[col].to_numpy()
        b = f2[col].to_numpy()
        # Compare nulls and finite values strictly
        na_a = np.isnan(a.astype(np.float64)) if a.dtype.kind == "f" else np.zeros(len(a), bool)
        na_b = np.isnan(b.astype(np.float64)) if b.dtype.kind == "f" else np.zeros(len(b), bool)
        assert np.array_equal(na_a, na_b), f"null mask mismatch on {col}"
        ok = ~na_a
        if ok.any():
            assert np.allclose(a[ok].astype(np.float64), b[ok].astype(np.float64), rtol=0.0, atol=0.0), f"causal leak on {col}"


def test_1m_holdout_refused() -> None:
    with pytest.raises(PermissionError):
        load_m1_ohlc("EURUSD", ["2025-01"])


def test_1m_no_infinities_and_index_vol_masked() -> None:
    m_idx = _synth_m1(n_bars=600, seed=3, base=25000.0)
    f_idx = build_1m_symbol_features("USA30IDXUSD", m_idx)
    assert f_idx["ms1_vol_imbal_1m"].null_count() == f_idx.height
    assert f_idx["ms1_vol_imbal_15m"].null_count() == f_idx.height
    for c in feature_columns_1m(f_idx):
        arr = f_idx[c].to_numpy().astype(np.float64)
        finite_or_nan = np.isfinite(arr) | np.isnan(arr)
        assert finite_or_nan.all(), f"inf detected in {c}"
        if c == "ms1_impact_corr_60":
            ok = np.isfinite(arr)
            if ok.any():
                assert (np.abs(arr[ok]) <= 1.0 + 1e-6).all()

    m_fx = _synth_m1(n_bars=600, seed=4, base=1.12)
    f_fx = build_1m_symbol_features("EURUSD", m_fx)
    assert f_fx["ms1_vol_imbal_1m"].null_count() == 0
    assert math.isfinite(float(f_fx["ms1_vol_imbal_15m"][-1]))
