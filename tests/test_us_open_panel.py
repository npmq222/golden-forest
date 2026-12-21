"""Unit tests for `goldenforest.us_open_panel` (holdout guard, causal rolling rank, 2019-03 parity)."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from goldenforest.us_open_panel import (
    ALL64_FEATURES,
    build_us_open_panel,
    causal_roll_ranks_oos,
)

ROOT = Path(__file__).resolve().parents[1]


def test_us_open_holdout_refused() -> None:
    with pytest.raises(PermissionError):
        build_us_open_panel(datetime.date(2024, 12, 1), datetime.date(2025, 1, 2), include_sens=False)


def test_causal_roll_ranks_oos_no_future_leak() -> None:
    rng = np.random.default_rng(42)
    days = np.repeat(np.array([f"2020-{(i // 20) + 1:02d}-{(i % 20) + 1:02d}" for i in range(180)]), 3)
    preds = rng.normal(0.0, 1.0, size=len(days))
    cut = "2020-07-10"
    preds_mut = preds.copy()
    preds_mut[days > cut] = 999.0

    r1 = causal_roll_ranks_oos(preds, days, lookback_days=120)
    r2 = causal_roll_ranks_oos(preds_mut, days, lookback_days=120)
    m = days <= cut
    na1, na2 = np.isnan(r1[m]), np.isnan(r2[m])
    assert np.array_equal(na1, na2)
    ok = ~na1
    assert ok.sum() > 0
    assert np.allclose(r1[m][ok], r2[m][ok], rtol=0.0, atol=0.0)


def test_us_open_panel_all64_schema_and_2019_slice_parity() -> None:
    p = build_us_open_panel(
        datetime.date(2019, 3, 1),
        datetime.date(2019, 3, 29),
        d_min=5,
        h_min=240,
        root=ROOT,
        include_sens=False,
    )
    assert p.height > 0
    assert len(ALL64_FEATURES) == 64
    for c in ALL64_FEATURES:
        assert c in p.columns, f"missing {c}"
        arr = p[c].to_numpy().astype(np.float64)
        assert (np.isfinite(arr) | np.isnan(arr)).all(), f"inf in {c}"

    ref_path = ROOT / "data" / "derived" / "sweep_us_open_panel_2015_2019.parquet"
    if ref_path.exists():
        ref = (
            pl.read_parquet(ref_path)
            .filter(
                (pl.col("d_min") == 5)
                & (pl.col("h_min") == 240)
                & (pl.col("day") >= datetime.date(2019, 3, 1))
                & (pl.col("day") <= datetime.date(2019, 3, 29))
            )
            .sort("T", "symbol")
        )
        j = p.join(ref, on=["symbol", "day"], how="inner", suffix="_ref")
        assert j.height == p.height == ref.height
        for col in ("R", "r_time", "r_fade"):
            a = j[col].to_numpy().astype(np.float64)
            b = j[f"{col}_ref"].to_numpy().astype(np.float64)
            assert np.allclose(a, b, rtol=0.0, atol=1e-12), f"parity diff on {col}: max={np.max(np.abs(a - b))}"
