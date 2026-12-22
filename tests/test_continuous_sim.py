import datetime
import math

import numpy as np
import pytest

from goldenforest.continuous_sim import (
    ALL_CLEAN_49,
    EXCLUDED_SPLIT_SYMS,
    TIER_A_33,
    build_continuous_daily_panel,
    financing_rate_daily,
    simulate_continuous_asset,
    simulate_continuous_reference,
)


def test_universe_counts_and_exclusions():
    assert len(TIER_A_33) == 33
    assert len(ALL_CLEAN_49) == 49
    assert len(set(ALL_CLEAN_49)) == 49
    assert not (set(ALL_CLEAN_49) & EXCLUDED_SPLIT_SYMS)


@pytest.mark.parametrize("symbol", ["EURUSD", "USDJPY", "USA500IDXUSD", "TLTUSUSD", "BTCUSD"])
@pytest.mark.parametrize("buffer_delta", [0.0, 0.1, 0.25])
@pytest.mark.parametrize("band_mode", ["to_edge", "to_target"])
def test_reference_parity_randomized(symbol, buffer_delta, band_mode):
    rng = np.random.default_rng(hash((symbol, buffer_delta, band_mode)) & 0xFFFFFFFF)
    n_paths = 14 if (buffer_delta == 0.1 and band_mode == "to_edge") else 5  # > 200 total combos check
    for _ in range(n_paths):
        n = int(rng.integers(15, 80))
        sig = rng.normal(0.0, 1.0, size=n)
        sig[rng.random(n) < 0.08] = np.nan
        vol = rng.uniform(0.003, 0.03, size=n)
        vol[rng.random(n) < 0.05] = np.nan
        mid = np.cumprod(1.0 + rng.normal(0.0, 0.01, size=n)) * 100.0
        mid[rng.random(n) < 0.03] = np.nan
        hb = rng.uniform(0.0, 0.002, size=n)
        hs = rng.uniform(0.0, 0.002, size=n)
        trd = rng.random(n) > 0.12
        nng = rng.choice([0, 1, 3], size=n, p=[0.1, 0.7, 0.2])
        y3m = rng.uniform(0.0, 5.5, size=n)

        fast = simulate_continuous_asset(
            sig, vol, mid, hb, hs, trd, nng, y3m, symbol,
            target_vol_ann=0.10, buffer_delta=buffer_delta, max_leverage=4.0, band_mode=band_mode,
        )
        ref = simulate_continuous_reference(
            sig, vol, mid, hb, hs, trd, nng, y3m, symbol,
            target_vol_ann=0.10, buffer_delta=buffer_delta, max_leverage=4.0, band_mode=band_mode,
        )
        for key in ("w", "dw", "pnl_gross", "pnl_fut_0x", "pnl_cfd_mkp", "pnl_cfd_real", "trade_cost", "fin_mkp", "fin_real"):
            np.testing.assert_allclose(fast[key], ref[key], rtol=0.0, atol=1e-12, err_msg=f"mismatch on {key}")
        assert abs(fast["ann_turnover"] - ref["ann_turnover"]) < 1e-12


def test_causality_zero_lookahead():
    rng = np.random.default_rng(42)
    n = 60
    sig = rng.normal(0.0, 1.0, size=n)
    vol = rng.uniform(0.005, 0.02, size=n)
    mid = np.cumprod(1.0 + rng.normal(0.0, 0.008, size=n)) * 50.0
    hb = rng.uniform(0.0001, 0.0005, size=n)
    hs = rng.uniform(0.0001, 0.0005, size=n)
    trd = np.ones(n, dtype=bool)
    nng = np.ones(n, dtype=np.int16)
    y3m = np.full(n, 2.0)

    base = simulate_continuous_asset(sig, vol, mid, hb, hs, trd, nng, y3m, "EURUSD", buffer_delta=0.10)
    for k in (5, 25, 45):
        sig2, mid2, hb2, hs2 = sig.copy(), mid.copy(), hb.copy(), hs.copy()
        sig2[k + 1 :] += 10.0
        mid2[k + 1 :] *= 3.0
        hb2[k + 1 :] = 0.05
        hs2[k + 1 :] = 0.05
        mut = simulate_continuous_asset(sig2, vol, mid2, hb2, hs2, trd, nng, y3m, "EURUSD", buffer_delta=0.10)
        np.testing.assert_array_equal(base["w"][: k + 1], mut["w"][: k + 1])
        np.testing.assert_array_equal(base["dw"][: k + 1], mut["dw"][: k + 1])
        np.testing.assert_array_equal(base["pnl_fut_0x"][: k + 1], mut["pnl_fut_0x"][: k + 1])


def test_buffer_invariants():
    rng = np.random.default_rng(7)
    n = 120
    sig = np.cumsum(rng.normal(0.0, 0.3, size=n))
    vol = np.full(n, 0.01)
    mid = np.cumprod(1.0 + rng.normal(0.0, 0.01, size=n)) * 100.0
    hb = np.full(n, 0.0002)
    hs = np.full(n, 0.0002)
    trd = np.ones(n, dtype=bool)
    nng = np.ones(n, dtype=np.int16)
    y3m = np.full(n, 1.5)

    r0 = simulate_continuous_asset(sig, vol, mid, hb, hs, trd, nng, y3m, "USA500IDXUSD", buffer_delta=0.0)
    r1 = simulate_continuous_asset(sig, vol, mid, hb, hs, trd, nng, y3m, "USA500IDXUSD", buffer_delta=0.10)
    r2 = simulate_continuous_asset(sig, vol, mid, hb, hs, trd, nng, y3m, "USA500IDXUSD", buffer_delta=0.25)

    daily_tgt = 0.10 / math.sqrt(252.0)
    expected_w0 = np.clip(sig * (daily_tgt / 0.01), -4.0, 4.0)
    np.testing.assert_allclose(r0["w"], expected_w0, atol=1e-12)
    assert r0["ann_turnover"] >= r1["ann_turnover"] >= r2["ann_turnover"]

    # Constant target weight -> zero turnover after day 0
    const_sig = np.full(n, 1.0)
    rc = simulate_continuous_asset(const_sig, vol, mid, hb, hs, trd, nng, y3m, "EURUSD", buffer_delta=0.10)
    np.testing.assert_allclose(rc["dw"][1:], 0.0, atol=1e-15)

    # Non-tradable day freezes w[t] == w[t-1] and trade_cost[t+1] == 0.0
    trd_gap = np.ones(n, dtype=bool)
    trd_gap[15:20] = False
    rg = simulate_continuous_asset(sig, vol, mid, hb, hs, trd_gap, nng, y3m, "EURUSD", buffer_delta=0.0)
    for t in range(15, 20):
        assert rg["w"][t] == rg["w"][t - 1]
        assert rg["dw"][t] == 0.0
        assert rg["trade_cost"][t + 1] == 0.0


def test_financing_and_holdout_guards():
    for sym in ("USA500IDXUSD", "TLTUSUSD", "BUNDTREUR", "XAUUSD", "SPYUSUSD", "BTCUSD"):
        assert financing_rate_daily(sym, -1, 5.0, "cfd_real") >= 0.0
        assert financing_rate_daily(sym, 1, 5.0, "cfd_real") > 0.0
        assert financing_rate_daily(sym, -1, 5.0, "cfd_mkp") > 0.0
        assert financing_rate_daily(sym, 1, 5.0, "fut_0x") == 0.0

    with pytest.raises(PermissionError):
        build_continuous_daily_panel(("EURUSD",), datetime.date(2024, 12, 1), datetime.date(2025, 1, 1))
    with pytest.raises(ValueError):
        build_continuous_daily_panel(("VXXUSUSD",), datetime.date(2017, 1, 1), datetime.date(2017, 2, 1))
