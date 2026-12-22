from __future__ import annotations

import datetime

import numpy as np
import polars as pl
import pytest

from goldenforest.calendar import ny_ms
from goldenforest.daily_panel import (
    DAILY_TAB_COLS,
    SEQ_CHANNELS,
    SEQ_LEN,
    attach_daily_regime_and_xm,
    attach_m1_bidask_labels,
    attach_multiday_real_tick_labels,
    build_daily_bars_from_m1,
    build_daily_panel,
    build_daily_regime_tables,
    build_sequence_tensor,
)
from goldenforest.gru_model import CanopyGRU


def _synth_daily_m1(n_days: int = 80, seed: int = 11, start_date: datetime.date = datetime.date(2017, 1, 2)) -> pl.DataFrame:
    """Create lightweight synthetic 1m bars covering 09:30..16:05 NY across n_days weekdays."""
    rng = np.random.default_rng(seed)
    ts_list = []
    d = start_date
    added = 0
    while added < n_days:
        if d.weekday() < 5:
            # Emit bars every 30m in [09:30..15:30], plus 15:54, 15:56, 15:59 to test strict 15:55 cutoff!
            for h, m in [(9, 30), (10, 0), (11, 0), (12, 0), (13, 0), (14, 0), (15, 0), (15, 54), (15, 56), (15, 59)]:
                ts_list.append(ny_ms(d, h, m))
            added += 1
        d += datetime.timedelta(days=1)
    ts = np.sort(np.asarray(ts_list, dtype=np.int64))
    rets = rng.normal(0.0, 0.002, size=len(ts))
    close = 100.0 * np.exp(np.cumsum(rets))
    op = np.roll(close, 1)
    op[0] = 100.0
    spread = np.abs(rng.normal(0.0004, 0.0001, size=len(ts)))
    return pl.DataFrame({
        "ts_ms": ts,
        "close_ms": ts + 60_000,
        "open": op,
        "high": np.maximum(op, close) * (1.0 + spread),
        "low": np.minimum(op, close) * (1.0 - spread),
        "close": close,
        "spr": np.full(len(ts), 0.0001),
        "ticks": rng.integers(10, 100, size=len(ts)).astype(np.float64),
        "bid_vol": rng.uniform(1.0, 5.0, size=len(ts)),
        "ask_vol": rng.uniform(1.0, 5.0, size=len(ts)),
    })


def _synth_macro_tables(start_date: datetime.date = datetime.date(2016, 1, 4), n_days: int = 380, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = []
    d = start_date
    while len(dates) < n_days:
        if d.weekday() < 5:
            dates.append(d)
        d += datetime.timedelta(days=1)
    avail = [ny_ms(x + datetime.timedelta(days=1), 18, 0) for x in dates]
    vix = pl.DataFrame({"date": dates, "close": 15.0 + np.cumsum(rng.normal(0, 0.3, len(dates))).clip(-5, 25), "available_ms": avail})
    vxn = pl.DataFrame({"date": dates, "close": 19.0 + np.cumsum(rng.normal(0, 0.4, len(dates))).clip(-6, 30), "available_ms": avail})
    tr = pl.DataFrame({
        "date": dates,
        "y2": 1.5 + np.cumsum(rng.normal(0, 0.02, len(dates))),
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


def _build_synth_panel(m1: pl.DataFrame, peer_m1: pl.DataFrame, daily_tuple) -> pl.DataFrame:
    vix, vxn, tr, cot, fred = daily_tuple
    db = build_daily_bars_from_m1("USA500IDXUSD", m1)
    pb = build_daily_bars_from_m1("USATECHIDXUSD", peer_m1)
    reg = build_daily_regime_tables("USA500IDXUSD", db, vix, vxn, tr, cot, fred)
    peers = {k: (pb if k in ("USATECHIDXUSD", "DEUIDXEUR", "COPPERCMDUSD", "XAGUSD", "DXY") else db)
             for k in ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "COPPERCMDUSD", "XAUUSD", "XAGUSD", "DXY", "LIGHTCMDUSD")}
    macro_ev = pl.DataFrame({"event": [], "ts_ms": [], "ny_date": []}, schema={"event": pl.String, "ts_ms": pl.Int64, "ny_date": pl.Date})
    out = attach_daily_regime_and_xm(db, reg, peers, macro_ev, "index")
    return out.with_columns(pl.lit("USA500IDXUSD").alias("symbol")).sort("dec_ms")


def test_future_mutation_bit_identical_tabular_and_seq():
    m1 = _synth_daily_m1(n_days=80, seed=11)
    pm1 = _synth_daily_m1(n_days=80, seed=23)
    daily = _synth_macro_tables(n_days=380, seed=7)
    d_cut = datetime.date(2017, 3, 24)
    t_cut = ny_ms(d_cut, 15, 55)

    base = _build_synth_panel(m1, pm1, daily)
    seq_b, mask_b = build_sequence_tensor(base, SEQ_CHANNELS, SEQ_LEN)

    def _mut(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns([
            pl.when(pl.col("close_ms") > t_cut).then(pl.col(c) * 1.5 + 10.0).otherwise(pl.col(c)).alias(c)
            for c in ("open", "high", "low", "close")
        ] + [
            pl.when(pl.col("close_ms") > t_cut).then(pl.col("ticks") * 4.0).otherwise(pl.col("ticks")).alias("ticks")
        ])

    vix, vxn, tr, cot, fred = daily
    vix_m = vix.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("close") * 2.0 + 3.0).otherwise(pl.col("close")).alias("close"))
    vxn_m = vxn.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("close") * 2.0 + 3.0).otherwise(pl.col("close")).alias("close"))
    tr_m = tr.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("y10") + 2.0).otherwise(pl.col("y10")).alias("y10"))
    cot_m = cot.with_columns(pl.when(pl.col("available_ms") > t_cut).then(pl.col("nc_long") + 20000).otherwise(pl.col("nc_long")).alias("nc_long"))
    fred_m = {
        "epu": fred["epu"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("dy_epu_z") + 5.0).otherwise(pl.col("dy_epu_z")).alias("dy_epu_z")),
        "real": fred["real"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("dy_real_y10_chg5d") + 1.0).otherwise(pl.col("dy_real_y10_chg5d")).alias("dy_real_y10_chg5d")),
        "nfci": fred["nfci"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("_nfci_c") + 2.0).otherwise(pl.col("_nfci_c")).alias("_nfci_c")),
        "stlf": fred["stlf"].with_columns(pl.when(pl.col("avail_ms") > t_cut).then(pl.col("_stlf_c") - 2.0).otherwise(pl.col("_stlf_c")).alias("_stlf_c")),
    }
    mut = _build_synth_panel(_mut(m1), _mut(pm1), (vix_m, vxn_m, tr_m, cot_m, fred_m))
    seq_m, mask_m = build_sequence_tensor(mut, SEQ_CHANNELS, SEQ_LEN)

    idx = np.flatnonzero(base["dec_ms"].to_numpy() <= t_cut)
    assert len(idx) >= 30
    a = base.filter(pl.col("dec_ms") <= t_cut)
    b = mut.filter(pl.col("dec_ms") <= t_cut)
    for c in DAILY_TAB_COLS:
        xa = a[c].to_numpy().astype(np.float64)
        xb = b[c].to_numpy().astype(np.float64)
        na, nb = ~np.isfinite(xa), ~np.isfinite(xb)
        assert np.array_equal(na, nb), f"Null mask mismatch on {c}"
        ok = ~na
        if ok.any():
            assert float(np.max(np.abs(xa[ok] - xb[ok]))) == 0.0, f"Future leak on {c}"

    # Verify every (L=20, C=11) sequence cell & mask is bit-identical
    assert np.array_equal(mask_b[idx], mask_m[idx]), "Sequence mask mismatch"
    sb, sm = seq_b[idx], seq_m[idx]
    nb_s, nm_s = ~np.isfinite(sb), ~np.isfinite(sm)
    assert np.array_equal(nb_s, nm_s), "Sequence NaN mask mismatch"
    ok_s = ~nb_s
    assert float(np.max(np.abs(sb[ok_s] - sm[ok_s]))) == 0.0, "Sequence future leak detected!"


def test_daily_holdout_refusal():
    with pytest.raises(PermissionError):
        build_daily_panel("US_IDX", datetime.date(2025, 1, 2), datetime.date(2025, 1, 10))
    holdout_df = pl.DataFrame({
        "symbol": ["USA500IDXUSD"],
        "ny_date": [datetime.date(2025, 1, 2)],
        "dec_ms": [ny_ms(datetime.date(2025, 1, 2), 15, 55)],
        "sigma_1d": [0.01],
        "sigma_ov": [0.006],
    })
    with pytest.raises(PermissionError):
        attach_multiday_real_tick_labels(holdout_df)


def test_canopy_gru_smoke_and_reproducible():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    n_tr, n_ev, L, C, F = 120, 30, 20, 11, 15
    X_seq_tr = rng.normal(0, 1, (n_tr, L, C)).astype(np.float32)
    mask_tr = np.zeros((n_tr, L, 1), dtype=np.float32)
    mask_tr[:10, :5, 0] = 1.0
    X_seq_tr[:10, :5, :] = np.nan
    X_tab_tr = rng.normal(0, 1, (n_tr, F)).astype(np.float32)
    y_tr = (0.4 * np.nan_to_num(X_seq_tr[:, -1, 0]) + 0.3 * X_tab_tr[:, 0] + rng.normal(0, 0.5, n_tr)).astype(np.float64)
    w_tr = np.ones(n_tr, dtype=np.float64)
    dec_ms_tr = np.arange(n_tr, dtype=np.int64) * 86_400_000
    exit_ms_tr = dec_ms_tr + 86_400_000

    X_seq_ev = rng.normal(0, 1, (n_ev, L, C)).astype(np.float32)
    mask_ev = np.zeros((n_ev, L, 1), dtype=np.float32)
    X_tab_ev = rng.normal(0, 1, (n_ev, F)).astype(np.float32)

    m1 = CanopyGRU(hidden=16, max_epochs=5, patience=3, seed=42)
    ptr1, pev1 = m1.fit_predict(X_seq_tr, mask_tr, X_tab_tr, y_tr, w_tr, dec_ms_tr, exit_ms_tr, X_seq_ev, mask_ev, X_tab_ev)
    m2 = CanopyGRU(hidden=16, max_epochs=5, patience=3, seed=42)
    ptr2, pev2 = m2.fit_predict(X_seq_tr, mask_tr, X_tab_tr, y_tr, w_tr, dec_ms_tr, exit_ms_tr, X_seq_ev, mask_ev, X_tab_ev)

    assert ptr1.shape == (n_tr,) and pev1.shape == (n_ev,)
    assert np.all(np.isfinite(ptr1)) and np.all(np.isfinite(pev1))
    assert np.allclose(ptr1, ptr2) and np.allclose(pev1, pev2)


def test_m1_bidask_labels_holdout_and_causality(tmp_path):
    # 1. Holdout refusal
    holdout_df = pl.DataFrame({
        "symbol": ["EURUSD"],
        "ny_date": [datetime.date(2025, 1, 2)],
        "dec_ms": [ny_ms(datetime.date(2025, 1, 2), 15, 55)],
        "sigma_1d": [0.005],
        "sigma_ov": [0.003],
    })
    with pytest.raises(PermissionError):
        attach_m1_bidask_labels(holdout_df, root=tmp_path)

    # 2. Synthetic M1 bid/ask fill + swap 0x/1x/2x monotonicity on 2018-03
    sym_dir = tmp_path / "data" / "dukascopy_m1" / "EURUSD"
    sym_dir.mkdir(parents=True)
    d0 = datetime.date(2018, 3, 5)  # Monday
    d1 = datetime.date(2018, 3, 6)  # Tuesday
    d2 = datetime.date(2018, 3, 7)  # Wednesday
    ts = np.array([
        ny_ms(d0, 15, 54),
        ny_ms(d0, 15, 55),
        ny_ms(d1, 15, 55),
        ny_ms(d2, 15, 55),
    ], dtype=np.int64)
    bid = np.array([1.2300, 1.2310, 1.2350, 1.2390], dtype=np.float64)
    ask = bid + 0.0001
    pl.DataFrame({
        "ts_ms": ts, "bid_open": bid, "ask_open": ask,
        "bid_vol": np.ones(len(ts)), "ask_vol": np.ones(len(ts)),
    }).write_parquet(sym_dir / "2018-03.parquet")

    # Daily treasury y3m = 2.0% -> EURUSD long swap is strictly positive cost per night
    d_dir = tmp_path / "data" / "daily"
    d_dir.mkdir(parents=True)
    pl.DataFrame({
        "date": [d0], "y3m": [2.0], "available_ms": [ny_ms(d0, 0, 0)],
    }).write_parquet(d_dir / "treasury.parquet")

    inp = pl.DataFrame({
        "symbol": ["EURUSD"],
        "ny_date": [d0],
        "dec_ms": [ny_ms(d0, 15, 55)],
        "sigma_1d": [0.005],
        "sigma_ov": [0.003],
        "side_trig": [1],
    })
    out = attach_m1_bidask_labels(inp, horizons=("H1d", "H2d"), root=tmp_path, is_macro=True)
    assert out["no_data_H1d"][0] == 0 and out["no_data_H2d"][0] == 0
    assert out["n_nights_H1d"][0] == 1 and out["n_nights_H2d"][0] == 2
    assert out["r_long_noswap_H1d"][0] > out["r_long_cfd_H1d"][0] > out["r_long_cfd2_H1d"][0]
    assert out["r_al_cfd_H1d"][0] == out["r_long_cfd_H1d"][0]
    assert out["r_fade_cfd_H1d"][0] == out["r_short_cfd_H1d"][0]

