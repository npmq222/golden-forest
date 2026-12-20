import datetime

import numpy as np
import polars as pl
import pytest

from goldenforest.calendar import NY, ny_ms
from goldenforest.features import (
    FeatureConfig,
    _event_1m_features,
    _rolling_autocorr1,
    _rolling_corr_beta,
    attach_calendar_and_history,
    attach_daily,
    attach_intermarket,
    build_symbol_state,
    feature_columns,
)


def _synth_minutes(days: int = 35, seed: int = 0, with_ticks: bool = True) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    start = ny_ms(datetime.date(2018, 1, 1), 0, 0)
    n = days * 1440
    ts = start + np.arange(n, dtype=np.int64) * 60_000
    r = rng.normal(0.0, 2e-4, n)
    mid = 100.0 * np.exp(np.cumsum(r))
    spr = np.full(n, 1e-4)
    ticks = rng.integers(5, 30, n).astype(np.float64) if with_ticks else np.full(n, np.nan)
    bvol = rng.uniform(1.0, 3.0, n)
    avol = rng.uniform(1.0, 3.0, n)
    return pl.DataFrame(
        {
            "ts_ms": ts,
            "close_ms": ts + 60_000,
            "mid": mid,
            "spr": spr,
            "ticks": ticks,
            "bid_vol": bvol,
            "ask_vol": avol,
            "bid_range": mid * spr * 2,
            "ask_range": mid * spr * 2,
        }
    )


def _synth_cal(days: list[datetime.date]) -> pl.DataFrame:
    rows = []
    for d in days:
        rows.append(("cpi", "A", d.isoformat(), "08:30", ny_ms(d, 8, 30), True, "agency", 0))
        rows.append(("fomc", "A", d.isoformat(), "14:00", ny_ms(d, 14, 0), True, "fed_page", 0))
    return pl.DataFrame(
        rows,
        schema=["event", "family", "date", "time_ny", "ts_ms", "scheduled", "time_source", "window_min"],
        orient="row",
    )


def _synth_daily(start_date: datetime.date, n_days: int) -> dict[str, pl.DataFrame]:
    dates = [start_date + datetime.timedelta(days=i) for i in range(n_days)]
    avail = [ny_ms(d, 16, 30) for d in dates]
    rng = np.random.default_rng(7)
    v = pl.DataFrame(
        {
            "available_ms": avail,
            "dy_vix_lvl": 15.0 + rng.normal(0, 1, n_days),
            "dy_vix_pct1y": rng.uniform(0, 1, n_days),
            "dy_vix_chg5d": rng.normal(0, 0.5, n_days),
        }
    )
    vx = pl.DataFrame(
        {
            "available_ms": avail,
            "dy_vxn_lvl": 19.0 + rng.normal(0, 1, n_days),
            "dy_vxn_pct1y": rng.uniform(0, 1, n_days),
            "dy_vxn_chg5d": rng.normal(0, 0.5, n_days),
        }
    )
    tr = pl.DataFrame(
        {
            "available_ms": avail,
            "dy_y3m": np.full(n_days, 2.0),
            "dy_y2": np.full(n_days, 2.5),
            "dy_y10": np.full(n_days, 3.0),
            "dy_slope_10_2": np.full(n_days, 0.5),
            "dy_slope_10_3m": np.full(n_days, 1.0),
            "dy_y10_chg5d": np.zeros(n_days),
            "dy_y2_chg5d": np.zeros(n_days),
            "dy_slope_10_2_chg5d": np.zeros(n_days),
        }
    )
    cot_rows = []
    for mkt in ("es", "dxy", "ty10"):
        for a in avail:
            cot_rows.append((mkt, a, 0.2, 0.01))
    cot = pl.DataFrame(cot_rows, schema=["market", "available_ms", "_z3y", "_chg4w"], orient="row")
    return {"vix": v, "vxn": vx, "treasury": tr, "cot": cot}


def test_symbol_state_causal():
    m = _synth_minutes(days=30, seed=1)
    cut = int(m["close_ms"][20 * 1440])
    a = build_symbol_state(m).filter(pl.col("close_ms") <= cut)
    m2 = m.with_columns(
        pl.when(pl.col("close_ms") > cut).then(pl.col("mid") * 1.15).otherwise(pl.col("mid")).alias("mid"),
        pl.when(pl.col("close_ms") > cut).then(pl.col("ticks") * 5.0).otherwise(pl.col("ticks")).alias("ticks"),
    )
    b = build_symbol_state(m2).filter(pl.col("close_ms") <= cut)
    assert a.equals(b)


def test_bar_starting_at_T_does_not_leak_into_pre_event():
    m = _synth_minutes(days=30, seed=2)
    cfg = FeatureConfig(d_min=5, h_min=60)
    d = datetime.date(2018, 1, 25)
    T = ny_ms(d, 10, 0)
    dec = T + 5 * 60_000
    ev = pl.DataFrame(
        {
            "symbol": ["USA500IDXUSD"],
            "family": ["A_other"],
            "event_name": ["test"],
            "day": [d],
            "T": [T],
            "dec_ms": [dec],
            "d_min": [5],
            "side_init": [0],
            "is_scheduled": [1],
        }
    )
    # Mutate the bar whose OPEN ts_ms == T (so its close_ms == T + 60_000 > T!)
    m_mut = m.with_columns(
        pl.when(pl.col("ts_ms") == T).then(pl.col("mid") * 2.0).otherwise(pl.col("mid")).alias("mid"),
        pl.when(pl.col("ts_ms") == T).then(pl.col("ticks") * 100.0).otherwise(pl.col("ticks")).alias("ticks"),
    )
    r1 = _event_1m_features("USA500IDXUSD", ev, m, cfg)
    r2 = _event_1m_features("USA500IDXUSD", ev, m_mut, cfg)
    pre_cols = [
        "mid_T", "ev_sig60", "cost_T", "st_cost_sig60", "st_sig_ratio_5m_60m", "ms_ticks_1m_last",
        "st_dist_day_high", "st_dist_day_low", "st_day_range_pos", "st_dist_prev_us_close",
        "st_overnight_gap", "st_asia_ret", "st_asia_range", "st_eur_ret", "st_eur_range",
        "st_us_open30_range", "st_vwap_dist_sig", "st_vwap_crossings",
    ]
    assert r1.select(pre_cols).equals(r2.select(pre_cols))
    # Reaction window (T, dec] DOES include that bar
    assert r1["ev_d_range_sig"][0] != r2["ev_d_range_sig"][0]


def test_event_1m_and_history_causal():
    m = _synth_minutes(days=30, seed=3)
    cfg = FeatureConfig(d_min=5, h_min=60)
    d = datetime.date(2018, 1, 24)
    t1 = ny_ms(d, 9, 30)
    t2 = ny_ms(d, 10, 0)    # overlaps with t1 (exit = 10:35)
    t3 = ny_ms(d, 11, 0)    # strictly after t1 exit (10:35 <= 11:00)
    ev = pl.DataFrame(
        {
            "symbol": ["USA500IDXUSD"] * 3,
            "family": ["B_shock"] * 3,
            "event_name": ["shock"] * 3,
            "day": [d] * 3,
            "T": [t1, t2, t3],
            "dec_ms": [t1 + 5 * 60_000, t2 + 5 * 60_000, t3 + 5 * 60_000],
            "d_min": [5] * 3,
            "side_init": [1, 1, 1],
            "is_scheduled": [0] * 3,
        }
    )
    cal = _synth_cal([d])
    a = attach_calendar_and_history(_event_1m_features("USA500IDXUSD", ev, m, cfg), cal, m, cfg)
    # Mutate strictly after t2's dec_ms (affects t1's outcome, NOT t1 or t2 features!)
    cut = t2 + 5 * 60_000
    m2 = m.with_columns(
        pl.when(pl.col("close_ms") > cut).then(pl.col("mid") * 1.5).otherwise(pl.col("mid")).alias("mid")
    )
    b = attach_calendar_and_history(_event_1m_features("USA500IDXUSD", ev, m2, cfg), cal, m2, cfg)
    # For t2: overlapping t1 has NOT closed yet, so hist_prev5_same_fam_ret MUST be null!
    assert a.filter(pl.col("T") == t2)["hist_prev5_same_fam_ret"][0] is None
    assert b.filter(pl.col("T") == t2)["hist_prev5_same_fam_ret"][0] is None
    assert a.filter(pl.col("T") <= t2).equals(b.filter(pl.col("T") <= t2))
    # For t3: t1 IS closed (10:35 <= 11:00), so hist_prev5_same_fam_ret must be populated & differ after mutation
    assert a.filter(pl.col("T") == t3)["hist_prev5_same_fam_ret"][0] is not None
    assert a.filter(pl.col("T") == t3)["hist_prev5_same_fam_ret"][0] != b.filter(pl.col("T") == t3)["hist_prev5_same_fam_ret"][0]


def test_intermarket_and_daily_causal():
    m_sp = _synth_minutes(days=30, seed=10)
    m_dxy = _synth_minutes(days=30, seed=11)
    m_nq = _synth_minutes(days=30, seed=12)
    cfg = FeatureConfig(d_min=5, h_min=60, include_partial_peers=False)

    def build_cache(msp, mdxy, mnq):
        out = {}
        for name, m in (("USA500IDXUSD", msp), ("DXY", mdxy), ("USATECHIDXUSD", mnq)):
            st = build_symbol_state(m, FeatureConfig(include_interbar=False))
            b5 = st.select("close_ms", pl.col("_state_sigma").alias("sig5"), pl.col("_state_r5").alias("r5"), pl.lit(1).alias("gap"))
            m1 = m.select("close_ms", "mid").sort("close_ms").join_asof(b5.select("close_ms", "sig5").sort("close_ms"), on="close_ms", strategy="backward")
            out[name] = (m1, b5)
        return out

    d = datetime.date(2018, 1, 25)
    T = ny_ms(d, 10, 0)
    dec = T + 5 * 60_000
    ev = pl.DataFrame(
        {
            "symbol": ["USATECHIDXUSD"],
            "family": ["B_shock"],
            "event_name": ["shock"],
            "day": [d],
            "T": [T],
            "dec_ms": [dec],
            "d_min": [5],
            "side_init": [1],
            "is_scheduled": [0],
            "_rv_5d_ann": [0.15],
        }
    )
    a = attach_intermarket(ev, "USATECHIDXUSD", build_cache(m_sp, m_dxy, m_nq), cfg)
    daily = _synth_daily(datetime.date(2018, 1, 1), 35)
    a = attach_daily(a, "USATECHIDXUSD", daily)

    # Mutate all peers strictly after dec
    mut = lambda df: df.with_columns(pl.when(pl.col("close_ms") > dec).then(pl.col("mid") * 1.4).otherwise(pl.col("mid")).alias("mid"))
    b = attach_intermarket(ev, "USATECHIDXUSD", build_cache(mut(m_sp), mut(m_dxy), mut(m_nq)), cfg)
    daily2 = {
        k: v.with_columns(
            [pl.when(pl.col("available_ms") > dec).then(pl.col(c) * 3.0).otherwise(pl.col(c)).alias(c)
             for c in v.columns if c.startswith("dy_")]
        )
        for k, v in daily.items()
    }
    b = attach_daily(b, "USATECHIDXUSD", daily2)
    assert a.equals(b)

    # Also mutating peers in (T, dec] must NOT change r5/r60/r1d/corr/beta
    mut_T = lambda df: df.with_columns(pl.when(pl.col("close_ms") > T).then(pl.col("mid") * 1.4).otherwise(pl.col("mid")).alias("mid"))
    c = attach_intermarket(ev, "USATECHIDXUSD", build_cache(mut_T(m_sp), mut_T(m_dxy), mut_T(m_nq)), cfg)
    pre_xm = [col for col in a.columns if col.startswith("xm_") and not col.endswith(("_rd", "_agree_d"))]
    assert a.select(pre_xm).equals(c.select(pre_xm))


def test_rolling_helpers_exact():
    rng = np.random.default_rng(42)
    x = rng.normal(size=100)
    y = 0.7 * x + rng.normal(scale=0.5, size=100)
    c, b = _rolling_corr_beta(x, y, 40)
    exp_c = np.corrcoef(x[60:100], y[60:100])[0, 1]
    exp_b = np.cov(x[60:100], y[60:100], ddof=1)[0, 1] / np.var(y[60:100], ddof=1)
    assert np.isclose(c[99], exp_c)
    assert np.isclose(b[99], exp_b)
    ac = _rolling_autocorr1(x, 40)
    exp_ac = np.corrcoef(x[59:99], x[60:100])[0, 1]
    assert np.isclose(ac[99], exp_ac)


def test_holdout_refused():
    from goldenforest.features import build_features_dataset

    with pytest.raises(PermissionError):
        build_features_dataset(["USA500IDXUSD"], datetime.date(2024, 12, 1), datetime.date(2025, 1, 2))


def test_london_dst_and_tokyo_monday():
    from goldenforest.features import LONDON, TOKYO, build_symbol_events

    # US switches DST on 2018-03-11, UK switches on 2018-03-25 -> 2018-03-15 is a mismatch week!
    # 08:00 Europe/London on 2018-03-15 is 04:00 NY (NOT 03:00 NY!).
    d = datetime.date(2018, 3, 15)
    from goldenforest.features import session_opens

    opens = session_opens(d, d)
    ldn_ts = [t for fam, _, t in opens if fam == "C_london"][0]
    ldn_dt = datetime.datetime.fromtimestamp(ldn_ts / 1000, LONDON)
    assert ldn_dt.hour == 8 and ldn_dt.minute == 0

    # Monday 09:00 JST (2018-01-22) = Sunday 19:00 NY (2018-01-21) must NOT be dropped by skip_day!
    m = _synth_minutes(days=30, seed=5)
    cal = _synth_cal([datetime.date(2018, 1, 22)])
    ev = build_symbol_events("USDJPY", m, datetime.date(2018, 1, 22), datetime.date(2018, 1, 22), cal, d_min=5)
    tokyo_ev = ev.filter(pl.col("family") == "C_tokyo")
    assert tokyo_ev.height == 1
    tk_dt = datetime.datetime.fromtimestamp(tokyo_ev["T"][0] / 1000, TOKYO)
    assert tk_dt.date() == datetime.date(2018, 1, 22) and tk_dt.hour == 9


def test_ms_impact_corr_bounded_and_scheduled_fomc():
    m = _synth_minutes(days=30, seed=9)
    # Inject gaps where ticks are null to reproduce the old mask mismatch bug
    m_gap = m.with_columns(
        pl.when((pl.col("ts_ms") // 60_000) % 17 == 0).then(None).otherwise(pl.col("ticks")).alias("ticks")
    )
    st = build_symbol_state(m_gap, FeatureConfig(include_interbar=False))
    c = st["ms_impact_corr_48"].drop_nulls().to_numpy()
    assert len(c) > 0
    assert np.all((c >= -1.0 - 1e-12) & (c <= 1.0 + 1e-12))

    # Unscheduled emergency FOMC must NOT leak into cal_days_to_fomc or cal_fomc_week
    d_now = datetime.date(2018, 1, 24)
    d_unsched = datetime.date(2018, 1, 26)
    d_sched = datetime.date(2018, 2, 14)
    cal = pl.DataFrame(
        [
            ("fomc", "B", d_unsched.isoformat(), "10:00", ny_ms(d_unsched, 10, 0), False, "fed_page", 0),
            ("fomc", "B", d_sched.isoformat(), "14:00", ny_ms(d_sched, 14, 0), True, "fed_page", 0),
            ("cpi", "A", d_now.isoformat(), "08:30", ny_ms(d_now, 8, 30), True, "agency", 0),
        ],
        schema=["event", "family", "date", "time_ny", "ts_ms", "scheduled", "time_source", "window_min"],
        orient="row",
    )
    cfg = FeatureConfig(d_min=5, h_min=60)
    ev = pl.DataFrame(
        {
            "symbol": ["USA500IDXUSD"],
            "family": ["C_us_open"],
            "event_name": ["us_open"],
            "day": [d_now],
            "T": [ny_ms(d_now, 9, 30)],
            "dec_ms": [ny_ms(d_now, 9, 35)],
            "d_min": [5],
            "side_init": [0],
            "is_scheduled": [1],
        }
    )
    res = attach_calendar_and_history(_event_1m_features("USA500IDXUSD", ev, m, cfg), cal, m, cfg)
    assert res["cal_fomc_week"][0] == 0.0
    assert res["cal_days_to_fomc"][0] > 15.0
    assert res["cal_has_0830_news_today"][0] == 1.0


def test_prev_us_close_evening_event():
    m = _synth_minutes(days=30, seed=14)
    cfg = FeatureConfig(d_min=5, h_min=60)
    d = datetime.date(2018, 1, 24)
    # Event at 19:00 NY (Tokyo morning) should see 2018-01-24 16:00 NY close, NOT 2018-01-23!
    T_eve = ny_ms(d, 19, 0)
    ev = pl.DataFrame(
        {
            "symbol": ["USDJPY"],
            "family": ["C_tokyo"],
            "event_name": ["tokyo_open"],
            "day": [datetime.date(2018, 1, 25)],
            "T": [T_eve],
            "dec_ms": [T_eve + 5 * 60_000],
            "d_min": [5],
            "side_init": [0],
            "is_scheduled": [1],
        }
    )
    res = _event_1m_features("USDJPY", ev, m, cfg)
    # Manually grab 2018-01-24 16:00 NY close
    t_16 = ny_ms(d, 16, 0)
    p16 = float(m.filter(pl.col("close_ms") <= t_16).sort("close_ms")["mid"][-1])
    pT = float(res["mid_T"][0])
    sig = float(res["ev_sig60"][0])
    expected = np.log(pT / p16) / (sig * np.sqrt(60.0))
    assert np.isclose(res["st_dist_prev_us_close"][0], expected, atol=1e-9)
    # Before 09:30 NY, st_overnight_gap should be null (not duplicating st_dist_prev_us_close)
    assert res["st_overnight_gap"][0] is None
    # Asia session fallback should populate (using previous JST day since 09:00 JST has < 30 bars)
    assert res["st_asia_ret"][0] is not None
