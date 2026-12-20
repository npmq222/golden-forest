import dataclasses
import datetime

import numpy as np
import pytest

from goldenforest.fill import NY, Costs, Order, flat_by, in_rollover, rollovers, simulate, simulate_reference

C = Costs(tick=0.1, commission_per_m=0.0, latency_ms=1000, stop_latency_ms=1000)


def ticks(rows):
    a = np.array(rows, dtype=float)
    return a[:, 0].astype(np.int64), a[:, 1], a[:, 2]


def both(t, o, c=C):
    a, b = simulate(*t, o, c), simulate_reference(*t, o, c)
    assert a == b
    return a


def test_market_entry_after_latency_and_time_exit():
    t = ticks([(0, 100.0, 100.2), (500, 100.1, 100.3), (1000, 100.2, 100.4), (5000, 101.0, 101.2), (9000, 101.1, 101.3)])
    f = both(t, Order(side=1, decision_ms=0, exit_ms=5000))
    assert (f.entry_ms, f.entry_px) == (1000, 100.4)          # first tick at decision + 1 s, at the ask
    assert (f.exit_ms, f.exit_px, f.reason) == (5000, 101.0, "time")  # long exits at the bid
    s = both(t, Order(side=-1, decision_ms=0, exit_ms=5000))
    assert (s.entry_px, s.exit_px) == (100.2, 101.2)          # short: sells the bid, buys back the ask


def test_limit_needs_trade_through_by_one_tick():
    t = ticks([(1000, 99.8, 100.0), (2000, 99.75, 99.95), (3000, 99.7, 99.9), (4000, 99.9, 100.1), (9000, 100, 100.2)])
    f = both(t, Order(side=1, decision_ms=0, exit_ms=9000, limit=100.0))
    assert f.entry_ms == 3000 and f.entry_px == 100.0         # ask 100.0 touches, 99.95 is not a full tick, 99.9 is
    g = both(t, Order(side=1, decision_ms=0, exit_ms=9000, limit=100.0, entry_deadline_ms=2500))
    assert not g.filled and g.reason == "no_fill"


def test_stop_fills_at_worst_bid_within_stop_latency():
    t = ticks([(1000, 100, 100.2), (2000, 99.0, 99.2), (2500, 98.5, 98.7), (2900, 98.8, 99.0), (3500, 97.0, 97.2),
               (9000, 99, 99.2)])
    f = both(t, Order(side=1, decision_ms=0, exit_ms=9000, sl=99.0))
    assert (f.reason, f.exit_ms, f.exit_px) == ("sl", 2000, 98.5)  # triggered at 2000, worst bid through 3000


def test_tp_is_a_limit_and_stop_wins_ties():
    t = ticks([(1000, 100, 100.2), (2000, 101.05, 101.25), (3000, 101.2, 101.4), (9000, 100, 100.2)])
    f = both(t, Order(side=1, decision_ms=0, exit_ms=9000, tp=101.0, sl=99.0))
    assert (f.reason, f.exit_ms, f.exit_px) == ("tp", 3000, 101.0)  # 101.05 is not a full tick through 101.0
    # a short whose stop and target are both met on one tick: the stop wins
    t2 = ticks([(1000, 100, 100.2), (2000, 98.0, 101.5), (9000, 100, 100.2)])
    g = both(t2, Order(side=-1, decision_ms=0, exit_ms=9000, tp=99.0, sl=101.0))
    assert g.reason == "sl"


def test_costs_and_rollovers():
    d = datetime.datetime(2019, 3, 6, 16, 30, tzinfo=NY)
    e = int(d.timestamp() * 1000)
    assert rollovers(e, e + 3600_000) == 1 and rollovers(e, e + 60_000) == 0
    t = ticks([(e + 1000, 100, 100), (e + 3600_000, 100, 100)])
    f = both(t, Order(1, e, e + 3600_000), Costs(tick=0.1, commission_per_m=37.5, swap_per_night=-0.0001))
    assert f.cost == pytest.approx(2 * 37.5e-6 + 0.0001) and f.net == pytest.approx(-f.cost)
    noon = int(datetime.datetime(2019, 3, 6, 15, 30, tzinfo=NY).timestamp() * 1000)
    assert flat_by(noon, 60) == int(datetime.datetime(2019, 3, 6, 15, 59, tzinfo=NY).timestamp() * 1000)


def test_no_data_and_entry_tick_cannot_exit():
    t = ticks([(1000, 100, 100.2)])
    assert both(t, Order(1, 0, 9000)).reason == "no_data"
    assert both(ticks([(0, 1, 1)]), Order(1, 0, 9000)).reason == "no_data"


def test_numpy_matches_reference_on_random_paths():
    rng = np.random.default_rng(7)
    for _ in range(600):
        n = int(rng.integers(5, 400))
        ts = np.cumsum(rng.integers(0, 900, n)).astype(np.int64)
        mid = 100 + np.cumsum(rng.normal(0, 0.15, n))
        half = rng.uniform(0.02, 0.2, n)
        bid, ask = np.round(mid - half, 2), np.round(mid + half, 2)
        side = int(rng.choice([-1, 1]))
        dec = int(rng.integers(0, max(ts[-1] // 2, 1)))
        o = Order(side=side, decision_ms=dec, exit_ms=int(dec + rng.integers(500, ts[-1] + 2000)),
                  limit=None if rng.random() < 0.5 else float(np.round(100 + rng.normal(0, 1), 2)),
                  tp=None if rng.random() < 0.3 else float(np.round(100 + side * rng.uniform(0, 3), 2)),
                  sl=None if rng.random() < 0.3 else float(np.round(100 - side * rng.uniform(0, 3), 2)))
        c = dataclasses.replace(C, latency_ms=int(rng.integers(0, 2000)), stop_latency_ms=int(rng.integers(0, 2000)))
        assert simulate(ts, bid, ask, o, c) == simulate_reference(ts, bid, ask, o, c), o


def test_tick_loader_refuses_holdout():
    from goldenforest.seal import exploration_end_ms
    from goldenforest.ticks import load
    with pytest.raises(PermissionError):
        load("USA30IDXUSD", exploration_end_ms() - 1000, exploration_end_ms() + 1)


def test_flat_by_never_crosses_rollover():
    ms = lambda d, h, m=0: int(datetime.datetime(*d, h, m, tzinfo=NY).timestamp() * 1000)
    assert flat_by(ms((2019, 3, 6), 14), 240) == ms((2019, 3, 6), 15, 59)
    assert flat_by(ms((2019, 3, 6), 20), 240) == ms((2019, 3, 7), 0)            # evening FX trade, horizon fits
    assert flat_by(ms((2019, 3, 7), 13), 240) == ms((2019, 3, 7), 15, 59)
    assert flat_by(ms((2019, 3, 8), 14), 240) == ms((2019, 3, 8), 15, 59)       # Friday: not over the weekend
    assert in_rollover(ms((2019, 3, 6), 16, 30)) and not in_rollover(ms((2019, 3, 6), 18))
