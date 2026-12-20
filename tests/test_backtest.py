import datetime

import numpy as np
import polars as pl

from goldenforest.backtest import run
from goldenforest.calendar import ny_ms


def fake_loader(day, path):
    """ticks every second from 08:00 to 16:00 NY; mid follows `path(t_sec_from_0800)`."""
    t0 = ny_ms(day, 8)
    ts = t0 + np.arange(8 * 3600, dtype=np.int64) * 1000
    rng = np.random.default_rng(1)
    mid = 100 * np.exp(rng.normal(0, 2e-5, len(ts)).cumsum()) + path(np.arange(len(ts)))
    def loader(symbol, a, b):
        m = (ts >= a) & (ts < b)
        return ts[m], mid[m] - 0.005, mid[m] + 0.005
    return loader


def test_long_hits_tp_on_rally_and_one_position_per_symbol():
    day = datetime.date(2019, 6, 5)
    T = ny_ms(day, 10)
    rally = lambda s: np.where(s > 2 * 3600 + 600, (s - 2 * 3600 - 600) * 0.002, 0.0)  # from 10:10
    ev = pl.DataFrame({"T": [T, T + 60_000], "side": [1, 1]})
    tr = run("X", ev, "side", tick=0.001, commission_per_m=0.0, k=1.0, min_r_cost=0.0, loader=fake_loader(day, rally))
    assert tr["reason"].to_list() == ["tp", "skip_busy"]
    assert tr["net_R"][0] > 0.9


def test_skip_days_and_no_trade():
    day = datetime.date(2019, 12, 24)   # early close and year-end
    ev = pl.DataFrame({"T": [ny_ms(day, 10)], "side": [1]})
    assert run("X", ev, "side", tick=0.001, commission_per_m=0.0, loader=fake_loader(day, lambda s: 0 * s))["reason"][0] == "skip_day"
    day = datetime.date(2019, 6, 5)
    ev = pl.DataFrame({"T": [ny_ms(day, 10)], "side": [0]})
    assert run("X", ev, "side", tick=0.001, commission_per_m=0.0, loader=fake_loader(day, lambda s: 0 * s))["reason"][0] == "no_trade"
