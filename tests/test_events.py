import numpy as np
import polars as pl

from goldenforest.events import shocks

DAY = 86_400_000


def series(days=40, jump_day=30, jump_min=13 * 60 + 35, seed=0):
    rng = np.random.default_rng(seed)
    ts = np.arange(days * 1440, dtype=np.int64) * 60_000 + 1_500_000_000_000 // DAY * DAY
    r = rng.normal(0, 1e-4, len(ts))
    j = jump_day * 1440 + jump_min
    r[j] = 0.01
    return pl.DataFrame({"ts_ms": ts, "mid": 100 * np.exp(np.cumsum(r)), "spr": np.full(len(ts), 1e-5)}), ts[j]


def test_detects_injected_jump_once():
    m, tj = series()
    e = shocks(m, commission=25.0, k=6)
    hits = e.filter((pl.col("T") > tj) & (pl.col("T") <= tj + 300_000))
    assert hits.height == 1 and hits["side"][0] == 1
    assert e.filter(pl.col("r5").abs() > 0.005).height == 1


def test_causal_future_does_not_change_past():
    m, tj = series()
    a = shocks(m, commission=25.0).filter(pl.col("T") <= tj + 300_000)
    m2 = m.with_columns(pl.when(pl.col("ts_ms") > tj + 600_000).then(pl.col("mid") * 1.05).otherwise(pl.col("mid")).alias("mid"))
    b = shocks(m2, commission=25.0).filter(pl.col("T") <= tj + 300_000)
    assert a.equals(b)


def test_cost_floor_blocks_small_moves():
    m, tj = series()
    assert shocks(m, commission=1e5).height == 0   # cost far above every move
