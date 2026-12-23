import numpy as np
import polars as pl

from goldenforest import volforecast as vf


def _sim(n=1500, seed=0):
    g = np.random.default_rng(seed)
    h = np.zeros(n)
    for i in range(1, n):
        h[i] = 0.97 * h[i - 1] + 0.2 * g.normal()
    v = 1e-4 * np.exp(h)
    return v, v * g.gamma(20, 1 / 20, n), np.sqrt(v) * g.normal(size=n)


def test_har_is_causal():
    v, rv, r = _sim()
    e = np.random.default_rng(1).normal(size=(len(rv), 2))
    a = vf.har_forecast(rv, r, e)
    rv2, r2, e2 = rv.copy(), r.copy(), e.copy()
    rv2[901:] *= 50
    r2[901:] *= -9
    e2[901:] = 7
    b = vf.har_forecast(rv2, r2, e2)
    np.testing.assert_array_equal(a[:901], b[:901])
    assert not np.allclose(a[901:], b[901:])


def test_har_beats_ewma_and_is_calibrated():
    v, rv, r = _sim(4000)
    f = vf.har_forecast(rv, r)
    ew = np.sqrt(pl.Series(r**2).ewm_mean(span=20, adjust=False).to_numpy())
    k = np.arange(500, 3999)
    ql = lambda s: np.mean(v[k + 1] / s[k] ** 2 - np.log(v[k + 1] / s[k] ** 2) - 1)
    assert ql(f) < 0.7 * ql(ew)
    assert abs(np.mean(r[k + 1] ** 2 / f[k] ** 2) - 1) < 0.1


def test_har_skips_unusable_intervals():
    v, rv, r = _sim()
    use = np.ones(len(rv), bool)
    use[[700, 1000]] = False
    a = vf.har_forecast(rv, r, usable=use)
    rv2, r2 = rv.copy(), r.copy()
    rv2[[700, 1000]] = 1e3
    r2[[700, 1000]] = 5
    np.testing.assert_array_equal(a, vf.har_forecast(rv2, r2, usable=use))
    assert np.isfinite(a[1000])


def test_realized_var(monkeypatch):
    g = np.random.default_rng(0)
    t = np.arange(1, 3001) * 60_000
    p = 100 * np.exp(np.cumsum(g.normal(0, 1e-4, 3000)))
    b = pl.DataFrame({"close_ms": t, "bid_close": p, "ask_close": p})
    monkeypatch.setattr(vf, "_load_symbol_m1_raw", lambda *a, **k: b)
    dec = np.array([0, 1000, 2000, 2010]) * 60_000
    v = vf.realized_var("X", dec, [], 0)
    q = np.log(p[4::5])  # 5-minute closes at minutes 5, 10, ...
    assert np.isnan(v[0]) and np.isnan(v[3])  # no price before the first decision; too few prices in the last
    assert np.isnan(v[1])
    np.testing.assert_allclose(v[2], (np.diff(q[199:400]) ** 2).sum())
