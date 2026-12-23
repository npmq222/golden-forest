"""feature_lab on a made-up panel: finds a planted effect, not noise; exits, costs and look-ahead are right."""

import sys
from pathlib import Path

import numpy as np
import pytest

from goldenforest import feature_lab as L

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_feature_lab as B  # noqa: E402


@pytest.fixture(scope="module")
def panel():
    g = B.grid()
    n = int(np.searchsorted(g["date"], np.datetime64("2014-01-01")))
    g = {k: v[:n] for k, v in g.items()}
    rng = np.random.default_rng(0)
    r = rng.normal(0, 4e-4, (n, 2))
    at = np.flatnonzero((g["minute"] == 600))
    sg = rng.normal(size=len(at))
    for k in range(1, 13):
        r[at + k, 0] += 1.5e-4 * sg  # EURUSD follows sg for an hour after 10:00
    m = np.exp(np.cumsum(r, 0)).astype(np.float64)
    f = {k: m.astype(np.float32) for k in ("hi", "lo", "rv")} | {"bid": m * (1 - 1e-4), "ask": m * (1 + 1e-4)}
    f |= {"bid1": f["bid"], "ask1": f["ask"], "sig": np.full((n, 2), 4e-4 * np.sqrt(288))}
    return L.Panel(g["t"], g["week"], g["slot"], g["date"], g["minute"], ["EURUSD", "XAUUSD"], f), at, sg


def test_grid_is_new_york_time():
    g = B.grid()
    for d, hh, utc in (("2014-01-15", 600, "2014-01-15T15:00"), ("2014-07-15", 600, "2014-07-15T14:00"), ("2014-03-09", 1200, "2014-03-10T00:00")):
        k = np.flatnonzero((g["date"] == np.datetime64(d)) & (g["minute"] == hh))
        assert len(k) == 1 and np.datetime64(int(g["t"][k[0]]), "ms") == np.datetime64(utc)
    wd = (g["date"].astype("datetime64[D]").astype(int) + 3) % 7
    assert np.array_equal(np.unique(g["slot"][(wd == 2) & (g["minute"] == 600)]), [2 * 288 + (600 + 420) // 5 - 1])


def test_finds_the_planted_effect_only(panel):
    P, at, sg = panel
    a = L.evaluate(P, at, np.zeros(len(at), int), sg, 60, "2012-01-01", "2013-12-31")
    b = L.evaluate(P, at, np.ones(len(at), int), sg, 60, "2012-01-01", "2013-12-31")
    assert a["ic"] > 0.5 and a["p"] < 0.02 and abs(b["ic"]) < 0.15 and b["p"] > 0.02
    assert abs(a["null_mean"]) < 0.02 and a["gross"] - a["net"] == pytest.approx(2.0 + 0.5, abs=0.02)
    assert a["strong_gross"] > a["gross"]


def test_exits(panel):
    P, at, _ = panel
    j, nights = L.exit_rows(P, at, "2d")
    ok = j >= 0
    assert np.all(P.minute[j[ok]] == 600)
    gap = (P.date[j[ok]] - P.date[at[ok]]).astype(int)
    assert set(gap) == {2, 4} and np.array_equal(nights[ok], gap)
    j, _ = L.exit_rows(P, at, "close")
    assert np.all(P.minute[j] == 955) and np.all(P.date[j] == P.date[at])
    late = np.flatnonzero(P.minute == 16 * 60 + 30)
    assert np.all(L.exit_rows(P, late, 60)[0] == -1) and np.all(L.exit_rows(P, at, 60)[0] == at + 12)


def test_causal_check(panel):
    P, at, _ = panel
    def good(Q):
        i = np.flatnonzero(Q.minute == 600)
        i = i[i >= 12]
        m = Q.mid("EURUSD")
        return {"mom": (i, np.zeros(len(i), int), m[i] / m[i - 12] - 1, 60)}

    def bad(Q):
        i, s, v, h = good(Q)["mom"]
        return {"mom": (i, s, v - v.mean(), h)}

    L.check_causal(P, good)
    with pytest.raises(AssertionError):
        L.check_causal(P, bad)


def test_confirmation_verdicts():
    import confirm_features_2017_2019 as C
    y = {2017: 0.1, 2018: 0.1, 2019: -0.1}
    r = C.verdicts([{"ic": 0.1, "p": 0.004, "years": y}, {"ic": 0.05, "p": 0.09, "years": y}, {"ic": 0.05, "p": 0.09, "years": {2017: 0.2, 2018: -0.1, 2019: -0.1}},
                    {"ic": -0.1, "p": 0.99, "years": y}, {"n": 3}])
    assert [x["pass"] for x in r] == [True, True, False, False, False] and [x["strong"] for x in r] == [True, True, False, False, False]
