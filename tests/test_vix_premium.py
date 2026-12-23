"""Causality and bookkeeping of scripts/explore_vix_premium_2007_2019.py on made-up prices."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import explore_vix_premium_2007_2019 as V  # noqa: E402


def _world(n=900, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.04, n)
    exp = (np.arange(n) // 21 + 2) * 21.0
    f1 = 20 * np.exp(rng.normal(0, 0.1, n))
    return rng, {"r": r, "exp": exp, "f1": f1}


def test_size_and_hedge_ignore_the_future():
    rng, c = _world()
    sp = rng.normal(0, 0.01, 900)
    s, w = V.sizes(c["r"]), -np.full(900, 0.2)
    h = V.hedge(w, c["r"], sp)
    r2, sp2, k = c["r"].copy(), sp.copy(), 600
    r2[k - 1:] *= 5  # these end after session k-1, so the trade of k cannot use them
    sp2[k - 1:] *= -3
    assert np.array_equal(s[:k + 1], V.sizes(r2)[:k + 1], equal_nan=True) and s[k + 1] != V.sizes(r2)[k + 1]
    assert np.allclose(h[:k - 1], V.hedge(w, r2, sp2)[:k - 1])
    ok = np.isfinite(s)
    assert np.all(s[ok] <= 0.10 / np.sqrt(252) / 0.03)


def test_model_uses_finished_targets_only():
    rng = np.random.default_rng(1)
    n, x = 3000, np.zeros(3000)
    for i in range(1, n):
        x[i] = 0.95 * x[i - 1] + rng.normal(0, 0.07)
    vix, rv = 18 * np.exp(x), 1e-4 * np.exp(2 * x + rng.normal(0, 0.3, n))
    life = 10.0 + (np.arange(n) % 21)
    a = V.vix_model(vix, rv, life)
    v2, r2 = vix.copy(), rv.copy()
    v2[700:], r2[700:] = 99.0, 1.0
    b = V.vix_model(v2, r2, life)
    assert np.isfinite(a[700]) and np.array_equal(a[:701], b[:701], equal_nan=True) and a[701] != b[701]
    ok = np.arange(n)[np.isfinite(a)]
    ok = ok[ok - 1 + life[ok].astype(int) < n]
    y = np.log(vix[ok - 1 + life[ok].astype(int)])
    assert np.corrcoef(np.log(a[ok]), y)[0, 1] > 0.3


def test_book_matches_a_hand_count():
    c = {"r": np.array([0.1, -0.05, 0.02, 0.0]), "exp": np.array([9.0, 9, 30, 30]), "f1": np.array([20.0, 22, 25, 25.5])}
    b = V.book(np.array([True, True, True, False]), c, np.full(4, 0.2), cost=0.02)
    w1 = -0.2 * 1.1  # drifted, inside the band
    assert np.allclose(b["w"], [-0.2, w1, -0.2, 0])
    w1e, f1e = w1 * 0.95, 22 * 0.95
    tc = [0.2 * 0.02 / 20, 0, abs(w1e) * 0.02 / f1e + 0.2 * 0.02 / 25, 0.2 * 1.02 * 0.02 / 25.5]
    assert np.allclose(b["tc"], tc)
    assert np.allclose(b["pnl"], [-0.02 - tc[0], w1 * -0.05, -0.2 * 0.02 - tc[2], -tc[3]])


def test_expiry_rule():
    import datetime as dt

    import fetch_vix_futures as F
    assert F.expiry(2018, 2) == dt.date(2018, 2, 14) and F.expiry(2019, 12) == dt.date(2019, 12, 18) and F.expiry(2008, 10) == dt.date(2008, 10, 22)
