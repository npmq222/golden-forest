import datetime

import numpy as np
import polars as pl
import pytest

from goldenforest.calendar import ny_ms
from goldenforest.factors import _z_ret, attach_composite_factors


def _make_cache(ts, mid_open, mid_close, sig, ny_d, guard=False):
    lmid = np.log(mid_close)
    lmopen = np.log(mid_open)
    if guard:
        r1 = np.diff(lmid, prepend=lmid[0])
        jcs = np.cumsum((np.abs(r1) > 0.15).astype(np.int32))
    else:
        jcs = np.zeros(len(ts), dtype=np.int32)
    return {
        "ts": np.asarray(ts, np.int64),
        "cms": np.asarray(ts, np.int64) + 60_000,
        "lmid": lmid,
        "lmopen": lmopen,
        "sig": np.asarray(sig, np.float64),
        "ny_d": np.asarray(ny_d, np.int32),
        "jump_cs": jcs,
        "guard": guard,
    }


def test_rth_open_anchor_ignores_overnight_split():
    # Yesterday close = 400 (pre-split), today 09:30 open = 100 (4:1 split overnight), 09:34 close = 101 (+1%)
    d_prev = datetime.date(2021, 7, 19)
    d_cur = datetime.date(2021, 7, 20)
    ts = [
        ny_ms(d_prev, 15, 59),
        ny_ms(d_cur, 9, 30),
        ny_ms(d_cur, 9, 31),
        ny_ms(d_cur, 9, 32),
        ny_ms(d_cur, 9, 33),
        ny_ms(d_cur, 9, 34),
    ]
    mid_open = np.array([400.0, 100.0, 100.2, 100.4, 100.6, 100.8])
    mid_close = np.array([400.0, 100.2, 100.4, 100.6, 100.8, 101.0])
    sig = np.full(6, 0.002)
    ny_d = np.array([d_prev.toordinal() - 719163] + [d_cur.toordinal() - 719163] * 5, np.int32)
    cache = _make_cache(ts, mid_open, mid_close, sig, ny_d, guard=True)

    T = np.array([ny_ms(d_cur, 9, 30)], np.int64)
    dec = np.array([ny_ms(d_cur, 9, 35)], np.int64)
    z = _z_ret(cache, dec, T, w_min=5, max_lag_ms=300_000, rth_same_day=True, anchor_open_on_rth=True)
    # Must equal log(101/100) / 0.002 ~ +4.975 (NOT masked by overnight split, NOT -log(4)!)
    assert np.isfinite(z[0])
    assert np.isclose(z[0], min(np.log(101.0 / 100.0) / 0.002, 5.0), atol=1e-6)


def test_intraday_split_jump_is_masked():
    d_cur = datetime.date(2021, 7, 20)
    ts = [ny_ms(d_cur, 10, m) for m in range(6)]
    mid = np.array([400.0, 400.0, 100.0, 100.1, 100.2, 100.3])  # 4:1 jump inside window
    sig = np.full(6, 0.002)
    ny_d = np.full(6, d_cur.toordinal() - 719163, np.int32)
    cache = _make_cache(ts, mid, mid, sig, ny_d, guard=True)

    z = _z_ret(
        cache,
        np.array([ny_ms(d_cur, 10, 6)], np.int64),
        np.array([ny_ms(d_cur, 10, 1)], np.int64),
        w_min=5,
        max_lag_ms=300_000,
        rth_same_day=True,
    )
    assert np.isnan(z[0])


def test_factors_holdout_refused():
    ev = pl.DataFrame({"T": [1], "dec_ms": [2]})
    with pytest.raises(PermissionError):
        attach_composite_factors(ev, datetime.date(2024, 12, 1), datetime.date(2025, 1, 2))
