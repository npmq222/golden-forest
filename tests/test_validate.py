import json

import numpy as np
import pytest

from goldenforest import validate as V


def test_p_right():
    assert V.p_right(3.0, np.arange(4.0)) == pytest.approx(2 / 5)
    assert V.p_right(9.0, np.zeros(99)) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        V.p_right(1.0, np.array([0.0, np.nan]))


def test_shift_labels_moves_whole_days():
    day = np.repeat(np.arange(400), 3)
    y = day * 10.0 + np.tile([0, 1, 2], 400)
    s = V.shift_labels(y, day, np.random.default_rng(0))
    assert sorted(s) == sorted(y)
    assert (s.reshape(400, 3) % 10 == [0, 1, 2]).all()
    k = (day[0] - s[0] // 10) % 400
    assert 120 <= k <= 280
    with pytest.raises(ValueError):
        V.shift_labels(y[1:], day[1:], np.random.default_rng(0))
    with pytest.raises(ValueError):
        V.shift_labels(y[::-1], day[::-1], np.random.default_rng(0))


def test_fake_events_keep_coincidence_and_stay_on_the_grid():
    month = np.arange(300) // 21
    idx = {"a": np.arange(2, 300, 21), "b": np.arange(2, 300, 42)}
    f = V.fake_events(idx, month, [-10, -5, 5, 10], np.random.default_rng(1))
    assert set(f["b"]) <= set(f["a"])  # types that share a day still share it
    assert all(((f["a"][:, None] - idx["a"]) % 5 == 2 - 2).any(1))
    assert not set(f["a"]) & set(idx["a"])
    assert min(map(min, f.values())) >= 0 and max(map(max, f.values())) < 300


def test_plant_is_exact():
    r = np.random.default_rng(0)
    y, s = r.normal(1, 3, 500), r.normal(size=500)
    z = V.plant(y, s, 0.1)
    assert z.std() == pytest.approx(y.std()) and z.mean() == pytest.approx(y.mean())
    e = s - s.mean() - (y - y.mean()) * np.polyfit(y, s, 1)[0]
    assert np.corrcoef(z, e)[0, 1] == pytest.approx(0.1)


def test_paired_sharpe():
    r = np.random.default_rng(0)
    c = r.normal(0, 1, 1500)
    a, b = c + r.normal(0.1, 0.3, 1500), c
    d = V.paired_sharpe(a, b, n_boot=500)
    assert d["lo"] > 0 and d["lo"] < d["diff"] < d["hi"]
    z = V.paired_sharpe(b, b, n_boot=50)
    assert (z["diff"], z["lo"], z["hi"]) == (0, 0, 0)
    with pytest.raises(ValueError):
        V.paired_sharpe(a, b[1:])


def test_seed_groups_and_ledger(tmp_path):
    p = np.arange(20.0)[:, None] * np.ones((20, 4))
    g = V.seed_groups(p, lambda v: v.mean())
    assert g == {"all": 9.5, "groups": [2.0, 7.0, 12.0, 17.0], "min": 2.0, "max": 17.0}
    f = tmp_path / "l.jsonl"
    V.log_dev("x", "s.py", 3, "2011-2019", "đóng", log=f)
    V.log_dev("y", "s.py", 1, "2011-2019", "ok", log=f)
    r = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    assert [x["family"] for x in r] == ["x", "y"] and r[0]["n_configs"] == 3 and len(r[0]["commit"]) == 40
