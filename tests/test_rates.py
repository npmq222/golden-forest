import datetime

import numpy as np
import pytest

from goldenforest.continuous_sim import commission_1way, financing_rate_daily, simulate_continuous_asset, simulate_continuous_reference
from goldenforest.daily_panel import _comm_per_m, _swap_cost_frac
from goldenforest.rates import foreign_rate_pct

D = datetime.date


def test_rate_changes_on_the_effective_date():
    assert foreign_rate_pct("EURUSD", D(2022, 9, 13)) == 0.0
    assert foreign_rate_pct("EURUSD", D(2022, 9, 14)) == 0.75
    assert foreign_rate_pct("EURUSD", D(2024, 1, 2)) == 4.0
    assert foreign_rate_pct("USDJPY", D(2019, 6, 3)) == -0.10
    assert foreign_rate_pct("AUDUSD", D(2019, 6, 3)) == 0.0  # no table
    with pytest.raises(ValueError):
        foreign_rate_pct("EURUSD", D(2009, 12, 31))


@pytest.mark.parametrize("sym", ["EURUSD", "USDJPY"])
def test_swap_is_the_rate_differential_less_markup(sym):
    us, rf, n = 5.3, 4.0, 3
    lo, sh = (_swap_cost_frac(sym, s, n, us, 1.0, rf) for s in (1, -1))
    long_usd, short_usd = (sh, lo) if sym == "EURUSD" else (lo, sh)
    assert long_usd == pytest.approx(-n * (0.053 - 0.040 - 0.015) / 360)
    assert short_usd == pytest.approx(n * (0.053 - 0.040 + 0.015) / 360)
    assert lo + sh == pytest.approx(2 * n * 0.015 / 360)  # the two sides together always pay the markup twice
    assert financing_rate_daily(sym, 1, us, "cfd_real", rf) == pytest.approx(lo / n)
    assert _swap_cost_frac(sym, 1, n, us) == _swap_cost_frac(sym, 1, n, us, 1.0, 0.0)


def test_metals_and_crypto_do_not_pay_the_fx_rates():
    assert [_comm_per_m(s) for s in ("EURUSD", "GBPJPY", "XAUUSD", "XAGUSD", "BTCUSD", "USA500IDXUSD")] == [25.0, 25.0, 37.5, 37.5, 37.5, 37.5]
    assert commission_1way("XAUUSD") == pytest.approx(37.5e-6)
    assert financing_rate_daily("XAUUSD", 1, 2.0, "cfd_mkp") == pytest.approx(0.025 / 360)
    assert financing_rate_daily("EURUSD", 1, 2.0, "cfd_mkp") == pytest.approx(0.015 / 360)


def test_both_simulators_use_the_foreign_rate():
    n = 40
    rng = np.random.default_rng(0)
    a = (np.where(np.arange(n) % 7 < 4, 1.0, -1.0), np.full(n, 0.005), 1.1 * np.cumprod(1 + rng.normal(0, 0.004, n)), np.full(n, 5e-6), np.full(n, 5e-6),
         np.ones(n, bool), np.ones(n), np.full(n, 5.0), "EURUSD")
    rf = np.linspace(0, 4, n)
    f, s = simulate_continuous_asset(*a, r_foreign=rf), simulate_continuous_reference(*a, r_foreign=rf)
    np.testing.assert_allclose(f["pnl_cfd_real"], s["pnl_cfd_real"], atol=1e-15)
    assert not np.allclose(f["pnl_cfd_real"], simulate_continuous_asset(*a)["pnl_cfd_real"])
