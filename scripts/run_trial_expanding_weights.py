"""
Weights for sleeves that trade a few days a year: inverse volatility from the whole past (expanding, from 2017) in place of the last 120 days.

    python scripts/run_trial_expanding_weights.py [--record]

Why: PF_CORE3 and PRE_CPI have a profit or loss on 3% and 5% of the days, so their 120-day volatility moves by a factor of 3 to 4 only because a trade
falls in or out of the window. One configuration, nothing tuned; the first 120 days of 2017 use InvVol120d as it is.

Rule, committed before the run, `cfd_real`:
    EXPANDING becomes the reference weighting if the four sleeves score at least as high as with InvVol120d on 2017-2019 and on 2020-2024.
    With it in place, the pre-holiday sleeve (rejected in T00027 because InvVol120d lost) is accepted only if EXPANDING gains at least 0.05 on both periods.
The second line re-opens a rejected sleeve under a new measure, after its numbers with the other two weightings were seen: weak evidence by construction.
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

import run_trial_index_calendar_oos as R

A, E, L, ROOT = R.A, R.E, R.L, R.ROOT


def expanding(q: list[np.ndarray], start: int = 120) -> np.ndarray:
    """Weights of day t use days before t only."""
    X = np.vstack(q)
    n = np.arange(X.shape[1])
    c1, c2 = np.cumsum(X, 1) - X, np.cumsum(X**2, 1) - X**2  # sums over days before t
    out = A._inv_vol_series(q, 120)
    t = n >= start
    sd = np.sqrt((c2[:, t] - c1[:, t] ** 2 / n[t]) / (n[t] - 1))
    w = 1 / sd
    out[t] = (w / w.sum(0) * X[:, t]).sum(0)
    return out


def main(do_record: bool) -> None:
    P = L.load(R.OUT)
    rates = pl.scan_parquet(ROOT / "data/daily/treasury.parquet").filter(pl.col("available_ms") < R.CUT).sort("available_ms").collect()
    M = E.Market(P, rates)
    x = M.series(R.calendar(P, M, range(2012, 2025))["HOL"])
    z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2024.npz")
    g = z["dates"].astype("datetime64[D]")
    y = g.astype("datetime64[Y]").astype(int) + 1970
    four = [z[f"{k}__cfd_real"] for k in R.FOUR]
    new, k = np.zeros(len(g)), (M.days >= g[0]) & (M.days <= g[-1])
    np.add.at(new, np.searchsorted(g, M.days[k]), x[k])
    rng = np.random.default_rng(0)
    j = 900  # weights of day j must not see day j or later
    alt = [np.r_[q[:j], rng.normal(0, 0.01, len(q) - j)] for q in four]
    assert np.allclose(expanding(alt)[:j], expanding(four)[:j])
    # InvVol120d of T00021 starts in 2019; its window is only 120 days, so 2020-2024 is the same from any earlier start
    v = {"four|InvVol120d": A._inv_vol_series(four, 120), "four|EXPANDING": expanding(four), "five|InvVol120d": A._inv_vol_series([*four, new], 120), "five|EXPANDING": expanding([*four, new])}
    out: dict = {}
    for nm, yrs in (("2017-2019", A.DEV_EVAL_YRS), ("2020-2024", A.OOS_YRS)):
        m = np.isin(y, yrs)
        for a, s in v.items():
            o = out[f"{nm}|{a}"] = A._summarize_daily(s[m], g[m].astype(object), yrs)
            print(f"{nm} {a:16s} {o['sharpe']:+.3f} CI95 {np.round(o['ci95_b5'], 2)} without best 3 days {o['noTop3']:+.3f} by year {[round(q, 2) for q in o['sh_by_year'].values()]}")
        d = out[f"{nm}|diff_four"] = R.paired_sharpe(v["four|EXPANDING"][m], v["four|InvVol120d"][m])
        print("   EXPANDING minus InvVol120d, four sleeves:", d)
    s = lambda p, a: out[f"{p}|{a}"]["sharpe"]  # noqa: E731
    per = ("2017-2019", "2020-2024")
    adopt = all(s(p, "four|EXPANDING") >= s(p, "four|InvVol120d") for p in per)
    hol = adopt and all(s(p, "five|EXPANDING") - s(p, "four|EXPANDING") >= 0.05 for p in per)
    print("reference weighting EXPANDING:", adopt, "| pre-holiday sleeve accepted:", hol)
    if do_record:
        best = s("2020-2024", "five|EXPANDING" if hol else "four|EXPANDING") if adopt else s("2020-2024", "four|InvVol120d")
        for fam, tag in (("PORT4_EXPANDING", "four|EXPANDING"), ("PORT5_PREHOLIDAY_EXPANDING", "five|EXPANDING")):
            print("recorded", R.record(fam, {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 1, "sleeves": [*R.FOUR, *(["PREHOLIDAY"] if tag[:4] == "five" else [])], "weighting": "inverse volatility, expanding from 2017"},
                                       {"portfolio": {q: r for q, r in out.items() if tag in q or "diff" in q}, "adopted": bool(adopt), "preholiday_accepted": bool(hol), "gate_pass": bool(best > 2.0)}, seeds=list(range(20))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true")
    main(ap.parse_args().record)
