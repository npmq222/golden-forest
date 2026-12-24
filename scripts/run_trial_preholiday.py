"""
The pre-holiday trade as a sleeve: the one tradable finalist of the hunt after 2020-2024 (T00026). US indices, long only, one third each.
Buy 15:55 New York two weekdays before a US market holiday, sell 15:55 on the eve. Risk unit, spread floor and financing (`cfd_real`) as in the index calendar sleeve.

    python scripts/run_trial_preholiday.py [--record]

Rule, committed before the run. Accepted only if ALL hold:
    1. Sharpe above the 90% point of 2000 random calendars (same trades on random days), on 2012-2019 and on 2020-2024;
    2. the four sleeves of T00021 gain at least 0.05 (mean of InvVol120d and EW Sharpe), on 2017-2019 and on 2020-2024.
Known before this run, so this is no clean test: the effect earned Sharpe +0.69, +0.84, +0.66 in 2012-2016, 2017-2019, 2020-2024 inside the rejected calendar sleeve
(T00022), whose note said no effect would be kept on its own. Quang opened 2020-2024 for free use on 2026-12-24. Only the holdout can confirm it.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import polars as pl

import run_trial_index_calendar_oos as R

A, E, L, ROOT = R.A, R.E, R.L, R.ROOT


def main(do_record: bool) -> None:
    P = L.load(R.OUT)
    rates = pl.scan_parquet(ROOT / "data/daily/treasury.parquet").filter(pl.col("available_ms") < R.CUT).sort("available_ms").collect()
    M = E.Market(P, rates)
    cal = {"HOL": R.calendar(P, M, range(2012, 2025))["HOL"]}
    x = M.series(cal["HOL"])
    yr = M.days.astype("datetime64[Y]").astype(int) + 1970
    out: dict = {"sleeve": {}, "portfolio": {}}
    for nm, lo, hi in (("2012-2019", 2012, 2019), ("2020-2024", 2020, 2024)):
        w = (yr >= lo) & (yr <= hi)
        d, h, v = cal["HOL"][0]
        k = (yr[d] >= lo) & (yr[d] <= hi)
        rng = np.random.default_rng(0)
        ok = np.flatnonzero(w & np.isfinite(M.path[1]["cfd_real"]).all((1, 2)))
        null = np.array([E.sharpe(M.series([(rng.choice(ok, k.sum(), replace=False), 1, v[k])])[w]) for _ in range(2000)])
        s = E.sharpe(x[w])
        bp = M.path[1]["bp"][d[k]].mean(1)
        o = out["sleeve"][nm] = {"sharpe": s, "random_q90": float(np.quantile(null, 0.9)), "p_random": R.p_right(s, null), "entries": int(k.sum()), "with_quotes": int(np.isfinite(bp).sum()), "mean_bp": float(np.nanmean(bp)),
                                 "win": float(np.mean(bp[np.isfinite(bp)] > 0)), "any_day_bp": float(np.nanmean(M.path[1]["bp"][w])), "no_top3": float(A._no_top3_sharpe(x[w])),
                                 "by_year": {int(y): round(E.sharpe(x[yr == y]), 2) for y in range(lo, hi + 1)}}
        print(nm, json.dumps({a: round(b, 3) if isinstance(b, float) else b for a, b in o.items()}))
    ref = {q["id"]: q for q in map(json.loads, (ROOT / "research/trials.jsonl").read_text(encoding="utf-8").splitlines())}["T00021"]["folds"]["portfolio"]
    for nm, f, y0, yrs in (("2017-2019", "2017_2019", 2017, A.DEV_EVAL_YRS), ("2020-2024", "2017_2024", 2019, A.OOS_YRS)):
        z = np.load(ROOT / f"data/derived/fixes_5sleeves_{f}.npz")
        g = z["dates"].astype("datetime64[D]")
        gy = g.astype("datetime64[Y]").astype(int) + 1970
        w0 = gy >= y0
        g0, m, warm = g[w0], np.isin(gy[w0], yrs), gy[w0] <= 2019
        four = [z[f"{k}__cfd_real"][w0] for k in R.FOUR]
        new, k = np.zeros(len(g0)), (M.days >= g0[0]) & (M.days <= g0[-1])
        np.add.at(new, np.searchsorted(g0, M.days[k]), x[k])
        gains = []
        for w, fn in (("InvVol120d", lambda q: A._inv_vol_series(q, 120)), ("EW", lambda q: A._ew_2019_scaled(q, warm))):  # noqa: B023
            old, five = fn(four)[m], fn([*four, new])[m]
            if y0 == 2019 and abs(E.sharpe(old) - ref[f"{w}_cfd_real"]["sharpe"]) > 1e-6:
                sys.exit("T00021 not reproduced")
            o = out["portfolio"][f"{nm}|{w}"] = A._summarize_daily(five, g0[m].astype(object), yrs) | {"minus_four_sleeves": R.paired_sharpe(five, old), "four_sharpe": E.sharpe(old)}
            gains.append(E.sharpe(five) - E.sharpe(old))
            print(f"{nm} {w:10s} five {E.sharpe(five):+.3f} four {E.sharpe(old):+.3f} CI95 {np.round(o['ci95_b5'], 2)} by year {[round(q, 2) for q in o['sh_by_year'].values()]}")
        out["portfolio"][f"{nm}|gain"] = float(np.mean(gains))
        print(f"{nm} mean gain {np.mean(gains):+.3f}; correlations {np.round([np.corrcoef(new[m], q[m])[0, 1] for q in four], 2)}")
    ok = all(o["sharpe"] > o["random_q90"] for o in out["sleeve"].values()) and all(out["portfolio"][f"{p}|gain"] >= 0.05 for p in ("2017-2019", "2020-2024"))
    print("ACCEPTED" if ok else "REJECTED")
    if do_record:
        best = max(out["portfolio"][f"2020-2024|{w}"]["sharpe"] for w in ("InvVol120d", "EW"))
        print("recorded", R.record("PREHOLIDAY", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 1, "candidate": "FX2+GOTOBI+PF_CORE3+PRE_CPI+PREHOLIDAY", "sleeves": [*R.FOUR, "PREHOLIDAY"]},
                                   out | {"accepted": bool(ok), "gate_pass": bool(best > 2.0)}, seeds=[0], note="Part of T00022 on its own; its 2020-2024 result was known before this run."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true")
    main(ap.parse_args().record)
