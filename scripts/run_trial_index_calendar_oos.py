#!/usr/bin/env python3
"""
One score of the index calendar sleeve on 2020-2024, alone and as fifth sleeve of the portfolio (approved by Quang, 2026-12-24).

The sleeve is the one of explore_index_calendar_sleeve_2012_2019.py: same effects, sizes, costs (spread floor from 2015-2019). Only the panel is longer.
A US market holiday is a scheduled NYSE holiday, so Juneteenth counts from 2022; one-off closures do not count, they are not known two days ahead.

Fixed before the run. The sleeve is accepted only if BOTH hold on 2020-2024, `cfd_real`:
    1. Sharpe above the 90% point of 2000 random calendars (same trades, sizes and holding times on random days of 2020-2024);
    2. the four sleeves of T00021 gain at least 0.05 (mean of InvVol120d and 2019-scaled EW Sharpe).
Otherwise the direction is closed: no change of the rules and no second score. Portfolio gate, as before: `cfd_real` Sharpe > 2.0 for one weighting.
The run stops unless the longer panel equals the Dev panel up to 2019, the Dev trades and Sharpe come back, and T00021 is reproduced.

    run_trial_index_calendar_oos.py --panel              build the panel, prints coverage only
    run_trial_index_calendar_oos.py --verify             Dev part only (2017-2019), nothing recorded
    run_trial_index_calendar_oos.py --run-oos --record   one run, two rows in research/trials.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_feature_lab as B  # noqa: E402
import explore_index_calendar_sleeve_2012_2019 as E  # noqa: E402

from goldenforest import feature_lab as L  # noqa: E402
from goldenforest.trials import record  # noqa: E402
from goldenforest.validate import paired_sharpe, p_right  # noqa: E402

A = E.A
OUT = ROOT / "data" / "derived" / "index_calendar_2011_2024"
CUT = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)  # the holdout starts here
FOUR = ("FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "PRE_CPI_XAUUSD")


def _long() -> None:
    B.OUT, B.CUT, B.END, B.YEARS = OUT, CUT, dt.date(2024, 12, 29), range(2011, 2025)


def _one(sym: str) -> str:
    _long()
    B.one(sym)
    return sym


def panel() -> None:
    _long()
    OUT.mkdir(parents=True, exist_ok=True)
    g = B.grid()
    assert g["t"].max() < CUT
    np.savez(OUT / "grid.npz", **g)
    (OUT / "symbols.json").write_text(json.dumps(E.US))
    with ProcessPoolExecutor(3) as ex:
        print(list(ex.map(_one, E.US)))
    for f in L.FIELDS:
        np.save(OUT / f"{f}.npy", np.column_stack([np.load(OUT / f"_{s}.npz")[f] for s in E.US]))
    P, D = L.load(OUT), L.load(E.LAB)
    n = len(D.t) - 2  # the last bar of 2019 has no later quote in the Dev panel
    assert np.array_equal(P.t[:n], D.t[:n])
    for f in L.FIELDS:
        assert np.array_equal(P.f[f][:n], D.f[f][:n][:, [D.s(s) for s in E.US]], equal_nan=True), f
    k = (P.minute == 955) & ((P.date.astype(int) + 3) % 7 < 5)
    y = P.date[k].astype("datetime64[Y]").astype(int) + 1970
    print("panel equals the Dev panel to 2019; 15:55 quotes by year", {int(q): np.isfinite(P.f["bid1"][k][y == q]).sum(0).tolist() for q in np.unique(y)})


def holidays() -> np.ndarray:
    h = {d for d in E.IXF.us_holidays(2010, 2025)}
    for y in range(2022, 2026):
        d = np.datetime64(f"{y}-06-19")
        wd = (d.astype(int) + 3) % 7
        h.add(d - 1 if wd == 5 else d + 1 if wd == 6 else d)
    return np.array(sorted(h))


def calendar(P: L.Panel, M: E.Market, years: range) -> dict[str, list]:
    n, wd = len(M.days), (M.days.astype(int) + 3) % 7
    keep = (M.days >= E.FIRST) & (M.days < np.datetime64(f"{years[-1] + 1}-01-01")) & (np.arange(n) < n - 1)
    w = np.zeros((n, len(E.US)))
    for a, s in enumerate(E.US):
        c = E.IXF.ffill(P.mid(s), 3)[M.rows]
        x = np.maximum(-np.log(c / E.IXF.lag(E.IXF.ffill(c, 4), 1)) / M.sig[:, a], 0)
        w[:, a] = np.where(wd == 0, np.minimum(np.nan_to_num(x), 2.0), 0)
    d = np.flatnonzero((w > 0).any(1) & keep)
    e = np.flatnonzero(np.isin(np.busday_offset(M.days, 2), holidays()) & keep)
    return {"TUE": [(d, 1, w[d])], "HOL": [(e, 1, np.ones((len(e), len(E.US))))], "OPX": E.expiry_weeks(M, years)}


def run(oos: bool, do_record: bool) -> None:
    P = L.load(OUT)
    if not oos:
        P = P.upto(int(np.searchsorted(P.t, B.CUT)))
    rates = pl.scan_parquet(ROOT / "data/daily/treasury.parquet").filter(pl.col("available_ms") < CUT).sort("available_ms").collect()
    M = E.Market(P, rates)
    cal = calendar(P, M, range(2012, 2025 if oos else 2020))
    allt = lambda c: [t for x in c.values() for t in x]  # noqa: E731

    D = L.load(E.LAB)
    MD = E.Market(D)
    CD = E.calendar(D, MD)
    early = M.days < np.datetime64("2019-12-30")  # the last two days of 2019 have no exit quote or a later one
    a, b = (m.series(allt(c)) for m, c in ((M, cal), (MD, CD)))
    n = int(early.sum())
    np.testing.assert_allclose(a[:n], b[:n], rtol=1e-6, atol=1e-12)
    print("Dev series reproduced:", f"Sharpe 2012-2019 {E.sharpe(b[MD.days >= E.FIRST]):+.3f}")

    y0, yrs = (2020, A.OOS_YRS) if oos else (2017, A.DEV_EVAL_YRS)
    first = np.datetime64(f"{y0}-01-01")
    w = M.days >= first
    days = M.days[w]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    now = {k: [(d[M.days[d] >= first], h, v[M.days[d] >= first]) for d, h, v in t] for k, t in cal.items()}
    S = {reg: M.series(allt(cal), reg) for reg in ("cfd_real", "fut_0x")}
    x = S["cfd_real"][w]
    rng = np.random.default_rng(0)
    null = np.array([E.sharpe(M.series(allt(E.shuffled(M, now, rng, first)))[w]) for _ in range(2000)])
    s, q90 = E.sharpe(x), float(np.quantile(null, 0.9))
    mk = np.nan_to_num(np.r_[np.nan, M.mid[1:, 0] / M.mid[:-1, 0] - 1])[w]
    beta = np.cov(x, mk)[0, 1] / mk.var(ddof=1)
    sl = {reg: A._summarize_daily(v[w], days.astype(object), yrs) for reg, v in S.items()}
    sl |= {"random_mean": float(null.mean()), "random_q90": q90, "p_random": p_right(s, null), "sharpe_after_beta": E.sharpe(x - beta * mk), "corr_sp500": float(np.corrcoef(x, mk)[0, 1])}
    r = sl["cfd_real"]
    print(f"{'OOS 2020-2024' if oos else 'DEV 2017-2019'} sleeve: Sharpe {s:+.3f} (no financing {sl['fut_0x']['sharpe']:+.3f}) CI95 {np.round(r['ci95_b5'], 2)}, random mean {null.mean():+.3f}, 90% {q90:+.3f}, p {sl['p_random']:.4f}, "
          f"without best 3 days {r['noTop3']:+.3f}, max drawdown {r['max_dd']:.3f}, by year {[round(q, 2) for q in r['sh_by_year'].values()]}")
    print(f"  S&P 500 correlation {sl['corr_sp500']:+.2f}, Sharpe after beta {sl['sharpe_after_beta']:+.3f}")
    sl["effects"] = {}
    for k, t in now.items():
        bp = np.concatenate([M.path[h]["bp"][d][v > 0] for d, h, v in t])
        o = sl["effects"][k] = {"sharpe": E.sharpe(M.series(t)[w]), "bp": float(np.nanmean(bp)), "entries": int(sum(len(d) for d, _, _ in t)), "any_day_bp": float(np.nanmean(M.path[t[-1][1] if k != "OPX" else 5]["bp"][w]))}
        print(f"  {k}: {o['entries']} entries, Sharpe {o['sharpe']:+.2f}, mean net {o['bp']:+.1f} bp, any day {o['any_day_bp']:+.1f}")

    z = np.load(ROOT / f"data/derived/fixes_5sleeves_{'2017_2024' if oos else '2017_2019'}.npz")
    g = z["dates"].astype("datetime64[D]")
    gy = g.astype("datetime64[Y]").astype(int) + 1970
    w0 = gy >= (2019 if oos else 2017)
    g0, m = g[w0], np.isin(gy[w0], yrs)
    warm = gy[w0] <= 2019
    trials = {q["id"]: q for q in map(json.loads, (ROOT / "research/trials.jsonl").read_text(encoding="utf-8").splitlines())}
    if oos and any(q["family"] == "INDEX_CALENDAR" for q in trials.values()):
        sys.exit("already scored")
    port, gains, cor = {}, {}, None
    for reg in ("cfd_real", "fut_0x"):
        four = [z[f"{k}__{reg}"][w0] for k in FOUR]
        new, k = np.zeros(len(g0)), (M.days >= g0[0]) & (M.days <= g0[-1])
        np.add.at(new, np.searchsorted(g0, M.days[k]), S[reg][k])
        five = [*four, new]
        for nm, f in (("InvVol120d", lambda q: A._inv_vol_series(q, 120)), ("EW", lambda q: A._ew_2019_scaled(q, warm))):
            old, v = f(four)[m], f(five)[m]
            if oos and abs(E.sharpe(old) - trials["T00021"]["folds"]["portfolio"][f"{nm}_{reg}"]["sharpe"]) > 1e-6:
                sys.exit("T00021 not reproduced")
            o = port[f"{nm}_{reg}"] = A._summarize_daily(v, g0[m].astype(object), yrs)
            o["minus_four_sleeves"] = paired_sharpe(v, old)
            gains[f"{nm}_{reg}"] = E.sharpe(v) - E.sharpe(old)
            print(f"  five sleeves {nm:10s} {reg:8s} {o['sharpe']:+.3f} (four {E.sharpe(old):+.3f}) CI95 {np.round(o['ci95_b5'], 2)} without best 3 days {o['noTop3']:+.3f} by year {[round(q, 2) for q in o['sh_by_year'].values()]}")
        if reg == "cfd_real":
            cor = A._corr_matrix([*FOUR, "INDEX_CALENDAR"], [q[m] for q in five])
    gain = float(np.mean([gains["InvVol120d_cfd_real"], gains["EW_cfd_real"]]))
    ok = bool(s > q90 and gain >= 0.05)
    gate = bool(max(port["InvVol120d_cfd_real"]["sharpe"], port["EW_cfd_real"]["sharpe"]) > 2.0)
    print("  correlations with the four", np.round(cor["matrix"][-1][:4], 2))
    print(f"mean gain {gain:+.3f} | above random: {s > q90} | sleeve {'ACCEPTED' if ok else 'REJECTED'} | portfolio gate > 2.0: {gate}")
    if do_record:
        cfg = {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 1}
        one = record("INDEX_CALENDAR", cfg | {"candidate": "TUE+HOL+OPX, US indices, long only", "random_calendars": 2000}, sl | {"accepted": ok, "gate_pass": bool(s > 2.0)},
                     note="Three calendar effects chosen on data up to 2019; first score on 2020-2024.")
        two = record("PORT5_CALENDAR", cfg | {"candidate": "FX2+GOTOBI+PF_CORE3+PRE_CPI+INDEX_CALENDAR", "sleeves": [*FOUR, "INDEX_CALENDAR"], "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW"},
                     {"portfolio": port, "corr_real": cor, "mean_gain": gain, "accepted": ok, "gate_pass": gate}, seeds=list(range(20)), note="T00021 plus the index calendar sleeve.")
        print("recorded", one, two)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for q in ("--panel", "--verify", "--run-oos", "--record"):
        ap.add_argument(q, action="store_true")
    x = ap.parse_args()
    if x.panel + x.verify + x.run_oos != 1 or x.run_oos != x.record:
        ap.error("pass --panel, --verify, or --run-oos --record (an OOS score is always recorded)")
    panel() if x.panel else run(x.run_oos, x.record)
