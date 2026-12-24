#!/usr/bin/env python3
"""
One score of the portfolio without the BTC sleeve on 2020-2024 (approved by Quang, 2026-12-24: he does not trade BTC).

Fixed before the run:
  - sleeves: the five of T00020 minus BTCUSD_T4_BRK_d10. Daily series are the ones T00020 saved (fixes_5sleeves_*.npz); nothing is refitted;
  - the run stops unless the same file gives back the T00020 Sharpe of all five sleeves together, for both weightings and all cost regimes;
  - weightings as in T00020: causal InvVol120d (2019 warm-up) and 2019-scaled EW. Gate, as before: `cfd_real` Sharpe > 2.0 for one of them;
  - paired difference against the five sleeves (21-day block bootstrap, 90% interval) is descriptive: BTC leaves whatever it says;
  - the four sleeves were picked after their own 2020-2024 results, so the score is an upper estimate, not a clean test.

    run_trial_no_btc_oos.py --verify-2017-2019      Dev only, nothing recorded
    run_trial_no_btc_oos.py --run-oos --record      one run, one row in research/trials.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_trial_int1_btc_fomc_oos as A  # noqa: E402
from run_trial_fixes_oos import NAMES, _paired  # noqa: E402

from goldenforest.trials import record  # noqa: E402

BTC = "BTCUSD_T4_BRK_d10"
KEEP = [n for n in NAMES if n != BTC]


def run(dev: bool, do_record: bool) -> None:
    z = np.load(ROOT / "data" / "derived" / f"fixes_5sleeves_{'2017_2019' if dev else '2017_2024'}.npz")
    grid = np.array([datetime.date.fromisoformat(d) for d in z["dates"]])
    assert grid.max() <= (A.DEV_END if dev else A.OOS_END)
    yr = np.array([d.year for d in grid])
    yrs = A.DEV_EVAL_YRS if dev else A.OOS_YRS
    w0 = yr >= (2017 if dev else 2019)
    m = np.isin(yr[w0], yrs)
    warm = yr[w0] <= 2019
    days = grid[w0][m]

    def ports(names: list[str], reg: str) -> dict[str, np.ndarray]:
        s = [z[f"{k}__{reg}"][w0] for k in names]
        return {"InvVol120d": A._inv_vol_series(s, 120)[m], "EW": A._ew_2019_scaled(s, warm)[m]}

    five = {reg: ports(NAMES, reg) for reg in A.REGIMES}
    if not dev:
        rows = [json.loads(x) for x in (ROOT / "research/trials.jsonl").read_text(encoding="utf-8").splitlines()]
        if any(r["family"] == "PORT4_NO_BTC" for r in rows):
            sys.exit("already scored")
        ref = next(r for r in rows if r["id"] == "T00020")["folds"]["portfolio"]
        for reg in A.REGIMES:
            for nm, v in five[reg].items():
                if abs(A._sharpe(v) - ref[f"{nm}_{reg}"]["sharpe"]) > 1e-6:
                    sys.exit(f"T00020 not reproduced: {nm} {reg}")
        print("T00020 reproduced")

    port: dict = {}
    for reg in A.REGIMES:
        for nm, v in ports(KEEP, reg).items():
            r = port[f"{nm}_{reg}"] = A._summarize_daily(v, days, yrs)
            r["block_sign_p"] = A._block_shuffle_p([z[f"{k}__{reg}"][w0][m] for k in KEEP], float(r["sharpe"]))["p_emp"]
            r["minus_five_sleeves"] = _paired(v, five[reg][nm])
            print(f"  4 sleeves {nm:10s} {reg:8s} {r['sharpe']:+.3f} (five {A._sharpe(five[reg][nm]):+.3f}, diff CI90 {np.round(r['minus_five_sleeves']['ci90'], 2)}) "
                  f"CI95 {np.round(r['ci95_b5'], 2)} noTop3 {r['noTop3']:+.3f} maxDD {r['max_dd']:.3f} by year {[round(x, 2) for x in r['sh_by_year'].values()]}")
    gate = bool(max(port["InvVol120d_cfd_real"]["sharpe"], port["EW_cfd_real"]["sharpe"]) > 2.0)
    print("  gate > 2.0:", gate)
    if do_record:
        folds = {"portfolio": port, "by_sleeve": {k: {reg: A._summarize_daily(z[f"{k}__{reg}"][w0][m], days, yrs) for reg in A.REGIMES} for k in KEEP},
                 "corr_real": A._corr_matrix(KEEP, [z[f"{k}__cfd_real"][w0][m] for k in KEEP]), "gate_pass": gate}
        t = record("PORT4_NO_BTC", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 1, "candidate": "FX2+GOTOBI+PF_CORE3+PRE_CPI", "sleeves": KEEP,
                                    "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW"},
                   folds, seeds=list(range(20)), note="T00020 without the BTC sleeve, which Quang does not trade; same daily series. Sleeves were chosen after their own OOS results.")
        print("recorded", t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-2017-2019", action="store_true")
    ap.add_argument("--run-oos", action="store_true")
    ap.add_argument("--record", action="store_true")
    x = ap.parse_args()
    if x.verify_2017_2019 == x.run_oos or (x.run_oos and not x.record):
        ap.error("pass --verify-2017-2019, or --run-oos --record (an OOS score is always recorded)")
    run(x.verify_2017_2019, x.record and x.run_oos)
