#!/usr/bin/env python3
"""
One corrected re-score of FX2_MLP_SW_k0.50 and of the five surviving sleeves on 2020-2024 (approved by Quang, 2026-12-23).

What changed against T00011-T00018 (corrections only, no trading parameter was touched):
  1. swap: EUR and JPY policy rates in the FX2 score, in FX2 `cfd_real` and in the EURUSD leg of PF_CORE3 (the old model used 0);
  2. gold: commission 37.5 instead of 25 USD per million per side, `cfd_mkp` markup 2.5% instead of 1.5% (PF_CORE3, PRE_CPI);
  3. FX2: no trade held over more than 6 nights (the 22 Dec - 2 Jan break);
  4. FX2: 20 MLP seeds (0-19) instead of 5, to cut seed noise.

Fixed before the run:
  - trial A, FX2 against the carry rule: same rows, ranks and swap with the ML score set to zero. FX2 is still called an ML sleeve only if
    the 90% interval of Sharpe(FX2) - Sharpe(carry), `cfd_real`, 21-day paired block bootstrap, lies above zero;
  - trial B, the five sleeves with the two weightings used so far (InvVol120d and 2019-scaled EW). Gate: `cfd_real` Sharpe > 2.0.
  - The other lines (four disjoint groups of 5 seeds, single sleeves) are descriptive.

    run_trial_fixes_oos.py --verify-2015-2019            Dev only, nothing recorded
    run_trial_fixes_oos.py --run-oos --record            one run, two rows in research/trials.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_trial_int1_btc_fomc_oos as A  # noqa: E402
from run_trial_port5_port6_oos import _build_pre_cpi_xau_ticks  # noqa: E402

from goldenforest.trials import record  # noqa: E402

SEEDS = list(range(20))
NAMES = ["FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "BTCUSD_T4_BRK_d10", "PRE_CPI_XAUUSD"]
FIXES = ("EUR/JPY policy rates in the swap (score and cfd_real); gold commission 37.5/M and 2.5% markup; no FX2 trade over more than 6 nights; "
         "20 MLP seeds instead of 5. No trading parameter changed.")


def _paired(a: np.ndarray, b: np.ndarray, block: int = 21, n_boot: int = 5000, seed: int = 0) -> dict:
    """Sharpe(a) - Sharpe(b) with a circular block bootstrap that resamples both series on the same days."""
    rng = np.random.default_rng(seed)
    n = len(a)
    off = np.arange(block)
    d = np.empty(n_boot)
    for i in range(n_boot):
        ix = ((rng.integers(0, n, n // block + 1)[:, None] + off) % n).ravel()[:n]
        d[i] = A._sharpe(a[ix]) - A._sharpe(b[ix])
    return {"diff": A._clean_num(A._sharpe(a) - A._sharpe(b)), "ci90": [A._clean_num(q) for q in np.quantile(d, [0.05, 0.95])],
            "share_above_0": A._clean_num(np.mean(d > 0))}


def _event_sleeve(df, d15: np.ndarray, grid: np.ndarray, w: float) -> dict[str, np.ndarray]:
    ix = {d: i for i, d in enumerate(d15)}
    out = {reg: np.zeros(len(d15)) for reg in A.REGIMES}
    for r in df.iter_rows(named=True):
        if r["ny_date"] in ix:
            for reg in A.REGIMES:
                out[reg][ix[r["ny_date"]]] += w * float(r[reg])
    return {reg: A._align_to_grid(d15, v, grid) for reg, v in out.items()}


def run(end: datetime.date, do_record: bool, jobs: int) -> None:
    t0 = time.time()
    dev = end <= A.DEV_END
    grid = A._nyse_dates(datetime.date(2017, 1, 1), end)
    d15 = A._nyse_dates(datetime.date(2015, 1, 1), end)
    yr = np.array([d.year for d in grid])
    yrs = A.DEV_EVAL_YRS if dev else A.OOS_YRS
    m = np.isin(yr, yrs)

    fx = A._build_fx2_mlp_sw(end, grid, seeds=SEEDS, n_jobs=jobs)
    ps, ev = fx["preds_seed"], fx["eval"]
    carry, n_carry = ev(np.zeros(ps.shape[1]))
    groups = [ev(np.nanmean(ps[i:i + 5], axis=0))[0]["cfd_real"] for i in range(0, len(SEEDS), 5)]
    btc = A._build_btc_sleeve(end)
    pf, _ = A._build_pre_fomc_ticks(datetime.date(2015, 1, 1), end)
    cpi, _ = _build_pre_cpi_xau_ticks(end)
    S = dict(zip(NAMES, [
        fx["daily"], A._load_gotobi(end, grid)["daily"], _event_sleeve(pf, d15, grid, 1 / 3),
        {reg: A._align_to_grid(btc["dates"], btc["res"][0.10][f"pnl_{reg}"], grid) for reg in A.REGIMES},
        _event_sleeve(cpi, d15, grid, 1.0),
    ]))
    out = ROOT / "data" / "derived" / f"fixes_5sleeves_{'2017_2019' if dev else '2017_2024'}.npz"
    np.savez(out, dates=np.array([d.isoformat() for d in grid]), carry__cfd_real=carry["cfd_real"], fx2_preds_seed=ps,
             **{f"{k}__{reg}": v[reg] for k, v in S.items() for reg in A.REGIMES})

    def summ(v: dict) -> dict:
        return {reg: A._summarize_daily(v[reg][m], grid[m], yrs) for reg in A.REGIMES}

    print(f"{'DEV 2017-2019' if dev else 'OOS 2020-2024'} | cfd_real unless stated | {time.time() - t0:.0f}s")
    sl = {k: summ(v) for k, v in S.items()}
    for k, v in sl.items():
        r = v["cfd_real"]
        print(f"  {k:18s} 0x {v['fut_0x']['sharpe']:+.3f} mkp {v['cfd_mkp']['sharpe']:+.3f} real {r['sharpe']:+.3f} noTop3 {r['noTop3']:+.3f} by year {[round(x, 2) for x in r['sh_by_year'].values()]}")

    fr, ca = S[NAMES[0]]["cfd_real"][m], carry["cfd_real"][m]
    pair = _paired(fr, ca)
    is_ml = pair["ci90"][0] > 0
    fx_folds = {"FX2": sl[NAMES[0]], "carry_rule": summ(carry), "fx2_minus_carry": pair, "five_seed_groups": [A._clean_num(A._sharpe(g[m])) for g in groups],
                "n_trades": fx["n_trades"], "n_trades_carry": n_carry, "ml_label_kept": is_ml, "gate_pass": bool(sl[NAMES[0]]["cfd_real"]["sharpe"] > 2.0)}
    print(f"  carry rule {A._sharpe(ca):+.3f} | FX2 - carry {pair['diff']:+.3f} CI90 {np.round(pair['ci90'], 2)} | ML label kept: {is_ml} | groups of 5 seeds {np.round(fx_folds['five_seed_groups'], 2)}")

    y0 = 2017 if dev else 2019  # weights warm up on 2019 for the OOS score, as in T00013-T00018
    w0 = yr >= y0
    port: dict = {}
    for reg in A.REGIMES:
        L = [S[k][reg][w0] for k in NAMES]
        mm = m[w0]
        warm = (yr[w0] <= 2019) if dev else (yr[w0] == 2019)
        for nm, v in (("InvVol120d", A._inv_vol_series(L, 120)), ("EW", A._ew_2019_scaled(L, warm))):
            r = port[f"{nm}_{reg}"] = A._summarize_daily(v[mm], grid[w0][mm], yrs)
            r["block_sign_p"] = A._block_shuffle_p([x[mm] for x in L], float(r["sharpe"]))["p_emp"]
            print(f"  5 sleeves {nm:10s} {reg:8s} {r['sharpe']:+.3f} CI95 {np.round(r['ci95_b5'], 2)} noTop3 {r['noTop3']:+.3f} by year {[round(x, 2) for x in r['sh_by_year'].values()]}")
    gate = bool(max(port["InvVol120d_cfd_real"]["sharpe"], port["EW_cfd_real"]["sharpe"]) > 2.0)
    pf_folds = {"portfolio": port, "by_sleeve": sl, "corr_real": A._corr_matrix(NAMES, [S[k]["cfd_real"][m] for k in NAMES]), "gate_pass": gate}
    print(f"  gate > 2.0: {gate} | {time.time() - t0:.0f}s")

    if do_record:
        cfg = {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 1}
        a = record("FX2_FIXES", cfg | {"candidate": "FX2_MLP_SW_k0.50", "k": 0.5, "rank": [0.20, 0.80], "lookback_days": 120, "max_nights": A.MAX_NIGHTS,
                                      "control": "same rule with the ML score set to zero (carry)"},
                   fx_folds, seeds=SEEDS, fixes=FIXES, note="Corrected re-score; replaces the FX2 numbers in T00009-T00018.")
        b = record("PORT5_SLEEVES_FIXES", cfg | {"candidate": "FX2+GOTOBI+PF_CORE3+BTC+PRE_CPI", "sleeves": NAMES,
                                                 "weighting": "Causal InvVol120d (2019 warm-up) + 2019-scaled EW"},
                   pf_folds, seeds=SEEDS, fixes=FIXES, note="Corrected re-score of the five surviving sleeves (chosen after their own OOS results).")
        print("recorded", a, b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify-2015-2019", action="store_true")
    ap.add_argument("--run-oos", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--jobs", type=int, default=10)
    x = ap.parse_args()
    if x.verify_2015_2019 == x.run_oos or (x.run_oos and not x.record):
        ap.error("pass --verify-2015-2019, or --run-oos --record (an OOS score is always recorded)")
    run(A.DEV_END if x.verify_2015_2019 else A.OOS_END, x.record and x.run_oos, x.jobs)
