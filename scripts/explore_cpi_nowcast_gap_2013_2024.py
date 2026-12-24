"""
Does the Cleveland Fed CPI nowcast know something the published consensus does not, and does the market pay for it?

    python scripts/explore_cpi_nowcast_gap_2013_2024.py --step1               # no prices
    python scripts/explore_cpi_nowcast_gap_2013_2024.py --step2 [--record]    # prices, only if step 1 passes

Input: D:/canopy_work/golden-forest/cpi_nowcast/cpi_consensus_2013_2024.csv (scripts/build_cpi_consensus.py), 136 releases, 2013-09 .. 2024-12.
gap = last nowcast dated before the release day - consensus read the evening before (headline CPI, month over month, points of percent).
surprise = first print rounded to 0.1 - consensus.

Rule, fixed and committed before either step was run:
  Step 1  passes when, on releases to 2019, corr(gap, surprise) > 0 with one-sided permutation p < 0.05. 2020-2024 is reported beside it, not used, because
          five consensus figures of that period that looked wrong differ from the press by 0.1-0.2 and such errors create false predictability.
  Step 2  trade only when |gap| >= 0.05 (the nowcast rounds to another number). gap > 0 means higher inflation than expected: long dollar, short gold.
          Primary: XAUUSD, EURUSD, USDJPY, weights proportional to 1/volatility of the same window over the previous 60 trading days, gross 1,
          in at 08:25 New York, out at 09:30, at bid/ask with commission. No swap (intraday).
          Passes when mean net > 0 with one-sided sign-permutation p < 0.05 to 2019, and mean net > 0 on 2020-2024.
  Reported, not used to pass: windows 15:55 the day before -> 08:25, 15:55 -> 09:30 (one swap night not charged) and 08:25 -> 15:55; each leg;
          the S&P 500 (gap > 0: short); size proportional to the gap; and the trade by the true surprise, which shows the most a perfect forecast could earn.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from goldenforest.calendar import ny_ms, skip_day  # noqa: E402
from goldenforest.continuous_sim import commission_1way  # noqa: E402

DATA = Path("D:/canopy_work/golden-forest/cpi_nowcast/cpi_consensus_2013_2024.csv")
LEGS = {"XAUUSD": -1, "EURUSD": -1, "USDJPY": 1}
SPX = "USA500IDXUSD"
WINDOWS = {"0825_0930": (False, (8, 25), (9, 30)), "prev1555_0825": (True, (15, 55), (8, 25)), "prev1555_0930": (True, (15, 55), (9, 30)), "0825_1555": (False, (8, 25), (15, 55))}
N_PERM = 20000


def releases() -> dict[str, np.ndarray]:
    r = list(csv.DictReader(open(DATA, encoding="utf-8")))
    assert max(x["release"] for x in r) < "2025-01-01"
    for x in r:
        assert datetime.datetime.fromisoformat(x["published"]).timestamp() * 1000 < int(x["ts_ms"]) and x["nowcast_date"] < x["release"], x
    c, n, a = (np.array([float(x[k]) for x in r]) for k in ("consensus", "nowcast", "actual_1dp"))
    return {"date": np.array([datetime.date.fromisoformat(x["release"]) for x in r]), "gap": n - c, "sur": np.round(a - c, 10), "nowcast": n, "consensus": c, "actual": a}


def step1(d: dict[str, np.ndarray]) -> bool:
    rng = np.random.default_rng(0)
    yr = np.array([x.year for x in d["date"]])
    ok = False
    for nm, m in (("2013-2019", yr <= 2019), ("2020-2024", yr >= 2020)):
        g, s = d["gap"][m], d["sur"][m]
        obs = np.corrcoef(g, s)[0, 1]
        null = np.array([np.corrcoef(rng.permutation(g), s)[0, 1] for _ in range(N_PERM)])
        p = (1 + (null >= obs).sum()) / (N_PERM + 1)
        big = np.abs(g) >= 0.05 - 1e-9
        hit, miss, zero = (int((np.sign(g[big]) * np.sign(s[big]) == k).sum()) for k in (1, -1, 0))
        rm = lambda e: float(np.sqrt(np.mean(e**2)))  # noqa: E731
        print(f"{nm}: n {m.sum()} corr {obs:+.3f} p {p:.4f} | |gap|>=0.05: {big.sum()} releases, surprise same sign {hit}, opposite {miss}, none {zero} | "
              f"RMSE consensus {rm(s):.3f} nowcast {rm(d['actual'][m] - d['nowcast'][m]):.3f} | share of releases with a surprise {np.mean(s != 0):.2f}")
        if nm == "2013-2019":
            ok = bool(obs > 0 and p < 0.05)
    print("step 1 passes:", ok)
    return ok


def window_returns(sym: str) -> dict[str, dict[datetime.date, tuple[float, float, float]]]:
    """Per window and New York day: (long net, short net, mid return)."""
    end = datetime.date(2024, 12, 31)
    if sym == SPX:
        import polars as pl
        from goldenforest.features import months_between
        from goldenforest.features_1m import load_m1_ohlc
        df = load_m1_ohlc(sym, months_between(datetime.date(2013, 1, 1), end)).filter(pl.col("ts_ms") < ny_ms(datetime.date(2025, 1, 1), 0, 0)).sort("ts_ms")
        ts, mid, spr = (df[k].to_numpy() for k in ("ts_ms", "open", "spr"))
        bid, ask = mid - spr / 2, mid + spr / 2
    else:
        from run_trial_port5_port6_oos import _load_m1_sym
        ts, bid, ask = _load_m1_sym(sym, datetime.date(2013, 1, 1), end)
    days = [x for i in range((end - datetime.date(2013, 1, 2)).days + 1) if not skip_day(x := datetime.date(2013, 1, 2) + datetime.timedelta(days=i), "index")]
    comm = 2 * commission_1way(sym)
    out: dict = {}
    for w, (prev, a, b) in WINDOWS.items():
        o = out[w] = {}
        for k in range(1, len(days)):
            t0, t1 = ny_ms(days[k - 1] if prev else days[k], *a), ny_ms(days[k], *b)
            i, j = np.searchsorted(ts, [t0, t1])
            if j >= len(ts) or ts[i] - t0 > 600_000 or ts[j] - t1 > 600_000:
                continue
            o[days[k]] = (bid[j] / ask[i] - 1 - comm, 1 - ask[j] / bid[i] - comm, (bid[j] + ask[j]) / (bid[i] + ask[i]) - 1)
    return out


def step2(d: dict[str, np.ndarray], do_record: bool) -> None:
    with ProcessPoolExecutor(4) as ex:
        ret = dict(zip((*LEGS, SPX), ex.map(window_returns, (*LEGS, SPX))))
    rng = np.random.default_rng(0)
    yr = np.array([x.year for x in d["date"]])
    big = np.abs(d["gap"]) >= 0.05 - 1e-9
    summary: dict = {}
    for w in WINDOWS:
        sig = {}
        for s in LEGS:
            ds = sorted(ret[s][w])
            mid = np.array([ret[s][w][x][2] for x in ds])
            pos = {x: k for k, x in enumerate(ds)}
            sig[s] = np.array([mid[max(0, pos[x] - 60):pos[x]].std() if pos.get(x, 0) >= 60 else np.nan for x in d["date"]])
        inv = np.array([1 / sig[s] for s in LEGS])
        wt = inv / inv.sum(0)
        # basket net return when the dollar side is +1 / -1
        net = {q: sum(wt[i] * np.array([ret[s][w].get(x, (np.nan,) * 3)[0 if q * LEGS[s] > 0 else 1] for x in d["date"]]) for i, s in enumerate(LEGS)) for q in (1, -1)}
        ok = np.isfinite(net[1]) & np.isfinite(net[-1])

        def pnl(side: np.ndarray) -> np.ndarray:
            return np.where(side > 0, net[1], np.where(side < 0, net[-1], 0.0))

        for nm, m in (("2013-2019", yr <= 2019), ("2020-2024", yr >= 2020)):
            k = ok & m & big
            v = pnl(np.sign(d["gap"]))[k] * 1e4
            null = np.array([pnl(np.sign(d["gap"]) * rng.choice([-1, 1], len(yr)))[k].mean() for _ in range(5000)]) * 1e4
            p = (1 + (null >= v.mean()).sum()) / 5001
            allv = np.where(np.sign(d["gap"])[ok & m] > 0, net[1][ok & m], net[-1][ok & m]) * np.abs(d["gap"][ok & m]) / np.abs(d["gap"][ok & m]).mean() * 1e4
            o = ok & m & (d["sur"] != 0)
            best = pnl(np.sign(d["sur"]))[o] * 1e4
            ny = 6.25 if nm == "2013-2019" else 5.0
            sh = v.mean() / v.std(ddof=1) * np.sqrt(len(v) / ny)
            legs = {s: float(np.nanmean([ret[s][w].get(x, (np.nan,) * 3)[0 if g * LEGS[s] > 0 else 1] * 1e4 for x, g in zip(d["date"][k], d["gap"][k])])) for s in LEGS}
            spx = float(np.nanmean([ret[SPX][w].get(x, (np.nan,) * 3)[0 if g < 0 else 1] * 1e4 for x, g in zip(d["date"][k], d["gap"][k])]))
            summary[f"{w}|{nm}"] = {"n": int(k.sum()), "mean_net_bp": float(v.mean()), "p_sign": float(p), "win": float((v > 0).mean()), "sharpe_year": float(sh),
                                    "legs_bp": legs, "spx_bp": spx, "gap_sized_bp": float(allv.mean()), "true_surprise_bp": float(best.mean()), "missing": int((m & big & ~ok).sum())}
            print(f"{w:14s} {nm}: n {k.sum():2d} net {v.mean():+6.2f} bp p {p:.3f} win {np.mean(v > 0):.2f} Sharpe/yr {sh:+.2f} | "
                  + " ".join(f"{s} {x:+.1f}" for s, x in legs.items()) + f" | S&P {spx:+.1f} | gap-sized {allv.mean():+.2f} | true surprise {best.mean():+.1f} (n {o.sum()}) | missing {summary[f'{w}|{nm}']['missing']}")
    a, b = summary["0825_0930|2013-2019"], summary["0825_0930|2020-2024"]
    passed = bool(a["mean_net_bp"] > 0 and a["p_sign"] < 0.05 and b["mean_net_bp"] > 0)
    print("step 2 passes:", passed)
    if do_record:
        from goldenforest.trials import record
        from goldenforest.validate import log_dev
        log_dev("CPI_NOWCAST_GAP", "scripts/explore_cpi_nowcast_gap_2013_2024.py", len(WINDOWS), "2013-09..2019-12", json.dumps({k: round(v["mean_net_bp"], 2) for k, v in summary.items() if "2019" in k}))
        t = record("CPI_NOWCAST_GAP", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": len(WINDOWS), "legs": LEGS, "min_gap": 0.05, "primary_window": "0825_0930", "weights": "inverse 60-day volatility of the window"},
                   {**summary, "gate_pass": False, "rule_pass": passed}, seeds=[0], note="Cleveland Fed CPI nowcast minus consensus, traded into the release. Per-event score, not a daily portfolio.")
        print("recorded", t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step1", action="store_true")
    ap.add_argument("--step2", action="store_true")
    ap.add_argument("--record", action="store_true")
    x = ap.parse_args()
    d = releases()
    ok = step1(d)
    if x.step2:
        if not ok:
            sys.exit("step 1 failed: prices stay closed")
        step2(d, x.record)
