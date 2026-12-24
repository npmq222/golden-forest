"""
Month-end currency hedge rebalancing: after a month in which US shares rose, foreign holders must sell dollars, mostly at the 16:00 London fix
of the last business day (Melvin and Prins 2015). Trade: short the dollar into that fix when the S&P 500 is up for the month, long when it is down.

    python scripts/explore_month_end_fx_2012_2024.py [--record]

Rule, fixed and committed before the run:
    signal    sign of the S&P 500 return from the last 16:00 New York of the previous month to the entry
    trade     EURUSD, GBPUSD, AUDUSD, NZDUSD, USDCAD, USDCHF, USDJPY, equal weights, gross 1; bid/ask, commission, 0.6 bp for a night
    primary   in at 16:00 London on the business day before the last one, out at 16:00 London on the last one
    passes when, 2012-2019: mean net > 0, one-sided sign-permutation p < 0.05, and mean net above the same rule on business days 3 to 12 from the end;
    and, 2020-2024: mean net > 0. Only then is it tried in the portfolio.
Reported, not used to pass: 08:00 to 16:00 London on the last day; the reverse trade from that fix to the next day's; size by the S&P move;
always short the dollar; every pair. Business day: weekday with a New York session (a holiday there is a holiday for the fix flow too); December 31 counts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from goldenforest.calendar import is_nyse_session, ny_ms  # noqa: E402
from goldenforest.continuous_sim import commission_1way  # noqa: E402

PAIRS = {"EURUSD": 1, "GBPUSD": 1, "AUDUSD": 1, "NZDUSD": 1, "USDCAD": -1, "USDCHF": -1, "USDJPY": -1}  # side when the dollar is sold
SPX = "USA500IDXUSD"
LON = ZoneInfo("Europe/London")
NIGHT = 0.6e-4
END = dt.date(2024, 12, 31)


def days() -> list[dt.date]:
    return [d for i in range((END - dt.date(2011, 11, 1)).days + 1) if (d := dt.date(2011, 11, 1) + dt.timedelta(days=i)).weekday() < 5 and is_nyse_session(d)]


def lon(d: dt.date, h: int) -> int:
    return int(dt.datetime.combine(d, dt.time(h), LON).timestamp() * 1000)


def quotes(job: tuple[str, list[int]]) -> np.ndarray:
    """First quote at or after each time: columns bid, ask; NaN when it is more than 10 minutes late."""
    sym, times = job
    if sym == SPX:
        import polars as pl
        fs = sorted((ROOT / "data/derived/m1_ticks" / sym).glob("*.parquet"))
        assert fs[-1].stem == "2024-12"
        d = pl.concat([pl.scan_parquet(f).select("ts_ms", "bid_open", "ask_open") for f in fs]).filter(pl.col("bid_open") > 0).collect().sort("ts_ms")
        ts, bid, ask = (d[c].to_numpy() for c in d.columns)
    else:
        from run_trial_port5_port6_oos import _load_m1_sym
        ts, bid, ask = _load_m1_sym(sym, dt.date(2011, 11, 1), END)
    t = np.array(times)
    i = np.minimum(np.searchsorted(ts, t), len(ts) - 1)
    ok = (ts[i] >= t) & (ts[i] - t <= 600_000)
    return np.where(ok[:, None], np.column_stack([bid[i], ask[i]]), np.nan)


def main(do_record: bool) -> None:
    D = days()
    n = len(D)
    t16, t08, tny = [lon(d, 16) for d in D], [lon(d, 8) for d in D], [ny_ms(d, 15, 55) for d in D]
    jobs = [(s, t16 + t08) for s in PAIRS] + [(SPX, t16 + tny)]
    with ProcessPoolExecutor(4) as ex:
        q = dict(zip([j[0] for j in jobs], ex.map(quotes, jobs)))
    spx16, spxc = q[SPX][:n].mean(1), q[SPX][n:].mean(1)
    month = np.array([d.year * 12 + d.month for d in D])
    last = np.array([k for k in range(1, n) if k + 1 == n or month[k + 1] != month[k]])
    prev_close = {m: spxc[np.flatnonzero(month == m)[-1]] for m in np.unique(month)}  # level at the end of month m
    fee = {s: 2 * commission_1way(s) for s in PAIRS}

    def trade(k_in: int, t_in: int, k_out: int, usd_sold: int, night: bool) -> dict[str, float]:
        """Net return of each pair. t_in: 0 = 16:00 London, 1 = 08:00."""
        o = {}
        for s, side in PAIRS.items():
            (b0, a0), (b1, a1) = q[s][k_in + t_in * n], q[s][k_out]
            side *= usd_sold
            o[s] = (b1 / a0 - 1 if side > 0 else 1 - a1 / b0) - fee[s] - NIGHT * night
        return o

    def mtd(k: int) -> float:
        """S&P return from the end of the month before D[k]'s month to 16:00 London of the day before D[k]: known at entry."""
        return spx16[k - 1] / prev_close[month[k] - 1] - 1

    last = last[[month[k] - 1 in prev_close and D[k].year >= 2012 for k in last]]
    yr = np.array([D[k].year for k in last])
    sig = np.array([mtd(k) for k in last])
    sg = np.sign(sig).astype(int)
    ok = np.isfinite(sig) & (sg != 0)
    both = {u: np.array([list(trade(k - 1, 0, k, u, True).values()) for k in last]) * 1e4 for u in (1, -1)}
    day = {u: np.array([list(trade(k, 1, k, u, False).values()) for k in last]) * 1e4 for u in (1, -1)}
    rev = {u: np.array([list(trade(k, 0, k + 1, u, True).values()) if k + 1 < n else [np.nan] * 7 for k in last]) * 1e4 for u in (1, -1)}
    pick = lambda x, s: np.where(s[:, None] > 0, x[1], x[-1])  # noqa: E731
    rng = np.random.default_rng(0)
    out: dict = {}
    for nm, m in (("2012-2019", yr <= 2019), ("2020-2024", yr >= 2020)):
        m = m & ok
        v = np.nanmean(pick(both, sg)[m], 1)
        null = np.array([np.nanmean(np.nanmean(pick(both, sg * rng.choice([-1, 1], len(sg)))[m], 1)) for _ in range(5000)])
        plac = []
        for back in range(2, 12):  # business days 3 to 12 from the end
            for k in last[m]:
                j = k - back
                s = np.sign(mtd(j)) if month[j] == month[k] and month[j - 1] == month[j] else np.nan
                if np.isfinite(s) and s != 0:
                    plac.append(np.nanmean(list(trade(j - 1, 0, j, int(s), True).values())) * 1e4)
        size = np.abs(sig[m]) / np.abs(sig[m]).mean()
        r = out[nm] = {"n": int(m.sum()), "mean_net_bp": float(np.nanmean(v)), "p_sign": float((1 + (null >= np.nanmean(v)).sum()) / 5001), "win": float(np.mean(v > 0)),
                       "sharpe_year": float(np.nanmean(v) / np.nanstd(v, ddof=1) * np.sqrt(12)), "placebo_days_bp": float(np.mean(plac)), "placebo_n": len(plac),
                       "size_by_move_bp": float(np.nanmean(v * size)), "always_short_usd_bp": float(np.nanmean(both[1][m])), "share_spx_up": float(np.mean(sg[m] > 0)),
                       "last_day_08_16_bp": float(np.nanmean(pick(day, sg)[m])), "reverse_after_bp": float(np.nanmean(pick(rev, -sg)[m])),
                       "pairs_bp": dict(zip(PAIRS, np.nanmean(pick(both, sg)[m], 0).round(1).tolist())),
                       "by_year_bp": {int(y): round(float(np.nanmean(v[yr[m] == y])), 1) for y in np.unique(yr[m])}}
        print(nm, json.dumps({a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()}))
    a, b = out["2012-2019"], out["2020-2024"]
    passed = bool(a["mean_net_bp"] > 0 and a["p_sign"] < 0.05 and a["mean_net_bp"] > a["placebo_days_bp"] and b["mean_net_bp"] > 0)
    print("passes:", passed)
    if do_record:
        from goldenforest.trials import record
        from goldenforest.validate import log_dev
        log_dev("MONTH_END_FX", "scripts/explore_month_end_fx_2012_2024.py", 3, "2012-01..2019-12", f"net {a['mean_net_bp']:+.2f} bp p {a['p_sign']:.3f} placebo days {a['placebo_days_bp']:+.2f}; pass {passed}")
        print("recorded", record("MONTH_END_FX", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 3, "pairs": PAIRS, "signal": "sign of S&P 500 month to date", "window": "16:00 London day -2 to 16:00 London last day"},
                                 {**out, "rule_pass": passed, "gate_pass": False}, seeds=[0], note="Per-event score, one trade a month; not a daily portfolio."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", action="store_true")
    main(ap.parse_args().record)
