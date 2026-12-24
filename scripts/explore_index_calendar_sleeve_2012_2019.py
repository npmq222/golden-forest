#!/usr/bin/env python3
"""
One sleeve from three known calendar effects of the US indices (approved by Quang 2026-12-24). Dev only, no 2020+ price. No model, nothing tuned.

Effects, exactly as found before (long only; S&P 500, Nasdaq, Dow, one third each):
    TUE   turnaround_tuesday: after a fall to Monday 15:55, buy, sell Tuesday 15:55; size = fall in daily volatilities, at most 2
    HOL   preholiday: buy 15:55 two weekdays before a US market holiday, sell 15:55 on the eve
    OPX   expiry week: buy 15:55 on the Friday before the third Friday, sell 15:55 on expiry day (Thursday when that is Good Friday)
Size: one trade carries one unit of risk for its holding time, 10% a year / sqrt(252) / (daily volatility x sqrt(days held)). The effects are added.
Costs: quotes one minute after the decision, spread at least the 2015-2019 median of that symbol (older index bars carry no spread), financing `cfd_real`.

Rule, fixed before any result of the sleeve was looked at. It passes, and Quang is asked about one score on 2020-2024, only if BOTH hold:
    1. Sharpe 2012-2019 above the 90% point of 2000 random calendars: same trades, sizes and holding times, on random days (this keeps the market drift);
    2. the four sleeves (2017-2019, mean of InvVol120d and EW Sharpe) gain at least 0.05.
All three effects were chosen on data up to 2019, so a pass is weak evidence. Descriptive: halves, years, each effect, part explained by the S&P 500.

    explore_index_calendar_sleeve_2012_2019.py --smoke    random days in place of the real calendar
    explore_index_calendar_sleeve_2012_2019.py --run      one look, one line in research/dev_ledger.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "research" / "hunt_2026-12-23" / "index")]

import features as IXF  # noqa: E402  (research/hunt_2026-12-23/index)
import run_trial_int1_btc_fomc_oos as A  # noqa: E402

from goldenforest import feature_lab as L  # noqa: E402
from goldenforest.continuous_sim import financing_rate_daily  # noqa: E402
from goldenforest.fill import rollovers  # noqa: E402
from goldenforest.validate import log_dev, p_right  # noqa: E402

LAB = ROOT / "data" / "derived" / "feature_lab"
US = IXF.US
UNIT = 0.10 / np.sqrt(252)
FIRST = np.datetime64("2012-01-01")
HOLD = (1, 4, 5, 6)


def sharpe(v: np.ndarray) -> float:
    return float(v.mean() / v.std(ddof=1) * np.sqrt(252))


class Market:
    """Every weekday at 15:55 New York."""

    def __init__(self, P: L.Panel, rates: pl.DataFrame | None = None) -> None:
        wd = (P.date.astype(int) + 3) % 7
        r = np.flatnonzero((P.minute == 955) & (wd < 5))
        self.rows, self.days, self.t = r, P.date[r], P.t[r]
        self.js = [P.s(s) for s in US]
        q = {k: P.f[k][r][:, self.js].astype(float) for k in ("bid", "ask", "bid1", "ask1", "sig")}
        m1, sp = 0.5 * (q["bid1"] + q["ask1"]), q["ask1"] - q["bid1"]
        late = (self.days >= np.datetime64("2015-01-01")) & (self.days < np.datetime64("2020-01-01"))
        floor = np.nanmedian((sp / m1)[late], 0)
        print("spread floor, bp", np.round(1e4 * floor, 2), "| share of 2012-2014 quotes below it", np.round(np.nanmean((sp / m1)[self.days < np.datetime64("2015-01-01")] < floor, 0), 2))
        half = 0.5 * np.maximum(sp, floor * m1)
        self.buy, self.sell, self.sig = m1 + half, m1 - half, q["sig"]
        mid = 0.5 * (q["bid"] + q["ask"])
        self.mid = np.column_stack([pl.Series(x).fill_nan(None).forward_fill(5).to_numpy().astype(float) for x in mid.T])
        tr = pl.read_parquet(LAB / "daily" / "treasury.parquet").sort("available_ms") if rates is None else rates
        y3 = tr["y3m"].forward_fill().to_numpy().astype(float)[np.searchsorted(tr["available_ms"].to_numpy(), self.t, "right") - 1]
        self.path = {h: self._path(h, y3) for h in HOLD}

    def _path(self, h: int, y3: np.ndarray) -> dict[str, np.ndarray]:
        """days x h x symbols: daily profit of a unit-risk long opened at row d and closed at row d + h; NaN when a quote is missing."""
        n = len(self.days)
        d = np.arange(n - h)
        a, m0 = self.buy[d], self.mid[d]
        nights = np.array([rollovers(int(self.t[i]), int(self.t[i + h])) for i in d], float)
        fin = np.array([[financing_rate_daily(s, 1, float(y), "cfd_real") for s in US] for y in y3[d]]) * nights[:, None]
        gross = self.sell[d + h] / a - 1
        step = np.stack([(self.mid[d + k + 1] - self.mid[d + k]) / m0 for k in range(h)], 1)
        scale = UNIT / (self.sig[d] * np.sqrt(h))
        out = {}
        for reg, f in (("cfd_real", fin), ("fut_0x", 0 * fin)):
            u = step.copy()
            u[:, -1] += gross - f - step.sum(1)
            out[reg] = np.full((n, h, len(US)), np.nan)
            out[reg][d] = u * scale[:, None, :]
        out["bp"] = np.full((n, len(US)), np.nan)
        out["bp"][d] = 1e4 * (gross - fin)
        return out

    def series(self, trades: list[tuple[np.ndarray, int, np.ndarray]], reg: str = "cfd_real") -> np.ndarray:
        """trades: (entry rows, days held, size by symbol). Profit is booked on the day it is marked."""
        o = np.zeros(len(self.days))
        for d, h, v in trades:
            u = np.nan_to_num(self.path[h][reg][d]) * v[:, None, :] / len(US)
            for k in range(h):
                np.add.at(o, d + 1 + k, u[:, k].sum(1))
        return o


def calendar(P: L.Panel, M: Market) -> dict[str, list]:
    f = IXF.build(P, LAB / "daily")
    n = len(M.days)
    out = {}
    for tag, name, cap in (("TUE", "turnaround_tuesday", 2.0), ("HOL", "preholiday", 1.0)):
        i, s, v, _ = f[name]
        w = np.zeros((n, len(US)))
        for a, j in enumerate(M.js):
            k = np.asarray(s) == j
            w[np.searchsorted(M.rows, np.asarray(i)[k]), a] = np.minimum(np.nan_to_num(np.asarray(v, float)[k]), cap)
        d = np.flatnonzero((w > 0).any(1) & (M.days >= FIRST) & (np.arange(n) < n - 1))
        out[tag] = [(d, 1, w[d])]
    out["OPX"] = expiry_weeks(M, range(2012, 2020))
    return out


def expiry_weeks(M: Market, years: range) -> list:
    quote = np.isfinite(M.buy).any(1)
    by: dict[int, list] = {}
    for y in years:
        for m in range(1, 13):
            x = datetime.date(y, m, 1)
            x += datetime.timedelta(days=(4 - x.weekday()) % 7 + 14)
            e = int(np.searchsorted(M.days, np.datetime64(x)))
            b = e - 5
            while not quote[e]:
                e -= 1
            while not quote[b]:
                b -= 1
            if M.days[b] >= FIRST:
                by.setdefault(e - b, []).append(b)
    return [(np.array(b), h, np.ones((len(b), len(US)))) for h, b in sorted(by.items())]


def shuffled(M: Market, cal: dict[str, list], rng: np.random.Generator, first: np.datetime64 = FIRST) -> dict[str, list]:
    """Same trades, sizes and holding times on random days with quotes; no two trades of one effect start on the same day."""
    ok = {h: np.flatnonzero((M.days >= first) & np.isfinite(M.path[h]["cfd_real"]).all((1, 2))) for h in HOLD}
    return {k: [(rng.choice(ok[h], len(d), replace=False), h, v[rng.permutation(len(d))]) for d, h, v in t] for k, t in cal.items()}


def run(P: L.Panel, smoke: bool) -> None:
    rng = np.random.default_rng(0)
    M = Market(P)
    cal = calendar(P, M)
    for k, t in cal.items():
        c = [np.isfinite(M.path[h]["bp"][d]) & (v > 0) for d, h, v in t]
        print(f"{k}: {sum(len(d) for d, _, _ in t)} entries, {sum(x.any(1).sum() for x in c)} with quotes, holding {[(h, len(d)) for d, h, _ in t]}, first {M.days[t[0][0][:2]]}")
    if smoke:
        cal = shuffled(M, cal, np.random.default_rng(99))
    w = M.days >= FIRST
    days = M.days[w]
    yr = days.astype("datetime64[Y]").astype(int) + 1970
    all_ = lambda c: [t for x in c.values() for t in x]  # noqa: E731
    x = M.series(all_(cal))[w]
    N = np.array([M.series(all_(shuffled(M, cal, rng)))[w] for _ in range(2000)])
    null = np.array([sharpe(v) for v in N])
    s, q90 = sharpe(x), float(np.quantile(null, 0.9))
    print(f"sleeve 2012-2019: Sharpe {s:+.3f} (no financing {sharpe(M.series(all_(cal), 'fut_0x')[w]):+.3f}), random mean {null.mean():+.3f}, 90% {q90:+.3f}, p {p_right(s, null):.4f}, without best 3 days {A._no_top3_sharpe(x):+.3f}, days with a position {np.mean(x != 0):.0%}")
    for nm, m in (("2012-2016", yr <= 2016), ("2017-2019", yr >= 2017)):
        nn = np.array([sharpe(v[m]) for v in N])
        print(f"  {nm}: Sharpe {sharpe(x[m]):+.3f}, random mean {nn.mean():+.3f}, 90% {np.quantile(nn, 0.9):+.3f}, p {p_right(sharpe(x[m]), nn):.3f}, without best 3 days {A._no_top3_sharpe(x[m]):+.3f}")
    print("  by year", {int(y): round(sharpe(x[yr == y]), 2) for y in np.unique(yr)})
    for k, t in cal.items():
        e = M.series(t)[w]
        bp = np.concatenate([M.path[h]["bp"][d][v > 0] for d, h, v in t])
        base = np.nanmean(M.path[t[0][1]]["bp"][M.days >= FIRST])
        print(f"  {k}: Sharpe 2012-16 {sharpe(e[yr <= 2016]):+.2f}, 2017-19 {sharpe(e[yr >= 2017]):+.2f}, mean net {np.nanmean(bp):+.1f} bp a trade, any day {base:+.1f}, share of variance {np.cov(e, x)[0, 1] / x.var(ddof=1):.0%}")
    mk = np.nan_to_num(np.r_[np.nan, M.mid[1:, 0] / M.mid[:-1, 0] - 1])[w]
    b = np.cov(x, mk)[0, 1] / mk.var(ddof=1)
    print(f"  link with the S&P 500: correlation {np.corrcoef(x, mk)[0, 1]:+.2f}, Sharpe left after beta {sharpe(x - b * mk):+.2f}")

    z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2019.npz")
    g = z["dates"].astype("datetime64[D]")
    names = ("FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "PRE_CPI_XAUUSD")
    four = [z[f"{k}__cfd_real"] for k in names]
    k = (days >= g[0]) & (days <= g[-1])
    new = np.zeros(len(g))
    np.add.at(new, np.searchsorted(g, days[k]), x[k])  # a day outside the grid is booked on the next grid day

    def combo(q: list) -> np.ndarray:
        return np.array([sharpe(A._inv_vol_series(q, 120)), sharpe(A._ew_2019_scaled(q, np.ones(len(g), bool)))])

    a, c = combo(four), combo([*four, new])
    gain = float((c - a).mean())
    ok = s > q90 and gain >= 0.05
    print(f"four sleeves 2017-2019 InvVol, EW {np.round(a, 2)} -> with the sleeve {np.round(c, 2)}, mean change {gain:+.3f} | correlations {np.round([np.corrcoef(new, q)[0, 1] for q in four], 2)}")
    print("PASS" if ok else "fail", "| above random:", s > q90, "| portfolio gain:", gain >= 0.05)
    if not smoke:
        log_dev("INDEX_CALENDAR_SLEEVE", "scripts/explore_index_calendar_sleeve_2012_2019.py", 1, "2012-01..2019-12, portfolio 2017-2019",
                f"{'pass' if ok else 'fail'}: Sharpe {s:+.2f} against random 90% {q90:+.2f} (p {p_right(s, null):.3f}); four sleeves change {gain:+.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    x = ap.parse_args()
    if x.smoke == x.run:
        ap.error("pass --smoke or --run")
    P = L.load(LAB)
    assert P.t.max() <= 1_577_836_800_000
    run(P, x.smoke)
