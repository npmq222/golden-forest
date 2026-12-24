"""
Holding before big US news: does it work in other markets, and did the two sleeves we trade work before the years they were found in?

    python scripts/explore_pre_event_breadth_2012_2024.py --check           coverage, and the known results of the two sleeves; nothing new is shown
    python scripts/explore_pre_event_breadth_2012_2024.py --run [--record]  both parts, once

Trade, as in PF_CORE3 and PRE_CPI: enter 15:55 New York on the session before the news, leave 5 minutes before the news; quotes one minute after each
decision (5-minute panel). Direction fixed: long gold, silver and shares, short the dollar. Net of spread (at least the 2015-2019 median of that symbol
and clock: older index bars carry no spread), commission and financing (metals and indices `cfd_real`; FX 2% a year markup, no carry).
Every symbol has the same risk (net return / daily volatility), a trade is the mean over the symbols of its group, at least half of them quoted.

Part A, the two sleeves in 2012-2014. They were found on 2015-2019 and confirmed on 2020-2024; nobody has scored 2012-2014.
    Reading fixed now: a good sign for a sleeve when its mean net is > 0 with p < 0.10. It changes no sleeve by itself (about 24 and 39 trades).

Part B, 3 events x 4 groups that the sleeves do not hold = 12 cells.
    events: fomc, cpi, nfp       groups: fx (GBP AUD NZD CAD CHF JPY against the dollar), silver, us (S&P 500, Nasdaq), exus (DAX, FTSE, Euro Stoxx, Nikkei)
    p: share of 5000 draws of other days (same weekdays, same clock, same period, no fomc/cpi/nfp that day) whose mean net risk-scaled return is as high.
Rule, committed before the run. A cell is accepted only when
    1. mean net > 0 bp and p < 0.10, on 2012-2019 and on 2020-2024 (by luck about 12 x 0.01 = 0.1 cells), and
    2. as a fifth sleeve it adds at least 0.05 (mean of InvVol120d and EW Sharpe) to the four of T00021, on 2017-2019 and on 2020-2024.
No re-tuning of clocks, groups or directions afterwards.
Known before: on 2015-2019 silver before cpi earned +4.8 bp (17.8 more than other days), three US indices before cpi and nfp lost, US and other indices
before fomc gave Sharpe +0.33 and -0.10. The other cells, and all of 2012-2014 and 2020-2024 outside the sleeves, are new.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys

import numpy as np
import polars as pl

import run_trial_index_calendar_oos as R

from goldenforest.calendar import is_bad_day
from goldenforest.continuous_sim import financing_rate_daily
from goldenforest.fill import rollovers

A, E, L, ROOT = R.A, R.E, R.L, R.ROOT
PANEL = ROOT / "data" / "derived" / "feature_lab_2011_2024"
EVENTS = ("fomc", "cpi", "nfp")
OWN = {"PRE_CPI": ("cpi", ("XAUUSD",)), "PF_CORE3": ("fomc", ("USA30IDXUSD", "XAUUSD", "EURUSD"))}
GROUPS = {"fx": ("GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF", "USDJPY"), "silver": ("XAGUSD",), "us": ("USA500IDXUSD", "USATECHIDXUSD"),
          "exus": ("DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR", "JPNIDXJPY")}
DEV, OOS, OLD = (2012, 2019), (2020, 2024), (2012, 2014)


class Book:
    def __init__(self) -> None:
        self.P = P = L.load(PANEL)
        assert P.t.max() < R.CUT
        ev = pl.read_csv(ROOT / "research/calendar/events.csv").filter(pl.col("event").is_in(EVENTS) & pl.col("scheduled") & (pl.col("window_min") == 0) & (pl.col("ts_ms") < R.CUT))
        self.ev = {e: ev.filter(pl.col("event") == e).sort("ts_ms") for e in EVENTS}
        self.days = np.array(A._nyse_dates(dt.date(2011, 12, 1), dt.date(2024, 12, 27))).astype("datetime64[D]")
        self.year = self.days.astype("datetime64[Y]").astype(int) + 1970
        self.wday = (self.days.astype(int) + 3) % 7
        self.row = {(d, int(m)): i for i, d, m in zip(*(lambda k: (k, P.date[k], P.minute[k]))(np.flatnonzero(np.isin(P.minute, [505, 745, 835, 850, 955]))))}
        self.busy = np.isin(self.days, np.concatenate([np.array(v["date"].to_list(), "datetime64[D]") for v in self.ev.values()]))
        tr = pl.scan_parquet(ROOT / "data/daily/treasury.parquet").filter(pl.col("available_ms") < R.CUT).sort("available_ms").collect()
        self.y3 = tr["y3m"].forward_fill().to_numpy().astype(float), tr["available_ms"].to_numpy()
        self.cache: dict = {}

    def trades(self, sym: str, minute: int) -> tuple[np.ndarray, np.ndarray]:
        """For every session: net return and net risk-scaled return of a trade that leaves at `minute` of that session (NaN when a quote is missing)."""
        if (sym, minute) in self.cache:
            return self.cache[sym, minute]
        P, j, n = self.P, self.P.s(sym), len(self.days)
        a = np.array([-1, *(self.row.get((d, 955), -1) for d in self.days[:-1])])
        b = np.array([self.row.get((d, minute), -1) for d in self.days])
        ok = (a >= 0) & (b >= 0)
        ok &= np.array([not (is_bad_day(sym, d.astype(object)) or (k and is_bad_day(sym, self.days[k - 1].astype(object)))) for k, d in enumerate(self.days)])
        q = {}
        for k, i in (("in", a), ("out", b)):
            x, y = (P.f[f][np.maximum(i, 0), j].astype(float) for f in ("bid1", "ask1"))
            m, sp = 0.5 * (x + y), (y - x) / (0.5 * (x + y))
            q[k] = m, 0.5 * np.maximum(sp, np.nanmedian(sp[(self.year >= 2015) & (self.year <= 2019) & ok]))
        sig = P.f["sig"][np.maximum(a, 0), j].astype(float)
        side = -1 if sym.startswith("USD") else 1  # short the dollar; USA500, USATECH and USA30 start with USA
        nights = np.array([rollovers(int(P.t[i]), int(P.t[k])) if o else 0 for i, k, o in zip(a, b, ok)], float)
        if L.kind(sym) == "fx":
            fin = np.full(n, L.NIGHT_BP / 1e4)
        else:
            y = self.y3[0][np.maximum(np.searchsorted(self.y3[1], P.t[np.maximum(a, 0)], "right") - 1, 0)]
            fin = np.array([financing_rate_daily(sym, 1, float(v), "cfd_real") for v in y])
        gross = side * (q["out"][0] / q["in"][0] - 1)
        net = np.where(ok, gross - q["in"][1] - q["out"][1] - 2 * L.COMMISSION_BP[L.kind(sym)] / 1e4 - nights * fin, np.nan)
        self.cache[sym, minute] = net, net / sig
        return self.cache[sym, minute]

    def group(self, syms: tuple[str, ...], minute: int) -> tuple[np.ndarray, np.ndarray]:
        x = [self.trades(s, minute) for s in syms]
        net, z = (np.column_stack([v[k] for v in x]) for k in (0, 1))
        ok = np.isfinite(z).sum(1) >= max(1, len(syms) / 2)
        with np.errstate(all="ignore"):
            return (np.where(ok, np.nansum(v, 1) / np.maximum(np.isfinite(v).sum(1), 1), np.nan) for v in (net, z))

    def cell(self, event: str, syms: tuple[str, ...], seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """by session: net bp, risk-scaled net, is event, exit clock of the event."""
        net, z, hit, clock = (np.full(len(self.days), np.nan) for _ in range(4))
        hit[:] = 0
        for d, t in zip(np.array(self.ev[event]["date"].to_list(), "datetime64[D]"), self.ev[event]["time_ny"]):
            k = np.searchsorted(self.days, d)
            if k < len(self.days) and self.days[k] == d:
                m = int(t[:2]) * 60 + int(t[3:]) - 5
                hit[k], clock[k] = 1, m
        for m in np.unique(clock[np.isfinite(clock)]).astype(int):
            a, b = self.group(syms, m)
            k = clock == m
            net[k], z[k] = 1e4 * a[k], b[k]
        i = np.flatnonzero(hit == 1)
        for k in i[np.isfinite(z[i])]:  # the position is closed before the news
            assert self.P.t[self.row[self.days[k], int(clock[k])]] < self.ev[event].filter(pl.col("date") == str(self.days[k]))["ts_ms"][0]
        return net, z, hit == 1, clock

    def score(self, event: str, syms: tuple[str, ...], years: tuple[int, int], draws: int = 5000) -> dict:
        net, z, hit, clock = self.cell(event, syms)
        inside = (self.year >= years[0]) & (self.year <= years[1])
        k = np.flatnonzero(hit & inside & np.isfinite(z))
        rng = np.random.default_rng(0)
        total, base = np.zeros(draws), 0.0
        for m, w in {(int(clock[q]), int(self.wday[q])) for q in k}:
            nn, zz = self.group(syms, m)
            pool = np.flatnonzero(inside & ~self.busy & (self.wday == w) & np.isfinite(zz))
            c = int(np.sum((clock[k] == m) & (self.wday[k] == w)))
            if len(pool) < c:  # a rare weekday
                pool = np.flatnonzero(inside & ~self.busy & np.isfinite(zz))
            total += np.array([zz[rng.choice(pool, c, replace=False)].sum() for _ in range(draws)])
            base += c * 1e4 * nn[pool].mean()
        obs = z[k].sum()
        y = self.year[k]
        return {"n": len(k), "events": int((hit & inside).sum()), "net_bp": float(net[k].mean()), "other_days_bp": float(base / len(k)), "win": float(np.mean(net[k] > 0)),
                "z": float(z[k].mean()), "t": float(z[k].mean() / z[k].std(ddof=1) * np.sqrt(len(k))), "sharpe": E.sharpe(np.where(hit, np.nan_to_num(z), 0)[inside]),
                "p": float((1 + np.sum(total >= obs)) / (1 + draws)), "years": {int(q): round(float(net[k][y == q].mean()), 1) for q in np.unique(y)}}


def gains(B: Book, event: str, syms: tuple[str, ...]) -> dict:
    """What a cell adds as fifth sleeve; same portfolio code as T00027."""
    _, z, hit, _ = B.cell(event, syms)
    x = np.where(hit, np.nan_to_num(z), 0) * E.UNIT
    ref = {q["id"]: q for q in map(json.loads, (ROOT / "research/trials.jsonl").read_text(encoding="utf-8").splitlines())}["T00021"]["folds"]["portfolio"]
    out = {}
    for nm, f, y0, yrs in (("2017-2019", "2017_2019", 2017, A.DEV_EVAL_YRS), ("2020-2024", "2017_2024", 2019, A.OOS_YRS)):
        q = np.load(ROOT / f"data/derived/fixes_5sleeves_{f}.npz")
        g = q["dates"].astype("datetime64[D]")
        gy = g.astype("datetime64[Y]").astype(int) + 1970
        w0 = gy >= y0
        g0, m, warm = g[w0], np.isin(gy[w0], yrs), gy[w0] <= 2019
        four = [q[f"{k}__cfd_real"][w0] for k in R.FOUR]
        at = {d: v for d, v in zip(B.days, x)}
        new = np.array([at.get(d, 0.0) for d in g0])
        o = out[nm] = {}
        for w, fn in (("InvVol120d", lambda u: A._inv_vol_series(u, 120)), ("EW", lambda u: A._ew_2019_scaled(u, warm))):  # noqa: B023
            old, five = E.sharpe(fn(four)[m]), E.sharpe(fn([*four, new])[m])
            if y0 == 2019 and abs(old - ref[f"{w}_cfd_real"]["sharpe"]) > 1e-6:
                sys.exit("T00021 not reproduced")
            o[w] = {"four": old, "five": five}
        o["gain"] = float(np.mean([v["five"] - v["four"] for v in o.values()]))
        o["corr"] = [round(float(np.corrcoef(new[m], v[m])[0, 1]), 2) for v in four]
    return out


def show(name: str, s: dict) -> None:
    print(f"{name:22s} n {s['n']:3d}/{s['events']:3d}  net {s['net_bp']:+6.1f} bp (other days {s['other_days_bp']:+5.1f})  win {s['win']:.0%}  t {s['t']:+.2f}  Sharpe {s['sharpe']:+.2f}  p {s['p']:.3f}  {s['years']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    B = Book()
    if a.check:
        for nm, (e, syms) in OWN.items():
            for y in ((2015, 2019), OOS):
                show(f"{nm} {y[0]}-{y[1]}", B.score(e, syms, y, 500))
        for e in EVENTS:
            for g, syms in GROUPS.items():
                _, z, hit, _ = B.cell(e, syms)
                print(f"{e:4s} {g:6s} trades by year", {int(y): f"{np.isfinite(z[hit & (B.year == y)]).sum()}/{(hit & (B.year == y)).sum()}" for y in range(2012, 2025)})
    if a.run:
        out: dict = {"part_a": {}, "part_b": {}, "gains": {}}
        for nm, (e, syms) in OWN.items():
            out["part_a"][nm] = B.score(e, syms, OLD)
            show(f"A {nm} 2012-2014", out["part_a"][nm])
        for e in EVENTS:
            for g, syms in GROUPS.items():
                o = out["part_b"][f"{e}|{g}"] = {"2012-2019": B.score(e, syms, DEV), "2020-2024": B.score(e, syms, OOS)}
                for k, s in o.items():
                    show(f"B {e} {g} {k[2:4]}-{k[7:]}", s)
                o["pass1"] = all(s["net_bp"] > 0 and s["p"] < 0.10 for s in o.values())
        for c, o in out["part_b"].items():
            if o["pass1"]:
                e, g = c.split("|")
                out["gains"][c] = gains(B, e, GROUPS[g])
                print(c, json.dumps(out["gains"][c]))
        out["accepted"] = [c for c, g in out["gains"].items() if all(v["gain"] >= 0.05 for v in g.values())]
        out["gate_pass"] = any(v[w]["five"] > 2.0 for c in out["accepted"] for v in [out["gains"][c]["2020-2024"]] for w in ("InvVol120d", "EW"))
        print("step 1:", [c for c, o in out["part_b"].items() if o["pass1"]], "| accepted:", out["accepted"])
        if a.record:
            print("recorded", R.record("PRE_EVENT_BREADTH", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 12, "events": EVENTS, "groups": {k: list(v) for k, v in GROUPS.items()}},
                                       out, seeds=[0], note="Holding before fomc, cpi, nfp in markets the sleeves do not hold; plus the two sleeves on 2012-2014."))


if __name__ == "__main__":
    main()
