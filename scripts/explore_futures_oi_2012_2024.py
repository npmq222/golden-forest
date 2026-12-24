"""
Do open interest and real volume of CME futures say where FX, metals and US indices go in the next day or week?

    python scripts/explore_futures_oi_2012_2024.py --check          the open interest table against the CFTC reports, and causality; no price result
    python scripts/explore_futures_oi_2012_2024.py --run [--record] both periods, once

Canopy's `oi_chg`, `oi_ret_prod` and `rel_volume` are the model. Decision at 15:55 New York of day X with the figures of session X-1
(scripts/build_futures_oi.py); entry one minute later in the CFD or spot pair of the 5-minute panel; holding 1 or 5 weekdays.
g = d_oi / oi_prev; z() = minus the mean, over the standard deviation, of the 250 (oi20) or 60 days up to X; ret = return 16:00 to 16:00 of the same
session(s), in daily volatilities. Seven signals, the sign as written:
    oi1 oi5 oi20   z of g summed over 1, 5, 20 sessions; minus for USDJPY, USDCAD, USDCHF, where the future is the other currency
    co1 co5        ret x z(g): new positions confirm the move, closed positions undo it
    vr1 vr5        ret x z(log volume)
x 2 holding times x 3 groups (6 FX, 2 metals, 3 indices) = 42 cells.

Rule, committed before the run:
    1. 2012-2019 picks the direction: a cell goes on when its two-sided p is below 0.05 (whole-week shifts), turned round if its ic is negative.
    2. In that direction 2020-2024 must give ic > 0, p < 0.10 and at least three positive years of five.
    3. Tradable: net a trade > 0 in both periods, on all decisions or on the stronger half (the same choice in both).
By luck about 42 x 0.05 x 0.10 = 0.2 cells pass 1 and 2. Nothing passes 3: open interest and daily volume are closed as direction signals, no re-tuning.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest import feature_lab as L  # noqa: E402

PANEL, OI = ROOT / "data" / "derived" / "feature_lab_2011_2024", ROOT / "data" / "derived" / "futures_oi_daily.parquet"
MAP = {"6E": ("EURUSD", 1), "6J": ("USDJPY", -1), "6B": ("GBPUSD", 1), "6A": ("AUDUSD", 1), "6C": ("USDCAD", -1), "6S": ("USDCHF", -1),
       "GC": ("XAUUSD", 1), "SI": ("XAGUSD", 1), "ES": ("USA500IDXUSD", 1), "NQ": ("USATECHIDXUSD", 1), "YM": ("USA30IDXUSD", 1)}
GROUPS = {"fx": ("6E", "6J", "6B", "6A", "6C", "6S"), "metal": ("GC", "SI"), "index": ("ES", "NQ", "YM")}
SIGNALS, HOLD = ("oi1", "oi5", "oi20", "co1", "co5", "vr1", "vr5"), ("1d", "5d")
DEV, OOS = ("2012-01-01", "2019-12-31"), ("2020-01-01", "2024-12-31")


def z(x: pd.Series, n: int) -> pd.Series:
    r = x.rolling(n, min_periods=2 * n // 3)
    return (x - r.mean()) / r.std()


def signals(P: L.Panel, oi: pd.DataFrame, root: str) -> pd.DataFrame:
    """index: decision row in the panel; one column a signal."""
    sym, sg = MAP[root]
    wd = (P.date.astype("datetime64[D]").view("int64") - 4) % 7 < 5  # Monday to Friday
    dec, close = np.flatnonzero(wd & (P.minute == 955)), np.flatnonzero(wd & (P.minute == 960))
    o = oi[oi.root == root].set_index("day").sort_index()
    o.index = pd.DatetimeIndex(o.index)
    o = o[~((o.d_oi == 0) & (o.volume == o.volume.shift(1)))]  # the same figures sent again after a holiday
    g = o.d_oi / o.oi_prev.where(o.oi_prev > 0)
    v = np.log(o.volume.where(o.volume > 0))
    f = pd.DataFrame({"g1": z(g, 60), "g5": z(g.rolling(5).sum(), 60), "g20": z(g.rolling(20).sum(), 250),
                      "v1": z(v, 60), "v5": z(np.log(o.volume.rolling(5).sum().where(lambda q: q > 0)), 60)})
    mid = pd.Series(np.log(P.mid(sym)[close]), index=pd.DatetimeIndex(P.date[close]))
    day = pd.DatetimeIndex(P.date[dec])
    mid = mid.reindex(mid.index.union(day))  # at 15:55 the 16:00 row of the day itself does not exist yet
    r1, r5 = mid.diff().shift(1), mid.diff(5).shift(1)  # session X-1, sessions X-5 .. X-1
    f, r1, r5 = f.reindex(day), r1.reindex(day), r5.reindex(day)
    sig = pd.Series(P.f["sig"][dec, P.s(sym)].astype(float), index=day)
    out = pd.DataFrame({"oi1": sg * f.g1, "oi5": sg * f.g5, "oi20": sg * f.g20, "co1": r1 / sig * f.g1, "co5": r5 / sig / 5**0.5 * f.g5,
                        "vr1": r1 / sig * f.v1, "vr5": r5 / sig / 5**0.5 * f.v5})
    out.index = dec
    return out


def build(P: L.Panel, oi: pd.DataFrame) -> dict:
    last = P.date[-1]
    oi = oi[pd.DatetimeIndex(oi.day) <= pd.Timestamp(last)]
    f = {r: signals(P, oi, r) for r in MAP}
    out = {}
    for grp, roots in GROUPS.items():
        i = np.concatenate([f[r].index.to_numpy() for r in roots])
        s = np.concatenate([np.full(len(f[r]), P.s(MAP[r][0])) for r in roots])
        for n in SIGNALS:
            v = np.concatenate([f[r][n].to_numpy() for r in roots])
            for h in HOLD:
                out[f"{grp}|{n}|{h}"] = (i, s, v, h)
    return out


def cell(name: str) -> dict:
    P = L.load(PANEL)
    i, s, v, h = build(P, pd.read_parquet(OI))[name]
    a = L.evaluate(P, i, s, v, h, *DEV)
    turn = -1 if a["ic"] < 0 else 1
    if turn < 0:
        a = L.evaluate(P, i, s, -v, h, *DEV)
    b = L.evaluate(P, i, s, turn * v, h, *OOS)
    first = min(1.0, 2 * a["p"]) < 0.05
    second = first and b["ic"] > 0 and b["p"] < 0.10 and sum(x > 0 for x in b["years"].values()) >= 3
    trade = second and ((a["net"] > 0 and b["net"] > 0) or (a["strong_net"] > 0 and b["strong_net"] > 0))
    return {"cell": name, "turn": turn, "dev": a, "oos": b, "pass1": bool(first), "pass2": bool(second), "tradable": bool(trade)}


def check() -> None:
    P, oi = L.load(PANEL), pd.read_parquet(OI)
    L.check_causal(P, lambda Q: build(Q, oi))
    print("causal: values do not change when later data is removed")
    c = pd.read_parquet(ROOT / "data" / "daily" / "cot.parquet")
    for root, m in {"ES": "es", "NQ": "nq", "YM": "ym", "GC": "gold", "6E": "eur", "6J": "jpy"}.items():
        k = c[c.market.str.lower().str.startswith(m)]
        if not len(k):
            print(root, "no market in", sorted(c.market.unique()))
            continue
        d = oi[oi.root == root].copy()
        d["day"] = pd.to_datetime(d.day)
        k = k.assign(day=pd.to_datetime(k.date) + pd.Timedelta(days=1)).merge(d, on="day", suffixes=("_cot", ""))  # Tuesday's figure is known on Wednesday
        k = k[k.day.dt.dayofweek == 2]
        q = k.oi / k.oi_cot
        print(root, k.market.iloc[0], len(k), "weeks, ratio to the CFTC open interest: median %.4f, 1%% %.4f, 99%% %.4f; corr of weekly change %.3f" %
              (q.median(), q.quantile(0.01), q.quantile(0.99), k.oi.pct_change().corr(k.oi_cot.pct_change())))
    n = oi.assign(y=pd.to_datetime(oi.day).dt.year).groupby(["root", "y"]).size().unstack()
    print("days a year\n", n.to_string())


def run(do_record: bool) -> None:
    names = [f"{g}|{n}|{h}" for g in GROUPS for n in SIGNALS for h in HOLD]
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(cell, names, chunksize=4))
    for r in sorted(rows, key=lambda r: r["dev"]["p"]):
        a, b = r["dev"], r["oos"]
        print(f"{'TRADABLE' if r['tradable'] else 'pass2' if r['pass2'] else 'pass1' if r['pass1'] else '-':9s}{r['cell']:16s} turn {r['turn']:+d} | 12-19 n {a['n']} ic {a['ic']:+.4f} p1 {a['p']:.3f} "
              f"gross {a['gross']:+.1f} net {a['net']:+.1f} strong {a['strong_net']:+.1f} | 20-24 n {b['n']} ic {b['ic']:+.4f} p {b['p']:.3f} sd {b['null_sd']:.3f} gross {b['gross']:+.1f} net {b['net']:+.1f} strong {b['strong_net']:+.1f} yrs {list(b['years'].values())}")
    n1, n2, n3 = (sum(r[k] for r in rows) for k in ("pass1", "pass2", "tradable"))
    same = np.mean([r["oos"]["ic"] > 0 for r in rows])
    print(f"pass1 {n1} of 42 (2.1 by luck) | pass2 {n2} | tradable {n3} | same direction in both periods {same:.0%}")
    if do_record:
        from goldenforest.trials import record
        from goldenforest.validate import log_dev
        log_dev("futures_oi", Path(__file__).name, 42, "2012-2019", f"{n1} of 42 cells with two-sided p < 0.05")
        print("recorded", record("FUTURES_OI", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": 42, "cells": names}, {"cells": rows, "gate_pass": False}, seeds=[],
                                 note="open interest and volume of CME futures, direction from 2012-2019; per-decision scores, no portfolio"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    check() if a.check else run(a.record) if a.run else ap.print_help()
