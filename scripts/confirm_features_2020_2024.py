"""
The 22 finalists of the feature hunt (found on 2012-2016, scored once on 2017-2019) on 2020-2024. Same features.py files, nothing re-fitted.

    python scripts/confirm_features_2020_2024.py --panel      five-minute panel of 19 symbols, 2011-09 .. 2024-12, and the daily inputs cut before 2025
    python scripts/confirm_features_2020_2024.py --run        one run, one row in research/trials.jsonl

Rule, committed before the run:
    survives   ic > 0 and p < 0.10 on 2020-2024, ic > 0 in at least three of the five years, and ic > 0 on 2017-2019
    tradable   survives, and the net result a trade is positive on 2017-2019 and on 2020-2024
With no real effect about 0.10 x 22 = 2.2 pass the p line by luck; the sign conditions lower that. Only a tradable feature goes on to a daily sleeve.
Financing is a flat 0.6 bp a night, too low for long index positions in 2022-2024: a tradable one-day or longer feature is scored again with real rates.
The put/call file of Cboe ends in October 2019, so `putcall_extreme` cannot be scored.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_feature_lab as B  # noqa: E402
import confirm_features_2017_2019 as C  # noqa: E402

from goldenforest import feature_lab as L  # noqa: E402

LAB = ROOT / "data" / "derived" / "feature_lab"
OUT = ROOT / "data" / "derived" / "feature_lab_2011_2024"
HUNT = ROOT / "research" / "hunt_2026-12-23"
CUT = int(dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)  # the holdout starts here
FIRST, LAST = "2020-01-01", "2024-12-31"
NAMES = ("cross", "fx", "gold", "index", "trader")


def _one(sym: str) -> str:
    B.OUT, B.CUT, B.END, B.YEARS = OUT, CUT, dt.date(2024, 12, 29), range(2011, 2025)
    return B.one(sym)


def _done(sym: str) -> bool:
    """A symbol file left complete by an interrupted build."""
    try:
        with np.load(OUT / f"_{sym}.npz") as z:
            return all(len(z[f]) for f in L.FIELDS)
    except Exception:
        return False


def panel() -> None:
    B.OUT, B.CUT, B.END, B.YEARS = OUT, CUT, dt.date(2024, 12, 29), range(2011, 2025)
    (OUT / "daily").mkdir(parents=True, exist_ok=True)
    g = B.grid()
    assert g["t"].max() < CUT
    np.savez(OUT / "grid.npz", **g)
    (OUT / "symbols.json").write_text(json.dumps(B.SYMBOLS))
    todo = [s for s in B.SYMBOLS if not _done(s)]
    with ProcessPoolExecutor(1, max_tasks_per_child=1) as ex:  # one at a time: a worker needs over 1 GB and the machine is shared
        for x in ex.map(_one, todo):
            print(x, flush=True)
    D = L.load(LAB)
    n = len(D.t) - 2  # the last bar of 2019 has no later quote in the Dev panel
    assert np.array_equal(g["t"][:n], D.t[:n]) and D.symbols == B.SYMBOLS
    for f in L.FIELDS:
        x = np.column_stack([np.load(OUT / f"_{s}.npz")[f] for s in B.SYMBOLS])
        assert np.array_equal(x[:n], D.f[f][:n], equal_nan=True), f
        np.save(OUT / f"{f}.npy", x)
    for s in B.SYMBOLS:
        (OUT / f"_{s}.npz").unlink()
    for p in sorted((LAB / "daily").iterdir()):
        if p.suffix == ".parquet":
            old = pl.read_parquet(p)
            new = pl.read_parquet(ROOT / "data" / "daily" / p.name).filter(pl.col("available_ms") < CUT)
            same = new.filter(pl.col("available_ms").is_between(old["available_ms"].min(), old["available_ms"].max())).sort("available_ms").select(old.columns).equals(old.sort("available_ms"))
            new.write_parquet(OUT / "daily" / p.name)
            print(p.name, "rows", len(old), "->", len(new), "same to 2019:", same)
        else:
            t = pl.read_csv(ROOT / "research" / "calendar" / "events.csv", infer_schema_length=0).filter(pl.col("date") < "2025-01-01")
            t.write_csv(OUT / "daily" / p.name)
            print(p.name, "rows", len(t), "last", t["date"].max())
    print("panel equals the Dev panel to 2019")


def hunter(n: str) -> list[dict]:
    P, D = L.load(OUT), L.load(LAB)
    spec = importlib.util.spec_from_file_location(f"hunt_{n}", HUNT / n / "features.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    full, dev = m.build(P, OUT / "daily"), m.build(D, LAB / "daily")
    C.FIRST, C.LAST = FIRST, LAST
    rows = []
    for k, (i, s, v, h) in full.items():
        i2, s2, v2, _ = dev[k]
        a = {(int(x), int(y)): z for x, y, z in zip(i, s, v)}
        lim = len(D.t) - 300
        d = [abs(a.get((int(x), int(y)), np.inf) - z) < 1e-6 + 1e-6 * abs(z) for x, y, z in zip(i2, s2, v2) if np.isfinite(z) and x < lim]
        r = {"hunter": n, "name": k, "h": h, "same_as_dev": round(float(np.mean(d)), 4)} | L.evaluate(P, i, s, v, h, FIRST, LAST, min_n=20)
        t = C.daily_t_p(P, i, s, v, h) if "ic" in r else None
        rows.append(r if t is None else r | {"p": t, "p_kind": "daily t"})
    return rows


def run() -> None:
    old = {(r["hunter"], r["name"]): r for r in json.loads((HUNT / "confirm.json").read_text())}
    with ProcessPoolExecutor(1, max_tasks_per_child=1) as ex:
        rows = [r for x in ex.map(hunter, NAMES) for r in x]
    for r in rows:
        o = old[(r["hunter"], r["name"])]
        r["ic_2017_2019"], r["net_2017_2019"], r["pass_2017_2019"] = o.get("ic"), o.get("net"), o.get("pass")
        r["survives"] = bool(r.get("ic", 0) > 0 and r.get("p", 1) < 0.10 and sum(x > 0 for x in r.get("years", {}).values()) >= 3 and (o.get("ic") or 0) > 0)
        r["tradable"] = bool(r["survives"] and r["net"] > 0 and (o.get("net") or 0) > 0)
    for r in sorted(rows, key=lambda r: r.get("p", 1)):
        print(f"{'TRADABLE' if r['tradable'] else 'survives' if r['survives'] else '-':9s}{r['hunter']}/{r['name']} h={r['h']} n {r['n']} ic {r.get('ic')} (17-19 {r['ic_2017_2019']}) p {r.get('p')} "
              f"years {list(r.get('years', {}).values())} gross {r.get('gross')} net {r.get('net')} (17-19 {r['net_2017_2019']}) same {r['same_as_dev']}")
    ics = [(r["ic"], r["ic_2017_2019"]) for r in rows if "ic" in r and r["ic_2017_2019"] is not None]
    print(len(ics), "scored;", sum(a > 0 for a, _ in ics), "with ic > 0;", sum(r["survives"] for r in rows), "survive;", sum(r["tradable"] for r in rows), "tradable")
    from goldenforest.trials import record
    print("recorded", record("HUNT_FINALISTS", {"oos_window": "2020-01-01..2024-12-31", "search_space_size": len(rows), "features": [f"{r['hunter']}/{r['name']}" for r in rows]},
                             {"features": rows, "gate_pass": False}, seeds=[], note="22 finalists found on 2012-2016, seen on 2017-2019; per-decision scores, no portfolio."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--run", action="store_true")
    a = ap.parse_args()
    panel() if a.panel else run() if a.run else ap.print_help()
