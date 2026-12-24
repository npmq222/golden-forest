"""
Official daily statistics of 12 CME futures (all expiries) from Databento: open interest, cleared volume, settlement price.

    python scripts/fetch_databento_stats.py            # price only
    python scripts/fetch_databento_stats.py --yes      # download what is missing (stops when the quote exceeds --limit)

Raw files: data/databento/statistics/<year>.dbn.zst, 2010-06-07 .. 2024-12-31. The end of a request is exclusive and nothing from 2025 on is asked for.
The API key is read from DATABENTO_API_KEY and never printed.
"""

import argparse
import datetime as dt
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import databento as db

from goldenforest.seal import load_seal

OUT = Path(__file__).resolve().parents[1] / "data" / "databento" / "statistics"
ROOTS = ("GC", "SI", "6E", "6J", "6B", "6A", "6C", "6S", "ES", "NQ", "YM", "RTY")


def request(year: int) -> dict:
    a, b = max(dt.date(year, 1, 1), dt.date(2010, 6, 7)), dt.date(year + 1, 1, 1)
    assert b <= load_seal().holdout_1[0], "holdout"
    return dict(dataset="GLBX.MDP3", schema="statistics", stype_in="parent", symbols=[f"{r}.FUT" for r in ROOTS], start=a.isoformat(), end=b.isoformat())


def main(yes: bool, limit: float) -> None:
    c = db.Historical(os.environ["DATABENTO_API_KEY"])
    years = [y for y in range(2010, 2025) if not (OUT / f"{y}.dbn.zst").exists()]
    with ThreadPoolExecutor(5) as ex:
        cost = sum(ex.map(lambda y: c.metadata.get_cost(**request(y)), years))
    print(f"{len(years)} years to fetch, quote {cost:.2f} USD")
    if not yes:
        return
    if cost > limit:
        raise SystemExit("over the limit, nothing downloaded")
    OUT.mkdir(parents=True, exist_ok=True)

    def get(y: int) -> str:
        tmp = OUT / f"{y}.part"
        tmp.unlink(missing_ok=True)
        c.timeseries.get_range(**request(y), path=tmp)
        tmp.rename(OUT / f"{y}.dbn.zst")
        return f"{y} {(OUT / f'{y}.dbn.zst').stat().st_size / 1e6:.0f} MB"

    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(get, years):
            print(r, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--limit", type=float, default=5.0)
    a = ap.parse_args()
    main(a.yes, a.limit)
