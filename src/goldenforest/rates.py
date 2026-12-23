"""Overnight policy rate of the non-USD leg, for the financing of EURUSD and USDJPY (research/calendar/policy_rates.csv)."""

from __future__ import annotations

import bisect
import csv
import datetime
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOREIGN_LEG = {"EURUSD": "EUR", "USDJPY": "JPY"}


@lru_cache(maxsize=1)
def _table() -> dict[str, tuple[list[datetime.date], list[float]]]:
    out: dict[str, tuple[list[datetime.date], list[float]]] = {}
    with (ROOT / "research" / "calendar" / "policy_rates.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d, v = out.setdefault(r["currency"], ([], []))
            d.append(datetime.date.fromisoformat(r["effective_date"]))
            v.append(float(r["rate_pct"]))
    return out


def foreign_rate_pct(symbol: str, date: datetime.date) -> float:
    """Rate (percent a year) in effect on `date`; 0.0 for symbols without a table (their swap still ignores the foreign leg)."""
    cur = FOREIGN_LEG.get(symbol)
    if cur is None:
        return 0.0
    d, v = _table()[cur]
    i = bisect.bisect_right(d, date) - 1
    if i < 0:
        raise ValueError(f"no {cur} policy rate on {date}")
    return v[i]
