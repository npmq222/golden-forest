#!/usr/bin/env python3
"""EUR and JPY overnight policy rates -> research/calendar/policy_rates.csv (one row per change; cut before the holdout).

EUR: ECB deposit facility rate, data-api.ecb.europa.eu (free, no key), by date of effect. Decisions are announced days earlier, so
     reading the rate in effect on a trade date is causal.
JPY: Bank of Japan decisions, entered by hand: -0.10% on policy balances from 2016-02-16, 0-0.1% call rate from 2024-03-21
     (upper bound used), 0.25% from 2024-08-01. Before 2016 the 0-0.1% target is taken as 0.
"""

import csv
import io
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest.seal import is_holdout_month  # noqa: E402

URL = "https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV?startPeriod=2010-01-01&endPeriod=2024-12-31&format=csvdata&detail=dataonly"
JPY = [("2010-01-01", 0.0), ("2016-02-16", -0.10), ("2024-03-21", 0.10), ("2024-08-01", 0.25)]


def main() -> None:
    with urllib.request.urlopen(URL, timeout=60) as r:
        obs = [(x["TIME_PERIOD"], float(x["OBS_VALUE"])) for x in csv.DictReader(io.TextIOWrapper(r, encoding="utf-8"))]
    if any(is_holdout_month(d[:7]) for d, _ in obs):
        raise PermissionError("holdout month in the answer")
    if obs != sorted(obs) or obs[-1][0] != "2024-12-31":
        raise RuntimeError("unexpected order or end date")
    eur = [o for i, o in enumerate(obs) if i == 0 or o[1] != obs[i - 1][1]]
    out = ROOT / "research/calendar/policy_rates.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["currency", "effective_date", "rate_pct"])
        w.writerows([("EUR", *o) for o in eur] + [("JPY", *o) for o in JPY])
    print(len(eur), "EUR changes,", len(JPY), "JPY changes ->", out.name)


if __name__ == "__main__":
    main()
