#!/usr/bin/env python3
"""US Treasury note/bond auction schedule -> research/calendar/treasury_auctions.csv (free, no key: api.fiscaldata.treasury.gov).

Schedule only (dates, tenor, reopening, competitive closing time); no auction result is requested. Cut before the holdout.
"""

import csv
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest.seal import is_holdout_month  # noqa: E402

URL = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query"
FIRST, LAST = "2011-01-01", "2024-12-31"
COLS = ["security_type", "original_security_term", "reopening", "inflation_index_security", "floating_rate", "announcemt_date", "auction_date", "closing_time_comp"]


def main() -> None:
    q = {"filter": f"security_type:in:(Note,Bond),auction_date:gte:{FIRST},auction_date:lte:{LAST}", "fields": ",".join(COLS), "sort": "auction_date", "page[size]": "5000"}
    with urllib.request.urlopen(f"{URL}?{urllib.parse.urlencode(q)}", timeout=60) as r:
        j = json.load(r)
    rows = j["data"]
    if j["meta"]["total-count"] != len(rows):
        raise RuntimeError("more than one page")
    if any(is_holdout_month(x["auction_date"][:7]) for x in rows):
        raise PermissionError("holdout month in the answer")
    out = ROOT / "research/calendar/treasury_auctions.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "auctions ->", out.name)


if __name__ == "__main__":
    main()
