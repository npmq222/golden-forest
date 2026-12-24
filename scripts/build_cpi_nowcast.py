"""
Cleveland Fed daily nowcasts of monthly CPI and core CPI (month over month, percent), target months 2013-07 .. 2024-11, as published each day.

    python scripts/build_cpi_nowcast.py RAW_JSON OUT_CSV

RAW_JSON is nowcast_month.json, the file behind the chart on clevelandfed.org/indicators-and-data/inflation-nowcasting (free, 2013 on).
Charts for later target months are dropped before anything is computed.
"""

import csv
import datetime as dt
import json
import sys


def main(raw: str, out: str) -> None:
    rows = []
    for c in json.load(open(raw, encoding="utf-8-sig")):
        y, m = map(int, c["chart"]["subcaption"].split("-"))
        if (y, m) > (2024, 11):  # released in December 2024; later months belong to the holdout
            continue
        lab = [x["label"] for x in c["categories"][0]["category"]]
        days, prev = [], None
        for x in lab:
            if x[:2].isdigit():
                a, b = map(int, x.split("/"))
                d = dt.date(y + (1 if a < m else 0), a, b)
                assert prev is None or d > prev, (y, m, x)
                prev = d
                days.append(d.isoformat())
            else:
                days.append("mark:" + x)
        dates = [d for d in days if not d.startswith("mark:")]
        for s in c["dataset"]:
            v = [x.get("value", "") for x in s["data"]]
            v = v if len(v) == len(dates) else [q for q, d in zip(v, days) if not d.startswith("mark:")] if len(v) == len(days) else None
            assert v is not None, (y, m, s["seriesname"], len(s["data"]), len(dates), len(days))
            rows += [(f"{y}-{m:02d}", s["seriesname"], d, q) for d, q in zip(dates, v) if q != ""]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["target_month", "series", "date", "value"])
        w.writerows(rows)
    print(len(rows), "values;", len({r[0] for r in rows}), "target months;", sorted({r[1] for r in rows}))


if __name__ == "__main__":
    main(*sys.argv[1:])
