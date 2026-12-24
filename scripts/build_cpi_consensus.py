"""
One row per US CPI release (2013-08 .. 2024-12): the consensus known the evening before, the last Cleveland Fed nowcast dated before the release day,
and the first print. No prices.

    python scripts/build_cpi_consensus.py DIR      # DIR holds raw/cr_0..2.csv and nowcast_2013_2024.csv; writes cpi_consensus_2013_2024.csv
"""

import csv
import re
import sys
from pathlib import Path

NUM = r"(?:an? )?(?:of )?(-?\d*\.\d+|\d+)\s?%"
DOWN = r"(?:decrease|decline|drop|fall)"


def headline(s: str) -> float | None:
    """Month-over-month consensus for headline CPI from the first sentence that has one."""
    s = s[s.lower().index("consensus"):] if "consensus" in s.lower() else ""
    s = re.split(r"\d{1,2}:\d\d [AP]M|-----", s)[0]
    if m := re.match(r"consensus is (?:for |that )?(?:a |an )?(?:0\.0% change|no change|unchanged|CPI (?:to be |will be )?unchanged|CPI to be flat)", s, re.I):
        return 0.0
    if m := re.match(rf"consensus is (?:for |that )?(?:CPI (?:to|will) )?{NUM}? ?(increase|gain|rise|{DOWN}) (?:in|of|for) (?:the )?(?:headline )?(?:CPI|prices)", s, re.I):
        if m.group(1):
            return float(m.group(1)) * (-1 if re.match(DOWN, m.group(2), re.I) else 1)
    if m := re.match(rf"consensus is (?:for |that )?(?:headline )?CPI (?:to|will) (?:be )?(increase|rise|up|down|{DOWN}) (?:by )?{NUM}", s, re.I):
        return float(m.group(2)) * (-1 if re.match(DOWN + "|down", m.group(1), re.I) else 1)
    return None


def main(d: Path) -> None:
    ev = [r for r in csv.DictReader(open(Path(__file__).parents[1] / "research/calendar/events.csv", encoding="utf-8")) if r["event"] == "cpi" and "2013-08-01" <= r["date"] <= "2024-12-31"]
    post = [r for i in range(3) for r in csv.DictReader(open(d / f"raw/cr_{i}.csv", encoding="utf-8")) if r["published"]]
    now: dict[str, dict[str, list]] = {}
    for r in csv.DictReader(open(d / "nowcast_2013_2024.csv", encoding="utf-8")):
        now.setdefault(r["series"], {}).setdefault(r["target_month"], []).append((r["date"], float(r["value"])))
    first = {v[0][0]: (m, v[0][1]) for m, v in now["Actual CPI Inflation"].items()}  # release day -> month, first print
    out, bad = [], []
    for e in sorted(ev, key=lambda e: e["date"]):
        rel = e["date"]
        if rel not in first:
            bad.append((rel, "no first print", e.get("scheduled"), e.get("window_min")))
            continue
        month, actual = first[rel]
        ps = sorted(((p["published"], p["updated"], headline(p["sentence"]), p["title"], p["sentence"][:150]) for p in post if p["release"] == rel), key=lambda x: x[0])
        got = [p for p in ps if p[2] is not None]
        nc = [x for x in now["CPI Inflation"].get(month, []) if x[0] < rel]
        if not got or not nc:
            bad.append((rel, "no consensus" if not got else "no nowcast", [p[3:] for p in ps]))
            continue
        out.append([rel, e["ts_ms"], month, got[-1][2], got[-1][0], got[-1][1], got[0][2], len(got), nc[-1][1], nc[-1][0], actual, round(actual + 1e-9, 1)])
    with open(d / "cpi_consensus_2013_2024.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["release", "ts_ms", "month", "consensus", "published", "updated", "consensus_first", "n_posts", "nowcast", "nowcast_date", "actual", "actual_1dp"], *out])
    print(len(out), "releases written;", len(set(first) - {o[0] for o in out}), "first prints without a row:", sorted(set(first) - {o[0] for o in out}))
    for b in bad:
        print(b)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
