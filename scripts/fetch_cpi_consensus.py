"""
Pre-release CPI consensus as written on calculatedriskblog.com, for each US CPI release from 2013-08 to 2024-12.

    python scripts/fetch_cpi_consensus.py OUT_CSV PART PARTS

For each release it reads the blog's public feed for the 9 days before 08:30 New York and keeps only the sentence with the consensus,
with the post's publish and last-update times. One request at a time, one second apart. PART of PARTS splits the releases.
"""

import csv
import datetime as dt
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
FEED = "https://www.calculatedriskblog.com/feeds/posts/default?alt=json&max-results=100&published-min={}&published-max={}"


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(text)).replace("\xa0", " "))
    return [text[m.start():m.start() + 420] for m in re.finditer(r"Consumer Price Index", text)]


def main(out: str, part: int, parts: int) -> None:
    ev = [r["date"] for r in csv.DictReader(open(Path(__file__).parents[1] / "research/calendar/events.csv", encoding="utf-8")) if r["event"] == "cpi"]
    ev = sorted(d for d in ev if "2013-08-01" <= d <= "2024-12-31")
    rows = []
    for d in ev[part::parts]:
        t1 = dt.datetime.combine(dt.date.fromisoformat(d), dt.time(8, 29), NY)
        url = FEED.format((t1 - dt.timedelta(days=9)).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), t1.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research script)"}), timeout=40) as r:
            posts = json.load(r)["feed"].get("entry", [])
        for p in posts:
            pub = dt.datetime.fromisoformat(p["published"]["$t"])
            if not t1 - dt.timedelta(days=9) <= pub < t1:
                continue
            for s in sentences(p.get("content", p.get("summary", {})).get("$t", "")):
                if "consensus" in s.lower():
                    rows.append([d, pub.isoformat(), p["updated"]["$t"], p["title"]["$t"], s])
        if not any(r[0] == d for r in rows):
            rows.append([d, "", "", f"NONE of {len(posts)} posts", ""])
        time.sleep(1)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["release", "published", "updated", "title", "sentence"], *rows])
    print(part, len(ev[part::parts]), "releases;", len(rows), "rows;", [r[0] for r in rows if not r[1]])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
