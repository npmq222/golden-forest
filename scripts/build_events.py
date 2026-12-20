#!/usr/bin/env python3
"""
Calendar of scheduled macro releases and central-bank decisions, dev period only.

    build_events.py            (needs FRED_API_KEY in the environment or HKCU\\Environment)

FRED gives the date a release came out, not the time. Times are the agency's fixed release time (below). FRED's
FOMC release has a date for every day, and its housing release also holds the new home sales dates, so FOMC
statements come from federalreserve.gov instead (the year pages list them; each statement page says "For release at
h:mm a.m./p.m.", or "For immediate release" before about 2013, then fomc_time() gives the scheduled time), and
housing_starts drops the new home sales dates. Unscheduled statements are kept, flagged in `scheduled`. scripts/check_events.py checks each time against the price data.
Also: FOMC press conferences (Fed pages: 14:15 NY in 2011-2012, 14:30 from 2013); ECB monetary policy decisions
(ecb.europa.eu year lists: 13:45 Frankfurt until 2022-06-09, 14:15 from 2022-07-21, read off the EURUSD jumps) and
the ECB press conference 45 minutes later (14:30, then 14:45); BoJ decisions (boj.or.jp, from 2010) have no fixed
time (out when the meeting ends): ts_ms is 11:00 Tokyo and window_min = 180, so a rule must find the release in that
window itself; EIA weekly petroleum status report, Wednesday 10:30 NY, moved to Thursday 11:00 when a federal holiday
falls Monday to Wednesday and to Friday 11:00 when Christmas or New Year's Day is a Wednesday (rules read off WTI).
`time_source`: agency (fixed release time), fed_page (time printed on the statement), rule (schedule rule above),
window (BoJ).
Rows from the first holdout day on are dropped. Only the schedule is kept: no actual, consensus or surprise values.

Output: research/calendar/events.csv (event, family, date, time_ny, ts_ms, scheduled, time_source, window_min).
"""

import csv
import datetime
import os
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zoneinfo import ZoneInfo  # noqa: E402

from goldenforest.calendar import is_us_business_day, ny_ms  # noqa: E402
from goldenforest.seal import load_seal  # noqa: E402

OUT = ROOT / "research" / "calendar" / "events.csv"
FIRST = datetime.date(2008, 1, 1)
# FRED release id -> (event, family, NY release time)
RELEASES = {
    50: ("nfp", "A", (8, 30)),            # Employment Situation (BLS)
    10: ("cpi", "A", (8, 30)),            # Consumer Price Index (BLS)
    46: ("ppi", "A", (8, 30)),            # Producer Price Index (BLS)
    9: ("retail_sales", "A", (8, 30)),    # Advance Monthly Retail Sales (Census)
    53: ("gdp", "A", (8, 30)),            # Gross Domestic Product (BEA)
    54: ("pce", "A", (8, 30)),            # Personal Income and Outlays (BEA)
    180: ("jobless_claims", "A", (8, 30)),  # Unemployment Insurance Weekly Claims (DOL)
    27: ("housing_starts", "C", (8, 30)),   # New Residential Construction (Census)
    97: ("new_home_sales", "C", (10, 0)),   # New Residential Sales (Census)
    192: ("jolts", "C", (10, 0)),           # JOLTS (BLS)
    13: ("industrial_production", "C", (9, 15)),  # G.17 (Fed)
}
FED = "https://www.federalreserve.gov"
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}


def fomc_time(d: datetime.date) -> tuple[int, int]:
    """Statement time: 14:15 until 2011; 12:30 on press-conference days 2011-04-27..2012-12-12; 14:00 from 2013."""
    if d >= datetime.date(2013, 1, 1):
        return 14, 0
    if d >= datetime.date(2011, 4, 27) and d in PRESSER_2011_2012:
        return 12, 30
    return 14, 15


PRESSER_2011_2012 = {datetime.date(*x) for x in [
    (2011, 4, 27), (2011, 6, 22), (2011, 11, 2), (2012, 1, 25), (2012, 4, 25), (2012, 6, 20), (2012, 9, 13),
    (2012, 12, 12)]}


def fomc_statements(last: datetime.date) -> list[tuple[datetime.date, int, int, bool]]:
    """(date, hour, minute, scheduled) of each FOMC statement, FIRST..last."""
    pages = [f"{FED}/monetarypolicy/fomchistorical{y}.htm" for y in range(FIRST.year, 2021)]
    pages.append(f"{FED}/monetarypolicy/fomccalendars.htm")
    days = set()
    for url in pages:
        html = requests.get(url, headers=UA, timeout=60).text
        days |= set(re.findall(r"monetary/?(20\d{6})a\.htm", html))
        time.sleep(0.5)
    out = []
    for ds in sorted(days):
        d = datetime.datetime.strptime(ds, "%Y%m%d").date()
        if not FIRST <= d <= last:
            continue
        html = requests.get(f"{FED}/newsevents/pressreleases/monetary{ds}a.htm", headers=UA, timeout=60).text
        time.sleep(0.5)
        title = re.search(r"<title>([^<]+)", html)
        if not title or "FOMC statement" not in title.group(1):
            continue
        m = re.search(r"For release at (\d{1,2}):(\d{2}) ([ap])\.m\.", html)
        sched = fomc_time(d)
        if m:
            h = int(m.group(1)) % 12 + (12 if m.group(3) == "p" else 0)
            hm = (h, int(m.group(2)))
        else:
            hm = sched
        # scheduled meetings end on a Tuesday (one-day) or Wednesday at the scheduled time; 2008-03-11 (a Tuesday,
        # "immediate release") was the intermeeting TSLF announcement, released before the US open
        if d == datetime.date(2008, 3, 11):
            hm = (8, 30)
        out.append((d, *hm, (d.weekday() in (1, 2) or d in PRESSER_2011_2012) and hm == sched))
    return out


def local_ms(d: datetime.date, h: int, m: int, tz: str) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, h, m, tzinfo=ZoneInfo(tz)).timestamp() * 1000)


def ny_hm(ts: int) -> str:
    return datetime.datetime.fromtimestamp(ts / 1000, ZoneInfo("America/New_York")).strftime("%H:%M")


def fomc_pressers(last: datetime.date) -> list[datetime.date]:
    pages = [f"{FED}/monetarypolicy/fomchistorical{y}.htm" for y in range(2011, 2021)]
    pages.append(f"{FED}/monetarypolicy/fomccalendars.htm")
    days = set()
    for url in pages:
        days |= set(re.findall(r"fomcpresconf(20\d{6})\.htm", requests.get(url, headers=UA, timeout=60).text))
        time.sleep(0.5)
    out = [datetime.datetime.strptime(x, "%Y%m%d").date() for x in days]
    return sorted(d for d in out if FIRST <= d <= last)


def ecb_decisions(last: datetime.date) -> list[datetime.date]:
    days = set()
    for y in range(FIRST.year, last.year + 1):
        html = requests.get(f"https://www.ecb.europa.eu/press/govcdec/mopo/{y}/html/index_include.en.html",
                            headers=UA, timeout=60).text
        days |= {d for d, body in re.findall(r'<dt isoDate="([^"]+)">(.*?)</dd>', html, re.S)
                 if "Monetary policy decisions" in body}
        time.sleep(0.5)
    return sorted(d for d in map(datetime.date.fromisoformat, days) if FIRST <= d <= last)


def boj_decisions(last: datetime.date) -> list[datetime.date]:
    html = requests.get("https://www.boj.or.jp/en/mopo/mpmsche_minu/past.htm", headers=UA, timeout=60).text
    days = {datetime.date(2000 + int(a), int(b), int(c))
            for a, b, c in re.findall(r"mpr_20\d\d/k(\d\d)(\d\d)(\d\d)[a-z]?\.pdf", html)}
    return sorted(d for d in days if FIRST <= d <= last)


def eia_reports(last: datetime.date) -> list[tuple[datetime.date, int, int, bool]]:
    out = []
    monday = FIRST - datetime.timedelta(days=FIRST.weekday())
    while monday <= last:
        week = [monday + datetime.timedelta(days=i) for i in range(5)]
        if not any(is_us_business_day(x) for x in week):
            monday += datetime.timedelta(days=7)
            continue
        wed = week[2]
        if wed.month == 12 and wed.day == 25 or wed.month == 1 and wed.day == 1:
            out.append((week[4], 11, 0, False))
        elif any(not is_us_business_day(x) for x in week[:3]):
            out.append((week[3], 11, 0, False))
        else:
            out.append((wed, 10, 30, True))
        monday += datetime.timedelta(days=7)
    return [x for x in out if FIRST <= x[0] <= last]


def api_key() -> str:
    k = os.environ.get("FRED_API_KEY")
    if not k and sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "FRED_API_KEY")[0]
    if not k:
        sys.exit("FRED_API_KEY is not set")
    return k


def release_dates(rid: int, key: str, last: datetime.date) -> list[datetime.date]:
    out, offset = [], 0
    while True:
        r = requests.get("https://api.stlouisfed.org/fred/release/dates", timeout=60, params=dict(
            release_id=rid, api_key=key, file_type="json", realtime_start=FIRST.isoformat(),
            realtime_end=last.isoformat(), include_release_dates_with_no_data="false", limit=10000,
            offset=offset, sort_order="asc"))
        r.raise_for_status()
        j = r.json()
        out += [datetime.date.fromisoformat(x["date"]) for x in j["release_dates"]]
        offset += len(j["release_dates"])
        if offset >= j["count"] or not j["release_dates"]:
            return out
        time.sleep(0.5)


def main() -> None:
    key = api_key()
    seal = load_seal()
    last = seal.holdout_1[0] - datetime.timedelta(days=1)
    rows, dates = [], {}
    for rid, (event, family, t) in RELEASES.items():
        dates[event] = {d for d in release_dates(rid, key, last) if FIRST <= d <= last and d.weekday() < 5}
        time.sleep(0.5)
    dates["housing_starts"] -= dates["new_home_sales"]
    for rid, (event, family, (h, m)) in RELEASES.items():
        for d in sorted(dates[event]):
            rows.append((event, family, d.isoformat(), f"{h:02d}:{m:02d}", ny_ms(d, h, m), True, "agency", 0))
        print(f"{event}: {len(dates[event])} dates", flush=True)
    fomc = fomc_statements(last)
    rows += [("fomc", "B", d.isoformat(), f"{h:02d}:{m:02d}", ny_ms(d, h, m), s, "fed_page", 0) for d, h, m, s in fomc]
    print(f"fomc: {len(fomc)} statements, {sum(not x[3] for x in fomc)} unscheduled", flush=True)
    pc = fomc_pressers(last)
    for d in pc:
        h, m = (14, 15) if d.year < 2013 else (14, 30)
        rows.append(("fomc_presser", "B", d.isoformat(), f"{h:02d}:{m:02d}", ny_ms(d, h, m), True, "rule", 0))
    print(f"fomc_presser: {len(pc)}", flush=True)
    ecb = ecb_decisions(last)
    for d in ecb:
        h, m = (13, 45) if d < datetime.date(2022, 7, 1) else (14, 15)
        for ev, mm in (("ecb", m), ("ecb_presser", m + 45)):
            ts = local_ms(d, h + mm // 60, mm % 60, "Europe/Berlin")
            rows.append((ev, "B", d.isoformat(), ny_hm(ts), ts, True, "rule", 0))
    print(f"ecb: {len(ecb)}", flush=True)
    boj = boj_decisions(last)
    for d in boj:
        ts = local_ms(d, 11, 0, "Asia/Tokyo")
        rows.append(("boj", "B", d.isoformat(), ny_hm(ts), ts, True, "window", 180))
    print(f"boj: {len(boj)} (from {boj[0]})", flush=True)
    eia = eia_reports(last)
    rows += [("eia_crude", "A", d.isoformat(), f"{h:02d}:{m:02d}", ny_ms(d, h, m), s, "rule", 0) for d, h, m, s in eia]
    print(f"eia_crude: {len(eia)}, {sum(not x[3] for x in eia)} moved", flush=True)
    rows = [r for r in rows if r[4] < seal.start_ms]
    rows.sort(key=lambda r: (r[4], r[0]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["event", "family", "date", "time_ny", "ts_ms", "scheduled", "time_source", "window_min"])
        w.writerows(rows)
    print(f"{len(rows)} events -> {OUT.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
