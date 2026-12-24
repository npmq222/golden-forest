#!/usr/bin/env python3
"""
Daily context series with a causal availability time, cut before the holdout.

    fetch_daily.py [--sources treasury vix vxn putcall cot]

Each output row has `date` (the day the value describes) and `available_ms` (UTC ms from which a decision may read it,
set conservatively). Rows whose date or available_ms falls in a holdout are dropped before anything is written; the
downloaded files are not kept (they run into the holdout), only their SHA-256.

Sources (2026-12-19; FRED is unreachable from this machine, so yields come from the Treasury, FRED's own source):
    treasury  home.treasury.gov daily par yield curve, one CSV per year: 3 Mo, 2 Yr, 10 Yr (percent).
              Published late afternoon NY; available from the next NY day 08:00.
    vix, vxn, vix3m  cdn.cboe.com daily OHLC of VIX, VXN and VIX3M (from 2009-09). Close known at 16:15 NY; available that day 16:30 NY.
    putcall   cdn.cboe.com total and equity put/call ratio archives (end 2019-10-04: later data is not in a file).
              Available the next NY day 08:00.
    cot       cftc.gov legacy futures-only COT, one zip per year: open interest, non-commercial and commercial long and
              short, by CFTC contract code. Positions as of Tuesday, released Friday 15:30 NY; available Friday 16:00
              NY, moved to the next business day 16:00 when Friday is a federal holiday. Reports delayed by the 2013 and
              2018-2019 shutdowns are made available only after the catch-up ended (see SHUTDOWN_CATCHUP; conservative).
AAII sentiment is not fetched: aaii.com refuses the download without a login.

Output: data/daily/<source>.parquet (git-ignored); research/manifests/daily.jsonl (rows, date range, SHA-256s).
"""

import argparse
import csv
import datetime
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest.calendar import is_us_business_day, ny_ms  # noqa: E402
from goldenforest.seal import load_seal  # noqa: E402

OUT = ROOT / "data" / "daily"
MANIFEST = ROOT / "research" / "manifests" / "daily.jsonl"
FIRST_YEAR = 2008
UA = {"User-Agent": "Mozilla/5.0 (research data download)"}
COT_CODES = {  # CFTC contract market code -> short name
    "13874A": "es", "209742": "nq", "124603": "ym", "088691": "gold", "099741": "eur", "097741": "jpy",
    "098662": "dxy", "043602": "ty10", "067651": "wti",
}
# report dates (Tuesdays) whose release was delayed by a government shutdown -> conservative date they were all out
SHUTDOWN_CATCHUP = [
    (datetime.date(2013, 9, 24), datetime.date(2013, 10, 15), datetime.date(2013, 11, 8)),
    (datetime.date(2018, 12, 18), datetime.date(2019, 1, 29), datetime.date(2019, 3, 8)),
]


def get(url: str) -> bytes:
    r = requests.get(url, headers=UA, timeout=120, allow_redirects=True)
    r.raise_for_status()
    return r.content


def next_day_8(d: datetime.date) -> int:
    return ny_ms(d + datetime.timedelta(days=1), 8)


def treasury(last_year: int) -> tuple[pl.DataFrame, list[str]]:
    frames, hashes = [], []
    for y in range(FIRST_YEAR, last_year + 1):
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
               f"{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")
        raw = get(url)
        hashes.append(hashlib.sha256(raw).hexdigest())
        d = pl.read_csv(io.BytesIO(raw), infer_schema_length=0)
        frames.append(d.select(pl.col("Date").str.strptime(pl.Date, "%m/%d/%Y").alias("date"),
                               *[pl.col(c).cast(pl.Float64, strict=False).alias(n)
                                 for c, n in [("3 Mo", "y3m"), ("2 Yr", "y2"), ("10 Yr", "y10")]]))
    d = pl.concat(frames).sort("date")
    return d.with_columns(pl.col("date").map_elements(next_day_8, return_dtype=pl.Int64).alias("available_ms")), hashes


def cboe_index(name: str) -> tuple[pl.DataFrame, list[str]]:
    raw = get(f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv")
    d = pl.read_csv(io.BytesIO(raw))
    d = d.select(pl.col("DATE").str.strptime(pl.Date, "%m/%d/%Y").alias("date"),
                 *[pl.col(c).cast(pl.Float64).alias(c.lower()) for c in ("OPEN", "HIGH", "LOW", "CLOSE")])
    d = d.with_columns(pl.col("date").map_elements(lambda x: ny_ms(x, 16, 30), return_dtype=pl.Int64).alias("available_ms"))
    return d.sort("date"), [hashlib.sha256(raw).hexdigest()]


def putcall() -> tuple[pl.DataFrame, list[str]]:
    out, hashes = None, []
    for kind in ("total", "equity"):
        raw = get(f"https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{kind}pc.csv")
        hashes.append(hashlib.sha256(raw).hexdigest())
        lines = raw.decode("utf-8", "replace").splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith("DATE"))
        d = pl.read_csv(io.StringIO("\n".join(lines[start:])), infer_schema_length=0)
        d = d.select(pl.col("DATE").str.strip_chars().str.strptime(pl.Date, "%m/%d/%Y").alias("date"),
                     pl.col("P/C Ratio").str.strip_chars().cast(pl.Float64).alias(f"pc_{kind}"),
                     pl.col("TOTAL").str.strip_chars().cast(pl.Int64).alias(f"vol_{kind}"))
        out = d if out is None else out.join(d, on="date", how="full", coalesce=True)
    out = out.sort("date")
    return out.with_columns(pl.col("date").map_elements(next_day_8, return_dtype=pl.Int64).alias("available_ms")), hashes


def cot_available(report: datetime.date) -> int:
    for a, b, catchup in SHUTDOWN_CATCHUP:
        if a <= report <= b:
            return ny_ms(catchup, 16)
    d = report + datetime.timedelta(days=3)  # Friday
    while not is_us_business_day(d):
        d += datetime.timedelta(days=1)
    return ny_ms(d, 16)


def cot(last_year: int) -> tuple[pl.DataFrame, list[str]]:
    frames, hashes = [], []
    cols = {"CFTC Contract Market Code": "code", "As of Date in Form YYYY-MM-DD": "date",
            "Open Interest (All)": "oi", "Noncommercial Positions-Long (All)": "nc_long",
            "Noncommercial Positions-Short (All)": "nc_short", "Commercial Positions-Long (All)": "c_long",
            "Commercial Positions-Short (All)": "c_short"}
    for y in range(FIRST_YEAR, last_year + 1):
        raw = get(f"https://www.cftc.gov/files/dea/history/deacot{y}.zip")
        hashes.append(hashlib.sha256(raw).hexdigest())
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            txt = z.read(z.namelist()[0])
        # fields look like `"WHEAT - CHICAGO BOARD OF TRADE" ,`: a space after the closing quote, which the csv module
        # tolerates and polars does not
        rows = list(csv.reader(io.StringIO(txt.decode("latin-1"))))
        head = [h.strip() for h in rows[0]]
        idx = {v: head.index(k) for k, v in cols.items()}
        d = pl.DataFrame({v: [r[i].strip() for r in rows[1:] if len(r) > i] for v, i in idx.items()})
        frames.append(d.filter(pl.col("code").is_in(list(COT_CODES))))
    d = pl.concat(frames).with_columns(
        pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
        pl.col("code").replace_strict(COT_CODES).alias("market"),
        *[pl.col(c).cast(pl.Int64) for c in ("oi", "nc_long", "nc_short", "c_long", "c_short")]).drop("code")
    d = d.unique(["market", "date"]).sort("market", "date")
    return d.with_columns(pl.col("date").map_elements(cot_available, return_dtype=pl.Int64).alias("available_ms")), hashes


def fred_series(series_id: str, last_date: datetime.date, avail_fn) -> tuple[pl.DataFrame, list[str]]:
    import os
    k = os.environ.get("FRED_API_KEY")
    if not k and sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "FRED_API_KEY")[0]
    if not k:
        sys.exit("FRED_API_KEY is not set")
    r = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id,
            "api_key": k,
            "file_type": "json",
            "observation_start": f"{FIRST_YEAR}-01-01",
            "observation_end": last_date.isoformat(),
        },
        headers=UA,
        timeout=60,
    )
    r.raise_for_status()
    raw = r.content
    obs = r.json()["observations"]
    rows = []
    for o in obs:
        v = o["value"]
        if v == "." or v == "":
            continue
        rows.append((datetime.date.fromisoformat(o["date"]), float(v)))
    d = pl.DataFrame(rows, schema=["date", "value"], orient="row").sort("date")
    d = d.with_columns(pl.col("date").map_elements(avail_fn, return_dtype=pl.Int64).alias("available_ms"))
    return d, [hashlib.sha256(raw).hexdigest()]


def next_bday_offset_8(d: datetime.date, days: int) -> int:
    x = d + datetime.timedelta(days=days)
    while not is_us_business_day(x):
        x += datetime.timedelta(days=1)
    return ny_ms(x, 8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--sources",
        nargs="+",
        default=["treasury", "vix", "vxn", "putcall", "cot"],
    )
    args = ap.parse_args()
    seal = load_seal()
    h1 = seal.holdout_1[0]
    last_year = h1.year - 1
    last_date = h1 - datetime.timedelta(days=1)
    OUT.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if MANIFEST.exists():
        done = {json.loads(l)["source"]: json.loads(l) for l in MANIFEST.read_text(encoding="utf-8").splitlines()}
    loaders = {
        "treasury": lambda: treasury(last_year),
        "vix": lambda: cboe_index("VIX"),
        "vxn": lambda: cboe_index("VXN"),
        "vix3m": lambda: cboe_index("VIX3M"),
        "putcall": putcall,
        "cot": lambda: cot(last_year),
        # Group 12 FRED series (features_proposal.md). BAMLH0A0HYM2 starts 2023-12-19 (ICE rolling window), skipped for 2015-2023 gap.
        "fred_t5yie": lambda: fred_series("T5YIE", last_date, next_day_8),
        "fred_t10yie": lambda: fred_series("T10YIE", last_date, next_day_8),
        "fred_nfci": lambda: fred_series("NFCI", last_date, lambda d: next_bday_offset_8(d, 6)),      # Fri obs -> Thu 08:00 NY (rel Wed)
        "fred_stlfsi4": lambda: fred_series("STLFSI4", last_date, lambda d: next_bday_offset_8(d, 7)),  # Fri obs -> Fri 08:00 NY (rel Thu 17:30 NY)
        "fred_usepuindxd": lambda: fred_series("USEPUINDXD", last_date, lambda d: next_bday_offset_8(d, 2)),  # daily news -> +2d 08:00 NY conservative
    }
    for src in args.sources:
        d, hashes = loaders[src]()
        d = d.filter((pl.col("date") < h1) & (pl.col("available_ms") < seal.start_ms)
                     & (pl.col("date") >= datetime.date(FIRST_YEAR, 1, 1)))
        dst = OUT / f"{src}.parquet"
        d.write_parquet(dst)
        done[src] = {"source": src, "rows": d.height, "first": str(d["date"].min()), "last": str(d["date"].max()),
                     "columns": d.columns, "download_sha256": hashes, "retrieved": datetime.date.today().isoformat(),
                     "parquet": dst.relative_to(ROOT).as_posix(),
                     "parquet_sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
        print(f"{src}: {d.height} rows {done[src]['first']}..{done[src]['last']}", flush=True)
    MANIFEST.write_text("".join(json.dumps(done[k], sort_keys=True) + "\n" for k in sorted(done)), encoding="utf-8")


if __name__ == "__main__":
    main()
