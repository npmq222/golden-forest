"""
Daily prices of the monthly VIX futures (Cboe, free), one file per contract, contracts that expire by 2019-12-31 only.

    python scripts/fetch_vix_futures.py

Writes data/daily/vx_futures.parquet: date, expiry (final settlement day), open, high, low, close, settle, volume, oi.
Cboe has two sets of files, before and after 2013; they overlap in 2013 and each has gaps there, so both are read and a row with a
settlement price wins. A settlement of 0 with a last trade above 0 is replaced by the last trade.
Prices before 2007-03-26 were quoted at ten times the index and are divided by ten.
Expiry: the Wednesday 30 days before the third Friday of the next month, a day earlier when either day is a holiday.
"""

import datetime as dt
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "daily" / "vx_futures.parquet"
BASE = "https://cdn.cboe.com/"
NEW = BASE + "data/us/futures/market_statistics/historical_data/VX/VX_{}.csv"
OLD = BASE + "resources/futures/archive/volume-and-price/CFE_{}{:02d}_VX.csv"
LAST = dt.date(2019, 12, 31)
RESCALED = dt.date(2007, 3, 26)
COLS = {"Trade Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Settle": "settle",
        "Total Volume": "volume", "Open Interest": "oi"}


def expiry(year: int, month: int) -> dt.date:
    y, m = (year, month + 1) if month < 12 else (year + 1, 1)
    first = dt.date(y, m, 1)
    return first + dt.timedelta(days=(4 - first.weekday()) % 7 + 14 - 30)


def parse(text: str) -> pl.DataFrame:
    lines = text.lstrip("\ufeff").splitlines()
    k = next(i for i, x in enumerate(lines) if x.startswith("Trade Date"))
    n = lines[k].count(",") + 1
    rows = [",".join(x.split(",")[:n]) for x in lines[k:] if x.strip()]
    d = pl.read_csv(io.StringIO("\n".join(rows)), infer_schema=False).rename(lambda c: c.strip())
    d = d.select([pl.col(a).str.strip_chars().alias(b) for a, b in COLS.items()])
    f = "%Y-%m-%d" if "-" in d["date"][0] else "%m/%d/%Y"
    return d.with_columns(pl.col("date").str.to_date(f), *[pl.col(c).cast(pl.Float64) for c in list(COLS.values())[1:]])


def fetch(ym: tuple[int, int]) -> tuple[tuple[int, int], pl.DataFrame | None]:
    y, m = ym
    e = expiry(y, m)
    sets = [[NEW.format(e - dt.timedelta(days=k)) for k in (0, 1, 2)]] if y >= 2013 else []
    if y <= 2013:
        sets.append([OLD.format("FGHJKMNQUVXZ"[m - 1], y % 100)])
    parts = []
    for urls in sets:
        for u in urls:
            r = requests.get(u, timeout=30)
            if r.status_code == 200 and "Trade Date" in r.text[:3000]:
                parts.append(parse(r.text))
                break
            if r.status_code not in (200, 403, 404):
                r.raise_for_status()
    if not parts:
        return ym, None
    d = pl.concat(parts).sort("date", "settle", descending=[False, True]).unique("date", keep="first", maintain_order=True)
    return ym, d.with_columns(pl.when(pl.col("settle") > 0).then(pl.col("settle")).otherwise(pl.col("close")).alias("settle"))


def main() -> None:
    yms = [(y, m) for y in range(2004, 2020) for m in range(1, 13) if expiry(y, m) <= LAST]
    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(fetch, yms))
    out, missing = [], []
    for (y, m), d in got:
        if d is None:
            missing.append(f"{y}-{m:02d}")
            continue
        last = d["date"].max()
        e = expiry(y, m)
        exp = last if abs((last - e).days) <= 2 else e
        out.append(d.with_columns(pl.lit(exp).alias("expiry")))
    p = ["open", "high", "low", "close", "settle"]
    x = pl.concat(out).with_columns([pl.when(pl.col("date") < RESCALED).then(pl.col(c) / 10).otherwise(pl.col(c)).alias(c) for c in p])
    x = x.sort("date", "expiry").select("date", "expiry", *p, "volume", "oi")
    assert x["date"].max() <= LAST and x.select("date", "expiry").is_duplicated().sum() == 0
    x.write_parquet(OUT)
    print(f"{len(out)} contracts, {x.height:,} rows, {x['date'].min()} .. {x['date'].max()}; not found: {missing}")


if __name__ == "__main__":
    main()
