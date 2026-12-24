"""
Open interest and volume of 12 CME futures as known at 15:55 New York of every weekday, from the official statistics (fetch_databento_stats.py).

    python scripts/build_futures_oi.py

Writes data/derived/futures_oi_daily.parquet, one row a day and root:
    day     decision day. The last figures received before 15:55 are used; they describe the session before (the exchange sends them from the
            evening on and corrects them until about 12:30). No row when nothing new came since 15:55 of the weekday before.
    oi      open contracts, all expiries        volume  contracts cleared in that session, all expiries
    d_oi    change of oi over the expiries present on both days, so that an expiry that ends does not count as positions being closed
    oi_prev oi of those expiries the day before, the base of d_oi
"""

import datetime as dt
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "databento" / "statistics"
OUT = ROOT / "data" / "derived" / "futures_oi_daily.parquet"
OUTRIGHT = re.compile(r"(GC|SI|6E|6J|6B|6A|6C|6S|ES|NQ|YM|RTY)[FGHJKMNQUVXZ]\d{1,2}")
NY = ZoneInfo("America/New_York")
VOLUME, OI = 6, 9


def snapshots(year: int, days: list[dt.date]) -> pl.DataFrame:
    """day, root, contract, oi, volume, fresh (received since the last snapshot)."""
    s = db.DBNStore.from_file(RAW / f"{year}.dbn.zst")
    keep = []
    for x in s.to_ndarray(count=500_000):
        x = x[np.isin(x["stat_type"], (VOLUME, OI)) & (x["update_action"] == 1)]
        keep.append(pl.DataFrame({"id": x["instrument_id"].astype(np.int64), "t": x["ts_recv"].astype(np.int64), "stat": x["stat_type"].astype(np.int64), "q": x["quantity"].astype(np.int64)}))
    m = pl.DataFrame([(int(v["symbol"]), k, v["start_date"], v["end_date"]) for k, vs in s.metadata.mappings.items() if OUTRIGHT.fullmatch(k) for v in vs],
                     schema=["id", "contract", "a", "b"], orient="row")
    d = (pl.concat(keep).join(m, on="id").with_columns(pl.from_epoch("t", time_unit="ns").dt.date().alias("u"))
         .filter((pl.col("u") >= pl.col("a")) & (pl.col("u") < pl.col("b"))).sort("t"))
    cut = np.array([int(dt.datetime.combine(x, dt.time(15, 55), NY).timestamp()) * 10**9 for x in days])
    k = np.searchsorted(cut, d["t"].to_numpy(), "right")  # first snapshot strictly after the record
    d = d.with_columns(pl.Series("k", k)).filter((pl.col("k") > 0) & (pl.col("k") < len(days)))
    g = d.group_by("k", "contract", maintain_order=True).agg(
        pl.col("q").filter(pl.col("stat") == OI).last().alias("oi"), pl.col("q").filter(pl.col("stat") == VOLUME).last().alias("volume"))
    return g.with_columns(pl.Series("day", [days[i] for i in g["k"]]), pl.col("contract").str.replace(r"[FGHJKMNQUVXZ]\d{1,2}$", "").alias("root")).drop("k")


def main() -> None:
    parts = []
    for f in sorted(RAW.glob("*.dbn.zst")):
        y = int(f.name[:4])
        a = dt.date(y - 1, 12, 31)
        while a.weekday() > 4:
            a -= dt.timedelta(days=1)
        days = [a] + [x for n in range(366) if (x := dt.date(y, 1, 1) + dt.timedelta(days=n)).year == y and x.weekday() < 5]
        parts.append(snapshots(y, days))
        print(y, parts[-1]["contract"].n_unique(), "contracts", len(parts[-1]), "rows", flush=True)
    d = pl.concat(parts).drop_nulls("oi").sort("root", "contract", "day")
    assert d["day"].max() < dt.date(2025, 1, 1) and not d.select("day", "contract").is_duplicated().any()
    seen = d.select("root", "day").unique().sort("root", "day").with_columns(pl.col("day").shift(1).over("root").alias("before"))
    d = d.join(seen, on=["root", "day"]).join(d.select("contract", pl.col("day").alias("before"), pl.col("oi").alias("oi0")), on=["contract", "before"], how="left")
    both = pl.col("oi0").is_not_null()
    r = d.group_by("root", "day").agg(pl.col("oi").sum(), pl.col("volume").sum(), (pl.col("oi") - pl.col("oi0")).filter(both).sum().alias("d_oi"),
                                      pl.col("oi0").sum().alias("oi_prev"), both.sum().alias("n_both"), pl.len().alias("n")).sort("root", "day")
    r.write_parquet(OUT)
    print(r.group_by("root").agg(pl.len(), pl.col("day").min().alias("first"), pl.col("day").max().alias("last"), pl.col("oi").median(), pl.col("volume").median()).sort("root").rows())


if __name__ == "__main__":
    main()
