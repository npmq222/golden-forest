#!/usr/bin/env python3
"""
Download Dukascopy 1-minute bid and ask candles (feature instruments) and convert them to monthly Parquet.

    fetch_dukascopy_m1.py --from 2011-01 --to 2024-12 [--symbols ...]

Same bucket, month folders (zero-based) and holdout refusal as fetch_dukascopy.py. Per day the bucket holds
SYMBOL/YYYY/MM/DD/BID_candles_min_1.bi5 and .../ASK_candles_min_1.bi5: raw LZMA, 24-byte big-endian records >IIIIIf =
seconds since the UTC day start, open, close, low, high (integer points), volume. Every day has 1440 candles,
weekends included: a candle with volume 0 is a filler that repeats the last price (no quote in that minute).

Output (data/ is git-ignored):
    data/raw/dukascopy/SYMBOL/YYYY/MM/DD/{BID,ASK}_candles_min_1.bi5    as downloaded
    data/dukascopy_m1/SYMBOL/YYYY-MM.parquet   ts_ms (UTC minute open), {bid,ask}_{open,high,low,close,vol}
    research/manifests/dukascopy_m1.jsonl      one line per month: files, rows, rows with quotes, SHA-256s
"""

import argparse
import datetime
import hashlib
import importlib.util
import json
import lzma
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

_spec = importlib.util.spec_from_file_location("fetch_dukascopy", Path(__file__).with_name("fetch_dukascopy.py"))
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)

ROOT = fd.ROOT
OUT = ROOT / "data" / "dukascopy_m1"
MANIFEST = ROOT / "research" / "manifests" / "dukascopy_m1.jsonl"
# integer points per price unit, checked against known price levels of January 2019
POINT = {
    "DEUIDXEUR": 1000, "GBRIDXGBP": 1000, "EUSIDXEUR": 1000, "JPNIDXJPY": 1000, "HKGIDXHKD": 1000,
    "USDJPY": 1000, "AUDUSD": 100_000, "EURUSD": 100_000, "XAUUSD": 1000, "LIGHTCMDUSD": 1000,
    "USTBONDTRUSD": 1000, "DOLLARIDXUSD": 1000, "USSC2000IDXUSD": 1000, "SPYUSUSD": 1000, "QQQUSUSD": 1000,
    "TLTUSUSD": 1000, "BTCUSD": 10,
    # DXY components (synthetic DXY before DOLLARIDXUSD starts) and the Russell 2000 ETF
    "GBPUSD": 100_000, "USDCAD": 100_000, "USDSEK": 100_000, "USDCHF": 100_000, "IWMUSUSD": 1000,
    # Extended feature symbols (features_proposal.md section 5; divisors verified on 2021-06-15 & 2019-01-15)
    # J10YRTRJPY skipped: frozen at 150.328 (0/1440 quoted, 1888 bytes) from 2019 through 2024.
    "XAGUSD": 1000, "COPPERCMDUSD": 10_000, "BRENTCMDUSD": 1000, "GASCMDUSD": 10_000,
    "AUDJPY": 1000, "USDMXN": 100_000, "USDZAR": 100_000, "USDCNH": 100_000, "NZDUSD": 100_000,
    "EURJPY": 1000, "GBPJPY": 1000, "EURCHF": 100_000, "USDNOK": 100_000,
    "FRAIDXEUR": 1000, "ESPIDXEUR": 1000, "AUSIDXAUD": 1000,
    "XLFUSUSD": 1000, "XLKUSUSD": 1000, "XLEUSUSD": 1000, "GLDUSUSD": 1000, "GDXUSUSD": 1000,
    "EEMUSUSD": 1000, "FXIUSUSD": 1000, "VXXUSUSD": 1000, "IEFUSUSD": 1000,
    "AAPLUSUSD": 1000, "NVDAUSUSD": 1000, "MSFTUSUSD": 1000, "AMZNUSUSD": 1000,
    "BUNDTREUR": 1000, "UKGILTTRGBP": 1000,
}
DTYPE = np.dtype([("s", ">u4"), ("open", ">u4"), ("close", ">u4"), ("low", ">u4"), ("high", ">u4"), ("vol", ">f4")])


def decode(raw: bytes, day: datetime.date, point: int, side: str) -> pl.DataFrame:
    body = lzma.decompress(raw) if raw else b""
    if len(body) % DTYPE.itemsize:
        raise ValueError(f"{day} {side}: {len(body)} bytes is not a whole number of records")
    a = np.frombuffer(body, DTYPE)
    t0 = int(datetime.datetime.combine(day, datetime.time(), datetime.UTC).timestamp() * 1000)
    cols = {"ts_ms": a["s"].astype(np.int64) * 1000 + t0}
    for f in ("open", "high", "low", "close"):
        cols[f"{side}_{f}"] = a[f].astype(np.float64) / point
    cols[f"{side}_vol"] = a["vol"].astype(np.float32)
    return pl.DataFrame(cols)


def fetch_month(s3, sym: str, month: str, pool: ThreadPoolExecutor) -> dict:
    y, m = month.split("-")
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=fd.BUCKET, Prefix=fd.month_prefix(sym, month),
                                                              RequestPayer="requester"):
        keys += [(o["Key"], o["Size"]) for o in page.get("Contents", [])
                 if o["Key"].endswith(("/BID_candles_min_1.bi5", "/ASK_candles_min_1.bi5"))]
    keys.sort()

    def get(item):
        key, size = item
        dst = fd.RAW / key
        if dst.exists() and dst.stat().st_size == size:
            return key, dst.read_bytes()
        data = fd.read_object(s3, key)
        if len(data) != size:
            raise IOError(f"{key}: got {len(data)} bytes, listed {size}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return key, data

    raw_hash = hashlib.sha256()
    by_day: dict[datetime.date, dict[str, pl.DataFrame]] = {}
    raw_bytes = 0
    for key, data in pool.map(get, keys):
        dd, name = key.rsplit("/", 2)[1:]
        day = datetime.date(int(y), int(m), int(dd))
        side = "bid" if name.startswith("BID_") else "ask"
        by_day.setdefault(day, {})[side] = decode(data, day, POINT[sym], side)
        raw_hash.update(key.encode() + b"\0" + hashlib.sha256(data).digest())
        raw_bytes += len(data)
    frames = []
    for day in sorted(by_day):
        sides = by_day[day]
        if set(sides) != {"bid", "ask"}:
            raise ValueError(f"{sym} {day}: only {sorted(sides)} candles")
        frames.append(sides["bid"].join(sides["ask"], on="ts_ms", how="full", coalesce=True).sort("ts_ms"))
    df = pl.concat(frames) if frames else pl.DataFrame()
    if df.height and not df["ts_ms"].is_sorted():
        raise ValueError(f"{sym} {month}: timestamps out of order")
    dst = OUT / sym / f"{month}.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(dst, compression="zstd", statistics=True)
    quoted = df.filter((pl.col("bid_vol") > 0) | (pl.col("ask_vol") > 0)).height if df.height else 0
    return {
        "symbol": sym, "month": month, "files": len(keys), "raw_bytes": raw_bytes, "rows": df.height,
        "rows_quoted": quoted, "raw_sha256": raw_hash.hexdigest(), "parquet": dst.relative_to(ROOT).as_posix(),
        "parquet_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="first", required=True, help="YYYY-MM")
    ap.add_argument("--to", dest="last", required=True, help="YYYY-MM")
    ap.add_argument("--symbols", nargs="+", default=list(POINT))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--symbol-workers", type=int, default=1, help="symbols downloaded in parallel")
    args = ap.parse_args()

    seal = fd.load_seal()
    todo = fd.months(args.first, args.last)
    blocked = [mo for mo in todo if fd.is_holdout_month(mo, seal)]
    if blocked:
        sys.exit(f"refused: {blocked[0]}..{blocked[-1]} overlap the holdout")
    unknown = [s for s in args.symbols if s not in POINT]
    if unknown:
        sys.exit(f"no price divisor for {unknown}")

    import threading
    import boto3
    import urllib3
    from botocore.config import Config
    warnings.filterwarnings("ignore", category=urllib3.exceptions.InsecureRequestWarning)  # see fetch_dukascopy.py
    sym_w = max(1, min(args.symbol_workers, len(args.symbols)))
    per_sym_w = max(2, args.workers // sym_w)
    s3 = boto3.client("s3", region_name=fd.REGION, config=Config(max_pool_connections=sym_w * per_sym_w + 8,
                                                                 retries={"max_attempts": 10, "mode": "adaptive"}),
                      **fd.credentials())

    done = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["symbol"], r["month"])] = r
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def run_symbol(sym: str) -> None:
        since_flush = 0
        with ThreadPoolExecutor(per_sym_w) as pool:
            for mo in todo:
                with lock:
                    old = done.get((sym, mo))
                if old and (ROOT / old["parquet"]).exists() and \
                        hashlib.sha256((ROOT / old["parquet"]).read_bytes()).hexdigest() == old["parquet_sha256"]:
                    continue
                rec = fetch_month(s3, sym, mo, pool)
                if rec["files"] == 0:
                    (ROOT / rec["parquet"]).unlink()
                    continue
                with lock:
                    done[(sym, mo)] = rec
                    since_flush += 1
                    print(f"{sym} {mo}: {rec['files']} files {rec['raw_bytes'] / 1e6:.1f} MB "
                          f"{rec['rows_quoted']:,}/{rec['rows']:,} minutes quoted", flush=True)
                    if since_flush >= 12:
                        fd.write_manifest(MANIFEST, done)
                        since_flush = 0
        with lock:
            if since_flush:
                fd.write_manifest(MANIFEST, done)

    if sym_w == 1:
        for sym in args.symbols:
            run_symbol(sym)
    else:
        with ThreadPoolExecutor(sym_w) as sp:
            list(sp.map(run_symbol, args.symbols))


if __name__ == "__main__":
    main()
