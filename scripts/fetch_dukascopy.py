#!/usr/bin/env python3
"""
Download Dukascopy daily tick files from the official Requester Pays bucket and convert them to monthly Parquet.

    fetch_dukascopy.py --from 2012-01 --to 2024-12 [--symbols USA500IDXUSD USATECHIDXUSD USA30IDXUSD XAUUSD ...]

Source: s3://cfg-public-proper-wallaby (eu-west-1, Requester Pays; https://wiki.dukascopy.com/en/development/data-export).
Key layout SYMBOL/YYYY/MM/DD_ticks.bi5 with MM ZERO-based (00 = January, as on the datafeed; the wiki says 1-based,
but folder 01 of 2019 holds days 01..28 and February price levels); a missing day has no ticks.
Each file is raw LZMA; records are 20 bytes big-endian >IIIff: ms since the UTC day start, ask, bid (integer points),
ask volume, bid volume. Default symbols: the three US indices; gold and FX ticks with --symbols.

Months that overlap a holdout are refused: this script only fetches exploration data.
Credentials: DUKASCOPY_S3_ACCESS_KEY_ID / DUKASCOPY_S3_SECRET_ACCESS_KEY (environment or Windows user variables).

Output (data/ is git-ignored):
    data/raw/dukascopy/SYMBOL/YYYY/MM/DD_ticks.bi5    the bytes as downloaded (bucket keys, MM zero-based), never modified
    data/dukascopy/SYMBOL/YYYY-MM.parquet             ts_ms (UTC), bid, ask (index points), bid_vol, ask_vol
    research/manifests/dukascopy.jsonl                one line per month: files, ticks, raw and parquet SHA-256
"""

import argparse
import datetime
import hashlib
import json
import lzma
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest.seal import is_holdout_month, load_seal  # noqa: E402

BUCKET = "cfg-public-proper-wallaby"
REGION = "eu-west-1"
SYMBOLS = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
# integer points per price unit (checked against known price levels of January 2019)
POINT = {"USA500IDXUSD": 1000, "USATECHIDXUSD": 1000, "USA30IDXUSD": 1000,
         "XAUUSD": 1000, "EURUSD": 100_000, "USDJPY": 1000, "DEUIDXEUR": 1000}
RAW = ROOT / "data" / "raw" / "dukascopy"
OUT = ROOT / "data" / "dukascopy"
MANIFEST = ROOT / "research" / "manifests" / "dukascopy.jsonl"
DTYPE = np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("ask_vol", ">f4"), ("bid_vol", ">f4")])


def credentials() -> dict:
    out = {}
    for src, dst in [("DUKASCOPY_S3_ACCESS_KEY_ID", "aws_access_key_id"),
                     ("DUKASCOPY_S3_SECRET_ACCESS_KEY", "aws_secret_access_key")]:
        val = os.environ.get(src)
        if not val and sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                val = winreg.QueryValueEx(k, src)[0]
        if not val:
            sys.exit(f"missing {src}")
        out[dst] = val
    return out


def months(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_prefix(sym: str, month: str) -> str:
    """'YYYY-MM' (calendar) -> the bucket prefix, whose month folder is zero-based."""
    y, m = month.split("-")
    return f"{sym}/{y}/{int(m) - 1:02d}/"


def read_object(s3, key: str, tries: int = 6) -> bytes:
    """GET with retries: botocore retries the request but not a timeout while reading the body."""
    import time
    from botocore.exceptions import ConnectionError as BotoConnectionError, ReadTimeoutError
    for i in range(tries):
        try:
            return s3.get_object(Bucket=BUCKET, Key=key, RequestPayer="requester")["Body"].read()
        except (ReadTimeoutError, BotoConnectionError):
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def write_manifest(path: Path, records: dict, tries: int = 10) -> None:
    """Write via a temporary file and replace it: on Windows a reader or scanner briefly holding the file fails a write."""
    import time
    text = "".join(json.dumps(records[k], sort_keys=True) + "\n" for k in sorted(records))
    tmp = path.with_suffix(".tmp")
    for i in range(tries):
        try:
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(0.5 * (i + 1))


def decode(raw: bytes, day: datetime.date, point: int) -> pl.DataFrame:
    body = lzma.decompress(raw) if raw else b""
    if len(body) % DTYPE.itemsize:
        raise ValueError(f"{day}: {len(body)} bytes is not a whole number of records")
    a = np.frombuffer(body, DTYPE)
    t0 = int(datetime.datetime.combine(day, datetime.time(), datetime.UTC).timestamp() * 1000)
    return pl.DataFrame({
        "ts_ms": a["ms"].astype(np.int64) + t0,
        "bid": a["bid"].astype(np.float64) / point,
        "ask": a["ask"].astype(np.float64) / point,
        "bid_vol": a["bid_vol"].astype(np.float32),
        "ask_vol": a["ask_vol"].astype(np.float32),
    })


def fetch_month(s3, sym: str, month: str, pool: ThreadPoolExecutor) -> dict:
    y, m = month.split("-")
    prefix = month_prefix(sym, month)
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix, RequestPayer="requester"):
        keys += [(o["Key"], o["Size"]) for o in page.get("Contents", []) if o["Key"].endswith("_ticks.bi5")]
    keys.sort()

    def get(item):
        key, size = item
        dst = RAW / key
        if dst.exists() and dst.stat().st_size == size:
            return key, dst.read_bytes()
        data = read_object(s3, key)
        if len(data) != size:
            raise IOError(f"{key}: got {len(data)} bytes, listed {size}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dst)
        return key, data

    raw_hash = hashlib.sha256()
    frames, files, raw_bytes = [], [], 0
    for key, data in pool.map(get, keys):
        day = datetime.date(int(y), int(m), int(key.rsplit("/", 1)[1][:2]))
        frames.append(decode(data, day, POINT[sym]))
        raw_hash.update(key.encode() + b"\0" + hashlib.sha256(data).digest())
        files.append(key)
        raw_bytes += len(data)
    df = pl.concat(frames) if frames else decode(b"", datetime.date(int(y), int(m), 1), POINT[sym])
    if df.height and not df["ts_ms"].is_sorted():
        raise ValueError(f"{sym} {month}: timestamps out of order")
    dst = OUT / sym / f"{month}.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(dst, compression="zstd", statistics=True)
    return {
        "symbol": sym, "month": month, "files": len(files), "raw_bytes": raw_bytes, "ticks": df.height,
        "raw_sha256": raw_hash.hexdigest(), "parquet": dst.relative_to(ROOT).as_posix(),
        "parquet_sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="first", required=True, help="YYYY-MM")
    ap.add_argument("--to", dest="last", required=True, help="YYYY-MM")
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    seal = load_seal()
    todo = months(args.first, args.last)
    blocked = [mo for mo in todo if is_holdout_month(mo, seal)]
    if blocked:
        sys.exit(f"refused: {blocked[0]}..{blocked[-1]} overlap the holdout")

    import warnings

    import boto3
    import urllib3
    from botocore.config import Config
    # pip_system_certs (truststore) verifies certificates through the OS, outside urllib3, so urllib3 wrongly warns
    # that requests are unverified; a self-signed certificate is still rejected.
    warnings.filterwarnings("ignore", category=urllib3.exceptions.InsecureRequestWarning)
    s3 = boto3.client("s3", region_name=REGION, config=Config(max_pool_connections=args.workers + 4,
                                                              retries={"max_attempts": 10, "mode": "adaptive"}),
                      **credentials())

    done = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[(r["symbol"], r["month"])] = r
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for sym in args.symbols:
            for mo in todo:
                old = done.get((sym, mo))
                if old and (ROOT / old["parquet"]).exists() and \
                        hashlib.sha256((ROOT / old["parquet"]).read_bytes()).hexdigest() == old["parquet_sha256"]:
                    continue
                rec = fetch_month(s3, sym, mo, pool)
                done[(sym, mo)] = rec
                print(f"{sym} {mo}: {rec['files']} files {rec['raw_bytes'] / 1e6:.1f} MB {rec['ticks']:,} ticks",
                      flush=True)
                write_manifest(MANIFEST, done)


if __name__ == "__main__":
    main()
