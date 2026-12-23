"""
Daily copy of the MT5 ticks (Darwinex Zero) and swap terms, for the sealed period. Read only: it calls no order function.

    python scripts/record_mt5.py                 swap terms of today, then every finished day not stored yet
    python scripts/record_mt5.py --swap-only     swap terms only (needs no certificate)
    python scripts/record_mt5.py --status        counts of what is stored
    python scripts/record_mt5.py --keygen KEY    once, by Quang in his own terminal: OpenSSL asks for a passphrase

The server keeps old ticks, so a day missed while the computer was off is fetched on the next run. Swap terms have no
history: a missed day stays missing.

Ticks are inside the holdout: each symbol and day is encrypted in memory to research/holdout_cert.pem and only then
written (goldenforest.vault). Printed or stored in clear: counts, file hashes and contract terms that contain no price
(so not the tick value, which is an exchange rate). MT5 keeps its own unencrypted tick cache; the encryption guards the
research files against being read by mistake, it does not stop somebody who opens the terminal.

data/mt5/
  ticks/SYMBOL/YYYY-MM-DD.parquet.cms   all ticks of one server day, fields as MT5 gives them
  manifest.jsonl                        symbol, day, rows, rows without a quote, minutes with a tick, sha256 of the file
  terms.jsonl                           one line per symbol and run: swap and contract terms
  runs.jsonl                            one line per run: counts, measured server clock offset

Times are the server's clock written as if UTC. Server clock = New York + 7 h, so a server day ends at 17:00 New York; each
run measures the offset from a fresh tick and stores it (`offset_h`, null when the market is closed).
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import msvcrt
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from goldenforest import vault  # noqa: E402

TERMINAL = r"C:\Program Files\MetaTrader 5\terminal64.exe"
SERVER = "Darwinex-Live"
START = dt.date(2026, 12, 21)
CERT = ROOT / "research" / "holdout_cert.pem"
OUT = ROOT / "data" / "mt5"
UTC, NY = dt.timezone.utc, ZoneInfo("America/New_York")
SETTLE = dt.timedelta(minutes=15)  # wait after the end of a day before it counts as finished
EMPTY_AFTER = 7  # days: only then is a day without ticks accepted as empty
TERMS = ("description", "swap_mode", "swap_long", "swap_short", "swap_rollover3days", "trade_mode", "trade_contract_size",
         "trade_tick_size", "digits", "volume_min", "volume_step", "margin_initial", "margin_maintenance",
         "currency_base", "currency_profit", "expiration_time")


def server_clock(now: dt.datetime) -> dt.datetime:
    """The server's wall clock (naive) at an aware instant."""
    return now.astimezone(NY).replace(tzinfo=None) + dt.timedelta(hours=7)


def finished_days(now: dt.datetime, start: dt.date = START) -> list[dt.date]:
    last = (server_clock(now) - SETTLE).date() - dt.timedelta(days=1)
    return [start + dt.timedelta(days=i) for i in range((last - start).days + 1)]


def read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x] if path.exists() else []


def add_line(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def fetch_day(mt5, symbol: str, day: dt.date, pause: float = 1.0) -> np.ndarray:
    """All ticks of one server day. A terminal that is still loading history returns part of it: ask until two answers agree."""
    a = dt.datetime(day.year, day.month, day.day, tzinfo=UTC)
    lo, n = int(a.timestamp() * 1000), -1
    for _ in range(10):
        x = mt5.copy_ticks_range(symbol, a, a + dt.timedelta(days=1), mt5.COPY_TICKS_ALL)
        if x is None:
            raise RuntimeError(f"{symbol} {day}: {mt5.last_error()}")
        if len(x) == n:
            return x[(x["time_msc"] >= lo) & (x["time_msc"] < lo + 86_400_000)]
        n = len(x)
        time.sleep(pause)
    raise RuntimeError(f"{symbol} {day}: the tick count does not settle")


def store_day(x: np.ndarray, symbol: str, day: dt.date, out: Path, cert: Path) -> dict:
    row = {"symbol": symbol, "day": day.isoformat(), "rows": len(x)}
    if len(x):
        buf = io.BytesIO()
        pl.DataFrame({k: x[k] for k in x.dtype.names}).write_parquet(buf, compression="zstd")
        path = out / "ticks" / symbol / f"{day}.parquet.cms"
        vault.encrypt(buf.getvalue(), path, cert)
        row |= {"no_quote": int(((x["bid"] <= 0) | (x["ask"] <= 0)).sum()),
                "minutes": int(len(np.unique(x["time_msc"] // 60_000))),
                "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return row


def sync(mt5, symbols: list[str], out: Path, cert: Path, now: dt.datetime, start: dt.date = START, pause: float = 1.0) -> dict:
    have = {(r["symbol"], r["day"]) for r in read_lines(out / "manifest.jsonl")}
    days, stat = finished_days(now, start), {"stored": 0, "empty": 0, "rows": 0, "failed": []}
    for s in symbols:
        todo = [d for d in days if (s, d.isoformat()) not in have]
        if not todo:
            continue
        info = mt5.symbol_info(s)
        added = info is not None and not info.select and mt5.symbol_select(s, True)
        try:
            for d in todo:
                try:
                    row = store_day(fetch_day(mt5, s, d, pause), s, d, out, cert)
                except RuntimeError as e:
                    stat["failed"].append(str(e))
                    continue
                if row["rows"] or (days[-1] - d).days >= EMPTY_AFTER:
                    add_line(out / "manifest.jsonl", row | {"fetched_utc": dt.datetime.now(UTC).isoformat()[:19]})
                stat["stored" if row["rows"] else "empty"] += 1
                stat["rows"] += row["rows"]
        finally:
            if added:
                mt5.symbol_select(s, False)  # leave Market Watch as it was
    return stat


def save_terms(mt5, out: Path, now: dt.datetime) -> int:
    infos = mt5.symbols_get() or ()
    for i in infos:
        add_line(out / "terms.jsonl", {"utc": now.isoformat()[:19], "symbol": i.name} | {k: getattr(i, k) for k in TERMS})
    return len(infos)


def offset_hours(mt5, now: dt.datetime) -> float | None:
    """Server clock minus UTC, from the newest tick; None when no tick is fresh."""
    newest = max((i.time for i in mt5.symbols_get() or ()), default=0)
    h = (newest - now.timestamp()) / 3600
    return float(round(h)) if abs(h - round(h)) < 0.05 and 1 < h < 4 else None


def status(out: Path) -> None:
    m, t, r = (read_lines(out / f"{n}.jsonl") for n in ("manifest", "terms", "runs"))
    print(f"{len(m)} symbol days, {sum(x['rows'] for x in m):,} ticks, {sum(x.get('bytes', 0) for x in m) / 1e6:,.0f} MB; "
          f"swap terms on {len({x['utc'][:10] for x in t})} days; {len(r)} runs")
    for d in sorted({x["day"] for x in m})[-10:]:
        k = [x for x in m if x["day"] == d]
        print(d, sum(x["rows"] > 0 for x in k), "symbols", f"{sum(x['rows'] for x in k):,}", "ticks")
    if r:
        print("last run", r[-1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keygen", metavar="KEY")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--swap-only", action="store_true")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--start", type=dt.date.fromisoformat, default=START)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cert", type=Path, default=CERT)
    a = ap.parse_args()
    if a.keygen:
        if ROOT in Path(a.keygen).resolve().parents:
            ap.error("keep the private key outside the repository")
        vault.keygen(a.keygen, a.cert)
        print(f"private key: {a.keygen}\ncertificate: {a.cert}\nBack up the private key and remember its passphrase.")
        return 0
    if a.status:
        status(a.out)
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / "lock").open("a+")
    try:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("another run is active")
        return 0
    import MetaTrader5 as mt5
    now = dt.datetime.now(UTC)
    run = {"utc": now.isoformat()[:19]}
    try:
        if not mt5.initialize(TERMINAL, timeout=60_000):
            raise RuntimeError(f"MT5 did not start: {mt5.last_error()}")
        for _ in range(60):
            acc, term = mt5.account_info(), mt5.terminal_info()
            if acc and term and term.connected and mt5.symbols_total():
                break
            time.sleep(1)
        else:
            raise RuntimeError("MT5 is not connected: log in once in the terminal and tick 'Save password'")
        if acc.server != SERVER:
            raise RuntimeError(f"logged in to {acc.server}, expected {SERVER}: nothing stored")
        want = (server_clock(now) - now.replace(tzinfo=None)).total_seconds() / 3600
        run |= {"offset_h": offset_hours(mt5, now), "symbols": save_terms(mt5, a.out, now)}
        if run["offset_h"] not in (None, want):
            raise RuntimeError(f"server clock is UTC+{run['offset_h']}, expected UTC+{want}: ticks not stored")
        if a.swap_only or not a.cert.exists():
            run["ticks"] = "skipped" if a.swap_only else "skipped: no certificate yet (--keygen)"
        else:
            run |= sync(mt5, a.symbols or [i.name for i in mt5.symbols_get()], a.out, a.cert, now, a.start)
    except RuntimeError as e:
        run["error"] = str(e)
    finally:
        mt5.shutdown()
    add_line(a.out / "runs.jsonl", run)
    print(json.dumps(run, ensure_ascii=False))
    return 1 if run.get("error") or run.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
