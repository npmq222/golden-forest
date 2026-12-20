"""
Read Dukascopy bid/ask ticks (data/dukascopy/SYMBOL/YYYY-MM.parquet) for a time range, dev period only.

    ts, bid, ask = load("USA30IDXUSD", start_ms, end_ms)

Refuses any range that reaches the exploration end (goldenforest.seal.exploration_end_ms): holdout ticks are read
only by the frozen procedure, which does not go through this function.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.seal import exploration_end_ms

ROOT = Path(__file__).resolve().parents[2]
TICKS = ROOT / "data" / "dukascopy"


def _months(start_ms: int, end_ms: int) -> list[str]:
    a = datetime.datetime.fromtimestamp(start_ms / 1000, datetime.timezone.utc).date().replace(day=1)
    b = datetime.datetime.fromtimestamp(end_ms / 1000, datetime.timezone.utc).date()
    out = []
    while a <= b:
        out.append(f"{a.year}-{a.month:02d}")
        a = (a + datetime.timedelta(days=32)).replace(day=1)
    return out


def load(symbol: str, start_ms: int, end_ms: int, root: Path = TICKS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ticks with start_ms <= ts_ms < end_ms, in time order (file order kept for equal ms)."""
    if end_ms > exploration_end_ms():
        raise PermissionError("refused: the range reaches the holdout")
    files = [root / symbol / f"{m}.parquet" for m in _months(start_ms, end_ms - 1)]
    files = [str(f) for f in files if f.exists()]
    if not files:
        return np.empty(0, np.int64), np.empty(0), np.empty(0)
    d = (pl.scan_parquet(files).filter((pl.col("ts_ms") >= start_ms) & (pl.col("ts_ms") < end_ms))
           .select("ts_ms", "bid", "ask").collect())
    d = d.with_row_index("i").sort("ts_ms", "i", maintain_order=True)
    return d["ts_ms"].to_numpy().astype(np.int64), d["bid"].to_numpy().astype(float), d["ask"].to_numpy().astype(float)
