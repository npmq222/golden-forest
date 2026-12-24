"""
Build the 5-minute panel of goldenforest.feature_lab, 2011-09 .. 2019-12, and a copy that ends in 2016 for blind work.

    python scripts/build_feature_lab.py [--blind FOLDER]
"""

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from goldenforest.continuous_sim import _load_symbol_m1_raw  # noqa: E402
from goldenforest.feature_lab import FIELDS, SLOTS  # noqa: E402

SYMBOLS = ["EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY", "XAUUSD", "XAGUSD", "USA500IDXUSD", "USATECHIDXUSD",
           "USA30IDXUSD", "DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR", "JPNIDXJPY", "LIGHTCMDUSD"]
OUT = ROOT / "data" / "derived" / "feature_lab"
NY, UTC = ZoneInfo("America/New_York"), dt.timezone.utc
FIRST, END = dt.date(2011, 9, 4), dt.date(2019, 12, 29)  # Sundays; the last week stops at the end of 2019
CUT = int(dt.datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1000)
YEARS = range(2011, 2020)
BLIND_LAST = np.datetime64("2016-12-30")


def grid() -> dict[str, np.ndarray]:
    """Slot k of a week ends (k + 1) * 5 minutes after Sunday 17:00, by the New York clock."""
    t, week, slot, date, minute = [], [], [], [], []
    d, w = FIRST, 0
    while d <= END:
        for day in range(5):
            a = dt.datetime.combine(d + dt.timedelta(days=day), dt.time(17), NY).timestamp()  # no clock change between 17:00 and 17:00 on weekdays
            e = np.arange(1, 289) * 300_000 + int(a) * 1000
            m = 17 * 60 + np.arange(1, 289) * 5
            t.append(e)
            week.append(np.full(288, w, np.int32))
            slot.append(day * 288 + np.arange(288, dtype=np.int32))
            date.append(np.datetime64(d) + (day + (m >= 1440)).astype("timedelta64[D]"))
            minute.append((m % 1440).astype(np.int32))
        d, w = d + dt.timedelta(days=7), w + 1
    g = {k: np.concatenate(v) for k, v in dict(t=t, week=week, slot=slot, date=date, minute=minute).items()}
    k = g["t"] < CUT
    return {a: b[k] for a, b in g.items()}


def one(sym: str) -> str:
    g = np.load(OUT / "grid.npz")
    t = g["t"]
    b = _load_symbol_m1_raw(sym, [f"{y}-{m:02d}" for y in YEARS for m in range(1, 13)], CUT, ROOT)
    c, bid, ask = (b[x].to_numpy() for x in ("close_ms", "bid_close", "ask_close"))
    mid = 0.5 * (bid + ask)
    n, j1, j0 = len(t), np.searchsorted(c, t, "right"), np.searchsorted(c, t - 300_000, "right")
    has = j1 > j0
    o = {k: np.full(n, np.nan, np.float32) for k in FIELDS}
    last = np.maximum(j1 - 1, 0)
    o["bid"][has], o["ask"][has] = bid[last][has], ask[last][has]
    e = np.r_[mid, mid[-1]]
    lo_i, hi_i = np.where(has, j0, 0), np.where(has, j1, 1)
    pair = np.column_stack([lo_i, hi_i]).ravel()
    o["hi"][has] = np.maximum.reduceat(e, pair)[::2][has]
    o["lo"][has] = np.minimum.reduceat(e, pair)[::2][has]
    r = np.r_[0.0, np.diff(np.log(mid))]
    r[np.r_[True, np.diff(c) > 300_000]] = 0.0  # a gap is not a one-minute return
    cs = np.r_[0.0, np.cumsum(r * r)]
    o["rv"][has] = (cs[j1] - cs[j0])[has]
    f = np.searchsorted(c, t + 60_000, "right") - 1
    fresh = (f >= 0) & (c[np.maximum(f, 0)] > t - 120_000)
    o["bid1"][fresh], o["ask1"][fresh] = bid[f][fresh], ask[f][fresh]
    # volatility from 17:00 to 17:00, used from the next bar on
    end = np.flatnonzero(g["slot"] % 288 == 287)
    k = np.searchsorted(c, t[end], "right") - 1
    ok = (k >= 0) & (c[np.maximum(k, 0)] > t[end] - 6 * 3_600_000)
    px = np.where(ok, mid[np.maximum(k, 0)], np.nan)
    v, m, prev, sig = np.nan, 0, np.nan, np.full(len(end), np.nan)
    for q, x in enumerate(px):
        if np.isfinite(x):
            if np.isfinite(prev):
                r2 = np.log(x / prev) ** 2
                v = r2 if m == 0 else v + (r2 - v) * 2 / 21
                m += 1
            prev = x
        if m >= 20:
            sig[q] = np.sqrt(v)
    idx = np.searchsorted(end, np.arange(n), "right") - 1
    o["sig"][:] = np.where(idx >= 0, sig[np.maximum(idx, 0)], np.nan)
    np.savez(OUT / f"_{sym}.npz", **o)
    return f"{sym}: {has.mean():.0%} of bars, from {g['date'][np.flatnonzero(has)[0]]}, median spread {np.nanmedian(1e4 * (o['ask'] / o['bid'] - 1)):.2f} bp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", type=Path)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    g = grid()
    assert np.all(np.diff(g["t"]) > 0) and g["slot"].max() < SLOTS
    np.savez(OUT / "grid.npz", **g)
    (OUT / "symbols.json").write_text(json.dumps(SYMBOLS))
    with ProcessPoolExecutor(3) as ex:
        for x in ex.map(one, SYMBOLS):
            print(x, flush=True)
    n = int(np.searchsorted(g["date"], BLIND_LAST, "right"))
    for f in FIELDS:
        x = np.column_stack([np.load(OUT / f"_{s}.npz")[f] for s in SYMBOLS])
        np.save(OUT / f"{f}.npy", x)
        if a.blind:
            a.blind.mkdir(parents=True, exist_ok=True)
            np.save(a.blind / f"{f}.npy", x[:n])
    if a.blind:
        np.savez(a.blind / "grid.npz", **{k: v[:n] for k, v in g.items()})
        (a.blind / "symbols.json").write_text(json.dumps(SYMBOLS))
    for s in SYMBOLS:
        (OUT / f"_{s}.npz").unlink()
    print("rows", len(g["t"]), "blind rows", n, "until", g["date"][n - 1])


if __name__ == "__main__":
    main()
