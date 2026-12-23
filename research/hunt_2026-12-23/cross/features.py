"""Finalists of hunter "cross". build(P, daily) -> {name: (rows, symbols, values, holding time)}, ranked. v > 0: the price of the symbol should rise. Trailing windows only."""
import sys

sys.path.insert(0, "D:/Projects/golden-forest/golden-forest-extracted/src")
from pathlib import Path

import numpy as np
import polars as pl

DAILY = "D:/canopy_work/golden-forest/hunt/panel_2016/daily"
USD = {"EURUSD": -1, "GBPUSD": -1, "AUDUSD": -1, "NZDUSD": -1, "USDJPY": 1, "USDCHF": 1, "USDCAD": 1}  # sign: a stronger dollar
FX = [*USD, "EURJPY", "GBPJPY", "XAUUSD"]
RISK = {"AUDUSD": 1, "NZDUSD": 1, "USDCAD": -1, "USDJPY": 1, "EURJPY": 1, "GBPJPY": 1}
US = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
INDEX = [*US, "DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR", "JPNIDXJPY"]


def lag(x, k=1):
    out = np.full(len(x), np.nan)
    out[k:] = x[:-k]
    return out


def mean(x, n, m):
    return pl.Series(x).fill_nan(None).rolling_mean(n, min_samples=m).to_numpy().astype(float)


def build(P, daily=DAILY):
    cache = {}

    def lm(sym):  # log mid, last quote carried at most 25 hours
        if sym not in cache:
            x, n = P.mid(sym), np.arange(len(P.t))
            k = np.maximum.accumulate(np.where(np.isfinite(x), n, -1))
            y = np.where(k >= 0, x[np.maximum(k, 0)], np.nan)
            y[n - k > 300] = np.nan
            cache[sym] = np.log(y)
        return cache[sym]

    def sig(sym, r):
        return np.asarray(P.sig[r, P.s(sym)], float)

    def ret(sym, r, r0):
        return (lm(sym)[r] - lm(sym)[np.maximum(r0, 0)]) / sig(sym, r)

    def stack(parts):
        i = np.concatenate([p[1] for p in parts])
        s = np.concatenate([np.full(len(p[1]), P.s(p[0])) for p in parts])
        v = np.concatenate([p[2] for p in parts])
        k = np.isfinite(v) & (v != 0)
        return i[k], s[k], v[k]

    # 10-year Treasury yield, change over k days in units of its trailing size, as known at row r
    ty = pl.read_parquet(Path(daily) / "treasury.parquet").sort("available_ms")
    av, y10 = ty["available_ms"].to_numpy(), ty["y10"].cast(pl.Float64).to_numpy()

    def yz(k, n, m, r):
        d = y10 - lag(y10, k)
        z = d / lag(np.sqrt(mean(d**2, n, m)))
        j = np.searchsorted(av, P.t[r], "right") - 1
        out = np.where(j >= 0, z[np.maximum(j, 0)], np.nan)
        out[P.t[r] - av[np.maximum(j, 0)] > 2 * 864e5] = np.nan
        return out

    out = {}
    # 1. FOMC day: the move from the statement to 15:55 goes on for two days
    ev = pl.read_csv(Path(daily) / "events.csv", infer_schema_length=0).filter((pl.col("event") == "fomc") & (pl.col("scheduled").str.to_lowercase() == "true"))
    ts = np.unique(ev["ts_ms"].cast(pl.Int64).to_numpy())
    r = np.searchsorted(P.t, ts, "right") - 1
    r = r[(r > 0) & (np.abs(P.t[r] - ts) < 6e5)]
    q = r + (955 - P.minute[r].astype(np.int64)) // 5
    r, q = r[q < len(P.t)], q[q < len(P.t)]
    out["fomc_day_drift"] = (*stack([(s, q, ret(s, q, r)) for s in [*FX, *US]]), "2d")

    # 2. yesterday's change of the 10-year yield goes on into the dollar (up) and gold (down)
    r = np.flatnonzero(P.minute == 8 * 60 + 5)
    z = yz(1, 60, 30, r)
    out["yield10_1d_usd_gold"] = (*stack([(s, r, g * z) for s, g in {**USD, "XAUUSD": -1}.items()]), "2d")

    # 3. falling 10-year yields over 20 days: stock indices rise in the next week
    r = np.flatnonzero(P.minute == 10 * 60)
    z = yz(20, 120, 60, r)
    out["yield10_20d_equity"] = (*stack([(s, r, -z) for s in INDEX]), "5d")

    # 4. S&P 500 of the last hour leads the risk currencies in the next hour (11:00 to 15:00 New York)
    r = np.flatnonzero((P.minute % 60 == 0) & (P.minute >= 660) & (P.minute <= 900))
    z = ret("USA500IDXUSD", r, r - 12)
    out["spx_lead_riskfx_1h"] = (*stack([(s, r, g * z) for s, g in RISK.items()]), 60)

    # 5. move since midnight goes on when the FX and gold panel is more active than usual, comes back when it is quiet
    r = np.flatnonzero(P.minute == 10 * 60)
    a = np.zeros(len(P.t))
    for s in FX:
        g = np.asarray(P.sig[:, P.s(s)], float)
        a += np.nan_to_num(np.nan_to_num(np.asarray(P.rv[:, P.s(s)], float)) / np.where(g > 0, g, np.nan) ** 2)
    c = np.cumsum(a) / len(FX)
    act = c[r] - c[np.maximum(r - 120, 0)]
    act = np.where(act > 0, act, np.nan)
    z = np.log(act / lag(mean(act, 20, 10)))
    out["activity_mom_rev_fx"] = (*stack([(s, r, z * ret(s, r, r - 120)) for s in FX]), "close")
    return out


if __name__ == "__main__":
    from goldenforest import feature_lab as L

    P = L.load("D:/canopy_work/golden-forest/hunt/panel_2016")
    L.check_causal(P, build)
    print("causal")
    for name, (i, s, v, h) in build(P).items():
        print(name, h, L.evaluate(P, i, s, v, h, "2012-01-01", "2016-12-31"))
