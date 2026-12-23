#!/usr/bin/env python3
"""
Pooled model of the drift before scheduled events, 2011-09..2019 only (roadmap step 3). Mid prices, no costs, no 2020+.

Question: is there a law that carries over to an event type the model has never seen?

  units    17 event types x 4 asset classes. Classes: EQ (9 indices), FX (7 majors, foreign currency against USD), PM (gold, silver),
           CYC (WTI, Brent, copper). Class return = mean over its symbols of return / causal daily sigma, clipped at 6.
  windows  PRE1: 15:55 NY of the previous day -> 5 minutes before the event. PRE5: 15:55 NY five days before -> the same end.
           Option expiry (third Friday) ends at 15:55, so its PRE5 is the expiry week.
           FOMC ends 12:25 up to 2012 (some statements came at 12:30) and 13:55 from 2013.
  left out weekly events (claims, EIA: no control weeks), BoJ (no exact time), events without an exact schedule.
  effects  per class and window: OLS of the class return on weekday dummies and the dummies of all events of that day.

Scored leaving one event type out; days closer than the window to a day of the held-out type are dropped from training.
  M0  no ML: precision-weighted class mean of the other types.       Statistic: weighted correlation (around 0) with the held-out effects.
  M1  ridge (penalty = number of rows) on class x [1, state]         Statistic: correlation of prediction and outcome over event days,
  M2  LightGBM, 100 trees of 4 leaves, at least 200 rows per leaf     both demeaned within class.
  state: VIX rank over a year, 5-day VIX change, 20/60-day volatility ratio, 5- and 60-day class momentum, central bank flag,
         number of event types that day, mean outcome of the last 12 event rows of the class known at entry.

Null: 400 fake calendars; all events of a month move by the same random -10, -5, 5 or 10 trading days, so weekday, coincidence and count stay.

Fixed before the first run (6 configurations):
  transfer: M0 must reach p < 0.025 in PRE1 or in PRE5 (5% over both windows);
  ML:       M1 or M2 must reach p < 0.0125 in one window (5% over four tests), otherwise direction ML on events is closed.
  The shrinkage table (effect of each type x class pulled to the class mean) is written in any case.
Sensitivity, descriptive: M0 without FOMC and ECB. Power: the same tests with a drift planted on fake calendars.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, is_us_business_day, ny_ms  # noqa: E402
from goldenforest.continuous_sim import _load_symbol_m1_raw  # noqa: E402
from goldenforest.validate import fake_events, p_right  # noqa: E402

CLS = {
    "EQ": {s: 1 for s in ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR", "GBRIDXGBP", "EUSIDXEUR", "FRAIDXEUR", "JPNIDXJPY", "AUSIDXAUD")},
    "FX": {"EURUSD": 1, "GBPUSD": 1, "AUDUSD": 1, "NZDUSD": 1, "USDJPY": -1, "USDCAD": -1, "USDCHF": -1},
    "PM": {"XAUUSD": 1, "XAGUSD": 1},
    "CYC": {"LIGHTCMDUSD": 1, "BRENTCMDUSD": 1, "COPPERCMDUSD": 1},
}
MIN_SYM = {"EQ": 5, "FX": 5, "PM": 1, "CYC": 2}
C = list(CLS)
D0, D1 = datetime.date(2011, 9, 15), datetime.date(2019, 12, 31)
END = {e: (8, 25) for e in ("nfp", "cpi", "ppi", "retail_sales", "gdp", "pce", "housing_starts")} | {
    "industrial_production": (9, 10), "jolts": (9, 55), "new_home_sales": (9, 55), "ism_mfg": (9, 55), "ism_svc": (9, 55), "ecb": (7, 40),
    "auction_10y": (12, 55), "auction_30y": (12, 55), "expiry": (15, 55), "fomc": None}
EV = list(END)
WIN = {"PRE1": 1, "PRE5": 5}
OFFS = [-10, -5, 5, 10]
CACHE = ROOT / "data" / "derived" / "pooled_events_2011_2019.npz"


# ── data ────────────────────────────────────────────────────────────────────────
def event_days(days: list[datetime.date]) -> dict[str, np.ndarray]:
    pos = {d: i for i, d in enumerate(days)}
    out: dict[str, set] = {e: set() for e in EV}
    e = pl.read_csv(ROOT / "research/calendar/events.csv", try_parse_dates=True).filter(
        (pl.col("date") >= D0) & (pl.col("date") <= D1) & pl.col("scheduled") & (pl.col("window_min") == 0))
    for ev, d in e.select("event", "date").iter_rows():
        if ev in out:
            out[ev].add(d)
    first: dict[tuple, datetime.date] = {}  # the second monthly date of housing starts is only the revised permits
    for d in sorted(out["housing_starts"]):
        first.setdefault((d.year, d.month), d)
    out["housing_starts"] = set(first.values())
    a = pl.read_csv(ROOT / "research/calendar/treasury_auctions.csv", try_parse_dates=True).filter(
        (pl.col("auction_date") >= D0) & (pl.col("auction_date") <= D1) & (pl.col("inflation_index_security") == "No") & (pl.col("floating_rate") == "No")
        & (pl.col("closing_time_comp") == "01:00 PM") & (pl.col("announcemt_date") < pl.col("auction_date")))
    for t, d in a.select("original_security_term", "auction_date").iter_rows():
        if t in ("10-Year", "30-Year"):
            out[f"auction_{t[:2]}y"].add(d)
    for y in range(2011, 2020):
        for m in range(1, 13):
            b = [x for x in (datetime.date(y, m, k) for k in range(1, 12)) if is_us_business_day(x)]
            out["ism_mfg"].add(b[0])
            out["ism_svc"].add(b[2])
            f = datetime.date(y, m, 1)
            f += datetime.timedelta(days=(4 - f.weekday()) % 7 + 14)
            out["expiry"].add(f if f in pos or m == 12 else f - datetime.timedelta(days=1))
    return {k: np.array(sorted(pos[d] for d in v if d in pos and d >= D0)) for k, v in out.items()}


def _symbol(sym: str, days: list[datetime.date], sig: np.ndarray, ends: list[tuple]) -> np.ndarray:
    """windows x end times x days: return / sigma, NaN when a price is older than 6 hours."""
    b = _load_symbol_m1_raw(sym, [f"{y}-{m:02d}" for y in range(2011, 2020) for m in range(1, 13)], ny_ms(datetime.date(2020, 1, 1), 0))
    t, p = b["close_ms"].to_numpy(), np.log(0.5 * (b["bid_close"].to_numpy() + b["ask_close"].to_numpy()))
    bad = np.array([is_bad_day(sym, d) for d in days])

    def at(hm: tuple) -> np.ndarray:
        q = np.array([ny_ms(d, *hm) for d in days])
        i = np.searchsorted(t, q, "right") - 1
        ok = (i >= 0) & (q - t[np.maximum(i, 0)] <= 6 * 3_600_000) & ~bad
        return np.where(ok, p[np.maximum(i, 0)], np.nan)

    c = at((15, 55))
    out = np.full((len(WIN), len(ends), len(days)), np.nan)
    for wi, h in enumerate(WIN.values()):
        for k, hm in enumerate(ends):
            out[wi, k, h:] = (at(hm)[h:] - c[:-h]) / (sig[:-h] * np.sqrt(h))
    return np.clip(out, -6, 6)


def build() -> None:
    P = pl.read_parquet(ROOT / "data/derived/continuous_daily_panel_2011_2019.parquet").filter(pl.col("ny_date") <= D1).sort("symbol", "ny_date")
    g = {s: P.filter(pl.col("symbol") == s) for c in CLS.values() for s in c}
    days = g["EURUSD"]["ny_date"].to_list()
    ends = sorted({v for v in END.values() if v} | {(12, 25), (13, 55)})
    syms = [(c, s, k) for c, v in CLS.items() for s, k in v.items()]
    R = Parallel(n_jobs=3)(delayed(_symbol)(s, days, g[s]["sigma_eff"].to_numpy(), ends) for _, s, _ in syms)
    Z = np.full((len(WIN), len(ends), len(days), len(C)), np.nan)
    S = np.full((len(days), len(C), 3), np.nan)  # volatility ratio, 5- and 60-day momentum, all known at 15:55 of the day
    for j, c in enumerate(C):
        A = np.stack([k * r for (cc, _, k), r in zip(syms, R) if cc == c])
        n = np.isfinite(A).sum(0)
        Z[..., j] = np.where(n >= MIN_SYM[c], np.nansum(A, 0) / np.maximum(n, 1), np.nan)
        vr, m5, m60 = [], [], []
        for s, k in CLS[c].items():
            f = g[s]
            sg, r = f["sigma_eff"].to_numpy(), f["obs_r1d"].fill_nan(0.0)
            vr.append(np.log(f["sigma_20d"].to_numpy() / f["sigma_60d"].to_numpy()))
            m5.append(k * r.rolling_sum(5).to_numpy() / (sg * 5**0.5))
            m60.append(k * r.rolling_sum(60).to_numpy() / (sg * 60**0.5))
        for q, L in enumerate((vr, m5, m60)):
            L = np.array(L, float)
            n = np.isfinite(L).sum(0)
            S[:, j, q] = np.where(n > 0, np.nansum(L, 0) / np.maximum(n, 1), np.nan)
    v = pl.read_parquet(ROOT / "data/daily/vix.parquet").filter(pl.col("date") <= D1).sort("available_ms")
    lv, av = np.log(v["close"].to_numpy()), v["available_ms"].to_numpy()
    i = np.searchsorted(av, [ny_ms(d, 15, 55) for d in days], "right") - 1
    vix = np.array([[np.mean(lv[k - 251:k + 1] <= lv[k]), lv[k] - lv[k - 5]] for k in i])
    ev = event_days(days)
    np.savez(CACHE, Z=Z, S=S, vix=vix, days=np.array([d.isoformat() for d in days]), ends=np.array(ends), **{f"ev_{k}": x for k, x in ev.items()})
    print("days", len(days), days[0], days[-1], "| share of finite class returns", dict(zip(C, np.isfinite(Z[0, :, days.index(datetime.date(2011, 9, 15)):]).mean((0, 1)).round(3))))
    for k, x in ev.items():
        print(f"  {k:22s} {len(x):3d}  {days[x[0]]}..{days[x[-1]]}  weekdays {np.bincount([days[q].weekday() for q in x], minlength=5)}")


# ── model ───────────────────────────────────────────────────────────────────────
class Data:
    def __init__(self) -> None:
        z = np.load(CACHE)
        self.days = [datetime.date.fromisoformat(d) for d in z["days"]]
        n = len(self.days)
        self.month = np.array([d.year * 12 + d.month for d in self.days])
        wd = np.array([d.weekday() for d in self.days])
        self.W = np.eye(5)[wd]
        ends = [tuple(x) for x in z["ends"]]
        self.y = {}  # window -> event -> days x classes, measured to the end time of that event
        for wi, w in enumerate(WIN):
            self.y[w] = {}
            for e in EV:
                if END[e]:
                    self.y[w][e] = z["Z"][wi, ends.index(END[e])]
                else:
                    old = np.array([d.year <= 2012 for d in self.days])[:, None]
                    self.y[w][e] = np.where(old, z["Z"][wi, ends.index((12, 25))], z["Z"][wi, ends.index((13, 55))])
        self.S, self.vix = z["S"], z["vix"]
        self.ev = {e: z[f"ev_{e}"] for e in EV}
        self.live = np.arange(n) >= self.days.index(datetime.date(2011, 9, 15)) + 5


def effects(D: Data, w: str, ev: dict, Y: dict, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Effect and variance of every type x class, and the outcome net of the weekday means."""
    names = list(ev)
    X = np.zeros((len(D.days), 5 + len(names)))
    X[:, :5] = D.W
    for j, e in enumerate(names):
        X[ev[e], 5 + j] = 1
    B, V, res = np.full((len(names), len(C)), np.nan), np.full((len(names), len(C)), np.nan), {}
    fit: dict = {}
    for j, e in enumerate(names):
        y = Y[e]
        key = id(y) if END[e] is None else END[e]
        if key not in fit:
            r = np.full(y.shape, np.nan)
            b, v = np.empty((X.shape[1], len(C))), np.empty((X.shape[1], len(C)))
            for c in range(len(C)):
                ok = np.isfinite(y[:, c]) & D.live & (True if keep is None else keep)
                G = np.linalg.pinv(X[ok].T @ X[ok])
                b[:, c] = G @ (X[ok].T @ y[ok, c])
                u = y[ok, c] - X[ok] @ b[:, c]
                v[:, c] = np.diag(G) * (u @ u) / (ok.sum() - X.shape[1])
                r[ok, c] = y[ok, c] - X[ok][:, :5] @ b[:5, c]
            fit[key] = b, v, r
        b, v, r = fit[key]
        B[j], V[j], res[e] = b[5 + j], v[5 + j], r
    return B, V, res


def m0(B: np.ndarray, V: np.ndarray, drop: tuple = ()) -> float:
    k = [i for i in range(len(B)) if i not in drop]
    B, W = B[k], 1 / V[k]
    P = ((W * B).sum(0) - W * B) / (W.sum(0) - W)
    return float((W * B * P).sum() / np.sqrt((W * B**2).sum() * (W * P**2).sum()))


def rows(D: Data, w: str, ev: dict, res: dict) -> dict:
    h = WIN[w]
    cnt = np.zeros(len(D.days))
    for x in ev.values():
        cnt[x] += 1
    out = []
    for j, (e, x) in enumerate(ev.items()):
        x = x[x >= h]
        for c in range(len(C)):
            y = res[e][x, c]
            s = x - h  # entry day
            out.append(np.column_stack([y, np.full(len(x), j), np.full(len(x), c), x, D.vix[s], D.S[s, c], np.full(len(x), e in ("fomc", "ecb")), cnt[x]]))
    A = np.vstack(out)
    A = A[np.isfinite(A).all(1)]
    A = A[np.lexsort((A[:, 1], A[:, 3]))]
    past = np.zeros(len(A))
    for c in range(len(C)):  # mean outcome of the last 12 rows of the class that ended before the entry day
        q = np.flatnonzero(A[:, 2] == c)
        cs = np.r_[0, np.cumsum(A[q, 0])]
        m = np.searchsorted(A[q, 3], A[q, 3] - h, "left")
        past[q] = np.where(m >= 12, (cs[m] - cs[np.maximum(m - 12, 0)]) / 12, 0)
    F = np.column_stack([A[:, 4:], past])
    return {"y": A[:, 0], "e": A[:, 1].astype(int), "c": A[:, 2].astype(int), "d": A[:, 3].astype(int), "F": F}


def held_out(R: dict, h: int, model: str) -> np.ndarray:
    y, e, c, d, F = (R[k] for k in ("y", "e", "c", "d", "F"))
    p = np.full(len(y), np.nan)
    if model == "M1":
        G = (F - F.mean(0)) / np.maximum(F.std(0), 1e-9)
        X = (np.eye(len(C))[c][:, :, None] * np.column_stack([np.ones(len(G)), G])[:, None, :]).reshape(len(y), -1)
    else:
        X = np.column_stack([c, F])
    for j in np.unique(e):
        te = e == j
        td = np.unique(d[te])
        k = np.searchsorted(td, d)
        gap = np.minimum(np.abs(d - td[np.minimum(k, len(td) - 1)]), np.abs(d - td[np.maximum(k - 1, 0)]))
        tr = ~te & (gap >= h)
        if model == "M1":
            A = X[tr]
            p[te] = X[te] @ np.linalg.solve(A.T @ A + tr.sum() / len(C) * np.eye(A.shape[1]), A.T @ y[tr])
        else:
            m = lgb.train({"objective": "l2", "num_leaves": 4, "learning_rate": 0.03, "min_data_in_leaf": 200, "verbose": -1, "num_threads": 1, "deterministic": True, "seed": 0},
                          lgb.Dataset(X[tr], y[tr], categorical_feature=[0]), 100)
            p[te] = m.predict(X[te], num_threads=1)
    return p


def corr_in_class(p: np.ndarray, y: np.ndarray, c: np.ndarray) -> float:
    a, b = p.copy(), y.copy()
    for k in np.unique(c):
        a[c == k] -= a[c == k].mean()
        b[c == k] -= b[c == k].mean()
    s = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / s) if s > 1e-12 else 0.0


def score(D: Data, ev: dict, plant: tuple[str, float] | None = None, ml: bool = True) -> dict:
    out = {}
    for w, h in WIN.items():
        Y = D.y[w]
        if plant and plant[0] == "drift":  # every type gets the same drift, in units of the window's sigma
            Y = {}
            for e in ev:
                Y[e] = D.y[w][e].copy()
                for q in ev:  # a type that shares the end time carries the drift too
                    if END[q] == END[e]:
                        Y[e][ev[q]] += plant[1]
        B, V, res = effects(D, w, ev, Y)
        out[f"{w} M0"] = m0(B, V)
        out[f"{w} M0 without FOMC, ECB"] = m0(B, V, (EV.index("fomc"), EV.index("ecb")))
        if ml:
            R = rows(D, w, ev, res)
            if plant and plant[0] == "state":
                s = R["F"][:, 0] - R["F"][:, 0].mean()
                R["y"] = R["y"] + plant[1] * R["y"].std() * s / s.std()
            for m in ("M1", "M2"):
                out[f"{w} {m}"] = corr_in_class(held_out(R, h, m), R["y"], R["c"])
    return out


def _null(k: int, plant: tuple[str, float] | None = None, ml: bool = True) -> dict:
    global _D
    if "_D" not in globals():
        _D = Data()
    return score(_D, fake_events(_D.ev, _D.month, OFFS, np.random.default_rng(1000 + k)), plant, ml)


def run(n_null: int, n_pow: int, jobs: int) -> None:
    t0 = time.time()
    D = Data()
    with Parallel(n_jobs=jobs) as par:
        N = par(delayed(_null)(k) for k in range(n_null))
        obs = score(D, D.ev)
        print(f"{n_null} fake calendars, {time.time() - t0:.0f}s\n{'':28s}{'real':>8s}{'null mean':>11s}{'null 95%':>10s}{'p':>8s}")
        crit = {}
        for k, v in obs.items():
            a = np.array([x[k] for x in N])
            crit[k] = np.quantile(a, 0.975 if "M0" in k else 0.9875)
            print(f"{k:28s}{v:+8.3f}{a.mean():+11.3f}{np.quantile(a, .95):+10.3f}{p_right(v, a):8.3f}")
        print("\nPower: share of planted fake calendars above the critical value")
        for kind, sizes, ml in (("drift", (0.05, 0.10, 0.15), False), ("state", (0.05, 0.10, 0.15), True)):
            for s in sizes:
                P = par(delayed(_null)(5000 + k, (kind, s), ml) for k in range(n_pow))
                ks = [k for k in obs if ("M0" in k and "without" not in k) == (kind == "drift") and "without" not in k]
                print(f"  {kind} {s:.2f}: " + "  ".join(f"{k} {np.mean([x[k] > crit[k] for x in P]):.2f}" for k in ks))
    half = np.array([d.year <= 2015 for d in D.days])
    for w in WIN:
        B, V, _ = effects(D, w, D.ev, D.y[w])
        b1, b2 = effects(D, w, D.ev, D.y[w], half)[0], effects(D, w, D.ev, D.y[w], ~half)[0]
        W = 1 / V
        mu = (W * B).sum(0) / W.sum(0)
        q = (W * (B - mu) ** 2).sum(0)
        tau2 = np.maximum((q - (len(B) - 1)) / (W.sum(0) - (W**2).sum(0) / W.sum(0)), 0)  # DerSimonian-Laird
        sh = mu + (B - mu) * tau2 / (tau2 + V)
        print(f"\n{w}: effect in sigma (t) | half 2011-15 / half 2016-19 | shrunk.  class mean {dict(zip(C, mu.round(3)))}  spread between types {dict(zip(C, np.sqrt(tau2).round(3)))}")
        for j, e in enumerate(EV):
            print(f"  {e:22s}" + "  ".join(f"{c} {B[j, i]:+.2f} ({B[j, i] / V[j, i] ** .5:+.1f}) {b1[j, i]:+.2f}/{b2[j, i]:+.2f} -> {sh[j, i]:+.2f}" for i, c in enumerate(C)))
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="class returns and event days only; prints counts, no outcome")
    ap.add_argument("--time-null", action="store_true", help="time a few fake calendars, print nothing about the real one")
    ap.add_argument("--null", type=int, default=400)
    ap.add_argument("--power", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=10)
    x = ap.parse_args()
    if x.build:
        build()
    elif x.time_null:
        t = time.time()
        r = [_null(k) for k in range(3)]
        print(f"{(time.time() - t) / 3:.1f}s per fake calendar", {k: [round(q[k], 3) for q in r] for k in r[0]})
    else:
        run(x.null, x.power, x.jobs)
