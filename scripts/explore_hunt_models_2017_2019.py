"""
Do the four features that passed on 2017-2019 add anything to a model? And does the one tradable rule help the portfolio without BTC?
Settings and rule committed before the run.

    python scripts/explore_hunt_models_2017_2019.py [models|sleeve]

Models: pooled ridge (penalty 1000 on standardised inputs) and LightGBM (200 trees, 15 leaves), one setting each, trained on 2012 up to the test year less
7 days, test years 2017, 2018, 2019. Base inputs: returns over 30 min, 1 h, 4 h, 24 h, 5 d and 20 d in units of sig, distance to the 20-day high and low,
day against 20-day realised variance, VIX against its 20-day mean, clock and weekday, all also times an index flag.
    60 min    halfhour_reversal decisions (FX)                    + halfhour_reversal
    240 min   efficiency_switch_4h decisions (nine symbols)       + efficiency_switch_4h
    1 d, 5 d  15:55 New York every day, US indices and DAX        + turnaround_tuesday, yield10_20d_equity
A set stays in the model if the ic rises with both models and the 90% interval of the rise (week blocks) is above zero for at least one of them.

Sleeve: turnaround_tuesday, notional = value x 10% a year / sig (value capped at 2), equal weight for each index, net of spread and financing, zero on other days.
Kept as a candidate if adding it to the four sleeves without BTC raises the mean of the InvVol and EW Sharpe by at least 0.05.
These are the years on which the features were confirmed, so gains here are not independent evidence.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from goldenforest import feature_lab as L  # noqa: E402

HUNT, LAB = ROOT / "research" / "hunt_2026-12-23", ROOT / "data" / "derived" / "feature_lab"
US = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
YEARS = (2017, 2018, 2019)


def features(P: L.Panel, n: str) -> dict:
    sys.path.insert(0, str(HUNT / n))
    sp = importlib.util.spec_from_file_location(f"hunt_{n}", HUNT / n / "features.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m.build(P, LAB / "daily")


def base(P: L.Panel, i: np.ndarray, s: np.ndarray) -> np.ndarray:
    X = np.zeros((len(i), 14))
    v = pl.read_parquet(LAB / "daily" / "vix.parquet").sort("available_ms")
    c = np.log(v["close"].to_numpy())
    z = c - np.array([c[max(k - 19, 0):k + 1].mean() for k in range(len(c))])
    j = np.searchsorted(v["available_ms"].to_numpy(), P.t[i], "right") - 1
    vz, day = z[j], 288
    for q in np.unique(s):
        k = s == q
        m = pl.Series(P.mid(P.symbols[q])).fill_nan(None).forward_fill()
        lm = np.log(m.to_numpy())
        hi, lo = (getattr(m, f)(20 * day, min_samples=5 * day).to_numpy() for f in ("rolling_max", "rolling_min"))
        cs = np.r_[0.0, np.cumsum(np.nan_to_num(np.asarray(P.rv[:, q], float)))]
        r, sg = i[k], np.asarray(P.sig[i[k], q], float)
        for a, b in enumerate((6, 12, 48, day, 5 * day, 20 * day)):
            X[k, a] = (lm[r] - lm[np.maximum(r - b, 0)]) / (sg * np.sqrt(b / day))
        X[k, 6], X[k, 7] = np.log(hi[r]) - lm[r], lm[r] - np.log(lo[r])
        X[k, 6:8] /= sg[:, None]
        d1, d20 = cs[r + 1] - cs[np.maximum(r + 1 - day, 0)], cs[r + 1] - cs[np.maximum(r + 1 - 20 * day, 0)]
        X[k, 8] = np.log(np.maximum(20 * d1, 1e-12) / np.maximum(d20, 1e-12))
    X[:, 9] = vz
    X[:, 10], X[:, 11] = np.sin(P.minute[i] / 1440 * 2 * np.pi), np.cos(P.minute[i] / 1440 * 2 * np.pi)
    wd = P.slot[i] // 288
    X[:, 12], X[:, 13] = (wd == 0) * 1.0, (wd == 4) * 1.0
    X = np.clip(np.nan_to_num(X), -8, 8)
    ix = np.array([L.kind(P.symbols[q]) == "index" for q in s], float)[:, None]
    return np.hstack([X, X * ix]) if 0 < ix.mean() < 1 else X


def attach(i: np.ndarray, s: np.ndarray, f: tuple) -> np.ndarray:
    d = {(int(a), int(b)): c for a, b, c in zip(*f[:3]) if np.isfinite(c)}
    return np.array([d.get((int(a), int(b)), 0.0) for a, b in zip(i, s)])


def fit(kind: str, X: np.ndarray, y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    if kind == "ridge":
        m, q = X.mean(0), X.std(0) + 1e-12
        A = (X - m) / q
        return (Z - m) / q @ np.linalg.solve(A.T @ A + 1000 * np.eye(X.shape[1]), A.T @ (y - y.mean()))  # no intercept: the drift is not a forecast
    import lightgbm as lgb
    g = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=max(len(X) // 100, 50), subsample=0.7, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=10, n_jobs=2, random_state=0, verbose=-1).fit(X, y)
    return g.predict(Z) - y.mean()


def models(P: L.Panel) -> None:
    fx, tr, ix, cr = features(P, "fx"), features(P, "trader"), features(P, "index"), features(P, "cross")
    close = np.flatnonzero((P.minute == 955) & (P.date >= np.datetime64("2012-01-01")))
    idx = [P.s(x) for x in [*US, "DEUIDXEUR"]]
    di, ds = np.repeat(close, len(idx)), np.tile(idx, len(close))
    yld = cr["yield10_20d_equity"]
    last = {}
    for a, b, c in zip(*yld[:3]):
        last.setdefault(int(b), []).append((int(a), c))
    y20 = np.zeros(len(di))
    for q in idx:  # decided earlier in the day than 15:55: take the latest value of the same day
        w = sorted(last.get(q, []))
        r, v = np.array([x[0] for x in w]), np.array([x[1] for x in w])
        k = ds == q
        j = np.searchsorted(r, di[k], "right") - 1
        y20[k] = np.where((j >= 0) & (di[k] - r[np.maximum(j, 0)] < 288), np.nan_to_num(v[np.maximum(j, 0)]), 0.0)
    two = np.column_stack([attach(di, ds, ix["turnaround_tuesday"]), y20])
    h1, e4 = fx["halfhour_reversal"], tr["efficiency_switch_4h"]
    tasks = [("60 min", *map(np.asarray, h1[:2]), h1[3], np.asarray(h1[2], float)[:, None]), ("240 min", *map(np.asarray, e4[:2]), e4[3], np.asarray(e4[2], float)[:, None]),
             ("1 d", di, ds, "1d", two), ("5 d", di, ds, "5d", two)]
    rng = np.random.default_rng(0)
    for name, i, s, h, extra in tasks:
        k = (P.date[i] >= np.datetime64("2012-01-01")) & np.isfinite(extra).all(1)
        i, s, extra = i[k], s[k], extra[k]
        if len(i) > 200_000:  # keep every second decision time
            k = (P.slot[i] // 12) % 2 == 0
            i, s, extra = i[k], s[k], extra[k]
        z = L.outcomes(P, i, s, h)["z"]
        X = base(P, i, s)
        yr = P.date[i].astype("datetime64[Y]").astype(int) + 1970
        up = []
        for kind in ("ridge", "lgbm"):
            pr = {}
            for tag, A in (("without", X), ("with", np.hstack([X, extra]))):
                f = np.full(len(i), np.nan)
                for y in YEARS:
                    tr_ = np.isfinite(z) & (P.date[i] < np.datetime64(f"{y}-01-01") - np.timedelta64(8, "D"))
                    f[yr == y] = fit(kind, A[tr_], np.clip(z[tr_], -5, 5), A[yr == y])
                pr[tag] = f
                e = L.evaluate(P, i, s, f, h, "2017-01-01", "2019-12-31")
                print(f"{name:8}{kind:6}{tag:8} ic {e['ic']:+.4f} p {e['p']:.3f} years {e['years']} net {e['net']} strong half net {e['strong_net']}", flush=True)
            t = np.isfinite(z) & np.isfinite(pr["with"])
            w, zc = P.week[i[t]], np.clip(z[t], -6, 6)
            u, g = np.unique(w, return_inverse=True)
            S = {a: [np.bincount(g, q) for q in (b[t] * zc, b[t] ** 2, zc**2)] for a, b in pr.items()}

            def ic(a: str, o: np.ndarray) -> float:
                return S[a][0][o].sum() / np.sqrt(S[a][1][o].sum() * S[a][2][o].sum())

            every = np.arange(len(u))
            d = ic("with", every) - ic("without", every)
            b = [ic("with", o) - ic("without", o) for o in (rng.integers(0, len(u), len(u)) for _ in range(2000))]
            lo, hi = np.quantile(b, [0.05, 0.95])
            up.append((d, lo))
            print(f"{name:8}{kind:6}rise {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        print(f"{name}: {'STAYS' if min(x[0] for x in up) > 0 and max(x[1] for x in up) > 0 else 'dropped'}\n", flush=True)


def sleeve(P: L.Panel) -> None:
    import run_trial_int1_btc_fomc_oos as A
    i, s, v, h = features(P, "index")["turnaround_tuesday"]
    i, s, v = np.asarray(i), np.asarray(s), np.asarray(v, float)
    k = np.isfinite(v) & (v > 0)
    i, s, v = i[k], s[k], np.minimum(v[k], 2.0)
    j, _ = L.exit_rows(P, i, h)
    o = L.outcomes(P, i, s, h)
    r = o["up"] / 1e4 * v * 0.10 / np.sqrt(252) / np.asarray(P.sig[i, s], float)  # same risk unit as the other sleeves
    ok = np.isfinite(r)
    z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2019.npz", allow_pickle=True)
    g = np.array([np.datetime64(str(d)[:10]) for d in z["dates"]])
    days = np.arange("2012-01-01", "2020-01-01", dtype="datetime64[D]")
    days = days[np.is_busday(days)]
    x = np.bincount(np.searchsorted(days, P.date[j[ok]]), r[ok], len(days))

    def sh(a: np.ndarray) -> float:
        return float(a.mean() / a.std(ddof=1) * np.sqrt(252))

    y = days.astype("datetime64[Y]").astype(int) + 1970
    m1 = y >= 2017
    print("turnaround_tuesday: Sharpe 2012-16", round(sh(x[~m1]), 2), "2017-19", round(sh(x[m1]), 2), "by year", {int(q): round(sh(x[y == q]), 2) for q in np.unique(y)},
          "Mondays traded 2017-19:", len(np.unique(P.date[i[ok & (P.date[i] >= np.datetime64('2017-01-01'))]])))
    top = np.sort(x[m1])[::-1]
    print("  without its best three days:", round(sh(np.where(np.isin(x[m1], top[:3]), 0, x[m1])), 2), "by symbol", {P.symbols[q][:7]: round(float(np.nanmean(o['up'][(s == q) & (P.date[i] >= np.datetime64('2017-01-01'))])), 1) for q in np.unique(s)}, "bp")
    t = dict(zip(days, x))
    v1 = np.array([t.get(d, 0.0) for d in g])
    four = {n: z[f"{n}__cfd_real"] for n in ("FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "PRE_CPI_XAUUSD")}
    btc = z["BTCUSD_T4_BRK_d10__cfd_real"]

    def combo(q: list) -> tuple[float, float]:
        return round(sh(A._inv_vol_series(q, 120)), 3), round(sh(np.mean([a / a.std(ddof=1) for a in q], 0)), 3)

    a, b, c = combo([*four.values(), btc]), combo(list(four.values())), combo([*four.values(), v1])
    print("2017-2019 InvVol, EW: five sleeves", a, "| without BTC", b, "| without BTC, with Tuesday", c, "| correlations", {n: round(float(np.corrcoef(v1, q)[0, 1]), 2) for n, q in four.items()})
    gain = np.mean(np.array(c) - b)
    print(f"gain {gain:+.3f}: {'candidate' if gain >= 0.05 else 'not kept'}")


if __name__ == "__main__":
    P = L.load(LAB)
    todo = sys.argv[1:] or ["models", "sleeve"]
    if "models" in todo:
        models(P)
    if "sleeve" in todo:
        sleeve(P)
