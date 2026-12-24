#!/usr/bin/env python3
"""
Trade only when cost is cheap against the volatility to come (roadmap step 5, approved by Quang 2026-12-24). Dev only, no 2020+ price.

Ratio, known at the decision:  c = (median spread of the last 30 minutes + commission for both sides) / forecast volatility of the holding time
    forecast = sig x sqrt(EWMA, half-life 40 days, of [realised variance of the same holding time from the same clock on earlier days / sig^2])
Filter: keep a trade when c is below the 1/3 quantile of c over the previous 250 trading days, all decisions and symbols of the sleeve pooled.
A dropped trade is simply removed; the other trades of the sleeve do not change.

Three sleeves, one configuration each, fixed before any return was looked at:
    FX2         EURUSD, USDJPY at 15:55, two days         2017-01..2018-06 | 2018-07..2019-12   Sharpe, cfd_real
    GOTOBI      short USDJPY after the Tokyo fix, 305 min 2015-01..2017-06 | 2017-07..2019-12   Sharpe
    REVERSAL    halfhour_reversal, nine pairs, 60 min     2012-01..2015-12 | 2016-01..2019-12   mean net bp a trade
Rule:
    - the filter passes on a sleeve if, in BOTH halves, its statistic is above the 90% point of 1000 random subsets with the same number of trades;
    - FX2 and GOTOBI: used in the portfolio only if it passes and the four sleeves (2017-2019, mean of InvVol and EW Sharpe) gain at least 0.05;
    - REVERSAL: becomes a sleeve candidate only if it passes and its mean net is above 0 in both halves (lower cost alone beats random subsets);
    - otherwise the direction is closed. PF_CORE3 and PRE_CPI have too few trades to filter.
Descriptive: the same statistic when the filter is moved by whole weeks (clock kept), thirds of c, link of c with spread and volatility.

    explore_cost_vol_filter_2012_2019.py --check     no returns: share kept, causality
    explore_cost_vol_filter_2012_2019.py --run       one look, one line in research/dev_ledger.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "research" / "hunt_2026-12-23" / "fx")]

import features as FXF  # noqa: E402  (research/hunt_2026-12-23/fx)

from goldenforest import feature_lab as L  # noqa: E402

LAB = ROOT / "data" / "derived" / "feature_lab"
END = datetime.date(2019, 12, 31)
Q, REF_DAYS, MIN_DAYS, HL = 1 / 3, 250, 120, 40
HALVES = {"FX2": ("2017-01-01", "2018-07-01", "2020-01-01"), "GOTOBI": ("2015-01-01", "2017-07-01", "2020-01-01"), "REVERSAL": ("2012-01-01", "2016-01-01", "2020-01-01")}


def cost_ratio(P: L.Panel, rows: np.ndarray, syms: list[str], n: int) -> dict[str, np.ndarray]:
    """rows x symbols: c, spread (bp), forecast (bp) and keep (NaN before there is enough history). n: holding time in 5-minute bars."""
    js = [P.s(x) for x in syms]
    lag = -(-n // 288)
    win = rows[:, None] - np.arange(6)
    day = P.week[rows].astype(np.int64) * 5 + P.slot[rows] // 288
    # one decision a day is one clock, even when daylight saving moves its New York time (Gotobi is fixed in Tokyo time)
    clock = P.minute[rows] if len(np.unique(day)) < len(rows) else np.zeros(len(rows), int)
    out = {k: np.full((len(rows), len(js)), np.nan) for k in ("spr", "fc")}
    fut_row = rows + n
    inside = fut_row < len(P.t)
    for a, j in enumerate(js):
        b, k = P.f["bid"][:, j].astype(float), P.f["ask"][:, j].astype(float)
        sp = 1e4 * (k - b) / (0.5 * (k + b))
        w = sp[np.maximum(win, 0)]
        some = np.isfinite(w).any(1)
        out["spr"][some, a] = np.nanmedian(w[some], axis=1)
        rv = P.f["rv"][:, j].astype(float)
        cs = np.r_[0.0, np.cumsum(np.nan_to_num(rv))]
        y = np.full(len(rows), np.nan)
        y[inside] = cs[fut_row[inside] + 1] - cs[rows[inside] + 1]
        s = P.f["sig"][rows, j].astype(float)
        y = np.where(y > 0, y / s**2, np.nan)
        for m in np.unique(clock):
            z = np.flatnonzero(clock == m)
            e = FXF._ewm(y[z][:, None], HL)[:, 0]
            cnt = np.cumsum(np.isfinite(y[z]))
            e[cnt < 40] = np.nan
            f = np.full(len(z), np.nan)
            f[lag:] = e[:-lag]
            out["fc"][z, a] = 1e4 * s[z] * np.sqrt(f)
    fee = 2 * np.array([L.COMMISSION_BP[L.kind(x)] for x in syms])
    c = (out["spr"] + fee) / out["fc"]
    u, first = np.unique(day, return_index=True)
    first = np.r_[first, len(rows)]
    thr = np.full(len(rows), np.nan)
    for k in range(MIN_DAYS, len(u)):
        v = c[first[max(k - REF_DAYS, 0)]:first[k]]
        v = v[np.isfinite(v)]
        if len(v) >= MIN_DAYS * len(js) * 0.8:
            thr[first[k]:first[k + 1]] = np.quantile(v, Q)
    return out | {"c": c, "keep": np.where(np.isfinite(c) & np.isfinite(thr)[:, None], c < thr[:, None], np.nan)}


def decision_rows(P: L.Panel, name: str) -> tuple[np.ndarray, list[str], int]:
    if name == "FX2":
        return np.flatnonzero(P.minute == 15 * 60 + 55), ["EURUSD", "USDJPY"], 576
    if name == "GOTOBI":
        return np.flatnonzero(P.t % 86_400_000 == 55 * 60_000), ["USDJPY"], 61
    return np.flatnonzero((P.minute % 60 == 0) & ((P.minute <= 14 * 60) | (P.minute >= 20 * 60))), FXF.FX, 12


def trades(P: L.Panel, name: str) -> dict[str, np.ndarray]:
    """i: panel row, a: symbol number within the sleeve, r: net return, date."""
    rows, syms, _ = decision_rows(P, name)
    if name == "REVERSAL":
        i, s, v = map(np.asarray, FXF.build(P, LAB / "daily")["halfhour_reversal"][:3])
        g = v != 0
        i, s, v = i[g], s[g], v[g]
        o = L.outcomes(P, i, s, 60)
        r, gross = np.where(v > 0, o["up"], o["dn"]), np.where(v > 0, o["mid"], -o["mid"])
        g = np.isfinite(r)
        at = {P.s(x): a for a, x in enumerate(syms)}
        return {"i": i[g], "a": np.array([at[x] for x in s[g]]), "r": r[g], "gross": gross[g], "date": P.date[i[g]]}
    if name == "GOTOBI":
        d = pl.read_parquet(ROOT / "data/derived/oos_zeroswap_3sleeves_2015_2024.parquet").filter((pl.col("sleeve") == "N4_POST_GOTOBI_S") & (pl.col("ny_date") <= END)).sort("dec_ms")
        dec, r, dt, a = d["dec_ms"].to_numpy(), d["r_net"].to_numpy() / 100, d["ny_date"].to_numpy(), np.zeros(d.height, int)
    else:
        import run_trial_int1_btc_fomc_oos as A
        grid = A._nyse_dates(datetime.date(2017, 1, 1), END)
        z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2019.npz")
        fx = A._build_fx2_mlp_sw(END, grid, seeds=[0])  # only the rows and the evaluator; predictions come from the saved run
        ens, sym, dm = np.nanmean(z["fx2_preds_seed"], 0), fx["rows"]["symbol"], fx["rows"]["dec_ms"]
        by = [fx["eval"](ens, (sym == x).astype(float))[0]["cfd_real"] for x in syms]
        np.testing.assert_allclose(by[0] + by[1], z["FX2_MLP_SW_k0.50__cfd_real"], atol=1e-12)
        pos = {d.isoformat(): q for q, d in enumerate(grid)}
        when = {(str(x), datetime.datetime.fromtimestamp(t / 1000, datetime.timezone.utc).date().isoformat()): t for x, t in zip(sym, dm)}
        k = [(q, a) for a in (0, 1) for q in np.flatnonzero(by[a])]
        inv = {q: d for d, q in pos.items()}
        dec = np.array([when[(syms[a], inv[q])] for q, a in k])
        r, dt, a = np.array([by[a][q] for q, a in k]), np.array([inv[q] for q, a in k], "datetime64[D]"), np.array([a for _, a in k])
    i = np.searchsorted(P.t, dec)
    i = np.minimum(i, len(P.t) - 1)
    ok = P.t[i] == dec
    print(f"  {name}: {len(dec)} trades, {int((~ok).sum())} off the panel grid")
    return {"i": i[ok], "a": a[ok], "r": r[ok], "date": dt[ok].astype("datetime64[D]")}


def keep_of(P: L.Panel, name: str, t: dict) -> tuple[np.ndarray, dict]:
    rows, syms, n = decision_rows(P, name)
    R = cost_ratio(P, rows, syms, n)
    at = np.searchsorted(rows, t["i"])
    assert (rows[at] == t["i"]).all()
    return R["keep"][at, t["a"]], {k: R[k][at, t["a"]] for k in ("c", "spr", "fc")}


def check(P: L.Panel) -> None:
    for name in HALVES:
        rows, syms, n = decision_rows(P, name)
        R = cost_ratio(P, rows, syms, n)
        yr = P.date[rows].astype("datetime64[Y]").astype(int) + 1970
        ok = np.isfinite(R["keep"])
        print(f"{name}: kept by year", {int(y): round(float(np.nanmean(R['keep'][yr == y])), 2) for y in np.unique(yr) if ok[yr == y].any()})
        print("  by symbol", {s: round(float(np.nanmean(R["keep"][:, a])), 2) for a, s in enumerate(syms)}, "| median spread bp", np.round(np.nanmedian(R["spr"], 0), 2), "| median forecast bp", np.round(np.nanmedian(R["fc"], 0), 1))
        for cut in (0.45, 0.7, 0.9):  # nothing before the cut may change when later data is gone
            m = int(len(P.t) * cut)
            p = P.upto(m)
            r2 = decision_rows(p, name)[0]
            R2 = cost_ratio(p, r2, syms, n)
            for k in ("c", "keep"):
                np.testing.assert_allclose(R2[k], R[k][:len(r2)], rtol=1e-7, equal_nan=True)
    print("causal")


def sharpe(v: np.ndarray) -> float:
    return float(v.mean() / v.std(ddof=1) * np.sqrt(252))


def run(P: L.Panel, note: str = "") -> None:
    import run_trial_int1_btc_fomc_oos as A

    from goldenforest.validate import log_dev

    rng = np.random.default_rng(0)
    z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2019.npz")
    g17 = z["dates"].astype("datetime64[D]")
    grid = np.array(A._nyse_dates(datetime.date(2015, 1, 1), END), "datetime64[D]")
    names = {"FX2": "FX2_MLP_SW_k0.50", "GOTOBI": "G1a_GOTOBI_S", "PF": "PF_CORE3", "CPI": "PRE_CPI_XAUUSD"}
    four = {k: z[f"{v}__cfd_real"] for k, v in names.items()}

    def combo(d: dict) -> np.ndarray:
        s = list(d.values())
        return np.array([sharpe(A._inv_vol_series(s, 120)), sharpe(A._ew_2019_scaled(s, np.ones(len(g17), bool)))])

    base, verdict = combo(four), {}
    for name, (d0, d1, d2) in HALVES.items():
        t = trades(P, name)
        keep, x = keep_of(P, name, t)
        have = np.isfinite(keep)
        t, keep, x = {k: v[have] for k, v in t.items()}, keep[have] == 1, {k: v[have] for k, v in x.items()}
        rev, passed, res = name == "REVERSAL", [], []
        wk = P.week[t["i"]].astype(np.int64)
        for lo, hi in ((d0, d1), (d1, d2)):
            h = (t["date"] >= np.datetime64(lo)) & (t["date"] < np.datetime64(hi))
            r, kp, n = t["r"][h], keep[h], int(keep[h].sum())
            if rev:
                stat = lambda m: float(r[m].mean())  # noqa: E731
            else:
                days = grid[(grid >= np.datetime64(lo)) & (grid < np.datetime64(hi))]
                q = np.searchsorted(days, t["date"][h])
                stat = lambda m: sharpe(np.bincount(q[m], r[m], minlength=len(days)))  # noqa: E731
            null = np.empty(1000)
            for b in range(1000):
                m = np.zeros(len(r), bool)
                m[rng.choice(len(r), n, replace=False)] = True
                null[b] = stat(m)
            s, q90 = stat(kp), float(np.quantile(null, 0.9))
            passed.append(s > q90 and (not rev or s > 0))
            res.append(round(s, 2))
            print(f"{name} {lo[:7]}..{hi[:7]}: {len(r)} trades, kept {n} ({n / len(r):.0%}) | all {stat(np.ones(len(r), bool)):+.3f} kept {s:+.3f} dropped {stat(~kp):+.3f} | random 90% {q90:+.3f}, p {(1 + np.sum(null >= s)) / 1001:.3f}"
                  + (f" | gross kept {t['gross'][h][kp].mean():+.3f} all {t['gross'][h].mean():+.3f}" if rev else ""))
        third = np.digitize(x["c"], np.quantile(x["c"], [1 / 3, 2 / 3]))
        unit = 1 if rev else 1e2
        print("  thirds of c, cheap to dear: mean net", [round(float(t["r"][third == k].mean() * unit), 3) for k in range(3)], "bp" if rev else "R",
              "| rank corr of c with spread", round(A._spearman(x["c"], x["spr"]), 2), "with forecast volatility", round(A._spearman(x["c"], x["fc"]), 2), "| median c", round(float(np.median(x["c"])), 4))
        if rev:  # move the filter by whole weeks: same clock, same pair
            rows, syms, nb = decision_rows(P, name)
            K = np.full((int(P.week.max()) + 1, 1440, len(syms)), np.nan, np.float32)
            K[P.week[rows], P.slot[rows]] = cost_ratio(P, rows, syms, nb)["keep"]
            a, b = int(wk.min()), int(wk.max())
            sh = []
            for c in range(6, b - a + 1 - 6, 2):
                m = K[(wk - a + c) % (b - a + 1) + a, P.slot[t["i"]], t["a"]] == 1
                sh.append(t["r"][m].mean())
            print(f"  filter moved by whole weeks: kept {t['r'][keep].mean():+.3f}, moved mean {np.mean(sh):+.3f}, share at least as high {np.mean(np.array(sh) >= t['r'][keep].mean()):.3f}")
            print("  kept net by pair", {s: (int((keep & (t["a"] == a)).sum()), round(float(t["r"][keep & (t["a"] == a)].mean()), 2)) for a, s in enumerate(syms) if (keep & (t["a"] == a)).any()})
            print("  kept net by year", {int(y): round(float(t["r"][keep & (t["date"].astype("datetime64[Y]").astype(int) + 1970 == y)].mean()), 2) for y in range(2012, 2020)})
            verdict[name] = (all(passed), res, None)
        else:
            new = np.zeros(len(g17))
            m = keep & (t["date"] >= g17[0]) & np.isin(t["date"], g17)
            np.add.at(new, np.searchsorted(g17, t["date"][m]), t["r"][m])
            gain = combo(four | {name: new}) - base
            print(f"  four sleeves 2017-2019 InvVol, EW: {np.round(base, 2)} -> change {np.round(gain, 2)}, mean {gain.mean():+.3f}")
            verdict[name] = (all(passed) and gain.mean() >= 0.05, res, round(float(gain.mean()), 2))
        print(f"  {name}: {'PASS' if verdict[name][0] else 'fail'}")
    log_dev("COST_VOL_FILTER", "scripts/explore_cost_vol_filter_2012_2019.py", 3, "FX2 2017-2019, Gotobi 2015-2019, half-hour reversal 2012-2019",
            "; ".join(f"{k} {'pass' if v[0] else 'fail'} halves {v[1]} portfolio {v[2]}" for k, v in verdict.items()) + note)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--note", default="", help="added to the ledger line")
    x = ap.parse_args()
    P = L.load(LAB)
    assert P.t.max() < 1_577_836_800_000 + 1
    if x.check:
        check(P)
    if x.run:
        run(P, x.note)
