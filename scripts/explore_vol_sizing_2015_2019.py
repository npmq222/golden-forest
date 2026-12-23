#!/usr/bin/env python3
"""
Same trades, three ways of sizing (roadmap step 4). Dev only: portfolio 2017-2019, volatility 2015-2019. No 2020+ price.

  A0  today: FX2 and Gotobi 1/EWMA20, BTC 10% target on a blend of EWMA20 and EWMA60, pre-FOMC and pre-CPI constant notional
  A1  every sleeve 1/EWMA20 of daily returns (one risk unit, no model)
  A2  every sleeve 1/forecast: walk-forward log-HAR on 5-minute variance (1, 5, 22 days) + VIX + "FOMC, NFP, CPI or ECB before the next
      decision" + Friday, one specification for all symbols (goldenforest.volforecast). BTC keeps today's sigma until it has 250 days.

Score: gain in cfd_real Sharpe of the five sleeves over A0, averaged over the two combiners in use (InvVol120d, EW scaled by its own sd).
Fixed before the first run (2 configurations):
  - A1 or A2 enters the portfolio only if its gain is at least +0.05 AND above 90% of 500 placebos (the same size multipliers moved
    in time within each sleeve and symbol);
  - if both pass, A1 is kept unless A2 is better by at least 0.05;
  - otherwise the forecast is used for costs and label scale only.
Descriptive: QLIKE of the next interval, gains by sleeve and by year, three event sleeves over 2015-2019.
"""

from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_trial_int1_btc_fomc_oos as A  # noqa: E402
from run_trial_port5_port6_oos import _build_pre_cpi_xau_ticks  # noqa: E402

from goldenforest.calendar import ny_ms  # noqa: E402
from goldenforest.continuous_sim import simulate_continuous_asset  # noqa: E402
from goldenforest.validate import p_right  # noqa: E402
from goldenforest.volforecast import har_forecast, realized_var  # noqa: E402

SYMS = ("EURUSD", "USDJPY", "XAUUSD", "USA30IDXUSD", "BTCUSD")
NAMES = ["FX2", "GOTOBI", "PF_CORE3", "BTC", "PRE_CPI"]
END = datetime.date(2019, 12, 31)
CUT = ny_ms(datetime.date(2020, 1, 1), 0)
VOL = ROOT / "data" / "derived" / "vol_forecast_2011_2019.parquet"
TR = ROOT / "data" / "derived" / "vol_sizing_event_trades_2015_2019.parquet"


# ── volatility ──────────────────────────────────────────────────────────────────
def _vol(sym: str) -> pl.DataFrame:
    p = pl.read_parquet(ROOT / "data/derived/continuous_daily_panel_2011_2019.parquet").filter((pl.col("symbol") == sym) & (pl.col("ny_date") <= END)).sort("ny_date")
    dec, days = p["dec_ms"].to_numpy(), p["ny_date"].to_list()
    rv = realized_var(sym, dec, [f"{y}-{m:02d}" for y in range(2011, 2020) for m in range(1, 13)], CUT)
    v = pl.read_parquet(ROOT / "data/daily/vix.parquet").filter(pl.col("date") <= END).sort("available_ms")
    vix = np.log(v["close"].to_numpy())[np.searchsorted(v["available_ms"].to_numpy(), dec, "right") - 1]
    e = pl.read_csv(ROOT / "research/calendar/events.csv").filter(pl.col("event").is_in(["fomc", "nfp", "cpi", "ecb"]) & pl.col("scheduled") & (pl.col("ts_ms") < CUT))
    t = np.sort(e["ts_ms"].to_numpy())
    nxt = np.r_[dec[1:], dec[-1] + 86_400_000]
    news = (np.searchsorted(t, nxt, "right") > np.searchsorted(t, dec, "right")).astype(float)
    fri = np.array([d.weekday() == 4 for d in days], float)
    usable = np.r_[False, np.diff(dec) <= 4.5 * 86_400_000]  # drops the 22 Dec - 2 Jan break
    r = p["obs_r1d"].to_numpy()
    return p.select("symbol", "ny_date", "dec_ms", "sigma_20d", "sigma_eff", "obs_r1d").with_columns(
        pl.Series("rv", rv), pl.Series("usable", usable), pl.Series("har", har_forecast(rv, np.where(np.isfinite(r), r, np.nan), np.column_stack([vix, news, fri]), usable)))


def build() -> None:
    V = pl.concat(Parallel(n_jobs=3)(delayed(_vol)(s) for s in SYMS))
    V.write_parquet(VOL)
    pf, _ = A._build_pre_fomc_ticks(datetime.date(2015, 1, 1), END)
    cpi, _ = _build_pre_cpi_xau_ticks(END)
    c = ["ny_date", "symbol", "dec_ms", *A.REGIMES]
    pl.concat([pf.select(c).with_columns(pl.lit("PF_CORE3").alias("sleeve")), cpi.with_columns(pl.lit("XAUUSD").alias("symbol")).select(c).with_columns(pl.lit("PRE_CPI").alias("sleeve"))]).write_parquet(TR)
    print(V.group_by("symbol", maintain_order=True).agg(pl.len(), pl.col("rv").is_finite().sum().alias("rv_days"), pl.col("ny_date").filter(pl.col("har").is_finite()).min().alias("har_from"),
                                                        pl.col("ny_date").filter(pl.col("har").is_finite()).max().alias("har_to")))


def qlike_table(V: pl.DataFrame) -> None:
    print("Next-interval variance, QLIKE 2015-2019 (each forecast rescaled by its own past ratio to the realised variance)")
    for s in SYMS:
        d = V.filter(pl.col("symbol") == s)
        rv, yr, use = d["rv"].to_numpy(), d["ny_date"].dt.year().to_numpy(), d["usable"].to_numpy()
        q = {}
        for k in ("sigma_20d", "har"):
            f = d[k].to_numpy() ** 2
            z = np.full(len(f), np.nan)
            z[1:] = np.where(use[1:], rv[1:] / f[:-1], np.nan)
            ok = np.isfinite(z)
            lv = np.r_[np.nan, (np.cumsum(np.where(ok, z, 0)) / np.maximum(np.cumsum(ok), 1))[:-1]]
            q[k] = z / lv - np.log(z / lv) - 1
        m = np.isfinite(q["sigma_20d"]) & np.isfinite(q["har"]) & (yr >= 2015)
        dq = q["har"][m] - q["sigma_20d"][m]
        u = dq - dq.mean()
        se = np.sqrt(sum((1 if L == 0 else 2 * (1 - L / 11)) * np.mean(u[L:] * u[:len(u) - L]) for L in range(11)) / len(u))
        by = [round(float(dq[yr[m] == y].mean() / q["sigma_20d"][m][yr[m] == y].mean() * 100)) for y in np.unique(yr[m])]
        print(f"  {s:12s} n={m.sum():4d} EWMA20 {q['sigma_20d'][m].mean():.3f}  HAR {q['har'][m].mean():.3f}  change {dq.mean() / q['sigma_20d'][m].mean() * 100:+.0f}% (t {dq.mean() / se:+.1f})  by year % {by}")


# ── sleeves ─────────────────────────────────────────────────────────────────────
class Book:
    """Daily cfd_real series of the five sleeves for any set of size multipliers."""

    def __init__(self) -> None:
        self.V = pl.read_parquet(VOL)
        self.D = {s: self.V.filter(pl.col("symbol") == s) for s in SYMS}
        self.grid = A._nyse_dates(datetime.date(2015, 1, 1), END)
        self.yr = np.array([d.year for d in self.grid])
        self.m = self.yr >= 2017
        g17 = self.grid[self.m]
        self.pos = {d: i for i, d in enumerate(self.grid)}
        z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2019.npz")
        fx = A._build_fx2_mlp_sw(END, g17, seeds=[0])  # one seed: only the rows and the evaluator are used, predictions come from the cache
        self.ens, self.ev, self.fx = np.nanmean(z["fx2_preds_seed"], 0), fx["eval"], fx["rows"]
        t = pl.read_parquet(TR)
        got = pl.read_parquet(ROOT / "data/derived/oos_zeroswap_3sleeves_2015_2024.parquet").filter((pl.col("sleeve") == "N4_POST_GOTOBI_S") & (pl.col("ny_date") <= END)).sort("dec_ms")
        self.ev_tr = {"GOTOBI": got.select("ny_date", "symbol", "dec_ms", "R", (pl.col("r_net") / 100).alias("ret"))}
        self.ev_tr |= {k: t.filter(pl.col("sleeve") == k).sort("dec_ms", "symbol").with_columns((pl.col("cfd_real") / (3 if k == "PF_CORE3" else 1)).alias("ret")) for k in ("PF_CORE3", "PRE_CPI")}
        b = pl.read_parquet(ROOT / "data/derived/btc_continuous_2017_2019.parquet").sort("ny_date")
        c = b["obs_close"].to_numpy()
        M = np.vstack([A._donchian(c, k) for k in (20, 60, 120)])
        n = np.isfinite(M).sum(0)
        sig = np.where(n > 0, np.clip(np.nansum(M, 0) / np.maximum(n, 1) * 1.15, -2, 2), np.nan)
        self.b = b
        self.bargs = (sig, [b[k].to_numpy() for k in ("exec_mid", "hspr_buy", "hspr_sell")] + [b["tradable"].to_numpy(), b["n_nights"].to_numpy(), b["y3m"].to_numpy()])
        self.z = z
        self.base = self.series(self.sizes("A0"))
        for k, q in zip(NAMES, ("FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "BTCUSD_T4_BRK_d10", "PRE_CPI_XAUUSD")):
            np.testing.assert_allclose(self.base[k][self.m], z[f"{q}__cfd_real"], atol=1e-12, err_msg=k)  # A0 must be the recorded series

    def at(self, sym: np.ndarray, dec: np.ndarray, col: str) -> np.ndarray:
        """Forecast known at the last 15:55 decision not after `dec`."""
        out = np.full(len(dec), np.nan)
        for s in np.unique(sym):
            k = sym == s
            j = np.searchsorted(self.D[s]["dec_ms"].to_numpy(), dec[k], "right") - 1
            out[k] = self.D[s][col].to_numpy()[j]
        if not (np.isfinite(out).all() and (out > 0).all()):
            raise ValueError(f"missing {col}")
        return out

    def sizes(self, arm: str) -> dict[str, np.ndarray]:
        col = {"A1": "sigma_20d", "A2": "har"}.get(arm)
        o = {}
        o["FX2"] = np.ones(len(self.ens)) if arm != "A2" else self.fx["sigma_1d"] / self.at(self.fx["symbol"], self.fx["dec_ms"], col)
        for k, t in self.ev_tr.items():
            s, d = t["symbol"].to_numpy(), t["dec_ms"].to_numpy()
            if k == "GOTOBI":
                o[k] = np.ones(len(t)) if arm != "A2" else t["R"].to_numpy() / np.sqrt(5 / 24) / self.at(s, d, col)
            else:
                o[k] = np.ones(len(t)) if arm == "A0" else 0.01 / self.at(s, d, col)
        e = self.b["sigma_eff"].to_numpy()
        if arm == "A0":
            o["BTC"] = np.ones(len(e))
        else:
            h = self.D["BTCUSD"]
            f = self.b.select("ny_date").join(h.select("ny_date", col), on="ny_date", how="left", maintain_order="left")[col].to_numpy()
            o["BTC"] = np.where(np.isfinite(f) & (f > 0) & np.isfinite(e), e / f, 1.0)
        return o

    def series(self, sz: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        o = {}
        v = np.zeros(len(self.grid))
        v[self.m] = self.ev(self.ens, sz["FX2"])[0]["cfd_real"]
        o["FX2"] = v
        for k, t in self.ev_tr.items():
            v = np.zeros(len(self.grid))
            for d, r, w in zip(t["ny_date"].to_list(), t["ret"].to_numpy(), sz[k]):
                if d in self.pos:
                    v[self.pos[d]] += r * w
            o[k] = v
        sg, (mid, hb, hs, trd, nn, y3) = self.bargs
        q = simulate_continuous_asset(sg, self.b["sigma_eff"].to_numpy() / sz["BTC"], mid, hb, hs, trd, nn, y3, "BTCUSD", target_vol_ann=0.10, buffer_delta=0.10, max_leverage=4.0, band_mode="to_edge")
        o["BTC"] = A._align_to_grid(np.array(self.b["ny_date"].to_list()), q["pnl_cfd_real"], self.grid)
        return o

    def combos(self, S: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        L = [S[k][self.m] for k in NAMES]
        return {"InvVol": A._inv_vol_series(L, 120), "EW": np.mean([x / x.std(ddof=1) for x in L], 0)}

    def placebo(self, sz: dict[str, np.ndarray], base: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
        """The multipliers of an arm moved in time within each sleeve and symbol."""
        o = {}
        for k, v in sz.items():
            w = v / base[k]
            sym = self.fx["symbol"] if k == "FX2" else (np.zeros(len(w)) if k == "BTC" else self.ev_tr[k]["symbol"].to_numpy())
            w = w.copy()
            sh = rng.random()
            for s in np.unique(sym):
                i = np.flatnonzero(sym == s)
                w[i] = np.roll(w[i], 1 + int(sh * (len(i) - 1)))
            o[k] = w * base[k]
        return o


def sh(v: np.ndarray) -> float:
    return float(v.mean() / v.std(ddof=1) * np.sqrt(252))


def gain(a: dict, b: dict) -> float:
    return float(np.mean([sh(a[k]) - sh(b[k]) for k in a]))


def _placebos(arm: str, ks: list[int]) -> np.ndarray:
    global _B
    if "_B" not in globals():
        _B = Book()
    s0, s1 = _B.sizes("A0"), _B.sizes(arm)
    c0 = _B.combos(_B.base)
    return np.array([gain(_B.combos(_B.series(_B.placebo(s1, s0, np.random.default_rng(1 + k)))), c0) for k in ks])


def run(n_plac: int) -> None:
    B = Book()
    print("A0 equals the recorded sleeves on every day of 2017-2019\n")
    qlike_table(B.V)
    S = {a: B.series(B.sizes(a)) for a in ("A0", "A1", "A2")}
    P = {a: B.combos(v) for a, v in S.items()}
    yr = B.yr[B.m]
    print("\nSharpe, cfd_real, 2017-2019\n" + f"{'':14s}" + "".join(f"{a:>8s}" for a in S))
    for k in NAMES:
        print(f"{k:14s}" + "".join(f"{sh(S[a][k][B.m]):+8.2f}" for a in S))
    for k in ("InvVol", "EW"):
        print(f"5 sleeves {k:4s}"[:14].ljust(14) + "".join(f"{sh(P[a][k]):+8.3f}" for a in S) + "   by year " + " | ".join(f"{a} " + " ".join(f"{sh(P[a][k][yr == y]):+.2f}" for y in (2017, 2018, 2019)) for a in S))
    rng = np.random.default_rng(0)
    n = int(B.m.sum())
    ix = [((rng.integers(0, n, n // 21 + 1)[:, None] + np.arange(21)) % n).ravel()[:n] for _ in range(3000)]
    G = {}
    for a, b in (("A1", "A0"), ("A2", "A0"), ("A2", "A1")):
        g = G[a, b] = gain(P[a], P[b])
        bt = np.array([gain({k: v[i] for k, v in P[a].items()}, {k: v[i] for k, v in P[b].items()}) for i in ix])
        print(f"\n{a} - {b}: gain {g:+.3f}, 90% interval [{np.quantile(bt, .05):+.2f}, {np.quantile(bt, .95):+.2f}]", end="")
        if b == "A0":
            N = np.concatenate(Parallel(n_jobs=6)(delayed(_placebos)(a, list(range(i, n_plac, 12))) for i in range(12)))
            p = p_right(g, N)
            G[a] = g >= 0.05 and p < 0.10
            print(f" | {n_plac} placebos: mean {N.mean():+.3f}, 90% point {np.quantile(N, .9):+.3f}, p {p:.3f} | passes: {G[a]}")
    pick = "none" if not (G["A1"] or G["A2"]) else ("A2" if G["A2"] and (not G["A1"] or G["A2", "A1"] >= 0.05) else "A1")
    print(f"\n\nDecision by the fixed rule: {pick}")
    print("\nThree event sleeves, 2015-2019 (EW of unit-sd series)")
    for a in S:
        L = [S[a][k] / S[a][k].std(ddof=1) for k in ("GOTOBI", "PF_CORE3", "PRE_CPI")]
        print(f"  {a}: " + "  ".join(f"{k} {sh(S[a][k]):+.2f}" for k in ("GOTOBI", "PF_CORE3", "PRE_CPI")) + f"  together {sh(np.mean(L, 0)):+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="forecasts and event trades; prints coverage only")
    ap.add_argument("--placebos", type=int, default=500)
    x = ap.parse_args()
    build() if x.build else run(x.placebos)
