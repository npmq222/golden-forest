#!/usr/bin/env python3
"""
Dev-only (2015-2019) screen of two slow macro families, 0 ML, small grid fixed before the first run:

  RY  : real yield (y10 - T10YIE) change over L days, z-scored by its trailing 252-day std.
        Falling real yields -> long XAUUSD / TLT / IEF. Forms: sign, |z| > 1; long-short or long-only.
  COT : contrarian on extreme non-commercial net / OI (z over W weeks), held H trading days after each extreme report.
        Markets: EUR, JPY, gold, WTI, ES, NQ, YM. The trend-following sign is reported as a control.

Costs: continuous_sim (M1 half-spread + commission + financing). Null: circular shifts of the signals (gross pnl), with a
family-wise p from the best cell of the grid. No read of 2020+ prices; nothing is written to research/trials.jsonl.
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.continuous_sim import simulate_continuous_asset  # noqa: E402

DEV0, DEV1 = datetime.date(2015, 1, 1), datetime.date(2019, 12, 31)
RY_ASSETS = ("XAUUSD", "TLTUSUSD", "IEFUSUSD")
RY_L = (10, 20, 60)
COT_ASSETS = {"EURUSD": ("eur", 1), "USDJPY": ("jpy", -1), "XAUUSD": ("gold", 1), "LIGHTCMDUSD": ("wti", 1),
              "USA500IDXUSD": ("es", 1), "USATECHIDXUSD": ("nq", 1), "USA30IDXUSD": ("ym", 1)}
COT_W, COT_THR, COT_H = (52, 156), (1.5, 1.8, 2.0), (10, 20)
REG = ("fut_0x", "cfd_mkp", "cfd_real")


def sharpe(v: np.ndarray) -> float:
    s = v.std(ddof=1)
    return float(v.mean() / s * np.sqrt(252)) if len(v) > 20 and s > 0 else float("nan")


def load_panel() -> dict[str, pl.DataFrame]:
    p = pl.read_parquet(ROOT / "data/derived/continuous_daily_panel_2011_2019.parquet")
    assert p["ny_date"].max() <= DEV1
    return {s: p.filter(pl.col("symbol") == s).sort("ny_date") for s in {*RY_ASSETS, *COT_ASSETS}}


def asof(avail: np.ndarray, val: np.ndarray, dec: np.ndarray) -> np.ndarray:
    i = np.searchsorted(avail, dec, side="right") - 1
    return np.where(i >= 0, val[np.maximum(i, 0)], np.nan)


def ry_z(dec: np.ndarray, L: int, cut_ms: int | None = None) -> np.ndarray:
    """z of the L-observation change in the real yield, known at each decision time."""
    d = ROOT / "data/daily"
    t = pl.read_parquet(d / "treasury.parquet").select("date", "y10", pl.col("available_ms").alias("a1"))
    b = pl.read_parquet(d / "fred_t10yie.parquet").select("date", "value", pl.col("available_ms").alias("a2"))
    r = t.join(b, on="date").drop_nulls().with_columns(pl.max_horizontal("a1", "a2").alias("a"), (pl.col("y10") - pl.col("value")).alias("real"))
    r = r.filter(pl.col("a") <= (cut_ms or int(dec.max()))).sort("a")
    r = r.with_columns(pl.col("real").diff(L).alias("c")).with_columns((pl.col("c") / pl.col("c").rolling_std(252, min_samples=120)).alias("z"))
    return asof(r["a"].to_numpy(), r["z"].fill_null(np.nan).to_numpy(), dec)


def cot_sig(dec: np.ndarray, market: str, W: int, thr: float, H: int, cut_ms: int | None = None) -> np.ndarray:
    """+1 / -1 = crowd extremely long / short, for H decision days after the report becomes known."""
    c = pl.read_parquet(ROOT / "data/daily/cot.parquet").filter((pl.col("market") == market) & (pl.col("available_ms") <= (cut_ms or int(dec.max())))).sort("available_ms")
    c = c.with_columns(((pl.col("nc_long") - pl.col("nc_short")) / pl.col("oi")).alias("n"))
    z = ((c["n"] - c["n"].rolling_mean(W)) / c["n"].rolling_std(W)).fill_null(np.nan).to_numpy()
    out = np.zeros(len(dec))
    for a, x in zip(c["available_ms"].to_numpy(), z):
        if np.isfinite(x) and abs(x) > thr:
            i = int(np.searchsorted(dec, a, side="left"))
            out[i:i + H] = np.sign(x)
    return out


def run(p: pl.DataFrame, sig: np.ndarray) -> dict:
    g = lambda k: p[k].to_numpy()  # noqa: E731
    return simulate_continuous_asset(sig, g("sigma_eff"), g("exec_mid"), g("hspr_buy"), g("hspr_sell"), g("tradable"),
                                     g("n_nights"), g("y3m"), p["symbol"][0], target_vol_ann=0.10, buffer_delta=0.10)


def unit_ret(p: pl.DataFrame) -> np.ndarray:
    """Vol-scaled next-period return, so gross pnl[t+1] = sig[t] * unit_ret[t]."""
    m, s = p["exec_mid"].to_numpy(), p["sigma_eff"].to_numpy()
    r = np.zeros(len(m))
    r[:-1] = m[1:] / m[:-1] - 1
    r = r * (0.10 / np.sqrt(252)) / s
    return np.where(np.isfinite(r), r, 0.0)


def main() -> None:
    P = load_panel()
    dates = np.array(P["XAUUSD"]["ny_date"].to_list())
    dec = P["XAUUSD"]["dec_ms"].to_numpy()
    yr = np.array([d.year for d in dates])
    dev = dates >= DEV0
    first = {s: int(np.argmax(np.isfinite(P[s]["sigma_eff"].to_numpy()))) for s in P}
    cells: dict[str, dict[str, np.ndarray]] = {}

    # ---- signals
    for L in RY_L:
        z = np.nan_to_num(ry_z(dec, L))
        for form, s in (("sign", -np.sign(z)), ("z1", np.where(np.abs(z) > 1, -np.sign(z), 0.0))):
            for mode in ("LS", "LO"):
                q = s if mode == "LS" else np.maximum(s, 0)
                for a in RY_ASSETS:
                    cells[f"RY|{a}|L{L}|{form}|{mode}"] = {a: q}
    for W in COT_W:
        for thr in COT_THR:
            for H in COT_H:
                ss = {a: -sg * cot_sig(dec, m, W, thr, H) for a, (m, sg) in COT_ASSETS.items()}
                cells[f"COT|ALL7|W{W}|{thr}|H{H}"] = ss
                for a in ss:
                    cells[f"COT|{a}|W{W}|{thr}|H{H}"] = {a: ss[a]}

    # ---- causality: signals up to a cut must not change when later data is removed
    for cut in range(900, len(dec), 257):
        for L in RY_L:
            assert np.array_equal(ry_z(dec, L)[:cut + 1], ry_z(dec[:cut + 1], L, int(dec[cut])), equal_nan=True)
        for m, _ in COT_ASSETS.values():
            assert np.array_equal(cot_sig(dec, m, 52, 1.8, 20)[:cut + 1], cot_sig(dec[:cut + 1], m, 52, 1.8, 20, int(dec[cut])))
    print("causality ok")

    # ---- net results
    pil = None
    rows, daily = [], {}
    for name, ss in cells.items():
        st = max(first[a] for a in ss) if len(ss) == 1 else 0
        m = dev & (np.arange(len(dec)) > st)
        out = {k: run(P[a], s) for a, s in ss.items() for k in (a,)}
        pn = {r: sum(o[f"pnl_{r}"] for o in out.values()) / len(out) for r in REG}
        daily[name] = pn["cfd_real"]
        act = sum(int((np.diff(np.r_[0, s[m]]) != 0).sum()) for s in ss.values())
        rev = sum(run(P[a], -s)["pnl_cfd_mkp"] for a, s in ss.items()) / len(ss)
        v = pn["cfd_real"][m]
        w = v.copy()
        w[np.argsort(w)[::-1][:3]] = 0
        ys = {y: sharpe(v[yr[m] == y]) for y in range(2015, 2020) if (yr[m] == y).sum() > 60}
        rows.append({"cell": name, "days": int(m.sum()), "switches": act, **{f"sh_{r}": sharpe(pn[r][m]) for r in REG}, "sh_reverse_mkp": sharpe(rev[m]),
                     "noTop3": sharpe(w), "yrs_pos": sum(x > 0 for x in ys.values()), "yrs": len(ys), "by_year": " ".join(f"{x:+.1f}" for x in ys.values())})
    T = pl.DataFrame(rows)

    # ---- circular-shift null on gross pnl, family-wise over each grid
    rng = np.random.default_rng(0)
    U = {a: unit_ret(P[a]) for a in P}
    idx = np.flatnonzero(dev)
    n = len(idx)
    names = list(cells)

    def gross(shift: int) -> np.ndarray:
        r = np.empty(len(names))
        for j, nm in enumerate(names):
            v = np.zeros(n)
            for a, s in cells[nm].items():
                v += np.roll(s[idx], shift) * U[a][idx]
            r[j] = sharpe(v) if v.std() > 0 else np.nan
        return r

    obs = gross(0)
    N = np.array([gross(int(k)) for k in rng.integers(60, n - 60, 1000)])
    p1 = (np.nansum(N >= obs, 0) + 1) / (len(N) + 1)
    fam = np.array([x.split("|")[0] for x in names])
    pf = np.empty(len(names))
    for f in ("RY", "COT"):
        k = fam == f
        mx = np.nanmax(N[:, k], 1)
        pf[k] = [(np.sum(mx >= o) + 1) / (len(N) + 1) for o in obs[k]]
    T = T.with_columns(pl.Series("sh_gross", obs), pl.Series("p_shift", p1), pl.Series("p_family", pf))
    T.write_csv(ROOT / "data/derived/explore_real_yield_cot_2015_2019.csv")
    np.savez(ROOT / "data/derived/explore_real_yield_cot_daily_2015_2019.npz", dates=np.array([d.isoformat() for d in dates]), **daily)

    pl.Config.set_tbl_rows(60), pl.Config.set_tbl_width_chars(230), pl.Config.set_fmt_str_lengths(60), pl.Config.set_tbl_cols(20), pl.Config.set_float_precision(2)
    show = ["cell", "days", "switches", "sh_gross", "sh_fut_0x", "sh_cfd_mkp", "sh_cfd_real", "noTop3", "yrs_pos", "yrs", "by_year", "sh_reverse_mkp", "p_shift", "p_family"]
    print(T.filter(pl.col("cell").str.starts_with("RY")).select(show))
    print(T.filter(pl.col("cell").str.contains("ALL7")).select(show))
    print("COT single markets: median and best over the 12 settings")
    print(T.filter(pl.col("cell").str.starts_with("COT") & ~pl.col("cell").str.contains("ALL7")).with_columns(pl.col("cell").str.split("|").list.get(1).alias("a"))
          .group_by("a").agg(pl.col("sh_cfd_real").median().alias("med_real"), pl.col("sh_cfd_real").max().alias("max_real"), (pl.col("sh_cfd_real") > 0).sum().alias("n_pos"), pl.col("p_shift").min()).sort("med_real"))

    print("controls, Dev cfd_real: always long and own 20-day price trend")
    for a in RY_ASSETS:
        m = dev & (np.arange(len(dec)) > first[a])
        c = P[a]["obs_close"].to_numpy()
        tr = np.zeros(len(c))
        tr[20:] = np.nan_to_num(np.sign(c[20:] - c[:-20]))
        print(f"  {a}: long {sharpe(run(P[a], np.ones(len(c)))['pnl_cfd_real'][m]):+.2f} | trend20 {sharpe(run(P[a], tr)['pnl_cfd_real'][m]):+.2f} | first day {dates[first[a]]}")


if __name__ == "__main__":
    main()
