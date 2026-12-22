#!/usr/bin/env python3
"""
Step 2 (Pillar 2): Gotobi Expansion + Breedon-Ranaldo (2013) Home-Session Flows + Master Integration (2015-2024).
ZERO holdout 2025+ reads, ZERO writes to research/trials.jsonl, $0 data cost.
Every single intraday trade asserts `rollovers(entry_ms, exit_ms) == 0` (0 swap!) and uses separate Long/Short fills.
"""

from __future__ import annotations

import datetime
import math
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.daily_panel import TICK_SIZE, _comm_per_m  # noqa: E402
from goldenforest.features import months_between  # noqa: E402
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
ALL_YEARS = tuple(range(2015, 2025))
FX_7_MAJORS = ("EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD")
JPY_CROSSES = ("EURJPY", "GBPJPY", "AUDJPY")
TICK_FX = {"EURUSD", "USDJPY"}


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _jst_ms(d: datetime.date, h: int, m: int = 0) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, h, m, tzinfo=TOKYO).timestamp() * 1000)


def _valid_days(start: datetime.date, end: datetime.date, mkt: str = "fx") -> list[datetime.date]:
    out, d = [], start
    while d <= end:
        if not skip_day(d, mkt):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _daily_series(days_all: list[str], trade_days: np.ndarray, trade_r: np.ndarray) -> np.ndarray:
    if len(trade_r) == 0:
        return np.zeros(len(days_all), dtype=np.float64)
    s = pd.Series(trade_r).groupby(trade_days).sum()
    return np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)


def _sharpe(v: np.ndarray) -> float:
    if len(v) < 20:
        return math.nan
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _no_top3(v: np.ndarray) -> float:
    if len(v) < 25:
        return math.nan
    return _sharpe(np.delete(v, np.argsort(v)[-3:]))


def _p_sign_perm(dv: np.ndarray, n_perm: int = 1000, seed: int = 123) -> float:
    nz = dv[dv != 0.0]
    if len(nz) < 10:
        return 1.0
    obs = float(nz.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _block_shuffle_p_emp(dv_mat: np.ndarray, weights: np.ndarray, n_shuf: int = 200, block: int = 5, seed: int = 77) -> tuple[float, float, float]:
    T, K = dv_mat.shape
    obs_sh = _sharpe(dv_mat @ weights)
    if not np.isfinite(obs_sh):
        return 1.0, math.nan, math.nan
    rng = np.random.default_rng(seed)
    n_blk = (T + block - 1) // block
    nulls = np.empty(n_shuf, dtype=np.float64)
    for b in range(n_shuf):
        flips = rng.choice(np.array([-1.0, 1.0]), size=(n_blk, K))
        rep = np.repeat(flips, block, axis=0)[:T, :]
        nulls[b] = _sharpe((dv_mat * rep) @ weights)
    return float((np.sum(nulls >= obs_sh) + 1) / (n_shuf + 1)), float(np.nanmean(nulls)), float(np.nanmax(nulls))


def _is_gotobi_jst(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.day in (5, 10, 15, 20, 25, 30):
        return True
    if d.weekday() == 4:
        for off in (1, 2):
            if (d + datetime.timedelta(days=off)).day in (5, 10, 15, 20, 25, 30):
                return True
    return False


def _load_month_ticks(sym: str, ym: str, spill_days: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if is_holdout_month(ym):
        raise PermissionError(f"holdout month {ym}")
    lim = exploration_end_ms()
    p = ROOT / "data" / "dukascopy" / sym / f"{ym}.parquet"
    if not p.exists():
        return None
    dfs = [pl.read_parquet(p, columns=["ts_ms", "bid", "ask"])]
    y, m = int(ym[:4]), int(ym[5:7])
    nxt = f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"
    if not is_holdout_month(nxt):
        pn = ROOT / "data" / "dukascopy" / sym / f"{nxt}.parquet"
        if pn.exists():
            end_n = _utc_ms(int(nxt[:4]), int(nxt[5:7]), min(28, 1 + spill_days))
            tn = pl.read_parquet(pn, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= end_n)
            if tn.height > 0:
                dfs.append(tn)
    tk = pl.concat(dfs).filter(pl.col("ts_ms") <= lim).sort("ts_ms")
    if tk.height == 0:
        return None
    return tk["ts_ms"].to_numpy().astype(np.int64), tk["bid"].to_numpy().astype(np.float64), tk["ask"].to_numpy().astype(np.float64)


def _load_m1_arrays(sym: str, months: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("holdout month")
    lim = exploration_end_ms()
    parts = []
    cols = ["ts_ms", "bid_open", "ask_open"]
    for mo in months:
        ft = ROOT / "data" / "derived" / "m1_ticks" / sym / f"{mo}.parquet"
        fb = ROOT / "data" / "dukascopy_m1" / sym / f"{mo}.parquet"
        if ft.exists():
            parts.append(pl.read_parquet(ft, columns=cols).select(
                pl.col("ts_ms").cast(pl.Int64), pl.col("bid_open").cast(pl.Float64), pl.col("ask_open").cast(pl.Float64)
            ))
        elif fb.exists():
            parts.append(
                pl.read_parquet(fb, columns=[*cols, "bid_vol", "ask_vol"])
                .filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
                .select(pl.col("ts_ms").cast(pl.Int64), pl.col("bid_open").cast(pl.Float64), pl.col("ask_open").cast(pl.Float64))
            )
    df = pl.concat(parts).filter((pl.col("ts_ms") <= lim) & (pl.col("bid_open") > 0) & (pl.col("ask_open") > 0)).sort("ts_ms")
    return df["ts_ms"].to_numpy().astype(np.int64), df["bid_open"].to_numpy().astype(np.float64), df["ask_open"].to_numpy().astype(np.float64)


def _fill_m1_0swap(ts, bo, ao, sym: str, dec_ms: int, ex_ms: int) -> dict | None:
    i0 = int(np.searchsorted(ts, dec_ms, "left"))
    if i0 >= len(ts) or (int(ts[i0]) - dec_ms) > 600_000:
        return None
    i1 = int(np.searchsorted(ts, ex_ms, "left"))
    if i1 >= len(ts) or (int(ts[i1]) - ex_ms) > 1_800_000 or int(ts[i1]) <= int(ts[i0]):
        return None
    e_ms, x_ms = int(ts[i0]), int(ts[i1])
    ng = rollovers(e_ms, x_ms)
    if ng != 0:
        raise AssertionError(f"M1 0-swap violated rollover={ng} sym={sym} e={e_ms} x={x_ms}")
    eb, ea, xb, xa = float(bo[i0]), float(ao[i0]), float(bo[i1]), float(ao[i1])
    comm_rt = 2.0 * _comm_per_m(sym) / 1e6
    return {"e_ms": e_ms, "x_ms": x_ms, "gl": (xb - ea) / ea - comm_rt, "gs": -(xa - eb) / eb - comm_rt}


def _fill_tick_0swap(ts, bid, ask, dec_ms: int, ex_ms: int, costs: Costs) -> dict | None:
    if ex_ms <= dec_ms:
        return None
    i0 = int(np.searchsorted(ts, dec_ms, "left"))
    i1 = int(np.searchsorted(ts, ex_ms + 600_000, "right"))
    if i1 <= i0:
        return None
    fl = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=1, decision_ms=dec_ms, exit_ms=ex_ms), costs)
    fs = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=-1, decision_ms=dec_ms, exit_ms=ex_ms), costs)
    if not (fl.filled and fs.filled):
        return None
    if rollovers(fl.entry_ms, fl.exit_ms) != 0 or rollovers(fs.entry_ms, fs.exit_ms) != 0:
        raise AssertionError(f"Tick 0-swap violated! entry={fl.entry_ms} exit={fl.exit_ms}")
    return {"e_ms": fl.entry_ms, "x_ms": max(fl.exit_ms, fs.exit_ms), "gl": fl.net, "gs": fs.net}


def _report_split(label: str, recs: list[dict], days_10y: list[str], days_17_24: list[str], side_key: str = "r_net", bps_key: str = "bps") -> tuple[dict, np.ndarray]:
    if not recs:
        print(f"  {label:32s} | EMPTY", flush=True)
        return {"sleeve": label, "n_10y": 0}, np.zeros(len(days_17_24))
    df = pl.DataFrame(recs).sort("dec_ms", "symbol")
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df["exit_ms"].to_numpy().astype(np.int64)
    syms = df["symbol"].to_numpy()
    dys = df["ny_date"].cast(pl.String).to_numpy()
    rs = df[side_key].to_numpy().astype(np.float64)
    bps = df[bps_key].to_numpy().astype(np.float64)

    # Deduplicate non-overlapping per symbol
    busy: dict[str, int] = {}
    td, tr, tb = [], [], []
    for i in range(len(dms)):
        s = str(syms[i])
        if dms[i] < busy.get(s, -1) or ems[i] <= dms[i] or not np.isfinite(rs[i]):
            continue
        td.append(str(dys[i])); tr.append(float(rs[i])); tb.append(float(bps[i]))
        busy[s] = int(ems[i])

    da, ra, ba = np.asarray(td), np.asarray(tr), np.asarray(tb)
    dv10 = _daily_series(days_10y, da, ra)
    dv8 = _daily_series(days_17_24, da, ra)
    m_dev = np.array([d < "2020" for d in days_10y])
    m_oos = ~m_dev
    md_t = da < "2020"
    mo_t = ~md_t
    sh_d, sh_o, sh_10 = _sharpe(dv10[m_dev]), _sharpe(dv10[m_oos]), _sharpe(dv10)
    bp_d = float(ba[md_t].mean()) if md_t.any() else math.nan
    bp_o = float(ba[mo_t].mean()) if mo_t.any() else math.nan
    bp_10 = float(ba.mean()) if len(ba) else math.nan
    p10 = _p_sign_perm(dv10, 1000, 123)
    yr_s = [_sharpe(dv10[[k for k, ds in enumerate(days_10y) if ds.startswith(f"{y}-")]]) for y in ALL_YEARS]
    pos10 = sum(1 for x in yr_s if np.isfinite(x) and x > 0)
    tag = " **BOTH+**" if (np.isfinite(bp_d) and bp_d > 0 and np.isfinite(bp_o) and bp_o > 0 and sh_d > 0 and sh_o > 0) else ""
    print(
        f"  {label:32s} | n={len(ra):5d} | Dev(15-19) bps={bp_d:+5.2f} sh={sh_d:+.2f} | "
        f"OOS(20-24) bps={bp_o:+5.2f} sh={sh_o:+.2f} | 10Y bps={bp_10:+5.2f} sh={sh_10:+.2f} p={p10:.3f} ({pos10}/10+){tag}",
        flush=True,
    )
    row = {
        "sleeve": label, "n_10y": len(ra), "bps_dev": bp_d, "sh_dev": sh_d,
        "bps_oos": bp_o, "sh_oos": sh_o, "bps_10y": bp_10, "sh_10y": sh_10, "p_10y": p10, "pos_yr10": pos10,
    }
    return row, dv8


def _eval_port_8y(pname: str, keys: list[str], dv_map: dict[str, dict[str, np.ndarray]], days_8y: list[str]) -> None:
    print(f"\n{'='*122}\n{pname}: {keys}\n{'='*122}", flush=True)
    m_dev = np.array([d < "2020" for d in days_8y])
    m_oos = ~m_dev
    m1 = np.column_stack([dv_map[k]["cfd"][m_oos] for k in keys])
    corr = np.corrcoef(m1.T)
    print("  [Corr matrix OOS 2020-2024, cfd_1x]", flush=True)
    print("  " + " " * 26 + " ".join(f"{k[:8]:>8s}" for k in keys), flush=True)
    for i, k in enumerate(keys):
        print(f"  {k:26s} " + " ".join(f"{corr[i,j]:+8.2f}" for j in range(len(keys))), flush=True)

    for wm in ("InvVol120d", "EW"):
        for tag in ("0x", "mkp", "cfd"):
            mt = np.column_stack([dv_map[k][tag] for k in keys])
            T, K = mt.shape
            if wm == "EW":
                p = mt.mean(axis=1)
            else:
                p = np.zeros(T)
                for t in range(T):
                    if t < 30:
                        wt = np.ones(K) / K
                    else:
                        sds = np.std(mt[max(0, t - 120):t], axis=0, ddof=1)
                        inv = np.where(sds > 1e-8, 1.0 / sds, 0.0)
                        wt = inv / inv.sum() if inv.sum() > 0 else np.ones(K) / K
                    p[t] = float(np.dot(mt[t], wt))
            sh_d, sh_o, sh_8 = _sharpe(p[m_dev]), _sharpe(p[m_oos]), _sharpe(p)
            nt3_o = _no_top3(p[m_oos])
            po = _p_sign_perm(p[m_oos], 1000, 123)
            p8 = _p_sign_perm(p, 1000, 123)
            pe_o, _, _ = _block_shuffle_p_emp(mt[m_oos], np.ones(K) / K, 200, 5, 77)
            yrs = [_sharpe(p[[k for k, ds in enumerate(days_8y) if ds.startswith(f"{y}-")]]) for y in range(2017, 2025)]
            yr_s = ",".join(f"{x:+.1f}" for x in yrs)
            print(
                f"  {wm:10s} {tag:3s} | Dev={sh_d:+.2f} | OOS={sh_o:+.2f} (nT3={nt3_o:+.2f}, p={po:.3f}, blkP={pe_o:.4f}) | "
                f"8Y={sh_8:+.2f} (p={p8:.3f}) | yr[17..24]=[{yr_s}]",
                flush=True,
            )


def main() -> None:
    t0 = time.time()
    d_dir = ROOT / "data" / "derived"
    print("=== PILLAR 2 AUDIT: GOTOBI EXPANSION + BREEDON-RANALDO HOME-SESSION FLOWS (2015-2024) ===", flush=True)

    days_10y_dt = _valid_days(datetime.date(2015, 1, 1), datetime.date(2024, 12, 31), "fx")
    days_10y = [d.isoformat() for d in days_10y_dt]
    days_17_24 = [d for d in days_10y if d >= "2017"]
    prev_day = {days_10y_dt[i]: days_10y_dt[i - 1] for i in range(1, len(days_10y_dt))}

    # Load daily sigma_1d lookup from oos_fx_g10_2015_2024.parquet (fallback to oos_s1_fx if needed)
    p_g10 = d_dir / "oos_fx_g10_2015_2024.parquet"
    dp_lut = pl.read_parquet(p_g10).select("symbol", "dec_ms", "sigma_1d").sort("symbol", "dec_ms") if p_g10.exists() else pl.read_parquet(d_dir / "oos_s1_fx_2015_2024.parquet").select("symbol", "dec_ms", "sigma_1d").sort("symbol", "dec_ms")
    s1_lut = {}
    for s in (*FX_7_MAJORS, *JPY_CROSSES):
        sub = dp_lut.filter(pl.col("symbol") == s).sort("dec_ms")
        s1_lut[s] = (sub["dec_ms"].to_numpy().astype(np.int64), sub["sigma_1d"].to_numpy().astype(np.float64))

    def _sig1(sym: str, t_ms: int) -> float | None:
        dms, s1s = s1_lut[sym]
        j = int(np.searchsorted(dms, t_ms, "left")) - 1
        return float(s1s[j]) if (j >= 0 and np.isfinite(s1s[j]) and s1s[j] > 0) else None

    all_months = months_between(datetime.date(2014, 12, 1), datetime.date(2024, 12, 31))
    m1_syms = [s for s in (*FX_7_MAJORS, *JPY_CROSSES) if s not in TICK_FX]
    print(f"  Loading M1 bid/ask arrays for {len(m1_syms)} non-tick G10 pairs (2014-12..2024-12)...", flush=True)
    m1_cache = {s: _load_m1_arrays(s, all_months) for s in m1_syms}

    # Containers
    g1_recs: dict[str, list[dict]] = {}
    g2_recs: dict[str, list[dict]] = {}
    def _add(dct, k, r): dct.setdefault(k, []).append(r)

    # Scan USDJPY & EURUSD exact real ticks month by month (2015-2024)
    months_10y = [f"{y}-{m:02d}" for y in ALL_YEARS for m in range(1, 13)]
    for sym in ("USDJPY", "EURUSD"):
        ts_s = time.time()
        costs = Costs(tick=TICK_SIZE[sym], commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)
        for ym in months_10y:
            tk = _load_month_ticks(sym, ym, spill_days=2)
            if tk is None:
                continue
            ts, bid, ask = tk
            y, m = int(ym[:4]), int(ym[5:7])
            d = datetime.date(y, m, 1)
            while d.month == m:
                if not skip_day(d, "fx") and not is_bad_day(sym, d):
                    is_g = _is_gotobi_jst(d)
                    # G1 on USDJPY real ticks
                    if sym == "USDJPY":
                        dec_post = _jst_ms(d, 9, 55)
                        s1 = _sig1(sym, dec_post)
                        if s1:
                            for ex_h in (13, 14, 15, 16, 17):
                                fl = _fill_tick_0swap(ts, bid, ask, dec_post, _jst_ms(d, ex_h, 0), costs)
                                if fl and is_g:
                                    R = s1 * math.sqrt((ex_h - 9.917) / 24.0)
                                    rec = {"symbol": sym, "ny_date": d, "dec_ms": dec_post, "exit_ms": fl["x_ms"], "r_net": fl["gs"] / R, "bps": fl["gs"] * 1e4}
                                    _add(g1_recs, f"G1a_UJ_POST_{ex_h:02d}00_S", rec)
                                    if ex_h == 15:
                                        _add(g1_recs, "G1d_UJ_POST_15_EOM" if d.day >= 25 else "G1d_UJ_POST_15_MID", rec)
                            # G1b PRE Gotobi (18:05 NY d-1 -> 09:50 JST d)
                            dp = d - datetime.timedelta(days=1)
                            dec_pre = ny_ms(dp, 18, 5)
                            ex_pre = _jst_ms(d, 9, 50)
                            if ex_pre > dec_pre + 600_000 and dp.weekday() < 4:
                                fl_p = _fill_tick_0swap(ts, bid, ask, dec_pre, ex_pre, costs)
                                if fl_p:
                                    R_p = s1 * math.sqrt(2.5 / 24.0)
                                    if is_g:
                                        _add(g1_recs, "G1b_UJ_PRE_GOT_L", {"symbol": sym, "ny_date": d, "dec_ms": dec_pre, "exit_ms": fl_p["x_ms"], "r_net": fl_p["gl"] / R_p, "bps": fl_p["gl"] * 1e4})
                                    else:
                                        _add(g1_recs, "G1b_UJ_PRE_OTH_L", {"symbol": sym, "ny_date": d, "dec_ms": dec_pre, "exit_ms": fl_p["x_ms"], "r_net": fl_p["gl"] / R_p, "bps": fl_p["gl"] * 1e4})
                                        _add(g1_recs, "G1b_UJ_PRE_OTH_S", {"symbol": sym, "ny_date": d, "dec_ms": dec_pre, "exit_ms": fl_p["x_ms"], "r_net": fl_p["gs"] / R_p, "bps": fl_p["gs"] * 1e4})
                        # G2 Tokyo session USDJPY (18:05 NY d_prev -> 02:00 NY d) & NY session (08:05 -> 15:50 NY)
                        if d.weekday() in (1, 2, 3, 4):
                            dec_t, ex_t = ny_ms(d - datetime.timedelta(days=1), 18, 5), ny_ms(d, 2, 0)
                            st = _sig1(sym, dec_t)
                            if st:
                                fl_t = _fill_tick_0swap(ts, bid, ask, dec_t, ex_t, costs)
                                if fl_t:
                                    Rt = st * math.sqrt(7.9 / 24.0)
                                    # Home depreciation of JPY during Tokyo = LONG USDJPY
                                    _add(g2_recs, "G2_ASIA_USDJPY_L_DEPR", {"symbol": sym, "ny_date": d, "dec_ms": dec_t, "exit_ms": fl_t["x_ms"], "r_net": fl_t["gl"] / Rt, "bps": fl_t["gl"] * 1e4})
                                    _add(g2_recs, "G2_ASIA_USDJPY_S_APPR", {"symbol": sym, "ny_date": d, "dec_ms": dec_t, "exit_ms": fl_t["x_ms"], "r_net": fl_t["gs"] / Rt, "bps": fl_t["gs"] * 1e4})
                                    _add(g2_recs, "G2_BASKET_HOME_DEPR", {"symbol": f"{sym}_AS", "ny_date": d, "dec_ms": dec_t, "exit_ms": fl_t["x_ms"], "r_net": fl_t["gl"] / Rt, "bps": fl_t["gl"] * 1e4})
                        dec_n, ex_n = ny_ms(d, 8, 5), ny_ms(d, 15, 50)
                        sn = _sig1(sym, dec_n)
                        if sn:
                            fl_n = _fill_tick_0swap(ts, bid, ask, dec_n, ex_n, costs)
                            if fl_n:
                                Rn = sn * math.sqrt(7.75 / 24.0)
                                # Home depreciation of USD during NY = SHORT USDJPY
                                rec_ny = {"symbol": sym, "ny_date": d, "dec_ms": dec_n, "exit_ms": fl_n["x_ms"], "r_net": fl_n["gs"] / Rn, "bps": fl_n["gs"] * 1e4}
                                _add(g2_recs, "G2_NY_USDJPY_S_DEPR", rec_ny)
                                _add(g2_recs, "G2_BASKET_HOME_DEPR", {**rec_ny, "symbol": f"{sym}_NY"})

                    # G2 EURUSD real ticks: London (03:00->08:00 NY Short EUR) & NY (08:05->15:50 NY Long EUR)
                    if sym == "EURUSD":
                        dec_l, ex_l = ny_ms(d, 3, 0), ny_ms(d, 8, 0)
                        sl_ = _sig1(sym, dec_l)
                        if sl_:
                            fl_l = _fill_tick_0swap(ts, bid, ask, dec_l, ex_l, costs)
                            if fl_l:
                                Rl = sl_ * math.sqrt(5.0 / 24.0)
                                rec_l = {"symbol": sym, "ny_date": d, "dec_ms": dec_l, "exit_ms": fl_l["x_ms"], "r_net": fl_l["gs"] / Rl, "bps": fl_l["gs"] * 1e4}
                                _add(g2_recs, "G2_LDN_EURUSD_S_DEPR", rec_l)
                                _add(g2_recs, "G2_BASKET_HOME_DEPR", {**rec_l, "symbol": f"{sym}_LN"})
                        dec_n, ex_n = ny_ms(d, 8, 5), ny_ms(d, 15, 50)
                        sn = _sig1(sym, dec_n)
                        if sn:
                            fl_n = _fill_tick_0swap(ts, bid, ask, dec_n, ex_n, costs)
                            if fl_n:
                                Rn = sn * math.sqrt(7.75 / 24.0)
                                rec_n = {"symbol": sym, "ny_date": d, "dec_ms": dec_n, "exit_ms": fl_n["x_ms"], "r_net": fl_n["gl"] / Rn, "bps": fl_n["gl"] * 1e4}
                                _add(g2_recs, "G2_NY_EURUSD_L_DEPR", rec_n)
                                _add(g2_recs, "G2_BASKET_HOME_DEPR", {**rec_n, "symbol": f"{sym}_NY"})
                d += datetime.timedelta(days=1)
        print(f"  Scanned exact real ticks {sym} (2015-2024) in {time.time() - ts_s:.1f}s", flush=True)

    # Scan non-tick M1 G10 pairs for G1c (JPY crosses Gotobi) & G2 (Home-session depreciation)
    for sym in m1_syms:
        ts, bo, ao = m1_cache[sym]
        for d in days_10y_dt:
            if is_bad_day(sym, d):
                continue
            # G1c JPY crosses post-Gotobi Short 09:55 -> 15:00 JST
            if sym in JPY_CROSSES and _is_gotobi_jst(d):
                dec_p, ex_p = _jst_ms(d, 9, 55), _jst_ms(d, 15, 0)
                s1 = _sig1(sym, dec_p)
                if s1:
                    fl = _fill_m1_0swap(ts, bo, ao, sym, dec_p, ex_p)
                    if fl:
                        R = s1 * math.sqrt(5.0 / 24.0)
                        rec = {"symbol": sym, "ny_date": d, "dec_ms": dec_p, "exit_ms": fl["x_ms"], "r_net": fl["gs"] / R, "bps": fl["gs"] * 1e4}
                        _add(g1_recs, f"G1c_{sym}_POST_S", rec)
                        _add(g1_recs, "G1c_JPY4_POST_S", rec)
            # G2 Home-session depreciation on remaining 5 Majors
            if sym in ("GBPUSD", "USDCHF"):  # London home session 03:00 -> 08:00 NY
                dec_l, ex_l = ny_ms(d, 3, 0), ny_ms(d, 8, 0)
                s1 = _sig1(sym, dec_l)
                if s1:
                    fl = _fill_m1_0swap(ts, bo, ao, sym, dec_l, ex_l)
                    if fl:
                        Rl = s1 * math.sqrt(5.0 / 24.0)
                        net = fl["gs"] if sym == "GBPUSD" else fl["gl"]  # sell GBP / sell CHF (long USDCHF)
                        rec = {"symbol": sym, "ny_date": d, "dec_ms": dec_l, "exit_ms": fl["x_ms"], "r_net": net / Rl, "bps": net * 1e4}
                        _add(g2_recs, f"G2_LDN_{sym}_DEPR", rec)
                        _add(g2_recs, "G2_BASKET_HOME_DEPR", {**rec, "symbol": f"{sym}_LN"})
            if sym in ("AUDUSD", "NZDUSD") and d.weekday() in (1, 2, 3, 4):  # Asia home session 18:05 NY d-1 -> 02:00 NY d
                dec_a, ex_a = ny_ms(d - datetime.timedelta(days=1), 18, 5), ny_ms(d, 2, 0)
                s1 = _sig1(sym, dec_a)
                if s1:
                    fl = _fill_m1_0swap(ts, bo, ao, sym, dec_a, ex_a)
                    if fl:
                        Ra = s1 * math.sqrt(7.9 / 24.0)
                        # Sell AUD / sell NZD during domestic Asia session
                        _add(g2_recs, f"G2_ASIA_{sym}_S_DEPR", {"symbol": sym, "ny_date": d, "dec_ms": dec_a, "exit_ms": fl["x_ms"], "r_net": fl["gs"] / Ra, "bps": fl["gs"] * 1e4})
                        _add(g2_recs, f"G2_ASIA_{sym}_L_APPR", {"symbol": sym, "ny_date": d, "dec_ms": dec_a, "exit_ms": fl["x_ms"], "r_net": fl["gl"] / Ra, "bps": fl["gl"] * 1e4})
                        _add(g2_recs, "G2_BASKET_HOME_DEPR", {"symbol": f"{sym}_AS", "ny_date": d, "dec_ms": dec_a, "exit_ms": fl["x_ms"], "r_net": fl["gs"] / Ra, "bps": fl["gs"] * 1e4})
            if sym in ("GBPUSD", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF"):  # NY session 08:05 -> 15:50 NY (sell USD)
                dec_n, ex_n = ny_ms(d, 8, 5), ny_ms(d, 15, 50)
                s1 = _sig1(sym, dec_n)
                if s1:
                    fl = _fill_m1_0swap(ts, bo, ao, sym, dec_n, ex_n)
                    if fl:
                        Rn = s1 * math.sqrt(7.75 / 24.0)
                        net = fl["gs"] if sym in ("USDCAD", "USDCHF") else fl["gl"]
                        rec = {"symbol": sym, "ny_date": d, "dec_ms": dec_n, "exit_ms": fl["x_ms"], "r_net": net / Rn, "bps": net * 1e4}
                        _add(g2_recs, f"G2_NY_{sym}_DEPR", rec)
                        _add(g2_recs, "G2_BASKET_HOME_DEPR", {**rec, "symbol": f"{sym}_NY"})

    # Add USDJPY real tick post Gotobi into G1c_JPY4_POST_S
    for r in g1_recs.get("G1a_UJ_POST_1500_S", []):
        _add(g1_recs, "G1c_JPY4_POST_S", r)

    rows = []
    dv8_0swap: dict[str, np.ndarray] = {}

    print(f"\n{'='*130}\nG1: GOTOBI TOKYO FIXING EXPANSION (0 ML, 0 SWAP, assert rollovers==0)\n{'='*130}", flush=True)
    for k in (
        "G1a_UJ_POST_1300_S", "G1a_UJ_POST_1400_S", "G1a_UJ_POST_1500_S", "G1a_UJ_POST_1600_S", "G1a_UJ_POST_1700_S",
        "G1b_UJ_PRE_GOT_L", "G1b_UJ_PRE_OTH_L", "G1b_UJ_PRE_OTH_S",
        "G1c_EURJPY_POST_S", "G1c_GBPJPY_POST_S", "G1c_AUDJPY_POST_S", "G1c_JPY4_POST_S",
        "G1d_UJ_POST_15_EOM", "G1d_UJ_POST_15_MID",
    ):
        r, dv8 = _report_split(k, g1_recs.get(k, []), days_10y, days_17_24)
        rows.append(r); dv8_0swap[k] = dv8

    print(f"\n{'='*130}\nG2: BREEDON & RANALDO (2013) HOME-SESSION DEPRECIATION (0 ML, 0 SWAP, assert rollovers==0)\n{'='*130}", flush=True)
    for k in sorted(g2_recs.keys()):
        r, dv8 = _report_split(k, g2_recs[k], days_10y, days_17_24)
        rows.append(r); dv8_0swap[k] = dv8

    # ---------------- BLOCK 3: MASTER HONEST INTEGRATION (2017-2019 | 2020-2024 | 8Y) ----------------
    p1_npz = d_dir / "audit_fx_pillar1_2017_2024.npz"
    if p1_npz.exists():
        npz = np.load(p1_npz, allow_pickle=True)
        d_npz = [str(x) for x in npz["days_all"]]
        if d_npz == days_17_24:
            dv_map: dict[str, dict[str, np.ndarray]] = {}
            for k in ("B4_LONG_USD_FX2", "B_CARRY_Y3M_ALL_FX2", "FX2_MLP_SW_k0.00", "FX2_MLP_SW_k0.50", "FX7_H2d_MLP_RG_k0.5", "FX10_H2d_MLP_RG_k0.5", "FX10_H2d_XS2_MLP_RG"):
                if f"{k}__0x" in npz:
                    dv_map[k] = {"0x": npz[f"{k}__0x"], "mkp": npz[f"{k}__mkp"], "cfd": npz[f"{k}__cfd"]}
            for k in ("G1a_UJ_POST_1500_S", "G1b_UJ_PRE_OTH_S", "G1c_JPY4_POST_S", "G2_BASKET_HOME_DEPR"):
                if k in dv8_0swap:
                    dv_map[k] = {"0x": dv8_0swap[k], "mkp": dv8_0swap[k], "cfd": dv8_0swap[k]}
            if "FX2_MLP_SW_k0.50" in dv_map and "G1a_UJ_POST_1500_S" in dv_map:
                _eval_port_8y("INT 1: 2 SURVIVING CORE (FX2_MLP_k0.5 + UJ_POST_GOTOBI_S)", ["FX2_MLP_SW_k0.50", "G1a_UJ_POST_1500_S"], dv_map, days_17_24)
            if "FX2_MLP_SW_k0.50" in dv_map and "G1a_UJ_POST_1500_S" in dv_map and "G1b_UJ_PRE_OTH_S" in dv_map:
                _eval_port_8y("INT 2: FX2_MLP_k0.5 + UJ_POST_GOTOBI_S + UJ_PRE_OTH_S", ["FX2_MLP_SW_k0.50", "G1a_UJ_POST_1500_S", "G1b_UJ_PRE_OTH_S"], dv_map, days_17_24)
            if "FX10_H2d_MLP_RG_k0.5" in dv_map and "G1c_JPY4_POST_S" in dv_map and "G2_BASKET_HOME_DEPR" in dv_map:
                _eval_port_8y("INT 3: FX10_MLP_k0.5 + JPY4_GOTOBI_S + G2_HOME_DEPR", ["FX10_H2d_MLP_RG_k0.5", "G1c_JPY4_POST_S", "G2_BASKET_HOME_DEPR"], dv_map, days_17_24)
            if "FX7_H2d_MLP_RG_k0.5" in dv_map and "G1a_UJ_POST_1500_S" in dv_map and "G2_BASKET_HOME_DEPR" in dv_map:
                _eval_port_8y("INT 4: FX7_MLP_k0.5 + UJ_POST_GOTOBI_S + G2_HOME_DEPR", ["FX7_H2d_MLP_RG_k0.5", "G1a_UJ_POST_1500_S", "G2_BASKET_HOME_DEPR"], dv_map, days_17_24)

    out_csv = d_dir / "audit_gotobi_fixing_2015_2024.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {len(rows)} rows -> {out_csv.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
