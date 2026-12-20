#!/usr/bin/env python3
"""
Step 3: Explore NEW intraday institutional anchors & horizons on REAL TICKS (2015-2019 ONLY, zero OOS/holdout!).

Tests (all causal, fill.py market entry with 1s latency, commission_per_m from events.py, R = causal 20d median |fwd|):
1. GAO_1530 (US_IDX): 15:30->15:58 NY cash close (Gao et al. 2018 intraday momentum from 09:30-10:00, 09:30-15:30, 15:00-15:30)
2. GAO_1500 (US_IDX): 15:00->15:58 NY last hour momentum/reversal
3. US_OPEN_CLOSE (US_IDX): 09:35->15:58 NY (full cash day extension of C_us_open)
4. WMR_FIX (FX_GOLD): 16:00 Europe/London -> +30/+60/+120m (fade pre-fix 15m/5m push!)
5. NY_CUT (FX_GOLD): 10:00 NY -> +60/+120m (fade 09:30-10:00 push!)
6. NAKANE_FIX (USDJPY, XAUUSD): 09:55 JST -> +30/+60/+120m (fade pre-fix push, split Gotobi vs non-Gotobi!)
7. FX_A_ALL (EURUSD, USDJPY, XAUUSD): scheduled macro releases at d in {1, 5, 15} x H in {30, 60, 120, 240} (real ticks, B1 vs B2 fade!)

Outputs:
  data/derived/new_anchors_2015_2019.parquet
  data/derived/new_anchors_summary_2015_2019.csv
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

from goldenforest.calendar import NY, is_bad_day, is_us_business_day, ny_ms, skip_day  # noqa: E402
from goldenforest.events import commission_per_m  # noqa: E402
from goldenforest.fill import Costs, Order, flat_by, in_rollover, simulate  # noqa: E402

LONDON = ZoneInfo("Europe/London")
TOKYO = ZoneInfo("Asia/Tokyo")
US_IDX = ["USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD"]
FX_GOLD = ["EURUSD", "USDJPY", "XAUUSD"]
ALL_SYMS = US_IDX + FX_GOLD


def _days(first: datetime.date, last: datetime.date, market: str) -> list[datetime.date]:
    out, d = [], first
    while d <= last:
        if not skip_day(d, market):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _tz_ms(d: datetime.date, hh: int, mm: int, tz: ZoneInfo) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, hh, mm, tzinfo=tz).timestamp() * 1000)


def _is_gotobi(d: datetime.date) -> bool:
    if d.day % 5 == 0:
        return True
    # Friday before a 5/10/15/20/25/30 weekend
    if d.weekday() == 4:
        for off in (1, 2):
            if (d + datetime.timedelta(days=off)).day % 5 == 0:
                return True
    return False


def _daily_sh(days_all: list, td: np.ndarray, tp: np.ndarray) -> float:
    if len(days_all) < 20 or len(tp) == 0:
        return math.nan
    s = pd.Series(tp).groupby(td).sum()
    v = np.array([float(s.get(d, 0.0)) for d in days_all], dtype=np.float64)
    sd = float(v.std(ddof=1))
    return float(v.mean() / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _mid_at(ts: np.ndarray, mid: np.ndarray, t_ms: int, max_lag_ms: int = 120_000) -> float:
    i = int(np.searchsorted(ts, t_ms, "right")) - 1
    if i < 0 or (t_ms - int(ts[i])) > max_lag_ms:
        return math.nan
    return float(mid[i])


def main() -> None:
    t0 = time.perf_counter()
    # Load scheduled macro events (window_min == 0, scheduled == True) <= 2019-12-31
    ev_csv = pl.read_csv(ROOT / "research" / "calendar" / "events.csv", infer_schema_length=10000)
    ev_a = ev_csv.filter((pl.col("window_min") == 0) & (pl.col("scheduled") == True))  # noqa: E712
    ev_a = ev_a.with_columns(
        pl.from_epoch("ts_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York").dt.date().alias("day"),
        pl.from_epoch("ts_ms", time_unit="ms").dt.replace_time_zone("UTC").dt.strftime("%Y-%m").alias("_mo"),
    ).filter((pl.col("day") >= datetime.date(2014, 11, 1)) & (pl.col("day") <= datetime.date(2019, 12, 31)))
    a_by_mo: dict[str, list[tuple[datetime.date, int, str]]] = {}
    for r in ev_a.select("day", "ts_ms", "event", "_mo").iter_rows():
        a_by_mo.setdefault(r[3], []).append((r[0], int(r[1]), str(r[2])))

    rows = []
    for sym in ALL_SYMS:
        market = "index" if sym in US_IDX else "fx"
        comm = commission_per_m(sym)
        tk = 0.00001 if sym == "EURUSD" else 0.001
        c_def = Costs(tick=tk, commission_per_m=comm, latency_ms=1000, stop_latency_ms=1000)
        days = _days(datetime.date(2014, 11, 1), datetime.date(2019, 12, 31), market)
        by_mo: dict[str, list[datetime.date]] = {}
        for d in days:
            by_mo.setdefault(f"{d.year}-{d.month:02d}", []).append(d)

        # Causal rolling |fwd| history per anchor key
        hist_r: dict[str, list[float]] = {}

        def _rec_trade(anchor: str, day: datetime.date, dec: int, ex_ms: int, s_dir: int, sig_feat: float,
                       ts, bid, ask, mid, extra_tag: str = "", gotobi: int = 0):
            if not (s_dir != 0 and np.isfinite(sig_feat)):
                return
            mD = _mid_at(ts, mid, dec)
            mX = _mid_at(ts, mid, ex_ms, 300_000)
            if not (np.isfinite(mD) and np.isfinite(mX) and mD > 0 and mX > 0):
                return
            h = hist_r.setdefault(anchor, [])
            R = float(np.median(h[-20:])) if len(h) >= 10 else math.nan
            i_d = int(np.searchsorted(ts, dec, "right")) - 1
            cost_d = (float(ask[i_d]) - float(bid[i_d])) / mD + 2.0 * comm / 1e6 if i_d >= 0 else math.nan
            if day.year >= 2015 and np.isfinite(R) and R > 0 and R >= 4.0 * cost_d and not in_rollover(dec):
                f_c = simulate(ts, bid, ask, Order(side=s_dir, decision_ms=dec, exit_ms=ex_ms), c_def)
                f_f = simulate(ts, bid, ask, Order(side=-s_dir, decision_ms=dec, exit_ms=ex_ms), c_def)
                if f_c.filled and f_f.filled:
                    rows.append({
                        "anchor": anchor, "symbol": sym, "group": "US_IDX" if sym in US_IDX else "FX_GOLD",
                        "day": day, "year": day.year, "dec_ms": dec, "exit_ms": ex_ms,
                        "side_dir": s_dir, "sig_feat": sig_feat, "R": R, "cost_R": cost_d / R,
                        "r_cont": f_c.net / R, "r_fade": f_f.net / R,
                        "bps_cont": f_c.net * 1e4, "bps_fade": f_f.net * 1e4,
                        "tag": extra_tag, "gotobi": gotobi,
                    })
            h.append(abs(math.log(mX / mD)))

        for mo in sorted(by_mo):
            f = ROOT / "data" / "dukascopy" / sym / f"{mo}.parquet"
            if not f.exists():
                continue
            df_m = pl.read_parquet(f).with_row_index("_i").sort("ts_ms", "_i", maintain_order=True).drop("_i")
            ts = df_m["ts_ms"].to_numpy().astype(np.int64)
            bid = df_m["bid"].to_numpy().astype(np.float64)
            ask = df_m["ask"].to_numpy().astype(np.float64)
            mid = 0.5 * (bid + ask)

            for day in by_mo[mo]:
                if is_bad_day(sym, day):
                    continue
                if sym in US_IDX:
                    t0930 = ny_ms(day, 9, 30)
                    t0935 = ny_ms(day, 9, 35)
                    t1000 = ny_ms(day, 10, 0)
                    t1500 = ny_ms(day, 15, 0)
                    t1530 = ny_ms(day, 15, 30)
                    t1558 = ny_ms(day, 15, 58)
                    m0930 = _mid_at(ts, mid, t0930)
                    m0935 = _mid_at(ts, mid, t0935)
                    m1000 = _mid_at(ts, mid, t1000)
                    m1500 = _mid_at(ts, mid, t1500)
                    m1530 = _mid_at(ts, mid, t1530)
                    # 1. GAO_1530 (by first 30m return 09:30-10:00!)
                    if np.isfinite(m0930) and np.isfinite(m1000) and np.isfinite(m1530):
                        r_o30 = math.log(m1000 / m0930)
                        _rec_trade("GAO_1530_by_o30", day, t1530, t1558, int(np.sign(r_o30)), abs(r_o30), ts, bid, ask, mid)
                        r_day = math.log(m1530 / m0930)
                        _rec_trade("GAO_1530_by_day", day, t1530, t1558, int(np.sign(r_day)), abs(r_day), ts, bid, ask, mid)
                        r_p30 = math.log(m1530 / m1500) if np.isfinite(m1500) else math.nan
                        if np.isfinite(r_p30):
                            _rec_trade("GAO_1530_by_p30", day, t1530, t1558, int(np.sign(r_p30)), abs(r_p30), ts, bid, ask, mid)
                    # 2. GAO_1500 (last hour by 09:30-15:00 & 09:30-10:00)
                    if np.isfinite(m0930) and np.isfinite(m1500):
                        r_d2 = math.log(m1500 / m0930)
                        _rec_trade("GAO_1500_by_day", day, t1500, t1558, int(np.sign(r_d2)), abs(r_d2), ts, bid, ask, mid)
                        if np.isfinite(m1000):
                            r_o30 = math.log(m1000 / m0930)
                            _rec_trade("GAO_1500_by_o30", day, t1500, t1558, int(np.sign(r_o30)), abs(r_o30), ts, bid, ask, mid)
                    # 3. US_OPEN_CLOSE (09:35 -> 15:58)
                    if np.isfinite(m0930) and np.isfinite(m0935):
                        r5 = math.log(m0935 / m0930)
                        _rec_trade("US_OPEN_CLOSE", day, t0935, t1558, int(np.sign(r5)), abs(r5), ts, bid, ask, mid)
                else:
                    # FX & Gold clocks!
                    # 4. WMR 16:00 London fix
                    tw = _tz_ms(day, 16, 0, LONDON)
                    mw0 = _mid_at(ts, mid, tw)
                    mw15 = _mid_at(ts, mid, tw - 15 * 60_000)
                    mw5 = _mid_at(ts, mid, tw - 5 * 60_000)
                    if np.isfinite(mw0) and np.isfinite(mw15):
                        r15 = math.log(mw0 / mw15)
                        for h in (30, 60, 120):
                            _rec_trade(f"WMR15_H{h}", day, tw, flat_by(tw, h), int(np.sign(r15)), abs(r15), ts, bid, ask, mid)
                    if np.isfinite(mw0) and np.isfinite(mw5):
                        r5 = math.log(mw0 / mw5)
                        for h in (30, 60):
                            _rec_trade(f"WMR5_H{h}", day, tw, flat_by(tw, h), int(np.sign(r5)), abs(r5), ts, bid, ask, mid)
                    # 5. NY 10:00 Option Cut (09:30-10:00 NY push)
                    t0930 = ny_ms(day, 9, 30)
                    t1000 = ny_ms(day, 10, 0)
                    m0 = _mid_at(ts, mid, t0930)
                    m1 = _mid_at(ts, mid, t1000)
                    if np.isfinite(m0) and np.isfinite(m1):
                        r30 = math.log(m1 / m0)
                        for h in (60, 120):
                            _rec_trade(f"NYCUT_H{h}", day, t1000, flat_by(t1000, h), int(np.sign(r30)), abs(r30), ts, bid, ask, mid)
                    # 6. Tokyo Nakane 09:55 JST (pre-fix 09:00-09:55 JST)
                    tn = _tz_ms(day, 9, 55, TOKYO)
                    tn0 = _tz_ms(day, 9, 0, TOKYO)
                    mn0 = _mid_at(ts, mid, tn0)
                    mn1 = _mid_at(ts, mid, tn)
                    if np.isfinite(mn0) and np.isfinite(mn1):
                        rn = math.log(mn1 / mn0)
                        gt = 1 if _is_gotobi(day) else 0
                        for h in (30, 60, 120):
                            _rec_trade(f"NAKANE_H{h}", day, tn, flat_by(tn, h), int(np.sign(rn)), abs(rn), ts, bid, ask, mid, gotobi=gt)

            # 7. FX_GOLD scheduled macro releases A_all sweep (d in {1, 5, 15} x H in {30, 60, 120, 240})
            if sym in FX_GOLD and mo in a_by_mo:
                for day, T, ev_nm in a_by_mo[mo]:
                    if skip_day(day, market) or is_bad_day(sym, day):
                        continue
                    mT = _mid_at(ts, mid, T)
                    if not np.isfinite(mT):
                        continue
                    for d_min in (1, 5, 15):
                        dec = T + d_min * 60_000
                        if in_rollover(dec):
                            continue
                        mD = _mid_at(ts, mid, dec)
                        if not np.isfinite(mD):
                            continue
                        rd = math.log(mD / mT)
                        for h_min in (30, 60, 120, 240):
                            ex_ms = flat_by(dec, h_min)
                            if ex_ms <= dec + 60_000:
                                continue
                            _rec_trade(f"A_ALL_d{d_min}_H{h_min}", day, dec, ex_ms, int(np.sign(rd)), abs(rd), ts, bid, ask, mid, extra_tag=ev_nm)

        print(f"Done {sym} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pl.DataFrame(rows, infer_schema_length=None)
    out_p = ROOT / "data" / "derived" / "new_anchors_2015_2019.parquet"
    df.write_parquet(out_p, compression="zstd")
    print(f"\nSaved {df.height:,} real-tick rows -> {out_p}\n")

    # Summary table (always-continue B1 vs always-fade B2 vs top-30% |sig_feat| fade/cont!)
    srows = []
    for (anc, grp, sy), sub in df.to_pandas().groupby(["anchor", "group", "symbol"]):
        years_c, years_f, yr_b = [], [], []
        for yv in (2015, 2016, 2017, 2018, 2019):
            sy_df = sub[sub["year"] == yv]
            if len(sy_df) < 30:
                continue
            da = sorted(sy_df["day"].astype(str).unique().tolist())
            years_c.append(_daily_sh(da, sy_df["day"].astype(str).to_numpy(), sy_df["r_cont"].to_numpy()))
            years_f.append(_daily_sh(da, sy_df["day"].astype(str).to_numpy(), sy_df["r_fade"].to_numpy()))
            yr_b.append(float(sy_df["bps_fade"].mean()))
        if len(years_c) < 4:
            continue
        srows.append({
            "anchor": anc, "group": grp, "symbol": sy, "n": len(sub),
            "cost_R": float(sub["cost_R"].mean()),
            "sh_cont": float(np.mean(years_c)), "pos_c": int(sum(x > 0 for x in years_c)),
            "sh_fade": float(np.mean(years_f)), "pos_f": int(sum(x > 0 for x in years_f)),
            "bps_cont": float(sub["bps_cont"].mean()), "bps_fade": float(sub["bps_fade"].mean()),
            "sh_f_vec": "[" + ",".join(f"{x:+.2f}" for x in years_f) + "]",
            "sh_c_vec": "[" + ",".join(f"{x:+.2f}" for x in years_c) + "]",
        })
    sdf = pd.DataFrame(srows)
    sdf.to_csv(ROOT / "data" / "derived" / "new_anchors_summary_2015_2019.csv", index=False)

    print("=== TOP 20 BY `sh_cont` (always continue, REAL TICKS 2015-2019) ===")
    print(sdf.sort_values("sh_cont", ascending=False).head(20)[["anchor", "symbol", "n", "cost_R", "sh_cont", "pos_c", "bps_cont", "sh_c_vec"]].round(3).to_string(index=False))
    print("\n=== TOP 20 BY `sh_fade` (always fade, REAL TICKS 2015-2019) ===")
    print(sdf.sort_values("sh_fade", ascending=False).head(20)[["anchor", "symbol", "n", "cost_R", "sh_fade", "pos_f", "bps_fade", "sh_f_vec"]].round(3).to_string(index=False))

    # Gotobi split on NAKANE
    nk = df.filter((pl.col("anchor").str.starts_with("NAKANE")) & (pl.col("symbol") == "USDJPY")).to_pandas()
    if len(nk):
        print("\n=== USDJPY NAKANE 09:55 JST (Gotobi vs Non-Gotobi) ===")
        for (anc, gt), g in nk.groupby(["anchor", "gotobi"]):
            print(f"  {anc:12s} gotobi={gt}: n={len(g):3d} bps_fade={g['bps_fade'].mean():+.2f} r_fade={g['r_fade'].mean():+.3f}")


if __name__ == "__main__":
    main()
