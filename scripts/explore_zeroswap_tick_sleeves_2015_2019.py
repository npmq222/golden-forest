#!/usr/bin/env python3
"""
Step 1 (Part B): Explore 3 Brand-New ZERO-SWAP Exact Real-Tick Structural Sleeves (2015-2019 ONLY).
ZERO reads of OOS 2020-2024, ZERO reads of holdout 2025+, ZERO writes to research/trials.jsonl, $0 cost.

Guardrails:
  - Every trade is executed on exact Dukascopy real bid/ask ticks via `goldenforest.fill.simulate`.
  - Long (side=+1) and Short (side=-1) are ALWAYS simulated separately (NEVER negate net returns!).
  - Every intraday 0-swap trade explicitly asserts `rollovers(fl.entry_ms, fl.exit_ms) == 0`.
  - London fix times use `ZoneInfo("Europe/London")` (DST-aware); NY times use `America/New_York` / `ny_ms`.

Sleeves:
  M1_WMR_LONDON_1600_FIX      : EURUSD, USDJPY, XAUUSD
      - M1a_WMR_POST_1800LDN_FADE  (16:01 LDN -> 18:00 LDN), fade 1h/2h pre-fix move (ALL, EOM, |r|>0.5sig)
      - M1b_WMR_POST_1550NY_FADE   (16:01 LDN -> 15:50 NY),  fade 1h pre-fix move (ALL, EOM)
      - M1c_WMR_PRE_1400_1559_CONT (14:00 LDN -> 15:59 LDN), follow 08:00->13:59 LDN move (ALL, EOM)
  M2_EVENT_INTRADAY_ZERO_SWAP : Scheduled macro events (events.csv, 2015-2019)
      - M2a_ECB_STMT     (dec=ts+5m, ex=ts+35m) on EURUSD, XAUUSD (CONT/FADE)
      - M2a_ECB_PRESSER  (dec=ts+5m, ex=+65m/+125m) on EURUSD, XAUUSD (CONT/FADE)
      - M2b_NFP          (dec=ts+5m, ex=+35m/+65m/+185m) on EURUSD, USDJPY, XAUUSD (CONT/FADE)
      - M2c_BOJ_SPIKE    (USDJPY causal 1m |r| > 3.5*sig_1m inside [ts, ts+180m], dec=+5m, ex=+60m/+180m)
      - M2d_FOMC_PRESSER (dec=ts+5m, ex=15:55 NY) on US_IDX, EURUSD, USDJPY, XAUUSD (CONT/FADE)
  M3_GOLD_SESSION_STRUCTURE   : XAUUSD
      - M3a_GOLD_PMFIX_FADE   (15:01 LDN -> 15:55 NY), fade 14:00->15:00 LDN move (ALL, |r|>0.5sig)
      - M3b_GOLD_COMEX_OV     (08:25 NY -> 15:55 NY), fade/cont 18:05 NY(d_prev)->08:20 NY(d) + causal RankIC/Ridge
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
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms, skip_day  # noqa: E402
from goldenforest.daily_panel import DAILY_TAB_COLS, TICK_SIZE, _comm_per_m  # noqa: E402
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402

LDN = ZoneInfo("Europe/London")
NY = ZoneInfo("America/New_York")
DATA_START = datetime.date(2015, 1, 1)
DATA_END = datetime.date(2019, 12, 31)
EVAL_YEARS = (2017, 2018, 2019)
ALL_YEARS = (2015, 2016, 2017, 2018, 2019)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
US_IDX = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _ldn_ms(d: datetime.date, h: int, m: int = 0, s: int = 0) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, h, m, s, tzinfo=LDN).timestamp() * 1000)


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


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


def _load_month_ticks(sym: str, ym: str, spill_days: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if is_holdout_month(ym):
        raise PermissionError(f"holdout month {ym}")
    lim = min(exploration_end_ms(), MAX_2019_END_MS)
    p = ROOT / "data" / "dukascopy" / sym / f"{ym}.parquet"
    if not p.exists():
        return None
    dfs = [pl.read_parquet(p, columns=["ts_ms", "bid", "ask"])]
    if spill_days > 0:
        y, m = int(ym[:4]), int(ym[5:7])
        nxt = f"{y + 1}-01" if m == 12 else f"{y}-{m + 1:02d}"
        if not is_holdout_month(nxt):
            pn = ROOT / "data" / "dukascopy" / sym / f"{nxt}.parquet"
            if pn.exists():
                end_n = _utc_ms(int(nxt[:4]), int(nxt[5:7]), min(28, 1 + spill_days))
                tn = pl.read_parquet(pn, columns=["ts_ms", "bid", "ask"]).filter(pl.col("ts_ms") <= end_n)
                if tn.height > 0:
                    dfs.append(tn)
    tk = pl.concat(dfs).filter(pl.col("ts_ms") < lim).sort("ts_ms")
    if tk.height == 0:
        return None
    return (
        tk["ts_ms"].to_numpy().astype(np.int64),
        tk["bid"].to_numpy().astype(np.float64),
        tk["ask"].to_numpy().astype(np.float64),
    )


def _mid_at_or_before(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray, t_ms: int, max_stale_ms: int = 1_800_000) -> float | None:
    i = int(np.searchsorted(ts, t_ms, "right")) - 1
    if i < 0 or (t_ms - int(ts[i])) > max_stale_ms:
        return None
    m = 0.5 * (float(bid[i]) + float(ask[i]))
    return m if (np.isfinite(m) and m > 0) else None


def _fill_pair(
    ts: np.ndarray, bid: np.ndarray, ask: np.ndarray,
    dec_ms: int, ex_ms: int, costs: Costs, require_zero_swap: bool = True,
) -> dict | None:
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
    ng_l = rollovers(fl.entry_ms, fl.exit_ms)
    ng_s = rollovers(fs.entry_ms, fs.exit_ms)
    if require_zero_swap:
        if ng_l != 0 or ng_s != 0:
            raise AssertionError(f"Expected 0 rollovers, got L={ng_l} S={ng_s} entry={fl.entry_ms} exit={fl.exit_ms}")
    return {
        "e_ms": fl.entry_ms, "x_ms": max(fl.exit_ms, fs.exit_ms),
        "gl": fl.net, "gs": fs.net, "ng": max(ng_l, ng_s),
    }


def _eval_rule(
    label: str, recs: list[dict], days_5y: list[str], days_3y: list[str],
    ret_key: str = "r_net", bps_key: str = "bps",
) -> tuple[dict, np.ndarray]:
    """Evaluate a 0-ML rule strictly paying real costs (NO sign negation allowed!)."""
    if not recs:
        print(f"  {label:38s} | EMPTY (n=0)", flush=True)
        return {"sleeve": label, "n_5y": 0}, np.zeros(len(days_3y), dtype=np.float64)
    df = pl.DataFrame(recs).sort("dec_ms", "symbol")
    syms = df["symbol"].to_numpy()
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df["exit_ms"].to_numpy().astype(np.int64)
    dys = df["ny_date"].cast(pl.String).to_numpy()
    yrs = df["year"].to_numpy().astype(np.int32)
    rs = df[ret_key].to_numpy().astype(np.float64)
    bps = df[bps_key].to_numpy().astype(np.float64)

    def _run(dlist, yr_set=None):
        busy: dict[str, int] = {}
        td, tr, tb = [], [], []
        for i in range(len(dms)):
            if yr_set is not None and yrs[i] not in yr_set:
                continue
            s = str(syms[i])
            if dms[i] < busy.get(s, -1) or ems[i] <= dms[i] or not np.isfinite(rs[i]):
                continue
            td.append(str(dys[i])); tr.append(float(rs[i])); tb.append(float(bps[i]))
            busy[s] = int(ems[i])
        return _daily_series(dlist, np.asarray(td), np.asarray(tr)), np.asarray(tr), np.asarray(tb)

    dv5, ra5, ba5 = _run(days_5y, None)
    dv3, ra3, _ = _run(days_3y, set(EVAL_YEARS))
    yr5 = [_sharpe(dv5[[k for k, ds in enumerate(days_5y) if ds.startswith(f"{y}-")]]) for y in ALL_YEARS]
    pos5 = sum(1 for x in yr5 if np.isfinite(x) and x > 0)
    sh5, p5, nt5 = _sharpe(dv5), _p_sign_perm(dv5, 1000, 123), _no_top3(dv5)
    sh3, p3, nt3 = _sharpe(dv3), _p_sign_perm(dv3, 1000, 123), _no_top3(dv3)
    mbps = float(ba5.mean()) if len(ba5) else math.nan
    med_bps = float(np.median(ba5)) if len(ba5) else math.nan
    win = float(100.0 * (ba5 > 0).mean()) if len(ba5) else math.nan
    mR = float(ra5.mean()) if len(ra5) else math.nan
    yr_s = ",".join(f"{x:+.2f}" if np.isfinite(x) else " nan" for x in yr5)
    star = " **PASS**" if (np.isfinite(p5) and p5 < 0.05 and pos5 >= 4 and np.isfinite(mbps) and mbps > 0) else ""
    print(
        f"  {label:38s} | n={len(ra5):4d} bps={mbps:+5.2f}(med{med_bps:+5.2f}) w={win:4.1f}% R={mR:+.4f} "
        f"sh5={sh5:+.2f} p5={p5:.3f} ({pos5}/5+) [{yr_s}] nT3={nt5:+.2f} | "
        f"3y: n={len(ra3):4d} sh3={sh3:+.2f} p3={p3:.3f} nT3={nt3:+.2f}{star}",
        flush=True,
    )
    row = {
        "sleeve": label, "n_5y": len(ra5), "mean_bps_5y": mbps, "med_bps_5y": med_bps, "win_5y": win,
        "mean_R_5y": mR, "sh5": sh5, "p5": p5, "pos_yr5": pos5, "noT3_5y": nt5,
        "yr2015": yr5[0], "yr2016": yr5[1], "yr2017": yr5[2], "yr2018": yr5[3], "yr2019": yr5[4],
        "n_3y": len(ra3), "sh3": sh3, "p3": p3, "noT3_3y": nt3,
    }
    return row, dv3


def _build_prior_daily_lookup(syms: tuple[str, ...]) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    d_dir = ROOT / "data" / "derived"
    parts = [
        pl.read_parquet(d_dir / "daily_panel_FX_2015_2019.parquet").select("symbol", "ny_date", "dec_ms", "sigma_1d", *DAILY_TAB_COLS),
        pl.read_parquet(d_dir / "daily_panel_US_IDX_2015_2019.parquet").select("symbol", "ny_date", "dec_ms", "sigma_1d", *DAILY_TAB_COLS),
        pl.read_parquet(d_dir / "daily_panel_XAUUSD_2015_2019.parquet").select("symbol", "ny_date", "dec_ms", "sigma_1d", *DAILY_TAB_COLS),
    ]
    all_df = pl.concat(parts).unique(subset=["symbol", "ny_date"], keep="first").sort("symbol", "dec_ms")
    out = {}
    for s in syms:
        sub = all_df.filter(pl.col("symbol") == s).sort("dec_ms")
        out[s] = (
            sub["dec_ms"].to_numpy().astype(np.int64),
            sub["sigma_1d"].to_numpy().astype(np.float64),
            sub.select(DAILY_TAB_COLS).to_numpy().astype(np.float64),
        )
    return out


def _get_prior(lut: dict, sym: str, t_ms: int) -> tuple[float | None, np.ndarray | None]:
    dms, s1s, fmat = lut[sym]
    j = int(np.searchsorted(dms, t_ms, "left")) - 1
    if j < 0 or not (np.isfinite(s1s[j]) and s1s[j] > 0):
        return None, None
    return float(s1s[j]), fmat[j]


def _make_rec(sym: str, ny_d: datetime.date, dec_ms: int, fl: dict, side: int, R: float, extra: dict | None = None) -> dict:
    assert side in (1, -1)
    net = fl["gl"] if side > 0 else fl["gs"]
    rec = {
        "symbol": sym, "ny_date": ny_d, "year": ny_d.year, "dec_ms": int(dec_ms), "exit_ms": int(fl["x_ms"]),
        "side": int(side), "r_net": float(net / R), "bps": float(net * 1e4),
    }
    if extra:
        rec.update(extra)
    return rec


def _ym_of_ms(t_ms: int) -> str:
    return datetime.datetime.fromtimestamp(t_ms / 1000, tz=datetime.timezone.utc).strftime("%Y-%m")


def _eval_m3b_ml(recs_both: list[dict], days_3y: list[str]) -> list[tuple[dict, np.ndarray]]:
    """Causal quarterly expanding walk-forward RankIC & Ridge_1e4 on XAUUSD COMEX session."""
    df = pl.DataFrame(recs_both).sort("dec_ms")
    fcols = [*DAILY_TAB_COLS, "ov_ret_z"]
    X_all = df.select(fcols).to_numpy().astype(np.float64)
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df["exit_ms"].to_numpy().astype(np.int64)
    dys = df["ny_date"].cast(pl.String).to_numpy()
    yrs = df["year"].to_numpy().astype(np.int32)
    rl = df["r_l"].to_numpy().astype(np.float64)
    rs = df["r_s"].to_numpy().astype(np.float64)
    bl = df["b_l"].to_numpy().astype(np.float64)
    bs = df["b_s"].to_numpy().astype(np.float64)
    y_all = 0.5 * (rl - rs)

    ev_mask = np.isin(yrs, EVAL_YEARS)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(y_all), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    preds = {"RankIC": np.full(len(ev_idx), np.nan), "Ridge_1e3": np.full(len(ev_idx), np.nan)}

    for y in EVAL_YEARS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            tr_m = (dms >= _utc_ms(2015, 1, 1)) & (ems > 0) & (ems < cut) & np.isfinite(y_all)
            ev_m = (dms >= cut) & (dms < end) & ev_mask
            if tr_m.sum() < 40 or ev_m.sum() == 0:
                continue
            med = np.nanmedian(X_all[tr_m], axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            Xt = np.where(np.isfinite(X_all[tr_m]), X_all[tr_m], med)
            Xe = np.where(np.isfinite(X_all[ev_m]), X_all[ev_m], med)
            mu = Xt.mean(axis=0)
            sd = np.where(Xt.std(axis=0) > 1e-12, Xt.std(axis=0), 1.0)
            Xtz = np.clip((Xt - mu) / sd, -5.0, 5.0)
            Xez = np.clip((Xe - mu) / sd, -5.0, 5.0)
            yt = y_all[tr_m]
            ics = np.array([_spearman(Xtz[:, j], yt, 25) for j in range(Xtz.shape[1])])
            ics = np.where(np.isfinite(ics), ics, 0.0)
            dn = float(np.sum(np.abs(ics)))
            ep = ev_pos[ev_m]
            if dn > 1e-12:
                preds["RankIC"][ep] = (Xez @ ics) / dn
            beta = np.linalg.solve(Xtz.T @ Xtz + 1e3 * np.eye(Xtz.shape[1]), Xtz.T @ yt)
            preds["Ridge_1e3"][ep] = Xez @ beta

    out = []
    ev_y, ev_d, ev_yr = y_all[ev_idx], dys[ev_idx], yrs[ev_idx]
    ev_rl, ev_rs = rl[ev_idx], rs[ev_idx]
    ev_bl, ev_bs = bl[ev_idx], bs[ev_idx]
    for mn in ("RankIC", "Ridge_1e3"):
        p = preds[mn]
        ic = _spearman(p, ev_y, 20)
        yic = [_spearman(p[ev_yr == y], ev_y[ev_yr == y], 15) for y in EVAL_YEARS]
        # Causal 120d rolling rank B80
        td, tr, tb = [], [], []
        for i in range(len(p)):
            if not np.isfinite(p[i]):
                continue
            lo = max(0, i - 120)
            hist = p[lo:i]
            hist = hist[np.isfinite(hist)]
            if len(hist) < 30:
                continue
            rk = float(np.mean(hist <= p[i]))
            if rk >= 0.80:
                td.append(str(ev_d[i])); tr.append(float(ev_rl[i])); tb.append(float(ev_bl[i]))
            elif rk <= 0.20:
                td.append(str(ev_d[i])); tr.append(float(ev_rs[i])); tb.append(float(ev_bs[i]))
        dv = _daily_series(days_3y, np.asarray(td), np.asarray(tr))
        sh3, p3, nt3 = _sharpe(dv), _p_sign_perm(dv, 1000, 123), _no_top3(dv)
        mbps = float(np.mean(tb)) if tb else math.nan
        yr3 = [_sharpe(dv[[k for k, ds in enumerate(days_3y) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
        print(
            f"  M3b_GOLD_COMEX_OV|{mn:10s} (3y B80)   | IC={ic:+.4f} [{yic[0]:+.2f},{yic[1]:+.2f},{yic[2]:+.2f}] "
            f"n={len(tr):3d} bps={mbps:+5.2f} sh3={sh3:+.2f} p3={p3:.3f} nT3={nt3:+.2f} yr=[{yr3[0]:+.2f},{yr3[1]:+.2f},{yr3[2]:+.2f}]",
            flush=True,
        )
        out.append((
            {"sleeve": f"M3b_GOLD_COMEX_OV|{mn}", "n_5y": None, "mean_bps_5y": None, "sh5": None, "p5": None,
             "pos_yr5": None, "n_3y": len(tr), "sh3": sh3, "p3": p3, "noT3_3y": nt3, "ic_3y": ic},
            dv,
        ))
    return out


def main() -> None:
    t0 = time.time()
    print("=== STEP 1 (PART B): ZERO-SWAP EXACT REAL-TICK STRUCTURAL SLEEVES (2015-2019 ONLY) ===", flush=True)
    all_syms = ("EURUSD", "USDJPY", "XAUUSD", *US_IDX)
    lut = _build_prior_daily_lookup(all_syms)
    days_5y_dt = _valid_days(DATA_START, DATA_END, "fx")
    days_5y = [d.isoformat() for d in days_5y_dt]
    days_3y = [d.isoformat() for d in days_5y_dt if d.year >= 2017]
    idx_days_dt = _valid_days(DATA_START, DATA_END, "index")

    # EOM: last 2 NYSE trading days of each month
    by_ym_d: dict[tuple[int, int], list[datetime.date]] = {}
    for d in idx_days_dt:
        by_ym_d.setdefault((d.year, d.month), []).append(d)
    eom2_dates = set()
    for dlist in by_ym_d.values():
        eom2_dates.update(dlist[-2:])

    # Load scheduled macro events (2015-2019)
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("scheduled") == True)  # noqa: E712
        & (pl.col("date") >= "2015-01-01")
        & (pl.col("date") <= "2019-12-31")
        & (pl.col("ts_ms") < MAX_2019_END_MS)
    )
    ev_by_type: dict[str, list[tuple[datetime.date, int]]] = {}
    for rw in ev.filter(pl.col("event").is_in(["ecb", "ecb_presser", "nfp", "boj", "fomc_presser"])).to_dicts():
        ev_by_type.setdefault(rw["event"], []).append((datetime.date.fromisoformat(rw["date"]), int(rw["ts_ms"])))

    # Containers for all rules
    buckets: dict[str, list[dict]] = {}
    def _add(key: str, rec: dict):
        buckets.setdefault(key, []).append(rec)

    m3b_ml_recs: list[dict] = []

    # Process ONE symbol at a time, ONE month at a time -> fast & low RAM!
    months_to_scan = [f"{y}-{m:02d}" for y in ALL_YEARS for m in range(1, 13)]
    # Pre-group valid dates and events by YYYY-MM
    dates_by_ym: dict[str, list[datetime.date]] = {}
    for d in days_5y_dt:
        dates_by_ym.setdefault(d.strftime("%Y-%m"), []).append(d)
    ev_by_ym: dict[str, dict[str, list[tuple[datetime.date, int]]]] = {}
    for et, lst in ev_by_type.items():
        for d, tms in lst:
            ev_by_ym.setdefault(_ym_of_ms(tms), {}).setdefault(et, []).append((d, tms))

    # Build previous NY valid day lookup for M3b overnight
    prev_fx_day = {days_5y_dt[i]: days_5y_dt[i - 1] for i in range(1, len(days_5y_dt))}

    for sym in all_syms:
        ts_sym = time.time()
        costs = Costs(tick=TICK_SIZE[sym], commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)
        is_wmr = sym in ("EURUSD", "USDJPY", "XAUUSD")
        is_gold = sym == "XAUUSD"
        prev_tail_tk = None  # small carry for 18:05 NY of last day of prior month (M3b)

        for ym in months_to_scan:
            need_ev = ev_by_ym.get(ym, {})
            # Only load US_IDX in months with fomc_presser!
            if sym in US_IDX and "fomc_presser" not in need_ev:
                continue
            tk = _load_month_ticks(sym, ym, spill_days=2)
            if tk is None:
                continue
            ts, bid, ask = tk
            # Prepend last 2 days of previous month if needed for M3b (18:05 NY of d_prev)
            if is_gold and prev_tail_tk is not None:
                t_cut_prev = int(ts[0]) - 3 * 86_400_000
                pm = prev_tail_tk[0] >= t_cut_prev
                ts_ext = np.concatenate([prev_tail_tk[0][pm], ts])
                bid_ext = np.concatenate([prev_tail_tk[1][pm], bid])
                ask_ext = np.concatenate([prev_tail_tk[2][pm], ask])
            else:
                ts_ext, bid_ext, ask_ext = ts, bid, ask
            if is_gold:
                cut_tail = int(ts[-1]) - 4 * 86_400_000
                tm = ts >= cut_tail
                prev_tail_tk = (ts[tm], bid[tm], ask[tm])

            # ---------------- M1: WMR LONDON 16:00 FIX ----------------
            if is_wmr:
                for d in dates_by_ym.get(ym, []):
                    if is_bad_day(sym, d):
                        continue
                    t_0800 = _ldn_ms(d, 8, 0)
                    t_1359 = _ldn_ms(d, 13, 59, 59)
                    t_1400 = _ldn_ms(d, 14, 0)
                    t_1500 = _ldn_ms(d, 15, 0)
                    t_1559 = _ldn_ms(d, 15, 59, 59)
                    t_1601 = _ldn_ms(d, 16, 1)
                    t_1800 = _ldn_ms(d, 18, 0)
                    t_1550ny = ny_ms(d, 15, 50)
                    # Guard: skip rare DST mismatch weeks where 16:01 LDN >= 15:50 NY
                    sig1, _ = _get_prior(lut, sym, t_1601)
                    if sig1 is None:
                        continue
                    p_1500 = _mid_at_or_before(ts, bid, ask, t_1500)
                    p_1559 = _mid_at_or_before(ts, bid, ask, t_1559)
                    p_1400 = _mid_at_or_before(ts, bid, ask, t_1400)
                    p_0800 = _mid_at_or_before(ts, bid, ask, t_0800)
                    p_1359 = _mid_at_or_before(ts, bid, ask, t_1359)
                    is_eom = d in eom2_dates
                    sig_1h = sig1 / math.sqrt(24.0)
                    sig_2h = sig1 * math.sqrt(2.0 / 24.0)

                    # M1a: 16:01 LDN -> 18:00 LDN (fade 1h & 2h pre-fix move)
                    if p_1500 and p_1559:
                        r1h = math.log(p_1559 / p_1500)
                        if r1h != 0.0:
                            fl_a = _fill_pair(ts, bid, ask, t_1601, t_1800, costs, require_zero_swap=True)
                            if fl_a is not None:
                                R_a = sig1 * math.sqrt(2.0 / 24.0)
                                sd_fade = -1 if r1h > 0 else 1
                                rec = _make_rec(sym, d, t_1601, fl_a, sd_fade, R_a)
                                _add("M1a_WMR_1800LDN_FADE1H_ALL", rec)
                                _add(f"M1a_WMR_{sym}_FADE1H_ALL", rec)
                                if is_eom:
                                    _add("M1a_WMR_1800LDN_FADE1H_EOM", rec)
                                if abs(r1h) > 0.5 * sig_1h:
                                    _add("M1a_WMR_1800LDN_FADE1H_BIG", rec)
                            # M1b: 16:01 LDN -> 15:50 NY
                            if t_1550ny > t_1601 + 600_000:
                                fl_b = _fill_pair(ts, bid, ask, t_1601, t_1550ny, costs, require_zero_swap=True)
                                if fl_b is not None:
                                    h_hrs = max(0.5, (t_1550ny - t_1601) / 3_600_000.0)
                                    R_b = sig1 * math.sqrt(h_hrs / 24.0)
                                    sd_fade = -1 if r1h > 0 else 1
                                    rec_b = _make_rec(sym, d, t_1601, fl_b, sd_fade, R_b)
                                    _add("M1b_WMR_1550NY_FADE1H_ALL", rec_b)
                                    if is_eom:
                                        _add("M1b_WMR_1550NY_FADE1H_EOM", rec_b)

                    if p_1400 and p_1559:
                        r2h = math.log(p_1559 / p_1400)
                        if r2h != 0.0:
                            fl_a2 = _fill_pair(ts, bid, ask, t_1601, t_1800, costs, require_zero_swap=True)
                            if fl_a2 is not None:
                                R_a2 = sig1 * math.sqrt(2.0 / 24.0)
                                sd_fade2 = -1 if r2h > 0 else 1
                                rec2 = _make_rec(sym, d, t_1601, fl_a2, sd_fade2, R_a2)
                                _add("M1a_WMR_1800LDN_FADE2H_ALL", rec2)
                                if abs(r2h) > 0.5 * sig_2h:
                                    _add("M1a_WMR_1800LDN_FADE2H_BIG", rec2)

                    # M1c: 14:00 LDN -> 15:59 LDN follow 08:00->13:59 LDN direction
                    if p_0800 and p_1359:
                        rses = math.log(p_1359 / p_0800)
                        if rses != 0.0:
                            fl_c = _fill_pair(ts, bid, ask, t_1400, t_1559, costs, require_zero_swap=True)
                            if fl_c is not None:
                                R_c = sig1 * math.sqrt(2.0 / 24.0)
                                sd_cont = 1 if rses > 0 else -1
                                rec_c = _make_rec(sym, d, t_1400, fl_c, sd_cont, R_c)
                                _add("M1c_WMR_PRE_14_16_CONT_ALL", rec_c)
                                if is_eom:
                                    _add("M1c_WMR_PRE_14_16_CONT_EOM", rec_c)

                    # ---------------- M3: GOLD SESSION STRUCTURE ----------------
                    if is_gold:
                        # M3a: Gold LBMA PM fix fade (15:01 LDN -> 15:55 NY, fade 14:00->15:00 LDN)
                        t_1501 = _ldn_ms(d, 15, 1)
                        t_1555ny = ny_ms(d, 15, 55)
                        if p_1400 and p_1500 and t_1555ny > t_1501 + 600_000:
                            r_pm = math.log(p_1500 / p_1400)
                            if r_pm != 0.0:
                                fl_pm = _fill_pair(ts, bid, ask, t_1501, t_1555ny, costs, require_zero_swap=True)
                                if fl_pm is not None:
                                    h_pm = max(0.5, (t_1555ny - t_1501) / 3_600_000.0)
                                    R_pm = sig1 * math.sqrt(h_pm / 24.0)
                                    rec_pm = _make_rec(sym, d, t_1501, fl_pm, -1 if r_pm > 0 else 1, R_pm)
                                    _add("M3a_GOLD_PMFIX_FADE_ALL", rec_pm)
                                    if abs(r_pm) > 0.5 * sig_1h:
                                        _add("M3a_GOLD_PMFIX_FADE_BIG", rec_pm)

                        # M3b: Gold COMEX (08:25 NY -> 15:55 NY), signal = 18:05 NY(d_prev) -> 08:20 NY(d)
                        dp = prev_fx_day.get(d)
                        if dp is not None:
                            t_ov0 = ny_ms(dp, 18, 5)
                            t_ov1 = ny_ms(d, 8, 20)
                            t_cx0 = ny_ms(d, 8, 25)
                            t_cx1 = ny_ms(d, 15, 55)
                            sig_g, fv_g = _get_prior(lut, sym, t_cx0)
                            p_ov0 = _mid_at_or_before(ts_ext, bid_ext, ask_ext, t_ov0, max_stale_ms=3_600_000)
                            p_ov1 = _mid_at_or_before(ts_ext, bid_ext, ask_ext, t_ov1, max_stale_ms=1_800_000)
                            if sig_g and p_ov0 and p_ov1:
                                r_ov = math.log(p_ov1 / p_ov0)
                                if r_ov != 0.0:
                                    fl_cx = _fill_pair(ts, bid, ask, t_cx0, t_cx1, costs, require_zero_swap=True)
                                    if fl_cx is not None:
                                        R_cx = sig_g * math.sqrt(7.5 / 24.0)
                                        _add("M3b_GOLD_COMEX_OV_FADE", _make_rec(sym, d, t_cx0, fl_cx, -1 if r_ov > 0 else 1, R_cx))
                                        _add("M3b_GOLD_COMEX_OV_CONT", _make_rec(sym, d, t_cx0, fl_cx, 1 if r_ov > 0 else -1, R_cx))
                                        mrec = {
                                            "symbol": sym, "ny_date": d, "year": d.year,
                                            "dec_ms": t_cx0, "exit_ms": fl_cx["x_ms"],
                                            "r_l": fl_cx["gl"] / R_cx, "r_s": fl_cx["gs"] / R_cx,
                                            "b_l": fl_cx["gl"] * 1e4, "b_s": fl_cx["gs"] * 1e4,
                                            "ov_ret_z": float(np.clip(r_ov / max(sig_g * 0.75, 1e-6), -5.0, 5.0)),
                                        }
                                        for c, v in zip(DAILY_TAB_COLS, fv_g):
                                            mrec[c] = float(v)
                                        m3b_ml_recs.append(mrec)

            # ---------------- M2: EVENT INTRADAY ZERO-SWAP ----------------
            # M2a: ECB statement (EURUSD, XAUUSD)
            if sym in ("EURUSD", "XAUUSD") and "ecb" in need_ev:
                for d, tms in need_ev["ecb"]:
                    if is_bad_day(sym, d):
                        continue
                    sig1, _ = _get_prior(lut, sym, tms)
                    p0 = _mid_at_or_before(ts, bid, ask, tms)
                    p5 = _mid_at_or_before(ts, bid, ask, tms + 300_000, max_stale_ms=60_000)
                    if not (sig1 and p0 and p5):
                        continue
                    spk = math.log(p5 / p0)
                    if spk == 0.0:
                        continue
                    fl = _fill_pair(ts, bid, ask, tms + 300_000, tms + 35 * 60_000, costs, require_zero_swap=True)
                    if fl:
                        R = sig1 * math.sqrt(30.0 / 1440.0)
                        _add("M2a_ECB_STMT_30M_CONT", _make_rec(sym, d, tms + 300_000, fl, 1 if spk > 0 else -1, R))
                        _add("M2a_ECB_STMT_30M_FADE", _make_rec(sym, d, tms + 300_000, fl, -1 if spk > 0 else 1, R))
                        if sym == "EURUSD":
                            _add("M2a_ECB_STMT_EU_30M_CONT", _make_rec(sym, d, tms + 300_000, fl, 1 if spk > 0 else -1, R))

            # M2a: ECB presser (EURUSD, XAUUSD)
            if sym in ("EURUSD", "XAUUSD") and "ecb_presser" in need_ev:
                for d, tms in need_ev["ecb_presser"]:
                    if is_bad_day(sym, d):
                        continue
                    sig1, _ = _get_prior(lut, sym, tms)
                    p0 = _mid_at_or_before(ts, bid, ask, tms)
                    p5 = _mid_at_or_before(ts, bid, ask, tms + 300_000, max_stale_ms=60_000)
                    if not (sig1 and p0 and p5):
                        continue
                    spk = math.log(p5 / p0)
                    if spk == 0.0:
                        continue
                    for hmin in (60, 120):
                        fl = _fill_pair(ts, bid, ask, tms + 300_000, tms + (5 + hmin) * 60_000, costs, require_zero_swap=True)
                        if fl:
                            R = sig1 * math.sqrt(hmin / 1440.0)
                            _add(f"M2a_ECB_PRESS_{hmin}M_CONT", _make_rec(sym, d, tms + 300_000, fl, 1 if spk > 0 else -1, R))
                            _add(f"M2a_ECB_PRESS_{hmin}M_FADE", _make_rec(sym, d, tms + 300_000, fl, -1 if spk > 0 else 1, R))
                            if sym == "EURUSD":
                                _add(f"M2a_ECB_PRESS_EU_{hmin}M_FADE", _make_rec(sym, d, tms + 300_000, fl, -1 if spk > 0 else 1, R))

            # M2b: NFP (EURUSD, USDJPY, XAUUSD)
            if sym in ("EURUSD", "USDJPY", "XAUUSD") and "nfp" in need_ev:
                for d, tms in need_ev["nfp"]:
                    if is_bad_day(sym, d):
                        continue
                    sig1, _ = _get_prior(lut, sym, tms)
                    p0 = _mid_at_or_before(ts, bid, ask, tms)
                    p5 = _mid_at_or_before(ts, bid, ask, tms + 300_000, max_stale_ms=60_000)
                    if not (sig1 and p0 and p5):
                        continue
                    spk = math.log(p5 / p0)
                    if spk == 0.0:
                        continue
                    for hmin in (30, 60, 180):
                        fl = _fill_pair(ts, bid, ask, tms + 300_000, tms + (5 + hmin) * 60_000, costs, require_zero_swap=True)
                        if fl:
                            R = sig1 * math.sqrt(hmin / 1440.0)
                            _add(f"M2b_NFP_{hmin}M_CONT", _make_rec(sym, d, tms + 300_000, fl, 1 if spk > 0 else -1, R))
                            _add(f"M2b_NFP_{hmin}M_FADE", _make_rec(sym, d, tms + 300_000, fl, -1 if spk > 0 else 1, R))
                            if sym == "EURUSD":
                                _add(f"M2b_NFP_EU_{hmin}M_FADE", _make_rec(sym, d, tms + 300_000, fl, -1 if spk > 0 else 1, R))

            # M2c: BoJ causal spike detection (USDJPY inside [ts, ts+180m])
            if sym == "USDJPY" and "boj" in need_ev:
                for d, tms in need_ev["boj"]:
                    if is_bad_day(sym, d):
                        continue
                    sig1, _ = _get_prior(lut, sym, tms)
                    if not sig1:
                        continue
                    sig_1m = sig1 / math.sqrt(1440.0)
                    # Build causal 1m mids inside [tms, tms + 180m]
                    detect_ms, spk = None, 0.0
                    prev_m = _mid_at_or_before(ts, bid, ask, tms)
                    for k_min in range(1, 181):
                        tk_ms = tms + k_min * 60_000
                        cm = _mid_at_or_before(ts, bid, ask, tk_ms, max_stale_ms=60_000)
                        if prev_m and cm:
                            rm = math.log(cm / prev_m)
                            if abs(rm) > 3.5 * sig_1m:
                                detect_ms = tk_ms
                                spk = rm
                                break
                        if cm:
                            prev_m = cm
                    if detect_ms is None:
                        continue
                    dec_b = detect_ms + 300_000
                    p_dec = _mid_at_or_before(ts, bid, ask, dec_b, max_stale_ms=60_000)
                    p_det0 = _mid_at_or_before(ts, bid, ask, detect_ms - 60_000, max_stale_ms=60_000)
                    if p_dec and p_det0:
                        spk5 = math.log(p_dec / p_det0)
                        if spk5 != 0.0:
                            spk = spk5
                    # Next 15:55 NY strictly after dec_b
                    d_det_ny = datetime.datetime.fromtimestamp(dec_b / 1000, tz=NY).date()
                    cut_ny = ny_ms(d_det_ny, 15, 55)
                    if cut_ny <= dec_b:
                        cut_ny = ny_ms(d_det_ny + datetime.timedelta(days=1), 15, 55)
                    for hmin in (60, 180):
                        ex_b = min(dec_b + hmin * 60_000, cut_ny)
                        if ex_b <= dec_b + 600_000:
                            continue
                        fl = _fill_pair(ts, bid, ask, dec_b, ex_b, costs, require_zero_swap=True)
                        if fl:
                            R = sig1 * math.sqrt(hmin / 1440.0)
                            _add(f"M2c_BOJ_SPK_{hmin}M_CONT", _make_rec(sym, d, dec_b, fl, 1 if spk > 0 else -1, R))
                            _add(f"M2c_BOJ_SPK_{hmin}M_FADE", _make_rec(sym, d, dec_b, fl, -1 if spk > 0 else 1, R))

            # M2d: FOMC presser (US_IDX, EURUSD, USDJPY, XAUUSD)
            if "fomc_presser" in need_ev:
                for d, tms in need_ev["fomc_presser"]:
                    if is_bad_day(sym, d):
                        continue
                    sig1, _ = _get_prior(lut, sym, tms)
                    p0 = _mid_at_or_before(ts, bid, ask, tms)
                    p5 = _mid_at_or_before(ts, bid, ask, tms + 300_000, max_stale_ms=60_000)
                    ex_f = ny_ms(d, 15, 55)
                    if not (sig1 and p0 and p5 and ex_f > tms + 900_000):
                        continue
                    spk = math.log(p5 / p0)
                    if spk == 0.0:
                        continue
                    fl = _fill_pair(ts, bid, ask, tms + 300_000, ex_f, costs, require_zero_swap=True)
                    if fl:
                        h_hrs = max(0.25, (ex_f - (tms + 300_000)) / 3_600_000.0)
                        R = sig1 * math.sqrt(h_hrs / (14.0 if sym in US_IDX else 24.0))
                        grp_tag = "US" if sym in US_IDX else "FXG"
                        _add(f"M2d_FOMC_PR_{grp_tag}_CONT", _make_rec(sym, d, tms + 300_000, fl, 1 if spk > 0 else -1, R))
                        _add(f"M2d_FOMC_PR_{grp_tag}_FADE", _make_rec(sym, d, tms + 300_000, fl, -1 if spk > 0 else 1, R))

        print(f"  Scanned {sym:14s} in {time.time() - ts_sym:.1f}s", flush=True)

    # Print and collect all results
    rows: list[dict] = []
    dv3_store: dict[str, np.ndarray] = {}

    def _print_group(title: str, keys: list[str]):
        print(f"\n{'='*125}\n{title}\n{'='*125}", flush=True)
        for k in keys:
            r, dv = _eval_rule(k, buckets.get(k, []), days_5y, days_3y)
            rows.append(r)
            dv3_store[k] = dv

    _print_group("M1: WMR LONDON 16:00 FIX (ZERO SWAP, REAL TICKS)", [
        "M1a_WMR_1800LDN_FADE1H_ALL", "M1a_WMR_1800LDN_FADE1H_EOM", "M1a_WMR_1800LDN_FADE1H_BIG",
        "M1a_WMR_1800LDN_FADE2H_ALL", "M1a_WMR_1800LDN_FADE2H_BIG",
        "M1a_WMR_EURUSD_FADE1H_ALL", "M1a_WMR_USDJPY_FADE1H_ALL", "M1a_WMR_XAUUSD_FADE1H_ALL",
        "M1b_WMR_1550NY_FADE1H_ALL", "M1b_WMR_1550NY_FADE1H_EOM",
        "M1c_WMR_PRE_14_16_CONT_ALL", "M1c_WMR_PRE_14_16_CONT_EOM",
    ])
    _print_group("M2: SCHEDULED MACRO EVENT INTRADAY (ZERO SWAP, REAL TICKS)", [
        "M2a_ECB_STMT_30M_CONT", "M2a_ECB_STMT_30M_FADE", "M2a_ECB_STMT_EU_30M_CONT",
        "M2a_ECB_PRESS_60M_CONT", "M2a_ECB_PRESS_60M_FADE", "M2a_ECB_PRESS_EU_60M_FADE",
        "M2a_ECB_PRESS_120M_CONT", "M2a_ECB_PRESS_120M_FADE", "M2a_ECB_PRESS_EU_120M_FADE",
        "M2b_NFP_30M_CONT", "M2b_NFP_30M_FADE", "M2b_NFP_EU_30M_FADE",
        "M2b_NFP_60M_CONT", "M2b_NFP_60M_FADE", "M2b_NFP_EU_60M_FADE",
        "M2b_NFP_180M_CONT", "M2b_NFP_180M_FADE", "M2b_NFP_EU_180M_FADE",
        "M2c_BOJ_SPK_60M_CONT", "M2c_BOJ_SPK_60M_FADE", "M2c_BOJ_SPK_180M_CONT", "M2c_BOJ_SPK_180M_FADE",
        "M2d_FOMC_PR_US_CONT", "M2d_FOMC_PR_US_FADE", "M2d_FOMC_PR_FXG_CONT", "M2d_FOMC_PR_FXG_FADE",
    ])
    _print_group("M3: GOLD SESSION STRUCTURE (ZERO SWAP, REAL TICKS)", [
        "M3a_GOLD_PMFIX_FADE_ALL", "M3a_GOLD_PMFIX_FADE_BIG",
        "M3b_GOLD_COMEX_OV_FADE", "M3b_GOLD_COMEX_OV_CONT",
    ])
    for r, dv in _eval_m3b_ml(m3b_ml_recs, days_3y):
        rows.append(r)
        dv3_store[r["sleeve"]] = dv

    out_csv = ROOT / "data" / "derived" / "explore_zeroswap_tick_sleeves_2015_2019.csv"
    out_npz = ROOT / "data" / "derived" / "zeroswap_tick_sleeves_2015_2019.npz"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    np.savez(out_npz, days_3y=np.asarray(days_3y), **{k.replace("|", "__"): v for k, v in dv3_store.items()})
    print(f"\nSaved {len(rows)} rows -> {out_csv.name} & {out_npz.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
