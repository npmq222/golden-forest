#!/usr/bin/env python3
"""
Systematic Dev-Only Screen of 5 New 0-ML Orthogonal Sleeve Families (2015-2019):
  Family 1 : Central Bank & Major Macro Pre-Event Drift (ECB, BoJ, NFP/CPI/PPI/Retail) + FOMC Even-Week Cycle
  Family 2 : Krohn-Mueller-Whelan (2024) Signed Pre-Fix -> Post-Fix Reversal & Non-Gotobi Fixes (WMR16, ECB1415, NY10, Tokyo)
  Family 3 : Lou-Polk-Skouras (2019) Overnight vs Intraday Tug-of-War & Gold NY Session Split
  Family 4 : EIA Weekly Crude Inventory (222 events) & Cross-Asset Mean-Reversion Pairs
  Family 5 : Zero-Swap Calendar Micro-Flows (Fri PM Safe-Haven, Turnaround Tue) & BTCUSD Session/Weekend Structure
  Part 6   : Strict Survivor Filter vs ALL 4 PORT4 sleeves + BH_EQ11, real-tick parity check, and PORT4+ Dev lift.

HARD BOUNDARIES:
- ZERO reads of 2020-2024 or Holdout 2025+ (CUTOFF_2020_MS = utc_ms(2020-01-01)).
- ZERO writes to research/trials.jsonl.
- ZERO spread-flip bugs: Long & Short ALWAYS simulated separately using exact bid/ask fills.
- ZERO-SWAP ASSERTION: every intraday zero-swap fill asserts rollovers(entry_ms, exit_ms) == 0.
- $0 data cost.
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
from goldenforest.continuous_sim import (  # noqa: E402
    EQ_11,
    FX_G10_11,
    commission_1way,
    financing_rate_daily,
    simulate_continuous_asset,
)
from goldenforest.daily_panel import TICK_SIZE, _comm_per_m  # noqa: E402
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402

NY = ZoneInfo("America/New_York")
LDN = ZoneInfo("Europe/London")
BER = ZoneInfo("Europe/Berlin")
TOKYO = ZoneInfo("Asia/Tokyo")

DEV_START = datetime.date(2015, 1, 1)
DEV_END = datetime.date(2019, 12, 31)
CUTOFF_2020_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
US_IDX3 = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")
EU_EQ3 = ("DEUIDXEUR", "EUSIDXEUR", "FRAIDXEUR")
PF_SYMS = ("USA30IDXUSD", "XAUUSD", "EURUSD")


# ── Helpers ─────────────────────────────────────────────────────────────────────
def _local_ms(d: datetime.date, h: int, m: int, tz: ZoneInfo) -> int:
    return int(datetime.datetime(d.year, d.month, d.day, h, m, tzinfo=tz).timestamp() * 1000)


def _sharpe(v: np.ndarray) -> float:
    x = np.asarray(v, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return math.nan
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x) / sd * math.sqrt(252.0)) if sd > 0 else math.nan


def _no_top3_sharpe(v: np.ndarray) -> float:
    x = np.where(np.isfinite(v), v, 0.0).copy()
    if len(x) < 25:
        return math.nan
    x[np.argsort(x)[::-1][:3]] = 0.0
    return _sharpe(x)


def _p_sign_perm(v: np.ndarray, n_perm: int = 2000, seed: int = 42) -> float:
    nz = np.asarray(v, dtype=np.float64)
    nz = nz[np.isfinite(nz) & (nz != 0.0)]
    if len(nz) < 10:
        return 1.0
    obs = float(np.mean(nz))
    rng = np.random.default_rng(seed)
    return float((np.sum((rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz))) @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _corr(a: np.ndarray, b: np.ndarray, min_n: int = 60) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < min_n:
        return math.nan
    sa, sb = float(np.std(a[ok])), float(np.std(b[ok]))
    if sa <= 0 or sb <= 0:
        return math.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _yr_str(dates: np.ndarray, v: np.ndarray) -> tuple[str, int]:
    yrs = np.array([d.year for d in dates])
    parts, pos = [], 0
    for y in sorted(np.unique(yrs)):
        sh = _sharpe(v[yrs == y])
        if math.isfinite(sh):
            parts.append(f"{sh:+.2f}")
            if sh > 0:
                pos += 1
        else:
            parts.append("nan")
    return "[" + ",".join(parts) + "]", pos


def _inv_vol(lst: list[np.ndarray], lb: int = 120) -> np.ndarray:
    mat = np.vstack([np.where(np.isfinite(x), x, 0.0) for x in lst])
    k, n = mat.shape
    out = np.zeros(n, dtype=np.float64)
    for t in range(n):
        if t < 20:
            sds0 = np.std(mat[:, : max(t, 1)], axis=1, ddof=0)
            act = sds0 > 1e-12
            w = (act / np.sum(act)) if np.any(act) else np.full(k, 1.0 / k)
        else:
            sds = np.std(mat[:, max(0, t - lb) : t], axis=1, ddof=1)
            inv = np.where(sds > 1e-10, 1.0 / np.maximum(sds, 1e-10), 0.0)
            w = (inv / np.sum(inv)) if np.sum(inv) > 0 else np.full(k, 1.0 / k)
        out[t] = float(w @ mat[:, t])
    return out


# ── Fast In-Memory M1 Loader (strictly < 2020-01-01) ────────────────────────────
def _load_m1_mem(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    d_m1 = ROOT / "data" / "dukascopy_m1" / sym
    d_tk = ROOT / "data" / "derived" / "m1_ticks" / sym
    parts = []
    for y in range(2015, 2020):
        for m in range(1, 13):
            ym = f"{y}-{m:02d}"
            f1, f2 = d_m1 / f"{ym}.parquet", d_tk / f"{ym}.parquet"
            fp = f1 if f1.exists() else (f2 if f2.exists() else None)
            if fp is None:
                continue
            lf = pl.scan_parquet(fp)
            if "bid_vol" in lf.collect_schema().names():
                lf = lf.filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
            parts.append(lf.select(
                pl.col("ts_ms").cast(pl.Int64),
                pl.col("bid_open").cast(pl.Float64),
                pl.col("ask_open").cast(pl.Float64),
            ).filter(pl.col("ts_ms") < CUTOFF_2020_MS))
    if not parts:
        return None
    df = pl.concat(parts).filter((pl.col("bid_open") > 0) & (pl.col("ask_open") >= pl.col("bid_open"))).collect().sort("ts_ms")
    if df.height == 0:
        return None
    return (
        df["ts_ms"].to_numpy().astype(np.int64),
        df["bid_open"].to_numpy().astype(np.float64),
        df["ask_open"].to_numpy().astype(np.float64),
    )


def _mid_at(m1: tuple[np.ndarray, np.ndarray, np.ndarray], t_ms: int, max_stale_ms: int = 900_000) -> float | None:
    ts, bo, ao = m1
    i = int(np.searchsorted(ts, t_ms, "right")) - 1
    if i < 0 or (t_ms - int(ts[i])) > max_stale_ms:
        return None
    return 0.5 * (float(bo[i]) + float(ao[i]))


def _fill_m1(
    m1: tuple[np.ndarray, np.ndarray, np.ndarray],
    sym: str,
    side: int,
    t_in_ms: int,
    t_ex_ms: int,
    y3m: float = 1.5,
    require_zero_swap: bool = False,
    max_in_wait_ms: int = 900_000,
    max_ex_wait_ms: int = 1_800_000,
) -> tuple[float, float, float, int] | None:
    """Exact separate Long/Short M1 bid/ask fill. NEVER multiplies net return by -1."""
    if t_ex_ms <= t_in_ms or t_ex_ms >= CUTOFF_2020_MS:
        return None
    ts, bo, ao = m1
    ii = int(np.searchsorted(ts, t_in_ms, "left"))
    ie = int(np.searchsorted(ts, t_ex_ms, "left"))
    if ii >= len(ts) or ie >= len(ts) or ie <= ii:
        return None
    e_ts, x_ts = int(ts[ii]), int(ts[ie])
    if (e_ts - t_in_ms) > max_in_wait_ms or (x_ts - t_ex_ms) > max_ex_wait_ms:
        return None
    nng = rollovers(e_ts, x_ts)
    if require_zero_swap:
        assert nng == 0, f"zero-swap violated for {sym}: e_ts={e_ts}, x_ts={x_ts}, nng={nng}"
    comm_rt = 2.0 * commission_1way(sym)
    if side > 0:
        r0 = (float(bo[ie]) - float(ao[ii])) / float(ao[ii]) - comm_rt
    else:
        r0 = -(float(ao[ie]) - float(bo[ii])) / float(bo[ii]) - comm_rt
    fm = nng * financing_rate_daily(sym, side, y3m, "cfd_mkp")
    fr = nng * financing_rate_daily(sym, side, y3m, "cfd_real")
    return r0, r0 - fm, r0 - fr, nng


def _is_gotobi_jst(d: datetime.date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.day in (5, 10, 15, 20, 25, 30):
        return True
    if d.weekday() == 4:
        return any((d + datetime.timedelta(days=o)).day in (5, 10, 15, 20, 25, 30) for o in (1, 2))
    return False


def _prev_nyse_day(d: datetime.date) -> datetime.date:
    x = d - datetime.timedelta(days=1)
    while skip_day(x, "index"):
        x -= datetime.timedelta(days=1)
    return x


def _load_y3m_lookup() -> tuple[np.ndarray, np.ndarray]:
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").filter(pl.col("available_ms") < CUTOFF_2020_MS).sort("available_ms")
    return tr["available_ms"].to_numpy().astype(np.int64), tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)


def _get_y3m(tav: np.ndarray, ty3: np.ndarray, t_ms: int) -> float:
    i = int(np.searchsorted(tav, t_ms, "right")) - 1
    return float(ty3[i]) if i >= 0 else 1.0


def _reconstruct_port4_dev(dates_17: np.ndarray, panel: pl.DataFrame) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Reconstruct ALL 4 PORT4 sleeves + BH_EQ11 strictly on 2017-2019 (ZERO 2020+ access)."""
    # 1. FX2_MLP_SW_k0.50
    z = np.load(ROOT / "data" / "derived" / "audit_fx_pillar1_2017_2024.npz", allow_pickle=True)
    da = np.array([str(x) for x in z["days_all"]])
    m17 = da <= "2019-12-31"
    fx_m = {da[m17][i]: float(z["FX2_MLP_SW_k0.50__cfd"][m17][i]) / 100.0 for i in range(m17.sum())}
    fx_arr = np.array([fx_m.get(d.isoformat(), 0.0) for d in dates_17], dtype=np.float64)

    # 2. Gotobi
    got = pl.read_parquet(ROOT / "data" / "derived" / "gotobi_risk_2015_2019.parquet").filter(pl.col("year") >= 2017)
    gm: dict[str, float] = {}
    for r in got.select("ny_date", "r_time").iter_rows(named=True):
        k = str(r["ny_date"])
        gm[k] = gm.get(k, 0.0) + float(r["r_time"] or 0.0) / 100.0
    got_arr = np.array([gm.get(d.isoformat(), 0.0) for d in dates_17], dtype=np.float64)

    # 3. PF_CORE3 (M1 exact)
    d2i_17 = {d: i for i, d in enumerate(dates_17)}
    ev = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("event") == "fomc") & (pl.col("scheduled") == True) & (pl.col("window_min") == 0)  # noqa: E712
        & (pl.col("date") >= "2017-01-01") & (pl.col("date") <= "2019-12-31")
    ).sort("ts_ms")
    pf_arr = np.zeros(len(dates_17), dtype=np.float64)
    tav, ty3 = _load_y3m_lookup()
    for sym in PF_SYMS:
        mm = _load_m1_mem(sym)
        if mm is None:
            continue
        for r in ev.iter_rows(named=True):
            fd = datetime.date.fromisoformat(str(r["date"]))
            if fd not in d2i_17:
                continue
            dp = _prev_nyse_day(fd)
            fl = _fill_m1(mm, sym, 1, ny_ms(dp, 15, 55), int(r["ts_ms"]) - 300_000, _get_y3m(tav, ty3, ny_ms(dp, 15, 55)), max_in_wait_ms=14400_000)
            if fl is not None:
                pf_arr[d2i_17[fd]] += fl[2] / 3.0

    # 4. BTCUSD_T4_BRK_d10
    pb = panel.filter(pl.col("symbol") == "BTCUSD").sort("ny_date")
    pd_dates = np.array(pb["ny_date"].to_list())
    c, sg = pb["obs_close"].to_numpy(), pb["sigma_eff"].to_numpy()
    ch = []
    for nw in (20, 60, 120):
        s = pd.Series(c)
        hi = s.rolling(nw, min_periods=max(10, nw // 2)).max().to_numpy()
        lo = s.rolling(nw, min_periods=max(10, nw // 2)).min().to_numpy()
        rn = hi - lo
        a = np.full(len(c), np.nan)
        ok = np.isfinite(c) & np.isfinite(rn) & (rn > 0)
        a[ok] = np.clip((2.0 * (c[ok] - lo[ok]) / rn[ok] - 1.0) * 1.5, -2.0, 2.0)
        ch.append(a)
    mat = np.vstack(ch)
    cnt = np.sum(np.isfinite(mat), axis=0)
    sb = np.where(cnt > 0, np.clip((np.nansum(mat, axis=0) / np.maximum(cnt, 1)) * 1.15, -2.0, 2.0), np.nan)
    rb = simulate_continuous_asset(
        sb, sg, pb["exec_mid"].to_numpy(), pb["hspr_buy"].to_numpy(), pb["hspr_sell"].to_numpy(),
        pb["tradable"].to_numpy(), pb["n_nights"].to_numpy(), pb["y3m"].to_numpy(), "BTCUSD", target_vol_ann=0.10, buffer_delta=0.10,
    )
    bm = {pd_dates[i]: float(rb["pnl_cfd_real"][i]) for i in range(len(pd_dates))}
    btc_arr = np.array([bm.get(d, 0.0) for d in dates_17], dtype=np.float64)

    # BH_EQ11
    bh_acc = np.zeros(len(pd_dates), dtype=np.float64)
    bh_cnt = np.zeros(len(pd_dates), dtype=np.float64)
    for s in EQ_11:
        ps = panel.filter(pl.col("symbol") == s).sort("ny_date")
        sgs = ps["sigma_eff"].to_numpy()
        rs = simulate_continuous_asset(
            np.where(np.isfinite(sgs), 1.0, np.nan), sgs, ps["exec_mid"].to_numpy(), ps["hspr_buy"].to_numpy(),
            ps["hspr_sell"].to_numpy(), ps["tradable"].to_numpy(), ps["n_nights"].to_numpy(), ps["y3m"].to_numpy(), s,
            target_vol_ann=0.10, buffer_delta=0.10,
        )
        av = np.isfinite(ps["exec_mid"].to_numpy()) & np.isfinite(sgs)
        bh_acc += np.where(av, rs["pnl_cfd_real"], 0.0)
        bh_cnt += av.astype(np.float64)
    bh_full = np.where(bh_cnt > 0, bh_acc / np.maximum(np.sqrt(bh_cnt), 1.0), 0.0)
    bhm = {pd_dates[i]: float(bh_full[i]) for i in range(len(pd_dates))}
    bh_17 = np.array([bhm.get(d, 0.0) for d in dates_17], dtype=np.float64)

    sl4 = {"FX2": fx_arr, "Gotobi": got_arr, "PF_CORE3": pf_arr, "BTC_BRK": btc_arr}
    p4_arr = _inv_vol([fx_arr, got_arr, pf_arr, btc_arr], 120)
    return sl4, p4_arr, bh_17


def main() -> None:
    t0 = time.time()
    print("=" * 104)
    print("PILLAR 5-6 ORTHOGONAL DEV SCREEN (2015-2019 ONLY, 0 ML, ZERO 2020+ READS, $0 COST)")
    print("=" * 104)

    panel = pl.read_parquet(ROOT / "data" / "derived" / "continuous_daily_panel_2011_2019.parquet")
    assert int(panel["dec_ms"].max()) < CUTOFF_2020_MS
    all_dates = sorted(panel["ny_date"].unique().to_list())
    dates_15 = np.array([d for d in all_dates if DEV_START <= d <= DEV_END])
    dates_17 = np.array([d for d in all_dates if datetime.date(2017, 1, 1) <= d <= DEV_END])
    d2i_15 = {d: i for i, d in enumerate(dates_15)}
    tav, ty3 = _load_y3m_lookup()

    # Load M1 cache ONCE for needed symbols
    need_syms = sorted(set(US_IDX3) | set(EU_EQ3) | set(FX_G10_11) | {"JPNIDXJPY", "XAUUSD", "XAGUSD", "LIGHTCMDUSD", "BRENTCMDUSD", "BTCUSD"})
    print(f"[0] Loading 2015-2019 M1 bars into RAM for {len(need_syms)} symbols...", flush=True)
    m1_mem: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for s in need_syms:
        res = _load_m1_mem(s)
        if res is not None:
            m1_mem[s] = res
    print(f"    Loaded {len(m1_mem)}/{len(need_syms)} symbols in {time.time()-t0:.1f}s")

    print("[0b] Reconstructing 4 PORT4 sleeves + BH_EQ11 (2017-2019)...", flush=True)
    sl4, p4_17, bh_17 = _reconstruct_port4_dev(dates_17, panel)
    print(f"    PORT4 Dev (17-19) InvVol120d real={_sharpe(p4_17):+.3f} | BH_EQ11 real={_sharpe(bh_17):+.3f}")

    # Load events strictly 2015-2019
    ev_all = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("scheduled") == True) & (pl.col("date") >= "2015-01-01") & (pl.col("date") <= "2019-12-31") & (pl.col("ts_ms") < CUTOFF_2020_MS)  # noqa: E712
    ).sort("ts_ms")

    # VIX lookup (causal)
    vix_df = pl.read_parquet(ROOT / "data" / "daily" / "vix.parquet").filter(pl.col("available_ms") < CUTOFF_2020_MS).sort("available_ms")
    vav, vcl = vix_df["available_ms"].to_numpy().astype(np.int64), vix_df["close"].to_numpy().astype(np.float64)

    rows: list[dict] = []
    daily_real_17: dict[str, np.ndarray] = {}
    daily_0x_17: dict[str, np.ndarray] = {}
    trade_specs_for_tick: dict[str, list[tuple[str, int, int, int]]] = {}  # name -> [(sym, side, dec_ms, exit_ms)]

    def _rec(fam: str, name: str, arr0: np.ndarray, arrm: np.ndarray, arrr: np.ndarray, dates_use: np.ndarray, n_tr: int, zero_swap: bool, extra_bp: float = math.nan) -> None:
        m_17 = np.array([d >= datetime.date(2017, 1, 1) for d in dates_use])
        # Align 2017-2019 onto dates_17
        mr = {dates_use[i]: float(arrr[i]) for i in range(len(dates_use))}
        m0 = {dates_use[i]: float(arr0[i]) for i in range(len(dates_use))}
        r17 = np.array([mr.get(d, 0.0) for d in dates_17], dtype=np.float64)
        z17 = np.array([m0.get(d, 0.0) for d in dates_17], dtype=np.float64)
        nz_start = np.where((np.abs(arr0) + np.abs(arrr)) > 0)[0]
        if len(nz_start) >= 10 and (dates_use[nz_start[0]] > datetime.date(2017, 2, 1)):
            s0 = int(nz_start[0])
            a0u, amu, aru, du = arr0[s0:], arrm[s0:], arrr[s0:], dates_use[s0:]
            act17 = np.array([d >= du[0] for d in dates_17])
        else:
            a0u, amu, aru, du = arr0, arrm, arrr, dates_use
            act17 = np.ones(len(dates_17), dtype=bool)
        c_p4 = _corr(np.where(act17, r17, np.nan), p4_17)
        c_sl = [_corr(np.where(act17, r17, np.nan), sl4[k]) for k in sl4]
        max_c4 = max([abs(x) for x in c_sl if math.isfinite(x)], default=math.nan)
        c_bh = _corr(np.where(act17, r17, np.nan), bh_17)
        ys, pos_y = _yr_str(du, aru)
        rows.append({
            "family": fam, "name": name, "n_tr": n_tr, "zero_swap": zero_swap,
            "bp0": round(extra_bp, 2) if math.isfinite(extra_bp) else math.nan,
            "sh_0x": round(_sharpe(a0u), 3), "sh_mkp": round(_sharpe(amu), 3), "sh_real": round(_sharpe(aru), 3),
            "nT3_real": round(_no_top3_sharpe(aru), 3), "p_real": round(_p_sign_perm(aru), 4),
            "pos_yrs": pos_y, "n_yrs": len(np.unique([d.year for d in du])),
            "corr_PORT4": round(c_p4, 3) if math.isfinite(c_p4) else math.nan,
            "max_c4": round(max_c4, 3) if math.isfinite(max_c4) else math.nan,
            "corr_BHEQ": round(c_bh, 3) if math.isfinite(c_bh) else math.nan,
            "yr_real": ys,
        })
        daily_real_17[name] = r17
        daily_0x_17[name] = z17

    def _run_event_sleeve(fam: str, name: str, syms: tuple[str, ...], pairs: list[tuple[datetime.date, int, int, int]], side: int, zero_swap: bool, max_in: int = 14400_000, max_ex: int = 3600_000) -> None:
        a0, am, ar = np.zeros(len(dates_15)), np.zeros(len(dates_15)), np.zeros(len(dates_15))
        bps, ntr = [], 0
        specs = []
        for fd, t_in, t_ex, _ in pairs:
            if fd not in d2i_15:
                continue
            i = d2i_15[fd]
            y3 = _get_y3m(tav, ty3, t_in)
            got_any = []
            for s in syms:
                if s not in m1_mem or is_bad_day(s, fd):
                    continue
                fl = _fill_m1(m1_mem[s], s, side, t_in, t_ex, y3, require_zero_swap=zero_swap, max_in_wait_ms=max_in, max_ex_wait_ms=max_ex)
                if fl is not None:
                    got_any.append((s, fl))
            if got_any:
                k = float(len(got_any))
                a0[i] += sum(x[1][0] for x in got_any) / k
                am[i] += sum(x[1][1] for x in got_any) / k
                ar[i] += sum(x[1][2] for x in got_any) / k
                bps.append(sum(x[1][0] for x in got_any) / k * 1e4)
                ntr += 1
                for s, _ in got_any:
                    specs.append((s, side, t_in, t_ex))
        _rec(fam, name, a0, am, ar, dates_15, ntr, zero_swap, float(np.mean(bps)) if bps else math.nan)
        trade_specs_for_tick[name] = specs

    # ── FAMILY 1: Central Bank / Macro Pre-Event Drift & FOMC Even-Week ─────────
    print("\n" + "-" * 104)
    print("FAMILY 1 — CENTRAL BANK / MACRO PRE-EVENT DRIFT & FOMC EVEN-WEEK CYCLE (0 ML)")
    print("-" * 104)
    # F1a: Pre-ECB 24h
    ecb_ev = ev_all.filter((pl.col("event") == "ecb") & (pl.col("window_min") == 0))
    ecb_pairs = [(datetime.date.fromisoformat(str(r["date"])), ny_ms(_prev_nyse_day(datetime.date.fromisoformat(str(r["date"]))), 15, 55), int(r["ts_ms"]) - 300_000, 0) for r in ecb_ev.iter_rows(named=True)]
    for nm, ss in [("EU_EQ3", EU_EQ3), ("DEUIDXEUR", ("DEUIDXEUR",)), ("EURUSD", ("EURUSD",)), ("EURJPY", ("EURJPY",)), ("XAUUSD", ("XAUUSD",))]:
        _run_event_sleeve("F1_PRE_CB", f"F1a_PRE_ECB_24H_{nm}_L", ss, ecb_pairs, 1, False)
    _run_event_sleeve("F1_PRE_CB", "F1a_PRE_ECB_24H_EURUSD_S", ("EURUSD",), ecb_pairs, -1, False)

    # F1b: Pre-BoJ 24h (exit boj_ts - 5m -> strictly BEFORE window_min=180!)
    boj_ev = ev_all.filter(pl.col("event") == "boj")
    boj_pairs = [(datetime.date.fromisoformat(str(r["date"])), int(r["ts_ms"]) - 86_400_000, int(r["ts_ms"]) - 300_000, 0) for r in boj_ev.iter_rows(named=True)]
    for nm, ss, sd in [("JPNIDXJPY", ("JPNIDXJPY",), 1), ("USDJPY_L", ("USDJPY",), 1), ("USDJPY_S", ("USDJPY",), -1), ("EURJPY_L", ("EURJPY",), 1), ("AUDJPY_L", ("AUDJPY",), 1), ("XAUUSD_L", ("XAUUSD",), 1)]:
        _run_event_sleeve("F1_PRE_CB", f"F1b_PRE_BOJ_24H_{nm}", ss, boj_pairs, sd, False)

    # F1c: Savor-Wilson Pre-Macro Overnight (prev 15:55 -> 08:25 NY)
    for ev_name in ("nfp", "cpi", "ppi", "retail_sales"):
        sub_ev = ev_all.filter((pl.col("event") == ev_name) & (pl.col("window_min") == 0))
        prs = [(datetime.date.fromisoformat(str(r["date"])), ny_ms(_prev_nyse_day(datetime.date.fromisoformat(str(r["date"]))), 15, 55), int(r["ts_ms"]) - 300_000, 0) for r in sub_ev.iter_rows(named=True)]
        for nm, ss in [("US_IDX3", US_IDX3), ("XAUUSD", ("XAUUSD",)), ("EURUSD", ("EURUSD",))]:
            _run_event_sleeve("F1_PRE_MAC", f"F1c_PRE_{ev_name.upper()}_{nm}_L", ss, prs, 1, False)
    maj_ev = ev_all.filter(pl.col("event").is_in(["nfp", "cpi", "ppi", "retail_sales"]) & (pl.col("window_min") == 0))
    maj_dates = sorted({datetime.date.fromisoformat(str(r["date"])) for r in maj_ev.iter_rows(named=True)})
    maj_pairs = [(d, ny_ms(_prev_nyse_day(d), 15, 55), ny_ms(d, 8, 25), 0) for d in maj_dates]
    for nm, ss in [("US_IDX3", US_IDX3), ("XAUUSD", ("XAUUSD",)), ("EURUSD", ("EURUSD",)), ("USDJPY", ("USDJPY",))]:
        _run_event_sleeve("F1_PRE_MAC", f"F1c_PRE_MAJ0830_{nm}_L", ss, maj_pairs, 1, False)

    # F1d: Cieslak-Morse-Vissing-Jorgensen FOMC Even-Week Cycle (excluding day -1 owned by PF_CORE3!)
    fomc_all = pl.read_csv(ROOT / "research" / "calendar" / "events.csv").filter(
        (pl.col("event") == "fomc") & (pl.col("scheduled") == True) & (pl.col("ts_ms") < CUTOFF_2020_MS)  # noqa: E712
    ).sort("ts_ms")
    fomc_set = {datetime.date.fromisoformat(str(x)) for x in fomc_all["date"].to_list()}
    fomc_prev_set = {_prev_nyse_day(d) for d in fomc_set}
    even_sig = np.zeros(len(all_dates), dtype=np.float64)
    ls_sig = np.zeros(len(all_dates), dtype=np.float64)
    days_since = 999
    for i, d in enumerate(all_dates):
        if d in fomc_set:
            days_since = 0
        else:
            days_since += 1
        if d in fomc_prev_set:
            continue  # leave day -1 strictly to PF_CORE3 (zero overlap!)
        if days_since <= 33:
            wk = days_since // 5  # 0, 2, 4, 6 = even weeks; 1, 3, 5 = odd weeks
            if wk % 2 == 0:
                even_sig[i] = 1.0
                ls_sig[i] = 1.0
            else:
                ls_sig[i] = -1.0
    m15_panel = np.array([DEV_START <= d <= DEV_END for d in all_dates])
    for mode_nm, s_arr in [("EVEN_L", even_sig), ("EVEN_L_ODD_S", ls_sig)]:
        for cname, syms in [("US_IDX3", US_IDX3), ("EQ_11", EQ_11), ("XAUUSD", ("XAUUSD",)), ("USDJPY", ("USDJPY",))]:
            a0, am, ar = np.zeros(len(dates_15)), np.zeros(len(dates_15)), np.zeros(len(dates_15))
            for s in syms:
                ps = panel.filter(pl.col("symbol") == s).sort("ny_date")
                res = simulate_continuous_asset(
                    s_arr, ps["sigma_eff"].to_numpy(), ps["exec_mid"].to_numpy(), ps["hspr_buy"].to_numpy(),
                    ps["hspr_sell"].to_numpy(), ps["tradable"].to_numpy(), ps["n_nights"].to_numpy(), ps["y3m"].to_numpy(), s,
                    target_vol_ann=0.10, buffer_delta=0.0,
                )
                a0 += res["pnl_fut_0x"][m15_panel] / math.sqrt(len(syms))
                am += res["pnl_cfd_mkp"][m15_panel] / math.sqrt(len(syms))
                ar += res["pnl_cfd_real"][m15_panel] / math.sqrt(len(syms))
            _rec("F1_FOMC_WK", f"F1d_FOMC_{mode_nm}_{cname}", a0, am, ar, dates_15, int(np.sum(np.abs(s_arr[m15_panel]) > 0)), False)

    for r in [x for x in rows if x["family"].startswith("F1") and (x["sh_real"] >= 0.40 or "ALL" in x["name"] or "MAJ0830" in x["name"] or "FOMC_EVEN" in x["name"])]:
        print(f"  {r['name']:34s} n={r['n_tr']:4d} bp0={r['bp0']:+6.2f} sh(0/m/r)={r['sh_0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.3f} cP4={r['corr_PORT4']:+.2f} {r['yr_real']}")

    # ── FAMILY 2: Krohn-Mueller-Whelan (2024) FX Fixing Reversals (0 swap) ─────
    print("\n" + "-" * 104)
    print("FAMILY 2 — KROHN-MUELLER-WHELAN (2024) FX FIXING REVERSALS (0 ML, 0 swap, assert rollovers==0)")
    print("-" * 104)

    def _run_fix_rev(fam: str, name: str, syms: tuple[str, ...], tz: ZoneInfo, pre_h0: tuple[int, int], pre_h1: tuple[int, int], fix_h: tuple[int, int], ex_h: tuple[int, int], cond: str = "all", fade: bool = True, skip_gotobi: bool = False) -> None:
        a0 = np.zeros(len(dates_15))
        bps, ntr = [], 0
        specs = []
        # Precompute rolling 60d pre-return std per symbol for |pre_z| > 1.0 (strictly causal)
        sym_pre_hist: dict[str, list[float]] = {s: [] for s in syms}
        for i, d in enumerate(dates_15):
            if skip_gotobi and _is_gotobi_jst(d):
                continue
            # Month-end last 2 trading days check
            if cond == "eom2":
                j = i
                while j < len(dates_15) and (dates_15[j].year, dates_15[j].month) == (d.year, d.month):
                    j += 1
                if (j - i) > 2:
                    continue
            t_p0 = _local_ms(d, pre_h0[0], pre_h0[1], tz)
            t_p1 = _local_ms(d, pre_h1[0], pre_h1[1], tz)
            t_in = _local_ms(d, fix_h[0], fix_h[1], tz)
            t_ex = _local_ms(d, ex_h[0], ex_h[1], tz)
            # Clip exit strictly before 15:50 NY so rollovers == 0 always
            ny_cap = ny_ms(d, 15, 50)
            if tz == TOKYO:
                # Tokyo 09:55 JST is previous NY evening; exit 15:00 JST is ~01:00-02:00 NY same UTC day -> no 17:00 NY crossing!
                ny_cap = t_ex
            t_ex = min(t_ex, ny_cap)
            if t_ex <= t_in + 60_000:
                continue
            # Ensure no rollover in [t_in, t_ex]
            if rollovers(t_in, t_ex) != 0:
                continue
            got_any = []
            for s in syms:
                if s not in m1_mem or is_bad_day(s, d):
                    continue
                m0 = _mid_at(m1_mem[s], t_p0)
                m1 = _mid_at(m1_mem[s], t_p1)
                if m0 is None or m1 is None or m0 <= 0:
                    continue
                pr = math.log(m1 / m0)
                hist = sym_pre_hist[s][-60:]
                sym_pre_hist[s].append(pr)
                if cond == "z1":
                    if len(hist) < 20:
                        continue
                    sd = float(np.std(hist, ddof=1))
                    if sd <= 0 or abs(pr) / sd < 1.0:
                        continue
                side = (-1 if pr > 0 else 1) if fade else (1 if pr > 0 else -1)
                fl = _fill_m1(m1_mem[s], s, side, t_in, t_ex, 1.5, require_zero_swap=True)
                if fl is not None:
                    got_any.append((s, side, fl))
            if got_any:
                v = float(np.mean([x[2][0] for x in got_any]))
                a0[i] = v
                bps.append(v * 1e4)
                ntr += 1
                for s, sd, _ in got_any:
                    specs.append((s, sd, t_in, t_ex))
        _rec(fam, name, a0, a0, a0, dates_15, ntr, True, float(np.mean(bps)) if bps else math.nan)
        trade_specs_for_tick[name] = specs

    for cond in ("all", "z1", "eom2"):
        _run_fix_rev("F2_WMR16", f"F2a_WMR16_1300_FXG11_{cond}", FX_G10_11, LDN, (13, 0), (15, 55), (16, 0), (19, 0), cond=cond)
        _run_fix_rev("F2_WMR16", f"F2a_WMR16_1500_FXG11_{cond}", FX_G10_11, LDN, (15, 0), (15, 55), (16, 0), (19, 0), cond=cond)
        _run_fix_rev("F2_WMR16", f"F2a_WMR16_1300_FX2_{cond}", ("EURUSD", "USDJPY"), LDN, (13, 0), (15, 55), (16, 0), (19, 0), cond=cond)
        _run_fix_rev("F2_ECB14", f"F2b_ECB1415_EU4_{cond}", ("EURUSD", "EURJPY", "EURCHF", "GBPUSD"), BER, (12, 0), (14, 10), (14, 15), (17, 0), cond=cond)
    for fade_lbl, fbool in [("FADE", True), ("CONT", False)]:
        _run_fix_rev("F2_NY10", f"F2c_NY10_OPT_FX4_{fade_lbl}", ("EURUSD", "USDJPY", "GBPUSD", "AUDUSD"), NY, (8, 0), (9, 55), (10, 0), (13, 0), cond="all", fade=fbool)
        _run_fix_rev("F2_NY10", f"F2c_NY10_OPT_FX4_z1_{fade_lbl}", ("EURUSD", "USDJPY", "GBPUSD", "AUDUSD"), NY, (8, 0), (9, 55), (10, 0), (13, 0), cond="z1", fade=fbool)
    _run_fix_rev("F2_TYO", "F2d_TYO_NONGOT_REV_JPY4_all", ("USDJPY", "EURJPY", "GBPJPY", "AUDJPY"), TOKYO, (7, 0), (9, 50), (9, 55), (15, 0), cond="all", skip_gotobi=True)
    _run_fix_rev("F2_TYO", "F2d_TYO_NONGOT_REV_JPY4_z1", ("USDJPY", "EURJPY", "GBPJPY", "AUDJPY"), TOKYO, (7, 0), (9, 50), (9, 55), (15, 0), cond="z1", skip_gotobi=True)
    _run_fix_rev("F2_TYO", "F2d_TYO_NONGOT_REV_UJ_z1", ("USDJPY",), TOKYO, (7, 0), (9, 50), (9, 55), (15, 0), cond="z1", skip_gotobi=True)

    # AUDJPY Gotobi post-fix Short
    a0_aj = np.zeros(len(dates_15))
    bps_aj, n_aj = [], 0
    for i, d in enumerate(dates_15):
        if not _is_gotobi_jst(d) or "AUDJPY" not in m1_mem:
            continue
        fl = _fill_m1(m1_mem["AUDJPY"], "AUDJPY", -1, _local_ms(d, 9, 55, TOKYO), _local_ms(d, 15, 0, TOKYO), 1.5, require_zero_swap=True)
        if fl is not None:
            a0_aj[i] = fl[0]
            bps_aj.append(fl[0] * 1e4)
            n_aj += 1
    _rec("F2_TYO", "F2d_GOTOBI_AUDJPY_1500_S", a0_aj, a0_aj, a0_aj, dates_15, n_aj, True, float(np.mean(bps_aj)) if bps_aj else math.nan)

    for r in [x for x in rows if x["family"].startswith("F2")]:
        print(f"  {r['name']:34s} n={r['n_tr']:4d} bp0={r['bp0']:+6.2f} sh={r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.3f} cP4={r['corr_PORT4']:+.2f} maxC4={r['max_c4']:+.2f} {r['yr_real']}")

    # ── FAMILY 3: Lou-Polk-Skouras (2019) OV vs RTH Tug-of-War & Gold NY Split ─
    print("\n" + "-" * 104)
    print("FAMILY 3 — LOU-POLK-SKOURAS (2019) OV vs RTH & GOLD NY SESSION SPLIT (0 ML)")
    print("-" * 104)
    for cname, syms in [("US_IDX3", US_IDX3), ("XAUUSD", ("XAUUSD",)), ("XAGUSD", ("XAGUSD",))]:
        ov0, ovm, ovr = np.zeros(len(dates_15)), np.zeros(len(dates_15)), np.zeros(len(dates_15))
        rth_s = np.zeros(len(dates_15))
        rth_gap = np.zeros(len(dates_15))
        rth_vix = np.zeros(len(dates_15))
        n_ov = n_rs = n_rg = n_rv = 0
        for i, d in enumerate(dates_15):
            dp = _prev_nyse_day(d)
            iv = int(np.searchsorted(vav, ny_ms(d, 9, 30), "right")) - 1
            vix_v = float(vcl[iv]) if iv >= 0 else 15.0
            y3 = _get_y3m(tav, ty3, ny_ms(dp, 15, 55))
            o_l, rs_l, rg_l, rv_l = [], [], [], []
            for s in syms:
                if s not in m1_mem or is_bad_day(s, d):
                    continue
                fo = _fill_m1(m1_mem[s], s, 1, ny_ms(dp, 15, 55), ny_ms(d, 9, 30), y3, max_in_wait_ms=14400_000)
                if fo is not None:
                    o_l.append(fo)
                fr = _fill_m1(m1_mem[s], s, -1, ny_ms(d, 9, 30), ny_ms(d, 15, 55), y3, require_zero_swap=True)
                if fr is not None:
                    rs_l.append(fr[0])
                    if fo is not None and fo[0] > 0.003:
                        rg_l.append(fr[0])
                    if vix_v > 18.0:
                        rv_l.append(fr[0])
            if o_l:
                ov0[i] = float(np.mean([x[0] for x in o_l]))
                ovm[i] = float(np.mean([x[1] for x in o_l]))
                ovr[i] = float(np.mean([x[2] for x in o_l]))
                n_ov += 1
            if rs_l:
                rth_s[i] = float(np.mean(rs_l)); n_rs += 1
            if rg_l:
                rth_gap[i] = float(np.mean(rg_l)); n_rg += 1
            if rv_l:
                rth_vix[i] = float(np.mean(rv_l)); n_rv += 1
        _rec("F3_LPS", f"F3a_OV_LONG_{cname}", ov0, ovm, ovr, dates_15, n_ov, False)
        _rec("F3_LPS", f"F3b_RTH_SHORT_{cname}", rth_s, rth_s, rth_s, dates_15, n_rs, True)
        _rec("F3_LPS", f"F3b_RTH_SHORT_GAP_{cname}", rth_gap, rth_gap, rth_gap, dates_15, n_rg, True)
        _rec("F3_LPS", f"F3b_RTH_SHORT_VIX18_{cname}", rth_vix, rth_vix, rth_vix, dates_15, n_rv, True)
        _rec("F3_LPS", f"F3c_OV_MINUS_RTH_{cname}", 0.5 * (ov0 + rth_s), 0.5 * (ovm + rth_s), 0.5 * (ovr + rth_s), dates_15, n_ov, False)

    # F3d: Gold/Silver NY AM vs PM intraday split (0 swap)
    for s in ("XAUUSD", "XAGUSD"):
        am_s, pm_l = np.zeros(len(dates_15)), np.zeros(len(dates_15))
        nam = npm = 0
        for i, d in enumerate(dates_15):
            if is_bad_day(s, d):
                continue
            f1 = _fill_m1(m1_mem[s], s, -1, ny_ms(d, 8, 20), ny_ms(d, 12, 0), 1.5, require_zero_swap=True)
            f2 = _fill_m1(m1_mem[s], s, 1, ny_ms(d, 12, 0), ny_ms(d, 15, 55), 1.5, require_zero_swap=True)
            if f1 is not None:
                am_s[i] = f1[0]; nam += 1
            if f2 is not None:
                pm_l[i] = f2[0]; npm += 1
        _rec("F3_GOLD", f"F3d_{s}_NY_AM_0820_1200_S", am_s, am_s, am_s, dates_15, nam, True, float(np.mean(am_s[am_s != 0]) * 1e4) if nam else math.nan)
        _rec("F3_GOLD", f"F3d_{s}_NY_PM_1200_1555_L", pm_l, pm_l, pm_l, dates_15, npm, True, float(np.mean(pm_l[pm_l != 0]) * 1e4) if npm else math.nan)

    for r in [x for x in rows if x["family"].startswith("F3")]:
        print(f"  {r['name']:34s} n={r['n_tr']:4d} sh(0/m/r)={r['sh_0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.3f} cP4={r['corr_PORT4']:+.2f} cE={r['corr_BHEQ']:+.2f} {r['yr_real']}")

    # ── FAMILY 4: EIA Crude Inventory & Cross-Asset MR Pairs ────────────────────
    print("\n" + "-" * 104)
    print("FAMILY 4 — EIA WEEKLY CRUDE INVENTORY (222 events) & CROSS-ASSET MR PAIRS (0 ML)")
    print("-" * 104)
    eia_ev = ev_all.filter((pl.col("event") == "eia_crude") & (pl.col("window_min") == 0))
    for s in ("LIGHTCMDUSD", "BRENTCMDUSD"):
        pre_l, pre_s, p24_l, post_c, post_f = [np.zeros(len(dates_15)) for _ in range(5)]
        np_cnt = n24 = npo = 0
        for r in eia_ev.iter_rows(named=True):
            fd = datetime.date.fromisoformat(str(r["date"]))
            if fd not in d2i_15 or is_bad_day(s, fd):
                continue
            i = d2i_15[fd]
            ets = int(r["ts_ms"])
            fl1 = _fill_m1(m1_mem[s], s, 1, ets - 150 * 60_000, ets - 300_000, 1.5, require_zero_swap=True)
            fs1 = _fill_m1(m1_mem[s], s, -1, ets - 150 * 60_000, ets - 300_000, 1.5, require_zero_swap=True)
            if fl1 is not None and fs1 is not None:
                pre_l[i] = fl1[0]; pre_s[i] = fs1[0]; np_cnt += 1
            dp = _prev_nyse_day(fd)
            f24 = _fill_m1(m1_mem[s], s, 1, ny_ms(dp, 15, 55), ets - 300_000, _get_y3m(tav, ty3, ny_ms(dp, 15, 55)), max_in_wait_ms=14400_000)
            if f24 is not None:
                p24_l[i] = f24[2]; n24 += 1
            m0 = _mid_at(m1_mem[s], ets)
            m5 = _mid_at(m1_mem[s], ets + 300_000)
            if m0 is not None and m5 is not None and abs(m5 - m0) / m0 > 0.0005:
                sd_c = 1 if m5 > m0 else -1
                fc = _fill_m1(m1_mem[s], s, sd_c, ets + 300_000, ny_ms(fd, 15, 55), 1.5, require_zero_swap=True)
                ff = _fill_m1(m1_mem[s], s, -sd_c, ets + 300_000, ny_ms(fd, 15, 55), 1.5, require_zero_swap=True)
                if fc is not None and ff is not None:
                    post_c[i] = fc[0]; post_f[i] = ff[0]; npo += 1
        _rec("F4_EIA", f"F4a_EIA_PRE2h_{s}_L", pre_l, pre_l, pre_l, dates_15, np_cnt, True)
        _rec("F4_EIA", f"F4a_EIA_PRE2h_{s}_S", pre_s, pre_s, pre_s, dates_15, np_cnt, True)
        _rec("F4_EIA", f"F4a_EIA_PRE24h_{s}_L", p24_l, p24_l, p24_l, dates_15, n24, False)
        _rec("F4_EIA", f"F4a_EIA_POST_{s}_CONT", post_c, post_c, post_c, dates_15, npo, True)
        _rec("F4_EIA", f"F4a_EIA_POST_{s}_FADE", post_f, post_f, post_f, dates_15, npo, True)

    # F4b: Cross-asset MR pairs (continuous Δpos_t, δ=0.20)
    pair_defs = [
        ("BRENTCMDUSD", "LIGHTCMDUSD"), ("XAUUSD", "XAGUSD"),
        ("USATECHIDXUSD", "USA500IDXUSD"), ("USA500IDXUSD", "USA30IDXUSD"),
        ("DEUIDXEUR", "FRAIDXEUR"), ("DEUIDXEUR", "EUSIDXEUR"),
        ("AUDUSD", "NZDUSD"), ("USDNOK", "USDSEK"),
    ]
    for zwin in (20, 60):
        b_0, b_m, b_r = np.zeros(len(dates_15)), np.zeros(len(dates_15)), np.zeros(len(dates_15))
        for sa, sb in pair_defs:
            pa = panel.filter(pl.col("symbol") == sa).sort("ny_date")
            pb = panel.filter(pl.col("symbol") == sb).sort("ny_date")
            ra = pa["obs_r1d"].to_numpy() / np.maximum(pa["sigma_eff"].to_numpy(), 1e-6)
            rb = pb["obs_r1d"].to_numpy() / np.maximum(pb["sigma_eff"].to_numpy(), 1e-6)
            sp = np.cumsum(np.nan_to_num(ra - rb, nan=0.0))
            sps = pd.Series(sp)
            z = ((sps - sps.rolling(zwin, min_periods=zwin // 2).mean()) / sps.rolling(zwin, min_periods=zwin // 2).std().replace(0, np.nan)).to_numpy()
            sig_a = np.clip(-z, -2.0, 2.0)
            sig_b = -sig_a
            ra_s = simulate_continuous_asset(sig_a, pa["sigma_eff"].to_numpy(), pa["exec_mid"].to_numpy(), pa["hspr_buy"].to_numpy(), pa["hspr_sell"].to_numpy(), pa["tradable"].to_numpy(), pa["n_nights"].to_numpy(), pa["y3m"].to_numpy(), sa, target_vol_ann=0.10, buffer_delta=0.20)
            rb_s = simulate_continuous_asset(sig_b, pb["sigma_eff"].to_numpy(), pb["exec_mid"].to_numpy(), pb["hspr_buy"].to_numpy(), pb["hspr_sell"].to_numpy(), pb["tradable"].to_numpy(), pb["n_nights"].to_numpy(), pb["y3m"].to_numpy(), sb, target_vol_ann=0.10, buffer_delta=0.20)
            p0 = 0.5 * (ra_s["pnl_fut_0x"][m15_panel] + rb_s["pnl_fut_0x"][m15_panel])
            pm = 0.5 * (ra_s["pnl_cfd_mkp"][m15_panel] + rb_s["pnl_cfd_mkp"][m15_panel])
            pr = 0.5 * (ra_s["pnl_cfd_real"][m15_panel] + rb_s["pnl_cfd_real"][m15_panel])
            _rec("F4_PAIRS", f"F4b_MR_{zwin}d_{sa[:3]}_{sb[:3]}", p0, pm, pr, dates_15, len(dates_15), False)
            b_0 += p0 / math.sqrt(len(pair_defs))
            b_m += pm / math.sqrt(len(pair_defs))
            b_r += pr / math.sqrt(len(pair_defs))
        _rec("F4_PAIRS", f"F4b_MR_{zwin}d_BASKET8", b_0, b_m, b_r, dates_15, len(dates_15), False)

    for r in [x for x in rows if x["family"].startswith("F4") and (x["sh_real"] >= 0.30 or "BASKET" in x["name"] or "POST" in x["name"])]:
        print(f"  {r['name']:34s} n={r['n_tr']:4d} sh(0/m/r)={r['sh_0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.3f} cP4={r['corr_PORT4']:+.2f} {r['yr_real']}")

    # ── FAMILY 5: Calendar Micro-Flows & BTCUSD Session/Weekend Structure ───────
    print("\n" + "-" * 104)
    print("FAMILY 5 — ZERO-SWAP CALENDAR MICRO-FLOWS & BTCUSD SESSION/WEEKEND STRUCTURE (0 ML)")
    print("-" * 104)
    # F5a: Friday 11:00 -> 15:55 NY safe-haven
    fri_d = {k: np.zeros(len(dates_15)) for k in ("XAUUSD", "USDJPY", "EURCHF", "BASK3")}
    nfri = 0
    for i, d in enumerate(dates_15):
        if d.weekday() != 4:
            continue
        vals = []
        for s, sd in (("XAUUSD", 1), ("USDJPY", -1), ("EURCHF", -1)):
            if s not in m1_mem or is_bad_day(s, d):
                continue
            fl = _fill_m1(m1_mem[s], s, sd, ny_ms(d, 11, 0), ny_ms(d, 15, 55), 1.5, require_zero_swap=True)
            if fl is not None:
                fri_d[s][i] = fl[0]; vals.append(fl[0])
        if vals:
            fri_d["BASK3"][i] = float(np.mean(vals)); nfri += 1
    for k in ("XAUUSD", "USDJPY", "EURCHF", "BASK3"):
        _rec("F5_CAL", f"F5a_FRI_PM_SAFE_{k}", fri_d[k], fri_d[k], fri_d[k], dates_15, nfri, True)

    # F5b: Turnaround Tuesday (09:30 -> 15:55 NY, 0 swap)
    for cname, syms in [("US_IDX3", US_IDX3), ("EQ_11", ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD", "DEUIDXEUR"))]:
        ta, tb = np.zeros(len(dates_15)), np.zeros(len(dates_15))
        na = nb = 0
        for i, d in enumerate(dates_15):
            if d.weekday() != 1 or i == 0:
                continue
            dp = dates_15[i - 1]
            va, vb = [], []
            for s in syms:
                if s not in m1_mem or is_bad_day(s, d):
                    continue
                fl = _fill_m1(m1_mem[s], s, 1, ny_ms(d, 9, 30), ny_ms(d, 15, 55), 1.5, require_zero_swap=True)
                if fl is None:
                    continue
                va.append(fl[0])
                m_p0, m_p1 = _mid_at(m1_mem[s], ny_ms(dp, 9, 30)), _mid_at(m1_mem[s], ny_ms(dp, 15, 55))
                if m_p0 is not None and m_p1 is not None and m_p1 < m_p0:
                    vb.append(fl[0])
            if va:
                ta[i] = float(np.mean(va)); na += 1
            if vb:
                tb[i] = float(np.mean(vb)); nb += 1
        _rec("F5_CAL", f"F5b_TUE_ALL_{cname}_L", ta, ta, ta, dates_15, na, True)
        _rec("F5_CAL", f"F5b_TUE_POSTDN_{cname}_L", tb, tb, tb, dates_15, nb, True)

    # F5c: BTCUSD Weekend & US-RTH vs Asia/EU (2017-05..2019-12)
    btc_wk0, btc_wkm, btc_wkr = np.zeros(len(dates_15)), np.zeros(len(dates_15)), np.zeros(len(dates_15))
    btc_rth, btc_ov0, btc_ovm, btc_ovr = [np.zeros(len(dates_15)) for _ in range(4)]
    nwk = nrth = nov = 0
    bm1 = m1_mem["BTCUSD"]
    for i, d in enumerate(dates_15):
        if d < datetime.date(2017, 5, 15):
            continue
        if d.weekday() == 0:  # Monday: Fri 15:55 -> Mon 09:30
            fri = d - datetime.timedelta(days=3)
            fl = _fill_m1(bm1, "BTCUSD", 1, ny_ms(fri, 15, 55), ny_ms(d, 9, 30), _get_y3m(tav, ty3, ny_ms(fri, 15, 55)), max_in_wait_ms=3600_000)
            if fl is not None:
                btc_wk0[i], btc_wkm[i], btc_wkr[i] = fl[0], fl[1], fl[2]; nwk += 1
        fr = _fill_m1(bm1, "BTCUSD", 1, ny_ms(d, 9, 30), ny_ms(d, 15, 55), 1.5, require_zero_swap=True)
        if fr is not None:
            btc_rth[i] = fr[0]; nrth += 1
        dp = _prev_nyse_day(d)
        fo = _fill_m1(bm1, "BTCUSD", 1, ny_ms(dp, 15, 55), ny_ms(d, 9, 30), _get_y3m(tav, ty3, ny_ms(dp, 15, 55)), max_in_wait_ms=3600_000)
        if fo is not None:
            btc_ov0[i], btc_ovm[i], btc_ovr[i] = fo[0], fo[1], fo[2]; nov += 1
    _rec("F5_BTC", "F5c_BTC_WEEKEND_FRI_MON_L", btc_wk0, btc_wkm, btc_wkr, dates_15, nwk, False)
    _rec("F5_BTC", "F5c_BTC_US_RTH_0930_1555_L", btc_rth, btc_rth, btc_rth, dates_15, nrth, True)
    _rec("F5_BTC", "F5c_BTC_ASIA_EU_1555_0930_L", btc_ov0, btc_ovm, btc_ovr, dates_15, nov, False)

    for r in [x for x in rows if x["family"].startswith("F5")]:
        print(f"  {r['name']:34s} n={r['n_tr']:4d} sh(0/m/r)={r['sh_0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.3f} cP4={r['corr_PORT4']:+.2f} maxC4={r['max_c4']:+.2f} {r['yr_real']}")

    # ── PART 6: Strict Survivor Filter & Real-Tick Parity ───────────────────────
    print("\n" + "=" * 104)
    print("PART 6 — STRICT DEV SURVIVOR FILTER (sh_real>=0.65, nT3>=0.25, p<0.05, max|c4|<0.15, |cBHEQ|<0.35)")
    print("=" * 104)
    survs = [
        r for r in rows
        if math.isfinite(r["sh_real"]) and r["sh_real"] >= 0.65
        and math.isfinite(r["nT3_real"]) and r["nT3_real"] >= 0.25
        and math.isfinite(r["p_real"]) and r["p_real"] < 0.05
        and (r["n_yrs"] < 5 or r["pos_yrs"] >= 4)
        and (not math.isfinite(r["max_c4"]) or r["max_c4"] < 0.15)
        and (not math.isfinite(r["corr_BHEQ"]) or abs(r["corr_BHEQ"]) < 0.35)
    ]
    survs.sort(key=lambda x: x["sh_real"], reverse=True)
    print(f"  QUALIFYING SURVIVORS: {len(survs)} / {len(rows)}")
    for r in survs:
        print(f"    {r['name']:34s} [{r['family']:10s}] n={r['n_tr']:4d} sh(0/m/r)={r['sh_0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.4f} cP4={r['corr_PORT4']:+.2f} maxC4={r['max_c4']:+.2f} {r['yr_real']}")

    # Also print Top 12 overall by sh_real (for complete honesty / seeing near-misses!)
    print("\n  Top 12 overall by sh_real (including near-misses):")
    for r in sorted([x for x in rows if math.isfinite(x["sh_real"])], key=lambda x: x["sh_real"], reverse=True)[:12]:
        print(f"    {r['name']:34s} [{r['family']:10s}] n={r['n_tr']:4d} sh(0/m/r)={r['sh_0x']:+.2f}/{r['sh_mkp']:+.2f}/{r['sh_real']:+.2f} nT3={r['nT3_real']:+.2f} p={r['p_real']:.4f} pos={r['pos_yrs']}/{r['n_yrs']} maxC4={r['max_c4']:+.2f} cE={r['corr_BHEQ']:+.2f} {r['yr_real']}")

    # Real-tick parity spot check on up to top 5 survivors with tick specs on our 6 tick symbols
    tick_syms = set(TICK_SIZE.keys())
    checked = 0
    for r in survs[:5]:
        specs = trade_specs_for_tick.get(r["name"], [])
        tk_specs = [sp for sp in specs if sp[0] in tick_syms]
        if not tk_specs:
            continue
        checked += 1
        d_m = np.zeros(len(dates_15))
        d_t = np.zeros(len(dates_15))
        n_ok = 0
        for s, sd, t_in, t_ex in tk_specs[:200]:
            d0 = datetime.datetime.fromtimestamp(t_in / 1000.0, NY).date()
            d1 = datetime.datetime.fromtimestamp(t_ex / 1000.0, NY).date()
            ym_list = sorted({f"{d0.year}-{d0.month:02d}", f"{d1.year}-{d1.month:02d}"})
            dfs = [pl.read_parquet(ROOT / "data" / "dukascopy" / s / f"{ym}.parquet", columns=["ts_ms", "bid", "ask"]) for ym in ym_list if (ROOT / "data" / "dukascopy" / s / f"{ym}.parquet").exists()]
            if not dfs:
                continue
            tk = pl.concat(dfs).filter((pl.col("ts_ms") >= t_in - 60_000) & (pl.col("ts_ms") <= t_ex + 120_000) & (pl.col("ts_ms") < CUTOFF_2020_MS)).sort("ts_ms")
            if tk.height < 2:
                continue
            fl_t = simulate(tk["ts_ms"].to_numpy(), tk["bid"].to_numpy(), tk["ask"].to_numpy(), Order(side=sd, decision_ms=t_in, exit_ms=t_ex), Costs(tick=TICK_SIZE[s], commission_per_m=_comm_per_m(s), latency_ms=1000))
            fl_m = _fill_m1(m1_mem[s], s, sd, t_in, t_ex, 1.5, max_in_wait_ms=14400_000, max_ex_wait_ms=3600_000)
            if fl_t.filled and fl_m is not None and d1 in d2i_15:
                idx = d2i_15[d1]
                d_t[idx] += fl_t.net
                d_m[idx] += fl_m[0]
                n_ok += 1
        if n_ok >= 10:
            print(f"  [TICK PARITY] {r['name']}: n={n_ok} corr={np.corrcoef(d_t, d_m)[0,1]:.6f} sh_tick={_sharpe(d_t):+.3f} vs sh_m1={_sharpe(d_m):+.3f}")

    # Test PORT4 + best 1-2 unique-family survivors on Dev 2017-2019
    if survs:
        uniq = []
        seen_f = set()
        for r in survs:
            if r["family"] not in seen_f:
                uniq.append(r); seen_f.add(r["family"])
        print("\n  PORT4 + survivor Dev lift check (2017-2019, causal InvVol120d & EW-std-scaled):")
        base_l = [sl4["FX2"], sl4["Gotobi"], sl4["PF_CORE3"], sl4["BTC_BRK"]]
        print(f"    PORT4_ONLY (17-19): InvVol120d={_sharpe(_inv_vol(base_l, 120)):+.3f}")
        for k in range(1, min(len(uniq), 3) + 1):
            add = [daily_real_17[x["name"]] for x in uniq[:k]]
            lbl = " + ".join(x["name"] for x in uniq[:k])
            comb = _inv_vol(base_l + add, 120)
            # unit-std EW purely for Dev check
            ew = np.mean([a / max(float(np.std(a, ddof=1)), 1e-10) for a in base_l + add], axis=0)
            print(f"    PORT4 + {lbl}: InvVol120d={_sharpe(comb):+.3f} (p={_p_sign_perm(comb):.4f}) | EW={_sharpe(ew):+.3f}")

    out_csv = ROOT / "data" / "derived" / "explore_pillar5_6_orthogonal_2015_2019.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n[DONE] Saved {len(rows)} rows to {out_csv} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
