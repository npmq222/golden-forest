#!/usr/bin/env python3
"""
Step 2: Rethink Labels x ML Methods x Trading Rules on S1_FX_TICK_H2d & S2_US_MACRO_TICK_H1d (2015-2019 ONLY).
ZERO reads of OOS 2020-2024, ZERO reads of holdout 2025+, ZERO writes to research/trials.jsonl, $0 data cost.

Substeps:
  2.1 Precompute & cache exact real-tick path/barrier/limit labels (`tick_path_labels_{S1,S2}_2015_2019.parquet`)
      and verify time-exit parity (`max|diff| < 1e-6`) against cached `daily_panel_FX` & `macro_multiday_US_IDX`.
  2.2 Block A: Alternative Labels (6 targets) across RankIC, Ridge_1e4, MLP_RG -> apples-to-apples real-tick B80 PnL.
  2.3 Block B: Alternative ML Methods (8 models incl. PLS_1/2, Huber_L2, Logistic_L2, MetaLabel, Ens5_Diverse).
  2.4 Block C: Alternative Trading Rules (B80, CONT_TANH, SL15, TB_20_10, TB_15_10, LIM_015R, SWAP_AWARE / META sizing).
  2.5 Block D: Master 100%-real-tick portfolio integration vs benchmark PORT 6 (2017-2019).
"""

from __future__ import annotations

import datetime
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from scipy.stats import spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import HuberRegressor, LogisticRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, skip_day  # noqa: E402
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_TAB_COLS,
    MACRO_EV_COLS,
    MACRO_TYPE_COLS,
    TICK_SIZE,
    _comm_per_m,
    _swap_cost_frac,
)
from goldenforest.fill import Costs, Order, rollovers, simulate  # noqa: E402
from goldenforest.seal import exploration_end_ms, is_holdout_month  # noqa: E402

DATA_START = datetime.date(2015, 1, 1)
DATA_END = datetime.date(2019, 12, 31)
EVAL_YEARS = (2017, 2018, 2019)
SEEDS = (0, 1, 2)
MAX_2019_END_MS = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _valid_days(start: datetime.date, end: datetime.date, mkt: str = "fx") -> list[datetime.date]:
    out, d = [], start
    while d <= end:
        if not skip_day(d, mkt):
            out.append(d)
        d += datetime.timedelta(days=1)
    return out


def _spearman(x: np.ndarray, y: np.ndarray, min_n: int = 20) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return math.nan
    r = float(spearmanr(x[ok], y[ok]).statistic)
    return r if np.isfinite(r) else math.nan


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


def _block_shuffle_p_emp(dv_mat: np.ndarray, weights: np.ndarray, n_shuf: int = 100, block: int = 5, seed: int = 77) -> tuple[float, float, float]:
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


def _y3m_lookup() -> tuple[np.ndarray, np.ndarray]:
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").sort("available_ms").filter(
        pl.col("available_ms") < MAX_2019_END_MS
    )
    return tr["available_ms"].to_numpy().astype(np.int64), tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)


def _get_y3m(tav: np.ndarray, ty3: np.ndarray, dec_ms: int) -> float:
    i = int(np.searchsorted(tav, dec_ms, "right")) - 1
    return float(ty3[i]) if i >= 0 else 1.0


def _load_ticks_sym_ym(sym: str, ym: str, spill_days: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if is_holdout_month(ym):
        raise PermissionError(f"holdout month {ym}")
    lim = min(exploration_end_ms(), MAX_2019_END_MS)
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
    tk = pl.concat(dfs).filter(pl.col("ts_ms") < lim).sort("ts_ms")
    if tk.height == 0:
        return None
    return (
        tk["ts_ms"].to_numpy().astype(np.int64),
        tk["bid"].to_numpy().astype(np.float64),
        tk["ask"].to_numpy().astype(np.float64),
    )


def _fold_cuts() -> list[tuple[int, int, int]]:
    tr_start = _utc_ms(2015, 1, 1)
    cuts = []
    for y in EVAL_YEARS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(y, m0, 1)
            end = _utc_ms(y + 1, 1, 1) if m0 == 10 else _utc_ms(y, m0 + 3, 1)
            cuts.append((tr_start, cut, end))
    return cuts


def _prep_xy(X_tr: np.ndarray, X_ev: np.ndarray):
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xt = np.where(np.isfinite(X_tr), X_tr, med)
    Xe = np.where(np.isfinite(X_ev), X_ev, med)
    mu = Xt.mean(axis=0)
    sd = np.where(Xt.std(axis=0) > 1e-12, Xt.std(axis=0), 1.0)
    return Xt, Xe, np.clip((Xt - mu) / sd, -5.0, 5.0), np.clip((Xe - mu) / sd, -5.0, 5.0)


def _causal_roll_ranks(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    u_days = np.unique(days)
    order = np.argsort(days, kind="stable")
    rk = np.full(len(preds), np.nan, dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(u_days)}
    buckets: list[list[int]] = [[] for _ in range(len(u_days))]
    for i in order:
        buckets[day_pos[days[i]]].append(int(i))
    for di in range(len(u_days)):
        lo = max(0, di - lookback_days)
        hist = [preds[k] for b in range(lo, di) for k in buckets[b] if np.isfinite(preds[k])]
        if len(hist) < 30:
            continue
        ha = np.asarray(hist, dtype=np.float64)
        for k in buckets[di]:
            if np.isfinite(preds[k]):
                rk[k] = float(np.mean(ha <= preds[k]))
    return rk


def _causal_roll_z(preds: np.ndarray, days: np.ndarray, lookback_days: int = 120) -> np.ndarray:
    u_days = np.unique(days)
    order = np.argsort(days, kind="stable")
    zs = np.full(len(preds), np.nan, dtype=np.float64)
    day_pos = {d: i for i, d in enumerate(u_days)}
    buckets: list[list[int]] = [[] for _ in range(len(u_days))]
    for i in order:
        buckets[day_pos[days[i]]].append(int(i))
    for di in range(len(u_days)):
        lo = max(0, di - lookback_days)
        hist = [preds[k] for b in range(lo, di) for k in buckets[b] if np.isfinite(preds[k])]
        if len(hist) < 30:
            continue
        ha = np.asarray(hist, dtype=np.float64)
        mu, sd = float(ha.mean()), float(ha.std(ddof=1))
        if sd > 1e-12:
            for k in buckets[di]:
                if np.isfinite(preds[k]):
                    zs[k] = float(np.clip((preds[k] - mu) / sd, -5.0, 5.0))
    return zs


# ---------------------------------------------------------------------------
# Substep 2.1: Precompute & cache exact real-tick path/barrier/limit labels
# ---------------------------------------------------------------------------
def build_or_load_tick_path_labels(tag: str, df_base: pl.DataFrame, exit_col: str, r_mult: float, cached_rl0_col: str, lim_deadline_ms: int, side_col: str | None = None) -> pl.DataFrame:
    cache_p = ROOT / "data" / "derived" / f"tick_path_labels_{tag}_2015_2019.parquet"
    if cache_p.exists():
        lbl = pl.read_parquet(cache_p)
        if lbl.height == df_base.height:
            print(f"  [Cache HIT] {cache_p.name} ({lbl.height} rows)", flush=True)
            return lbl

    t0 = time.time()
    print(f"  Computing real-tick path/barrier/limit labels for {tag} ({df_base.height} rows)...", flush=True)
    tav, ty3 = _y3m_lookup()
    d = df_base.with_columns(
        pl.from_epoch("dec_ms", time_unit="ms").dt.strftime("%Y-%m").alias("_ym")
    ).with_row_index("_rid")
    n = d.height

    cols_f = [
        "time_l0", "time_s0", "time_l1", "time_s1", "time_l2", "time_s2",
        "sl15_l0", "sl15_s0", "sl15_l1", "sl15_s1", "sl15_l2", "sl15_s2",
        "tb2010_l0", "tb2010_s0", "tb2010_l1", "tb2010_s1", "tb2010_l2", "tb2010_s2",
        "tb1510_l0", "tb1510_s0", "tb1510_l1", "tb1510_s1", "tb1510_l2", "tb1510_s2",
        "lim_l0", "lim_s0", "lim_l1", "lim_s1", "lim_l2", "lim_s2",
        "mae_l_R", "mae_s_R", "sw_l_R", "sw_s_R",
    ]
    arr = {c: np.full(n, np.nan, dtype=np.float64) for c in cols_f}
    lim_l_fill = np.zeros(n, dtype=np.int8)
    lim_s_fill = np.zeros(n, dtype=np.int8)
    ex_ms_check = np.full(n, -1, dtype=np.int64)
    syms_out = d["symbol"].to_numpy()
    decs_out = d["dec_ms"].to_numpy().astype(np.int64)

    for (sym, ym), grp in d.group_by(["symbol", "_ym"], maintain_order=False):
        tk = _load_ticks_sym_ym(sym, ym, spill_days=8)
        if tk is None:
            continue
        ts, bid, ask = tk
        costs = Costs(tick=TICK_SIZE[sym], commission_per_m=_comm_per_m(sym), latency_ms=1000, stop_latency_ms=1000)

        rids = grp["_rid"].to_numpy()
        dms = grp["dec_ms"].to_numpy().astype(np.int64)
        ems = grp[exit_col].to_numpy().astype(np.int64)
        s1s = grp["sigma_1d"].to_numpy().astype(np.float64)
        trigs = grp[side_col].to_numpy().astype(np.int8) if side_col else None

        for k in range(len(rids)):
            rid = int(rids[k])
            dec = int(dms[k])
            ex = int(ems[k])
            R = float(s1s[k]) * r_mult
            if not (np.isfinite(R) and R > 0 and ex > dec):
                continue
            y3m = _get_y3m(tav, ty3, dec)
            i0 = int(np.searchsorted(ts, dec, "left"))
            i1 = int(np.searchsorted(ts, ex + 600_000, "right"))
            if i1 <= i0:
                continue
            tss, bss, ass = ts[i0:i1], bid[i0:i1], ask[i0:i1]
            # Strictly causal reference mid at <= dec_ms (zero lookahead!)
            ir = int(np.searchsorted(ts, dec, "right")) - 1
            if ir < 0:
                continue
            e_ref = 0.5 * (float(bid[ir]) + float(ask[ir]))
            if not (np.isfinite(e_ref) and e_ref > 0):
                continue

            # For S2 (side_col='side_trig'), "l" = align with trigger, "s" = fade trigger
            trig = int(trigs[k]) if trigs is not None else 1

            def _sim_both(kind: str, tp_r: float | None, sl_r: float | None, lim_r: float | None):
                res_raw = {}
                for sd in (1, -1):
                    tp_px = (e_ref * (1.0 + sd * tp_r * R)) if tp_r is not None else None
                    sl_px = (e_ref * (1.0 - sd * sl_r * R)) if sl_r is not None else None
                    lim_px = (e_ref * (1.0 - sd * lim_r * R)) if lim_r is not None else None
                    dl_ms = (dec + lim_deadline_ms) if lim_r is not None else None
                    o = Order(side=sd, decision_ms=dec, exit_ms=ex, limit=lim_px, entry_deadline_ms=dl_ms, tp=tp_px, sl=sl_px)
                    fl = simulate(tss, bss, ass, o, costs)
                    if fl.filled:
                        ng = rollovers(fl.entry_ms, fl.exit_ms)
                        sw = _swap_cost_frac(sym, sd, ng, y3m, 1.0)
                        res_raw[sd] = (True, fl.net / R, (fl.net - sw) / R, (fl.net - 2.0 * sw) / R, sw / R, fl.entry_ms, fl.exit_ms, fl.entry_px)
                    else:
                        if kind == "lim":
                            res_raw[sd] = (False, 0.0, 0.0, 0.0, 0.0, -1, -1, math.nan)
                        else:
                            res_raw[sd] = (False, math.nan, math.nan, math.nan, math.nan, -1, -1, math.nan)
                # Map to (align/long, fade/short)
                a_sd, f_sd = (1, -1) if trig >= 0 else (-1, 1)
                return res_raw[a_sd], res_raw[f_sd]

            al_t, fd_t = _sim_both("time", None, None, None)
            if not (al_t[0] and fd_t[0]):
                continue
            arr["time_l0"][rid], arr["time_l1"][rid], arr["time_l2"][rid] = al_t[1], al_t[2], al_t[3]
            arr["time_s0"][rid], arr["time_s1"][rid], arr["time_s2"][rid] = fd_t[1], fd_t[2], fd_t[3]
            arr["sw_l_R"][rid], arr["sw_s_R"][rid] = al_t[4], fd_t[4]
            ex_ms_check[rid] = max(al_t[6], fd_t[6])

            # MAE inside [entry_ms, exit_ms] for time-exit (align/long & fade/short)
            for lbl_mae, info, sd_eff in (("mae_l_R", al_t, 1 if trig >= 0 else -1), ("mae_s_R", fd_t, -1 if trig >= 0 else 1)):
                j_in = int(np.searchsorted(tss, info[5], "left"))
                j_out = int(np.searchsorted(tss, info[6], "right"))
                if j_out > j_in:
                    epx = info[7]
                    if sd_eff > 0:
                        arr[lbl_mae][rid] = max(0.0, (epx - float(bss[j_in:j_out].min())) / epx / R)
                    else:
                        arr[lbl_mae][rid] = max(0.0, (float(ass[j_in:j_out].max()) - epx) / epx / R)
                else:
                    arr[lbl_mae][rid] = 0.0

            for nm, tp_r, sl_r, lim_r in (
                ("sl15", None, 1.5, None),
                ("tb2010", 2.0, 1.0, None),
                ("tb1510", 1.5, 1.0, None),
                ("lim", None, None, 0.15),
            ):
                a_r, f_r = _sim_both(nm, tp_r, sl_r, lim_r)
                arr[f"{nm}_l0"][rid], arr[f"{nm}_l1"][rid], arr[f"{nm}_l2"][rid] = a_r[1], a_r[2], a_r[3]
                arr[f"{nm}_s0"][rid], arr[f"{nm}_s1"][rid], arr[f"{nm}_s2"][rid] = f_r[1], f_r[2], f_r[3]
                if nm == "lim":
                    lim_l_fill[rid] = 1 if a_r[0] else 0
                    lim_s_fill[rid] = 1 if f_r[0] else 0

    out = pl.DataFrame({
        "symbol": syms_out,
        "dec_ms": decs_out,
        "lim_l_fill": lim_l_fill,
        "lim_s_fill": lim_s_fill,
        **arr,
    })
    # Parity check vs cached parquet
    cached = df_base[cached_rl0_col].to_numpy().astype(np.float64)
    fresh = out["time_l0"].to_numpy().astype(np.float64)
    ok = np.isfinite(cached) & np.isfinite(fresh)
    diffs = np.abs(cached[ok] - fresh[ok])
    max_d = float(diffs.max()) if len(diffs) else math.nan
    med_d = float(np.median(diffs)) if len(diffs) else math.nan
    p99_d = float(np.quantile(diffs, 0.99)) if len(diffs) else math.nan
    print(f"  [Parity {tag}] matched={ok.sum()}/{len(cached)} | med|diff|={med_d:.2e} p99={p99_d:.2e} max={max_d:.2e} R | lim_fill={100*lim_l_fill[ok].mean():.1f}%/{100*lim_s_fill[ok].mean():.1f}% | {time.time()-t0:.1f}s", flush=True)
    out.write_parquet(cache_p)
    return out


# ---------------------------------------------------------------------------
# Generic Evaluator for Predictions & Trading Rules
# ---------------------------------------------------------------------------
def _eval_pred_rule(
    p: np.ndarray,
    df: pl.DataFrame,
    ev_idx: np.ndarray,
    days_3y: list[str],
    rule: str = "R0_B80_TIME",
    p_meta: np.ndarray | None = None,
    sw_adj_k: float = 0.0,
) -> tuple[dict, dict[str, np.ndarray]]:
    ev_s = df["symbol"].to_numpy()[ev_idx]
    ev_d = df["ny_date"].cast(pl.String).to_numpy()[ev_idx]
    ev_yr = df["year"].to_numpy().astype(np.int32)[ev_idx]
    ev_dm = df["dec_ms"].to_numpy().astype(np.int64)[ev_idx]
    ev_em = df["_exit_ms"].to_numpy().astype(np.int64)[ev_idx]
    ev_wknd = df["_wknd"].to_numpy().astype(np.int8)[ev_idx]
    y_true = 0.5 * (df["time_l0"].to_numpy()[ev_idx] - df["time_s0"].to_numpy()[ev_idx])

    pref_map = {
        "R0_B80_TIME": "time",
        "R1_CONT_TANH": "time",
        "R2_SL15": "sl15",
        "R3_TB_20_10": "tb2010",
        "R3b_TB_15_10": "tb1510",
        "R4_LIM_015R": "lim",
        "R5a_NO_WKND": "time",
        "R5b_SWAP_ADJ": "time",
        "R5_META_55": "time",
        "R5_META_CONT": "time",
    }
    pr = pref_map[rule]
    sw_l = df["sw_l_R"].to_numpy()[ev_idx]
    sw_s = df["sw_s_R"].to_numpy()[ev_idx]
    lim_lf = df["lim_l_fill"].to_numpy()[ev_idx]
    lim_sf = df["lim_s_fill"].to_numpy()[ev_idx]

    # Precompute causal rolling rank / z-score
    p_eff = p.copy()
    if rule == "R5b_SWAP_ADJ":
        # Subtract directional swap drag difference causally (0x-agnostic check)
        p_eff = p_eff - sw_adj_k * (np.nan_to_num(sw_l, 0.0) - np.nan_to_num(sw_s, 0.0))
    rk = _causal_roll_ranks(p_eff, ev_d, 120)
    rz = _causal_roll_z(p_eff, ev_d, 120)

    dvs: dict[str, np.ndarray] = {}
    shs, ps, n_tr, n_fill = {}, {}, 0, 0
    for tag, sfx in (("0x", "0"), ("1x", "1"), ("2x", "2")):
        rl = df[f"{pr}_l{sfx}"].to_numpy().astype(np.float64)[ev_idx]
        rs = df[f"{pr}_s{sfx}"].to_numpy().astype(np.float64)[ev_idx]
        busy: dict[str, int] = {}
        td, tr, ws = [], [], []
        fills_cnt, tries_cnt = 0, 0
        for i in range(len(ev_dm)):
            s = str(ev_s[i])
            if ev_dm[i] < busy.get(s, -1) or ev_em[i] <= ev_dm[i]:
                continue
            if rule == "R5a_NO_WKND" and ev_wknd[i] == 1:
                continue

            wt, side_sel = 0.0, 0
            if rule in ("R0_B80_TIME", "R2_SL15", "R3_TB_20_10", "R3b_TB_15_10", "R4_LIM_015R", "R5a_NO_WKND", "R5b_SWAP_ADJ"):
                if not np.isfinite(rk[i]):
                    continue
                if rk[i] >= 0.80:
                    side_sel, wt = 1, 1.0
                elif rk[i] <= 0.20:
                    side_sel, wt = -1, 1.0
            elif rule == "R1_CONT_TANH":
                if not np.isfinite(rz[i]) or abs(rz[i]) < 0.5:
                    continue
                side_sel = 1 if rz[i] > 0 else -1
                wt = math.tanh((abs(rz[i]) - 0.5) / 1.5)
            elif rule == "R5_META_55":
                if not np.isfinite(p[i]) or p_meta is None or not np.isfinite(p_meta[i]) or p_meta[i] < 0.55:
                    continue
                side_sel, wt = (1 if p[i] > 0 else -1), 1.0
            elif rule == "R5_META_CONT":
                if not np.isfinite(p[i]) or p_meta is None or not np.isfinite(p_meta[i]) or p_meta[i] <= 0.50:
                    continue
                side_sel, wt = (1 if p[i] > 0 else -1), min(1.0, 2.0 * (float(p_meta[i]) - 0.50))

            if side_sel == 0:
                continue
            ret = rl[i] if side_sel > 0 else rs[i]
            if not np.isfinite(ret):
                continue
            tries_cnt += 1
            if rule == "R4_LIM_015R":
                is_f = (lim_lf[i] == 1) if side_sel > 0 else (lim_sf[i] == 1)
                if is_f:
                    fills_cnt += 1
                    busy[s] = int(ev_em[i])
            else:
                fills_cnt += 1
                busy[s] = int(ev_em[i])
            td.append(str(ev_d[i])); tr.append(float(ret * wt)); ws.append(float(wt))

        tra = np.asarray(tr, dtype=np.float64)
        wsa = np.asarray(ws, dtype=np.float64)
        if rule in ("R1_CONT_TANH", "R5_META_CONT") and len(wsa) > 0 and wsa.mean() > 0:
            tra = tra / float(wsa.mean())
        dv = _daily_series(days_3y, np.asarray(td), tra)
        dvs[tag] = dv
        shs[tag] = _sharpe(dv)
        ps[tag] = _p_sign_perm(dv, 1000, 123)
        if tag == "0x":
            n_tr = tries_cnt
            n_fill = fills_cnt

    ic = _spearman(p, y_true, 20)
    yic = [_spearman(p[ev_yr == y], y_true[ev_yr == y], 15) for y in EVAL_YEARS]
    yr3 = [_sharpe(dvs["0x"][[k for k, ds in enumerate(days_3y) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
    nt3 = _no_top3(dvs["0x"])
    fill_pct = 100.0 * n_fill / max(n_tr, 1)
    stat = {
        "ic": ic, "yic": yic, "n": n_tr, "fill_pct": fill_pct,
        "sh0": shs["0x"], "sh1": shs["1x"], "sh2": shs["2x"],
        "p0": ps["0x"], "p1": ps["1x"], "noT3": nt3, "yr3": yr3,
    }
    return stat, dvs


def _fmt_stat(name: str, st: dict, gap: float = math.nan, show_fill: bool = False) -> str:
    gstr = f"gap={gap:+.2f}" if np.isfinite(gap) else "        "
    fstr = f" f={st['fill_pct']:4.0f}%" if show_fill else ""
    return (
        f"  {name:34s} | IC={st['ic']:+.4f} [{st['yic'][0]:+.2f},{st['yic'][1]:+.2f},{st['yic'][2]:+.2f}] {gstr} | "
        f"n={st['n']:3d}{fstr} sh={st['sh0']:+.2f}/{st['sh1']:+.2f}/{st['sh2']:+.2f} p={st['p0']:.3f}/{st['p1']:.3f} "
        f"nT3={st['noT3']:+.2f} yr=[{st['yr3'][0]:+.2f},{st['yr3'][1]:+.2f},{st['yr3'][2]:+.2f}]"
    )


# ---------------------------------------------------------------------------
# Model & Label Factories
# ---------------------------------------------------------------------------
def _fit_pred_reg(mn: str, Xt, Xe, Xtz, Xez, y_tr, w_tr, seed: int):
    if mn == "RankIC":
        ics = np.array([_spearman(Xtz[:, j], y_tr, 25) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        dn = float(np.sum(np.abs(ics)))
        return ((Xtz @ ics) / dn, (Xez @ ics) / dn) if dn > 1e-12 else (np.zeros(len(Xt)), np.zeros(len(Xe)))
    if mn == "Ridge_1e4":
        ws = np.sqrt(w_tr)
        Xw, yw = Xtz * ws[:, None], y_tr * ws
        alpha = 1e4 if len(y_tr) > 2000 else 1e3
        beta = np.linalg.solve(Xw.T @ Xw + alpha * np.eye(Xtz.shape[1]), Xw.T @ yw)
        return Xtz @ beta, Xez @ beta
    if mn == "MLP_RG":
        qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=seed)
        Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
        Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
        m = MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
            n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=seed,
        )
        m.fit(Xq_tr, y_tr)
        return m.predict(Xq_tr), m.predict(Xq_ev)
    if mn == "PLS_1":
        m = PLSRegression(n_components=1, scale=False)
        m.fit(Xtz, y_tr)
        return m.predict(Xtz).ravel(), m.predict(Xez).ravel()
    if mn == "PLS_2":
        m = PLSRegression(n_components=2, scale=False)
        m.fit(Xtz, y_tr)
        return m.predict(Xtz).ravel(), m.predict(Xez).ravel()
    if mn == "Huber_L2":
        m = HuberRegressor(epsilon=1.35, alpha=100.0, max_iter=500)
        m.fit(Xtz, y_tr)
        return m.predict(Xtz), m.predict(Xez)
    raise ValueError(mn)


def _fit_pred_dual_cls(Xt, Xe, Xtz, Xez, rl1_tr, rs1_tr, w_tr, use_mlp: bool = False, seed: int = 0):
    y_l = (rl1_tr > 0.0).astype(int)
    y_s = (rs1_tr > 0.0).astype(int)
    if use_mlp:
        qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=seed)
        Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
        Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
        ml = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True, n_iter_no_change=8, max_iter=100, random_state=seed).fit(Xq_tr, y_l.astype(float))
        ms = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True, n_iter_no_change=8, max_iter=100, random_state=seed + 17).fit(Xq_tr, y_s.astype(float))
        return ml.predict(Xq_tr) - ms.predict(Xq_tr), ml.predict(Xq_ev) - ms.predict(Xq_ev)
    cl = LogisticRegression(C=0.05, max_iter=500).fit(Xtz, y_l, sample_weight=w_tr)
    cs = LogisticRegression(C=0.05, max_iter=500).fit(Xtz, y_s, sample_weight=w_tr)
    pt = cl.predict_proba(Xtz)[:, 1] - cs.predict_proba(Xtz)[:, 1]
    pe = cl.predict_proba(Xez)[:, 1] - cs.predict_proba(Xez)[:, 1]
    return pt, pe


def _fit_pred_metalabel(Xtz, Xez, y_raw_tr, rl1_tr, rs1_tr, dms_tr, ems_tr, cut_ms):
    """Strictly causal 2-stage Lopez de Prado meta-labeling inside tr_m (chronological 3-block OOF for Stage 1)."""
    order = np.argsort(dms_tr)
    n = len(y_raw_tr)
    s1_oof = np.full(n, np.nan)
    # 3 chronological splits inside tr_m: block 1 uses block 0, block 2 uses blocks 0+1
    b1, b2 = n // 3, (2 * n) // 3
    for lo_e, hi_e in ((b1, b2), (b2, n)):
        tr_pos = order[:lo_e]
        ev_pos = order[lo_e:hi_e]
        t_cut = dms_tr[ev_pos[0]]
        tr_pos = tr_pos[ems_tr[tr_pos] < t_cut]
        if len(tr_pos) < 40:
            continue
        ics = np.array([_spearman(Xtz[tr_pos, j], y_raw_tr[tr_pos], 20) for j in range(Xtz.shape[1])])
        ics = np.where(np.isfinite(ics), ics, 0.0)
        dn = float(np.sum(np.abs(ics)))
        if dn > 1e-12:
            s1_oof[ev_pos] = (Xtz[ev_pos] @ ics) / dn

    # Full Stage-1 RankIC for eval set
    ics_full = np.array([_spearman(Xtz[:, j], y_raw_tr, 25) for j in range(Xtz.shape[1])])
    ics_full = np.where(np.isfinite(ics_full), ics_full, 0.0)
    dn_f = float(np.sum(np.abs(ics_full)))
    s1_ev = (Xez @ ics_full) / dn_f if dn_f > 1e-12 else np.zeros(len(Xez))

    ok = np.isfinite(s1_oof) & (s1_oof != 0.0) & np.isfinite(rl1_tr) & np.isfinite(rs1_tr)
    if ok.sum() < 40:
        return s1_oof, s1_ev, np.full(len(s1_ev), 0.5)
    prim_ret = np.where(s1_oof[ok] > 0, rl1_tr[ok], rs1_tr[ok])
    y_meta = (prim_ret > 0.0).astype(int)
    Xm_tr = np.column_stack([Xtz[ok], np.abs(s1_oof[ok])])
    Xm_ev = np.column_stack([Xez, np.abs(s1_ev)])
    if len(np.unique(y_meta)) < 2:
        p_meta_ev = np.full(len(s1_ev), float(y_meta.mean()))
    else:
        clf = LogisticRegression(C=0.1, max_iter=500).fit(Xm_tr, y_meta)
        p_meta_ev = clf.predict_proba(Xm_ev)[:, 1]
    score_tr = np.where(ok, np.sign(s1_oof) * np.maximum(0.0, 0.0), np.nan)
    score_ev = np.sign(s1_ev) * np.maximum(0.0, p_meta_ev - 0.5)
    return np.nan_to_num(s1_oof, 0.0), s1_ev, score_ev, p_meta_ev


def _build_labels(df: pl.DataFrame) -> dict[str, np.ndarray]:
    rl0 = df["time_l0"].to_numpy().astype(np.float64)
    rs0 = df["time_s0"].to_numpy().astype(np.float64)
    rl1 = df["time_l1"].to_numpy().astype(np.float64)
    rs1 = df["time_s1"].to_numpy().astype(np.float64)
    tbl = df["tb1510_l0"].to_numpy().astype(np.float64)
    tbs = df["tb1510_s0"].to_numpy().astype(np.float64)
    mael = np.nan_to_num(df["mae_l_R"].to_numpy().astype(np.float64), nan=0.0)
    maes = np.nan_to_num(df["mae_s_R"].to_numpy().astype(np.float64), nan=0.0)
    return {
        "Y_RAW": 0.5 * (rl0 - rs0),
        "Y_TRIPLE_BARRIER": 0.5 * (tbl - tbs),
        "Y_PATH_SHARPE": 0.5 * (rl0 / np.sqrt(0.5 + mael ** 2) - rs0 / np.sqrt(0.5 + maes ** 2)),
        "Y_NET_TERNARY": np.where(rl1 > 0.25, 1.0, np.where(rs1 > 0.25, -1.0, 0.0)),
    }


def _eval_port(pname: str, keys: list[str], dv_all: dict[str, dict[str, np.ndarray]], days_3y: list[str]) -> None:
    print(f"\n{'='*118}\n{pname}: {keys}\n{'='*118}", flush=True)
    m0 = np.column_stack([dv_all[k]["0x"] for k in keys])
    corr = np.corrcoef(m0.T)
    print("  [Corr matrix 2017-2019, swap=0x]", flush=True)
    print("  " + " " * 32 + " ".join(f"{k[:8]:>8s}" for k in keys), flush=True)
    for i, k in enumerate(keys):
        print(f"  {k:32s} " + " ".join(f"{corr[i, j]:+8.2f}" for j in range(len(keys))), flush=True)

    for wmode in ("EW", "InvVol120d"):
        for tag in ("0x", "1x", "2x"):
            mt = np.column_stack([dv_all[k][tag] for k in keys])
            T, K = mt.shape
            if wmode == "EW":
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
            sh, nt3, pm = _sharpe(p), _no_top3(p), _p_sign_perm(p, 1000, 123)
            yr = [_sharpe(p[[k for k, ds in enumerate(days_3y) if ds.startswith(f"{y}-")]]) for y in EVAL_YEARS]
            p_emp, n_mu, n_max = _block_shuffle_p_emp(mt, np.ones(K) / K, 100, 5, 77)
            print(
                f"  {wmode:10s} swap={tag} | sh={sh:+.2f} | noTop3={nt3:+.2f} | yr=[{yr[0]:+.2f},{yr[1]:+.2f},{yr[2]:+.2f}] | "
                f"p_sign={pm:.3f} | blkShuf100: p_emp={p_emp:.4f} null={n_mu:+.2f} max={n_max:+.2f}",
                flush=True,
            )


def _run_sleeve_experiments(tag: str, df_raw: pl.DataFrame, feat_cols: list[str], exit_col: str, r_mult: float, cached_rl0_col: str, lim_deadline_ms: int, days_3y: list[str], side_col: str | None = None) -> tuple[list[dict], dict[str, dict[str, np.ndarray]]]:
    print(f"\n{'#'*125}\n# SLEEVE: {tag} (rows={df_raw.height}, feats={len(feat_cols)})\n{'#'*125}", flush=True)
    df_sorted = df_raw.sort("dec_ms", "symbol")
    lbl = build_or_load_tick_path_labels(tag, df_sorted, exit_col, r_mult, cached_rl0_col, lim_deadline_ms, side_col=side_col)
    df = pl.concat([
        df_sorted,
        lbl.drop(["symbol", "dec_ms"]),
    ], how="horizontal").with_columns(
        pl.col(exit_col).alias("_exit_ms"),
        pl.col(f"crosses_wknd_{'H2d' if tag=='S1' else 'H1d'}").alias("_wknd"),
    ).filter(pl.col("time_l0").is_finite() & pl.col("time_s0").is_finite())

    X_all = df.select(feat_cols).to_numpy().astype(np.float64)
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df["_exit_ms"].to_numpy().astype(np.int64)
    dys = df["ny_date"].cast(pl.String).to_numpy()
    yrs = df["year"].to_numpy().astype(np.int32)
    rl1 = df["time_l1"].to_numpy().astype(np.float64)
    rs1 = df["time_s1"].to_numpy().astype(np.float64)
    y_map = _build_labels(df)
    y_eval_true = y_map["Y_RAW"]

    ev_mask = np.isin(yrs, EVAL_YEARS)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(df), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    n_ev = len(ev_idx)
    cuts = _fold_cuts()

    csv_rows: list[dict] = []
    dv_store: dict[str, dict[str, np.ndarray]] = {}

    # ---------------- BLOCK A: ALTERNATIVE LABELS ----------------
    print(f"\n--- [{tag}] BLOCK A: ALTERNATIVE LABELS (apples-to-apples real-tick B80 time-exit PnL) ---", flush=True)
    for l_name in ("Y_RAW", "Y_WINSOR_GAUSS", "Y_NET_BINARY", "Y_NET_TERNARY", "Y_TRIPLE_BARRIER", "Y_PATH_SHARPE"):
        for mn in ("RankIC", "Ridge_1e4", "MLP_RG"):
            if l_name == "Y_NET_BINARY" and mn == "RankIC":
                continue
            preds = np.full(n_ev, np.nan)
            gaps = []
            for tr_s, cut, end in cuts:
                tr_m = (dms >= tr_s) & (ems > 0) & (ems < cut) & np.isfinite(y_eval_true)
                ev_m = (dms >= cut) & (dms < end) & ev_mask
                if tr_m.sum() < 40 or ev_m.sum() == 0:
                    continue
                Xt, Xe, Xtz, Xez = _prep_xy(X_all[tr_m], X_all[ev_m])
                _, inv, cnts = np.unique(dys[tr_m], return_inverse=True, return_counts=True)
                w_tr = 1.0 / cnts[inv].astype(np.float64)
                ep = ev_pos[ev_m]
                if l_name == "Y_NET_BINARY":
                    if mn == "Ridge_1e4":
                        ta, ea = _fit_pred_dual_cls(Xt, Xe, Xtz, Xez, rl1[tr_m], rs1[tr_m], w_tr, use_mlp=False)
                    else:
                        ta, ea = np.zeros(tr_m.sum()), np.zeros(ev_m.sum())
                        for sd in SEEDS:
                            t1, e1 = _fit_pred_dual_cls(Xt, Xe, Xtz, Xez, rl1[tr_m], rs1[tr_m], w_tr, use_mlp=True, seed=sd)
                            ta += t1; ea += e1
                        ta /= len(SEEDS); ea /= len(SEEDS)
                else:
                    if l_name == "Y_WINSOR_GAUSS":
                        yc = np.clip(y_eval_true[tr_m], -2.5, 2.5)
                        qyt = QuantileTransformer(n_quantiles=min(200, max(10, len(yc))), output_distribution="normal", random_state=0)
                        y_tr = np.clip(qyt.fit_transform(yc[:, None]).ravel(), -4.0, 4.0)
                    else:
                        y_tr = np.nan_to_num(y_map[l_name][tr_m], nan=0.0)
                    ms = (0,) if mn in ("RankIC", "Ridge_1e4") else SEEDS
                    ta, ea = np.zeros(tr_m.sum()), np.zeros(ev_m.sum())
                    for sd in ms:
                        t1, e1 = _fit_pred_reg(mn, Xt, Xe, Xtz, Xez, y_tr, w_tr, sd)
                        ta += t1; ea += e1
                    ta /= len(ms); ea /= len(ms)
                preds[ep] = ea
                it, ie = _spearman(ta, y_eval_true[tr_m], 20), _spearman(ea, y_eval_true[ev_m], 20)
                if np.isfinite(it) and np.isfinite(ie):
                    gaps.append(it - ie)
            gap = float(np.nanmean(gaps)) if gaps else math.nan
            st, dvs = _eval_pred_rule(preds, df, ev_idx, days_3y, "R0_B80_TIME")
            nm = f"{l_name}|{mn}"
            print(_fmt_stat(nm, st, gap), flush=True)
            csv_rows.append({"sleeve": tag, "block": "A_LABEL", "name": nm, **{k: st[k] for k in ("ic", "n", "sh0", "sh1", "sh2", "p0", "p1", "noT3")}, "gap": gap})

    # ---------------- BLOCK B: ALTERNATIVE ML METHODS ----------------
    print(f"\n--- [{tag}] BLOCK B: ALTERNATIVE ML METHODS (7 paradigms + Ens5_Diverse) ---", flush=True)
    ml_preds: dict[str, np.ndarray] = {}
    ml_meta_p: dict[str, np.ndarray] = {}
    ml_gaps: dict[str, list[float]] = {}
    for mn in ("RankIC", "MLP_RG", "PLS_1", "PLS_2", "Huber_L2", "Logistic_L2", "MetaLabel_RankIC_Logit"):
        ml_preds[mn] = np.full(n_ev, np.nan)
        ml_gaps[mn] = []
    ml_meta_p["MetaLabel_RankIC_Logit"] = np.full(n_ev, np.nan)
    s1_for_meta = np.full(n_ev, np.nan)

    for tr_s, cut, end in cuts:
        tr_m = (dms >= tr_s) & (ems > 0) & (ems < cut) & np.isfinite(y_eval_true)
        ev_m = (dms >= cut) & (dms < end) & ev_mask
        if tr_m.sum() < 40 or ev_m.sum() == 0:
            continue
        Xt, Xe, Xtz, Xez = _prep_xy(X_all[tr_m], X_all[ev_m])
        y_tr = y_eval_true[tr_m]
        _, inv, cnts = np.unique(dys[tr_m], return_inverse=True, return_counts=True)
        w_tr = 1.0 / cnts[inv].astype(np.float64)
        ep = ev_pos[ev_m]

        for mn in ("RankIC", "MLP_RG", "PLS_1", "PLS_2", "Huber_L2"):
            ms = SEEDS if mn == "MLP_RG" else (0,)
            ta, ea = np.zeros(tr_m.sum()), np.zeros(ev_m.sum())
            for sd in ms:
                t1, e1 = _fit_pred_reg(mn, Xt, Xe, Xtz, Xez, y_tr, w_tr, sd)
                ta += t1; ea += e1
            ta /= len(ms); ea /= len(ms)
            ml_preds[mn][ep] = ea
            it, ie = _spearman(ta, y_tr, 20), _spearman(ea, y_eval_true[ev_m], 20)
            if np.isfinite(it) and np.isfinite(ie):
                ml_gaps[mn].append(it - ie)

        tl, el = _fit_pred_dual_cls(Xt, Xe, Xtz, Xez, rl1[tr_m], rs1[tr_m], w_tr, use_mlp=False)
        ml_preds["Logistic_L2"][ep] = el
        it, ie = _spearman(tl, y_tr, 20), _spearman(el, y_eval_true[ev_m], 20)
        if np.isfinite(it) and np.isfinite(ie):
            ml_gaps["Logistic_L2"].append(it - ie)

        res_meta = _fit_pred_metalabel(Xtz, Xez, y_tr, rl1[tr_m], rs1[tr_m], dms[tr_m], ems[tr_m], cut)
        s1_oof, s1_ev, sc_ev, pm_ev = res_meta
        s1_for_meta[ep] = s1_ev
        ml_preds["MetaLabel_RankIC_Logit"][ep] = sc_ev
        ml_meta_p["MetaLabel_RankIC_Logit"][ep] = pm_ev

    # Ens5_Diverse: strictly equal-weighted average of causal z-scored predictions (0 learned weights)
    ens_members = ("RankIC", "PLS_2", "Huber_L2", "Logistic_L2", "MLP_RG")
    ev_d = dys[ev_idx]
    z_stack = np.column_stack([_causal_roll_z(ml_preds[m], ev_d, 120) for m in ens_members])
    ml_preds["Ens5_Diverse"] = np.nanmean(z_stack, axis=1)
    ml_gaps["Ens5_Diverse"] = []

    for mn in ("RankIC", "MLP_RG", "PLS_1", "PLS_2", "Huber_L2", "Logistic_L2", "MetaLabel_RankIC_Logit", "Ens5_Diverse"):
        gap = float(np.nanmean(ml_gaps[mn])) if ml_gaps[mn] else math.nan
        st, dvs = _eval_pred_rule(ml_preds[mn], df, ev_idx, days_3y, "R0_B80_TIME")
        print(_fmt_stat(mn, st, gap), flush=True)
        csv_rows.append({"sleeve": tag, "block": "B_ML", "name": mn, **{k: st[k] for k in ("ic", "n", "sh0", "sh1", "sh2", "p0", "p1", "noT3")}, "gap": gap})
        dv_store[f"{tag}|{mn}|R0"] = dvs

    # ---------------- BLOCK C: ALTERNATIVE TRADING RULES ----------------
    print(f"\n--- [{tag}] BLOCK C: ALTERNATIVE TRADING RULES (exact real-tick fill.py) ---", flush=True)
    rule_models = ("RankIC", "MLP_RG", "Ens5_Diverse")
    base_rules = ("R0_B80_TIME", "R1_CONT_TANH", "R2_SL15", "R3_TB_20_10", "R3b_TB_15_10", "R4_LIM_015R")
    extra_rules = ("R5a_NO_WKND", "R5b_SWAP_ADJ") if tag == "S1" else ()
    for mn in rule_models:
        for rl in (*base_rules, *extra_rules):
            st, dvs = _eval_pred_rule(ml_preds[mn], df, ev_idx, days_3y, rl, sw_adj_k=0.5)
            print(_fmt_stat(f"{mn}|{rl}", st, show_fill=(rl == "R4_LIM_015R")), flush=True)
            csv_rows.append({"sleeve": tag, "block": "C_RULE", "name": f"{mn}|{rl}", **{k: st[k] for k in ("ic", "n", "sh0", "sh1", "sh2", "p0", "p1", "noT3")}, "fill_pct": st["fill_pct"]})
            dv_store[f"{tag}|{mn}|{rl}"] = dvs

    if tag == "S2":
        for rl in ("R5_META_55", "R5_META_CONT"):
            st, dvs = _eval_pred_rule(s1_for_meta, df, ev_idx, days_3y, rl, p_meta=ml_meta_p["MetaLabel_RankIC_Logit"])
            print(_fmt_stat(f"MetaLabel|{rl}", st), flush=True)
            csv_rows.append({"sleeve": tag, "block": "C_RULE", "name": f"MetaLabel|{rl}", **{k: st[k] for k in ("ic", "n", "sh0", "sh1", "sh2", "p0", "p1", "noT3")}})
            dv_store[f"{tag}|MetaLabel|{rl}"] = dvs

    return csv_rows, dv_store


def _rebuild_n4_post_gotobi(days_3y: list[str]) -> dict[str, np.ndarray]:
    """Reproduce exact 2017-2019 USDJPY tick POST-Gotobi 0-swap daily series (`assert n_nights == 0`)."""
    dp_fx10 = pl.read_parquet(ROOT / "data" / "derived" / "port_daily_FX_G10_2015_2019.parquet")
    sub = dp_fx10.filter(pl.col("symbol") == "USDJPY").sort("dec_ms")
    dms_u = sub["dec_ms"].to_numpy().astype(np.int64)
    s1s_u = sub["sigma_1d"].to_numpy().astype(np.float64)
    from zoneinfo import ZoneInfo
    TOKYO = ZoneInfo("Asia/Tokyo")
    costs = Costs(tick=TICK_SIZE["USDJPY"], commission_per_m=_comm_per_m("USDJPY"), latency_ms=1000, stop_latency_ms=1000)
    td, tr = [], []
    for y in EVAL_YEARS:
        for m in range(1, 13):
            ym = f"{y}-{m:02d}"
            tk = _load_ticks_sym_ym("USDJPY", ym, spill_days=2)
            if tk is None:
                continue
            ts, bid, ask = tk
            d = datetime.date(y, m, 1)
            while d.month == m:
                is_g = False
                if d.weekday() < 5:
                    if d.day in (5, 10, 15, 20, 25, 30):
                        is_g = True
                    elif d.weekday() == 4:
                        for off in (1, 2):
                            if (d + datetime.timedelta(days=off)).day in (5, 10, 15, 20, 25, 30):
                                is_g = True
                if is_g and not skip_day(d, "fx") and not is_bad_day("USDJPY", d):
                    dec = int(datetime.datetime(d.year, d.month, d.day, 9, 55, tzinfo=TOKYO).timestamp() * 1000)
                    ex = int(datetime.datetime(d.year, d.month, d.day, 15, 0, tzinfo=TOKYO).timestamp() * 1000)
                    j = int(np.searchsorted(dms_u, dec, "left")) - 1
                    if j >= 0 and np.isfinite(s1s_u[j]) and s1s_u[j] > 0:
                        i0 = int(np.searchsorted(ts, dec, "left"))
                        i1 = int(np.searchsorted(ts, ex + 600_000, "right"))
                        fs = simulate(ts[i0:i1], bid[i0:i1], ask[i0:i1], Order(side=-1, decision_ms=dec, exit_ms=ex), costs)
                        if fs.filled:
                            assert rollovers(fs.entry_ms, fs.exit_ms) == 0
                            td.append(d.isoformat())
                            tr.append(fs.net / (float(s1s_u[j]) * math.sqrt(5.0 / 24.0)))
                d += datetime.timedelta(days=1)
    dv = _daily_series(days_3y, np.asarray(td), np.asarray(tr))
    print(f"  [Rebuilt N4_POST_GOTOBI_S] n={len(tr)} sh3={_sharpe(dv):+.2f} p3={_p_sign_perm(dv):.3f}", flush=True)
    return {"0x": dv, "1x": dv, "2x": dv}


def main() -> None:
    t0 = time.time()
    print("=== STEP 2: LABELS x ML METHODS x TRADING RULES (2015-2019, 100% EXACT REAL TICKS) ===", flush=True)
    d_dir = ROOT / "data" / "derived"
    days_3y = [d.isoformat() for d in _valid_days(DATA_START, DATA_END, "fx") if d.year >= 2017]

    fx = pl.read_parquet(d_dir / "daily_panel_FX_2015_2019.parquet").filter(pl.col("no_data_H2d") == 0)
    mac = pl.read_parquet(d_dir / "macro_multiday_US_IDX_2015_2019.parquet").filter(pl.col("no_data_H1d") == 0)
    for col in MACRO_TYPE_COLS:
        if col not in mac.columns:
            mac = mac.with_columns((pl.col("event") == col[len("ev_is_"):]).cast(pl.Float64).alias(col))

    r_s1, dv_s1 = _run_sleeve_experiments(
        "S1", fx, DAILY_TAB_COLS, "exit_ms_H2d", math.sqrt(2.0), "r_long_noswap_H2d", 180_000, days_3y, side_col=None
    )
    r_s2, dv_s2 = _run_sleeve_experiments(
        "S2", mac, [*DAILY_TAB_COLS, *MACRO_EV_COLS, *MACRO_TYPE_COLS], "exit_ms_H1d", 1.0, "r_al_noswap_H1d", 1_800_000, days_3y, side_col="side_trig"
    )

    # ---------------- BLOCK D: MASTER PORTFOLIO INTEGRATION ----------------
    print(f"\n{'#'*125}\n# BLOCK D: MASTER 100%-REAL-TICK PORTFOLIO INTEGRATION (2017-2019)\n{'#'*125}", flush=True)
    dv_all: dict[str, dict[str, np.ndarray]] = {}
    dv_all.update(dv_s1)
    dv_all.update(dv_s2)
    dv_all["N4_POST_GOTOBI_S"] = _rebuild_n4_post_gotobi(days_3y)

    # Benchmark PORT 6
    _eval_port("PORT_BENCH_6 (S1 MLP_RG R0 + S2 RankIC R0 + N4_POST)", ["S1|MLP_RG|R0", "S2|RankIC|R0", "N4_POST_GOTOBI_S"], dv_all, days_3y)

    # Clean low-complexity comparisons (NOT cherry-picking single seed/hp!)
    _eval_port("PORT_ENS5_R0 (S1 Ens5 R0 + S2 Ens5 R0 + N4_POST)", ["S1|Ens5_Diverse|R0", "S2|Ens5_Diverse|R0", "N4_POST_GOTOBI_S"], dv_all, days_3y)
    _eval_port("PORT_ENS5_TANH (S1 Ens5 R1_TANH + S2 Ens5 R1_TANH + N4_POST)", ["S1|Ens5_Diverse|R1_CONT_TANH", "S2|Ens5_Diverse|R1_CONT_TANH", "N4_POST_GOTOBI_S"], dv_all, days_3y)
    _eval_port("PORT_BENCH6_TANH (S1 MLP_RG R1_TANH + S2 RankIC R1_TANH + N4_POST)", ["S1|MLP_RG|R1_CONT_TANH", "S2|RankIC|R1_CONT_TANH", "N4_POST_GOTOBI_S"], dv_all, days_3y)
    _eval_port("PORT_BENCH6_TB1510 (S1 MLP_RG TB1510 + S2 RankIC TB1510 + N4_POST)", ["S1|MLP_RG|R3b_TB_15_10", "S2|RankIC|R3b_TB_15_10", "N4_POST_GOTOBI_S"], dv_all, days_3y)
    _eval_port("PORT_BENCH6_SL15 (S1 MLP_RG SL15 + S2 RankIC SL15 + N4_POST)", ["S1|MLP_RG|R2_SL15", "S2|RankIC|R2_SL15", "N4_POST_GOTOBI_S"], dv_all, days_3y)

    # Check if any Step 1 zero-swap sleeve genuinely passed (5y p<0.05, >=4/5+, mean_bps>0, corr<0.15)
    s1_csv = d_dir / "explore_zeroswap_tick_sleeves_2015_2019.csv"
    s1_npz = d_dir / "zeroswap_tick_sleeves_2015_2019.npz"
    if s1_csv.exists() and s1_npz.exists():
        df_z = pd.read_csv(s1_csv)
        npz = np.load(s1_npz, allow_pickle=True)
        passers = df_z[
            df_z["p5"].notna() & (df_z["p5"] < 0.05) & (df_z["pos_yr5"] >= 4) & (df_z["mean_bps_5y"] > 0)
        ]
        if len(passers) > 0:
            print(f"\n  [Step 1 Passers Found: {len(passers)}]", flush=True)
            print(passers[["sleeve", "n_5y", "mean_bps_5y", "sh5", "p5", "pos_yr5", "sh3"]].to_string(index=False), flush=True)
            added = []
            ref_m = np.column_stack([dv_all["S1|MLP_RG|R0"]["0x"], dv_all["S2|RankIC|R0"]["0x"], dv_all["N4_POST_GOTOBI_S"]["0x"]])
            for _, rw in passers.iterrows():
                k = str(rw["sleeve"])
                kk = k.replace("|", "__")
                if kk not in npz:
                    continue
                dv_new = npz[kk]
                if len(dv_new) != len(days_3y) or dv_new.std() <= 1e-12:
                    continue
                max_c = max(abs(float(np.corrcoef(dv_new, ref_m[:, j])[0, 1])) for j in range(3))
                print(f"    -> {k}: max|corr| vs PORT 6 = {max_c:.3f}", flush=True)
                if max_c < 0.15:
                    dv_all[k] = {"0x": dv_new, "1x": dv_new, "2x": dv_new}
                    added.append(k)
            if added:
                _eval_port(f"PORT_BENCH6_PLUS_NEW ({len(added)} Step1 passers)", ["S1|MLP_RG|R0", "S2|RankIC|R0", "N4_POST_GOTOBI_S", *added], dv_all, days_3y)
        else:
            print("\n  [Step 1 Passers]: NONE met (5y p<0.05 & >=4/5+ & mean_bps>0).", flush=True)

    out_csv = d_dir / "explore_rules_labels_ml_2015_2019.csv"
    pd.DataFrame([*r_s1, *r_s2]).to_csv(out_csv, index=False)
    print(f"\nSaved {len(r_s1) + len(r_s2)} rows -> {out_csv.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
