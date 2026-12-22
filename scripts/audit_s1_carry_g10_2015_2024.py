#!/usr/bin/env python3
"""
Step 1 (Pillar 1): Forensic Deconstruction of S1_FX_H2d | R5b_SWAP_ADJ + Expansion to All 7 FX Majors & 10 G10 FX
Strictly separated Dev (2017-2019) vs OOS (2020-2024).
ZERO holdout 2025+ reads, ZERO writes to research/trials.jsonl, $0 data cost.

3 Cost Regimes reported on EVERY multi-day FX strategy (critical swap-model honesty audit):
  - spot_0x     : bid/ask + commission only (0 swap credit or cost)
  - markup_only : symmetric -1.5%/yr financing cost BOTH ways (0 carry credit — worst-case pessimistic!)
  - cfd_1x      : daily_panel._swap_cost_frac (assumes r_foreign=0%, exact for USDJPY & 15-22 EURUSD)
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
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import QuantileTransformer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import skip_day  # noqa: E402
from goldenforest.daily_panel import (  # noqa: E402
    DAILY_TAB_COLS,
    FX_G10,
    _next_valid_day,
    _swap_cost_frac,
    attach_m1_bidask_labels,
    build_daily_panel,
)
from goldenforest.calendar import ny_ms  # noqa: E402
from goldenforest.fill import rollovers  # noqa: E402
from goldenforest.seal import exploration_end_ms  # noqa: E402

FX_7_MAJORS: tuple[str, ...] = ("EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD")
USD_BASE: set[str] = {"USDJPY", "USDCAD", "USDCHF"}
SEEDS_MLP = [0, 1, 2, 3, 4]
DEV_YRS = (2017, 2018, 2019)
OOS_YRS = (2020, 2021, 2022, 2023, 2024)
ALL_EVAL_YRS = (*DEV_YRS, *OOS_YRS)


def _utc_ms(y: int, m: int, d: int = 1) -> int:
    return int(datetime.datetime(y, m, d, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def _valid_days(start: datetime.date, end: datetime.date, mkt: str = "fx") -> list[str]:
    out, d = [], start
    while d <= end:
        if not skip_day(d, mkt):
            out.append(d.isoformat())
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


def _p_sign_perm(dv: np.ndarray, n_perm: int = 1000, seed: int = 123) -> float:
    nz = dv[dv != 0.0]
    if len(nz) < 10:
        return 1.0
    obs = float(nz.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(nz)))
    return float((np.sum((signs @ nz) / float(len(nz)) >= obs) + 1) / (n_perm + 1))


def _y3m_lookup(max_ms: int) -> tuple[np.ndarray, np.ndarray]:
    tr = pl.read_parquet(ROOT / "data" / "daily" / "treasury.parquet").sort("available_ms").filter(
        pl.col("available_ms") <= max_ms
    )
    return tr["available_ms"].to_numpy().astype(np.int64), tr["y3m"].fill_null(1.0).to_numpy().astype(np.float64)


def _get_y3m(tav: np.ndarray, ty3: np.ndarray, dec_ms: int) -> float:
    i = int(np.searchsorted(tav, dec_ms, "right")) - 1
    return float(ty3[i]) if i >= 0 else 1.0


def _attach_mkp_and_causal_swap(df: pl.DataFrame, horizons: tuple[str, ...], max_ms: int) -> pl.DataFrame:
    """Attach symmetric 1.5%/yr markup-only returns (0 carry credit!) AND causal swap difference per horizon."""
    tav, ty3 = _y3m_lookup(max_ms)
    syms = df["symbol"].to_list()
    dates = df["ny_date"].to_list()
    decs = df["dec_ms"].to_numpy().astype(np.int64)
    s1s = df["sigma_1d"].to_numpy().astype(np.float64)
    n = len(decs)
    extra = {}
    for H in horizons:
        k_days = {"H1d": 1, "H2d": 2, "H5d": 5}[H]
        r_mult = math.sqrt(float(k_days))
        ng_arr = df[f"n_nights_{H}"].to_numpy().astype(np.float64)
        R_arr = s1s * r_mult
        mkp_cost_R = np.where(R_arr > 0, (ng_arr * 0.015 / 360.0) / R_arr, 0.0)
        extra[f"r_long_mkp_{H}"] = df[f"r_long_noswap_{H}"].to_numpy().astype(np.float64) - mkp_cost_R
        extra[f"r_short_mkp_{H}"] = df[f"r_short_noswap_{H}"].to_numpy().astype(np.float64) - mkp_cost_R
        sw_l = np.zeros(n, dtype=np.float64)
        sw_s = np.zeros(n, dtype=np.float64)
        for i in range(n):
            R = R_arr[i]
            if not (np.isfinite(R) and R > 0):
                continue
            cur = dates[i]
            for _ in range(k_days):
                cur = _next_valid_day(cur, "fx")
            ng = rollovers(int(decs[i]), ny_ms(cur, 15, 55))
            y3m = _get_y3m(tav, ty3, int(decs[i]))
            sw_l[i] = _swap_cost_frac(syms[i], 1, ng, y3m, 1.0) / R
            sw_s[i] = _swap_cost_frac(syms[i], -1, ng, y3m, 1.0) / R
        extra[f"sw_l_R_{H}"] = sw_l
        extra[f"sw_s_R_{H}"] = sw_s
    return df.with_columns([pl.Series(k, v) for k, v in extra.items()])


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


def _predict_wf(df: pl.DataFrame, feat_cols: list[str], model: str, H: str) -> tuple[np.ndarray, np.ndarray]:
    """Expanding quarterly purged WF over 2017-2024 (5 seeds for MLP_RG)."""
    X = df.select(feat_cols).to_numpy().astype(np.float64)
    dms = df["dec_ms"].to_numpy().astype(np.int64)
    ems = df[f"exit_ms_{H}"].to_numpy().astype(np.int64)
    yrs = df["year"].to_numpy().astype(np.int32)
    dys = df["ny_date"].cast(pl.String).to_numpy()
    y = 0.5 * (df[f"r_long_noswap_{H}"].to_numpy().astype(np.float64) - df[f"r_short_noswap_{H}"].to_numpy().astype(np.float64))

    ev_mask = np.isin(yrs, ALL_EVAL_YRS)
    ev_idx = np.flatnonzero(ev_mask)
    ev_pos = np.full(len(df), -1, dtype=np.int64)
    ev_pos[ev_idx] = np.arange(len(ev_idx))
    preds = np.full(len(ev_idx), np.nan, dtype=np.float64)

    for yr in ALL_EVAL_YRS:
        for q in range(4):
            m0 = q * 3 + 1
            cut = _utc_ms(yr, m0, 1)
            end = _utc_ms(yr + 1, 1, 1) if m0 == 10 else _utc_ms(yr, m0 + 3, 1)
            tm = (dms >= _utc_ms(2015, 1, 1)) & (ems > 0) & (ems < cut) & np.isfinite(y)
            em = (dms >= cut) & (dms < end) & ev_mask
            if tm.sum() < 40 or em.sum() == 0:
                continue
            Xt, Xe, Xtz, Xez = _prep_xy(X[tm], X[em])
            y_tr = y[tm]
            _, inv, cnts = np.unique(dys[tm], return_inverse=True, return_counts=True)
            w_tr = 1.0 / cnts[inv].astype(np.float64)
            ep = ev_pos[em]
            if model == "RankIC":
                ics = np.array([_spearman(Xtz[:, j], y_tr, 25) for j in range(Xtz.shape[1])])
                ics = np.where(np.isfinite(ics), ics, 0.0)
                dn = float(np.sum(np.abs(ics)))
                preds[ep] = ((Xez @ ics) / dn) if dn > 1e-12 else 0.0
            elif model == "Ridge_1e4":
                ws = np.sqrt(w_tr)
                Xw, yw = Xtz * ws[:, None], y_tr * ws
                alpha = 1e4 if len(y_tr) > 2000 else 1e3
                beta = np.linalg.solve(Xw.T @ Xw + alpha * np.eye(Xtz.shape[1]), Xw.T @ yw)
                preds[ep] = Xez @ beta
            elif model == "MLP_RG":
                acc = np.zeros(em.sum(), dtype=np.float64)
                for sd in SEEDS_MLP:
                    qt = QuantileTransformer(n_quantiles=min(300, max(10, len(Xt))), output_distribution="normal", random_state=sd)
                    Xq_tr = np.clip(qt.fit_transform(Xt), -5.0, 5.0)
                    Xq_ev = np.clip(qt.transform(Xe), -5.0, 5.0)
                    m = MLPRegressor(
                        hidden_layer_sizes=(32, 16), alpha=2.0, early_stopping=True,
                        n_iter_no_change=8, max_iter=100, batch_size=min(128, max(32, len(Xt) // 8)), random_state=sd,
                    ).fit(Xq_tr, y_tr)
                    acc += m.predict(Xq_ev)
                preds[ep] = acc / len(SEEDS_MLP)
            else:
                raise ValueError(model)
    return preds, ev_idx


def _eval_dir(
    label: str, df: pl.DataFrame, ev_idx: np.ndarray, scores: np.ndarray, H: str, r_mult: float,
    days_all: list[str], mode: str = "q20", sw_k: float = 0.0,
) -> tuple[dict, dict[str, np.ndarray], list[dict]]:
    """Evaluate directional strategy (separate Long/Short fills) across spot_0x, markup_only, cfd_1x."""
    ev_s = df["symbol"].to_numpy()[ev_idx]
    ev_d = df["ny_date"].cast(pl.String).to_numpy()[ev_idx]
    ev_dm = df["dec_ms"].to_numpy().astype(np.int64)[ev_idx]
    ev_em = df[f"exit_ms_{H}"].to_numpy().astype(np.int64)[ev_idx]
    ev_s1 = df["sigma_1d"].to_numpy().astype(np.float64)[ev_idx]

    sc = scores.copy()
    if sw_k != 0.0:
        swl = df[f"sw_l_R_{H}"].to_numpy().astype(np.float64)[ev_idx]
        sws = df[f"sw_s_R_{H}"].to_numpy().astype(np.float64)[ev_idx]
        sc = sc - sw_k * (np.nan_to_num(swl, 0.0) - np.nan_to_num(sws, 0.0))

    rk = _causal_roll_ranks(sc, ev_d, 120) if mode == "q20" else None
    dvs: dict[str, np.ndarray] = {}
    trades_0x: list[dict] = []
    for tag, lc, sc_col in (
        ("0x", f"r_long_noswap_{H}", f"r_short_noswap_{H}"),
        ("mkp", f"r_long_mkp_{H}", f"r_short_mkp_{H}"),
        ("cfd", f"r_long_cfd_{H}", f"r_short_cfd_{H}"),
    ):
        rl = df[lc].to_numpy().astype(np.float64)[ev_idx]
        rs = df[sc_col].to_numpy().astype(np.float64)[ev_idx]
        busy: dict[str, int] = {}
        td, tr = [], []
        for i in range(len(ev_dm)):
            s = str(ev_s[i])
            if ev_dm[i] < busy.get(s, -1) or ev_em[i] <= ev_dm[i]:
                continue
            side = 0
            if mode == "q20":
                if not np.isfinite(rk[i]):
                    continue
                if rk[i] >= 0.80:
                    side = 1
                elif rk[i] <= 0.20:
                    side = -1
            elif mode == "all":
                if not np.isfinite(sc[i]) or sc[i] == 0.0:
                    continue
                side = 1 if sc[i] > 0 else -1
            if side == 0:
                continue
            ret = rl[i] if side > 0 else rs[i]
            if not np.isfinite(ret):
                continue
            busy[s] = int(ev_em[i])
            td.append(str(ev_d[i]))
            tr.append(float(ret))
            if tag == "0x":
                trades_0x.append({"sym": s, "day": str(ev_d[i]), "side": side, "ret0": float(ret), "bps0": float(ret * ev_s1[i] * r_mult * 1e4)})
        dvs[tag] = _daily_series(days_all, np.asarray(td), np.asarray(tr, dtype=np.float64))

    m_dev = np.array([d < "2020" for d in days_all])
    m_oos = ~m_dev
    sh_d = {t: _sharpe(dvs[t][m_dev]) for t in ("0x", "mkp", "cfd")}
    sh_o = {t: _sharpe(dvs[t][m_oos]) for t in ("0x", "mkp", "cfd")}
    p_o0 = _p_sign_perm(dvs["0x"][m_oos], 1000, 123)
    p_om = _p_sign_perm(dvs["mkp"][m_oos], 1000, 123)
    yr_o = [_sharpe(dvs["0x"][[k for k, ds in enumerate(days_all) if ds.startswith(f"{y}-")]]) for y in OOS_YRS]
    o_tr = [t for t in trades_0x if t["day"] >= "2020"]
    d_tr = [t for t in trades_0x if t["day"] < "2020"]
    mbps_o = float(np.mean([t["bps0"] for t in o_tr])) if o_tr else math.nan
    print(
        f"  {label:30s} | Dev(17-19) n={len(d_tr):4d} (0x/mkp/cfd)={sh_d['0x']:+.2f}/{sh_d['mkp']:+.2f}/{sh_d['cfd']:+.2f} | "
        f"OOS(20-24) n={len(o_tr):4d} bps0={mbps_o:+5.2f} (0x/mkp/cfd)={sh_o['0x']:+.2f}/{sh_o['mkp']:+.2f}/{sh_o['cfd']:+.2f} "
        f"p0={p_o0:.3f} pm={p_om:.3f} yr=[{','.join(f'{x:+.1f}' for x in yr_o)}]",
        flush=True,
    )
    row = {
        "strategy": label, "H": H, "n_dev": len(d_tr), "n_oos": len(o_tr), "bps0_oos": mbps_o,
        "dev_0x": sh_d["0x"], "dev_mkp": sh_d["mkp"], "dev_cfd": sh_d["cfd"],
        "oos_0x": sh_o["0x"], "oos_mkp": sh_o["mkp"], "oos_cfd": sh_o["cfd"],
        "p_oos_0x": p_o0, "p_oos_mkp": p_om,
    }
    return row, dvs, trades_0x


def _eval_xs2(label: str, df: pl.DataFrame, ev_idx: np.ndarray, scores: np.ndarray, H: str, r_mult: float, days_all: list[str]) -> tuple[dict, dict[str, np.ndarray]]:
    """Dollar-neutral cross-sectional XS2 (Long top-2 pairs, Short bottom-2 pairs, non-overlapping per symbol)."""
    ev_s = df["symbol"].to_numpy()[ev_idx]
    ev_d = df["ny_date"].cast(pl.String).to_numpy()[ev_idx]
    ev_dm = df["dec_ms"].to_numpy().astype(np.int64)[ev_idx]
    ev_em = df[f"exit_ms_{H}"].to_numpy().astype(np.int64)[ev_idx]
    ev_s1 = df["sigma_1d"].to_numpy().astype(np.float64)[ev_idx]

    # Group row indices by date
    by_day: dict[str, list[int]] = {}
    for i, ds in enumerate(ev_d):
        by_day.setdefault(str(ds), []).append(i)

    dvs: dict[str, np.ndarray] = {}
    bps_oos = []
    n_dev, n_oos = 0, 0
    for tag, lc, sc_col in (
        ("0x", f"r_long_noswap_{H}", f"r_short_noswap_{H}"),
        ("mkp", f"r_long_mkp_{H}", f"r_short_mkp_{H}"),
        ("cfd", f"r_long_cfd_{H}", f"r_short_cfd_{H}"),
    ):
        rl = df[lc].to_numpy().astype(np.float64)[ev_idx]
        rs = df[sc_col].to_numpy().astype(np.float64)[ev_idx]
        busy: dict[str, int] = {}
        td, tr = [], []
        for ds in sorted(by_day.keys()):
            avail = [i for i in by_day[ds] if np.isfinite(scores[i]) and ev_dm[i] >= busy.get(str(ev_s[i]), -1) and ev_em[i] > ev_dm[i]]
            if len(avail) < 5:
                continue
            avail.sort(key=lambda i: scores[i])
            bots, tops = avail[:2], avail[-2:]
            for i in tops:
                if np.isfinite(rl[i]):
                    td.append(ds); tr.append(float(rl[i]) * 0.25); busy[str(ev_s[i])] = int(ev_em[i])
                    if tag == "0x":
                        if ds >= "2020": n_oos += 1; bps_oos.append(float(rl[i] * ev_s1[i] * r_mult * 1e4))
                        else: n_dev += 1
            for i in bots:
                if np.isfinite(rs[i]):
                    td.append(ds); tr.append(float(rs[i]) * 0.25); busy[str(ev_s[i])] = int(ev_em[i])
                    if tag == "0x":
                        if ds >= "2020": n_oos += 1; bps_oos.append(float(rs[i] * ev_s1[i] * r_mult * 1e4))
                        else: n_dev += 1
        dvs[tag] = _daily_series(days_all, np.asarray(td), np.asarray(tr, dtype=np.float64))

    m_dev = np.array([d < "2020" for d in days_all])
    m_oos = ~m_dev
    sh_d = {t: _sharpe(dvs[t][m_dev]) for t in ("0x", "mkp", "cfd")}
    sh_o = {t: _sharpe(dvs[t][m_oos]) for t in ("0x", "mkp", "cfd")}
    p_o0 = _p_sign_perm(dvs["0x"][m_oos], 1000, 123)
    p_om = _p_sign_perm(dvs["mkp"][m_oos], 1000, 123)
    yr_o = [_sharpe(dvs["0x"][[k for k, ds in enumerate(days_all) if ds.startswith(f"{y}-")]]) for y in OOS_YRS]
    mbps = float(np.mean(bps_oos)) if bps_oos else math.nan
    print(
        f"  {label:30s} | Dev(17-19) n={n_dev:4d} (0x/mkp/cfd)={sh_d['0x']:+.2f}/{sh_d['mkp']:+.2f}/{sh_d['cfd']:+.2f} | "
        f"OOS(20-24) n={n_oos:4d} bps0={mbps:+5.2f} (0x/mkp/cfd)={sh_o['0x']:+.2f}/{sh_o['mkp']:+.2f}/{sh_o['cfd']:+.2f} "
        f"p0={p_o0:.3f} pm={p_om:.3f} yr=[{','.join(f'{x:+.1f}' for x in yr_o)}]",
        flush=True,
    )
    row = {
        "strategy": label, "H": H, "n_dev": n_dev, "n_oos": n_oos, "bps0_oos": mbps,
        "dev_0x": sh_d["0x"], "dev_mkp": sh_d["mkp"], "dev_cfd": sh_d["cfd"],
        "oos_0x": sh_o["0x"], "oos_mkp": sh_o["mkp"], "oos_cfd": sh_o["cfd"],
        "p_oos_0x": p_o0, "p_oos_mkp": p_om,
    }
    return row, dvs


def main() -> None:
    t0 = time.time()
    d_dir = ROOT / "data" / "derived"
    max_ms = exploration_end_ms()
    days_all = _valid_days(datetime.date(2017, 1, 1), datetime.date(2024, 12, 31), "fx")
    print("=== PILLAR 1 AUDIT: S1_SWAP_ADJ DECONSTRUCTION + FX 7 MAJORS & 10 G10 (2015-2024) ===", flush=True)

    # ---------------- BLOCK 1: FORENSIC DECONSTRUCTION ON EXACT REAL TICKS (EURUSD, USDJPY) ----------------
    print(f"\n{'='*130}\nBLOCK 1: FORENSIC DECONSTRUCTION ON EXACT REAL TICKS (EURUSD, USDJPY, H2d)\n{'='*130}", flush=True)
    fx2 = pl.read_parquet(d_dir / "oos_s1_fx_2015_2024.parquet").filter(pl.col("no_data_H2d") == 0).sort("dec_ms", "symbol")
    fx2 = _attach_mkp_and_causal_swap(fx2, ("H2d",), max_ms)

    p2_mlp, idx2 = _predict_wf(fx2, DAILY_TAB_COLS, "MLP_RG", "H2d")
    p2_ric, _ = _predict_wf(fx2, DAILY_TAB_COLS, "RankIC", "H2d")
    p2_rdg, _ = _predict_wf(fx2, DAILY_TAB_COLS, "Ridge_1e4", "H2d")

    usd_dir = np.array([1.0 if s in USD_BASE else -1.0 for s in fx2["symbol"].to_list()[idx2[0]:idx2[-1] + 1]] if False else [1.0 if s in USD_BASE else -1.0 for s in fx2["symbol"].to_numpy()[idx2]], dtype=np.float64)
    carry_sc = -(np.nan_to_num(fx2["sw_l_R_H2d"].to_numpy()[idx2], 0.0) - np.nan_to_num(fx2["sw_s_R_H2d"].to_numpy()[idx2], 0.0))

    rows: list[dict] = []
    dv_save: dict[str, np.ndarray] = {}

    def _rec_dv(nm: str, dvs: dict[str, np.ndarray]):
        for t in ("0x", "mkp", "cfd"):
            dv_save[f"{nm}__{t}"] = dvs[t]

    r, d_b4, _ = _eval_dir("B4_LONG_USD_FX2", fx2, idx2, usd_dir, "H2d", math.sqrt(2.0), days_all, mode="all")
    rows.append(r); _rec_dv("B4_LONG_USD_FX2", d_b4)
    r, d_ca, _ = _eval_dir("B_CARRY_Y3M_ALL_FX2", fx2, idx2, carry_sc, "H2d", math.sqrt(2.0), days_all, mode="all")
    rows.append(r); _rec_dv("B_CARRY_Y3M_ALL_FX2", d_ca)
    r, d_cq, _ = _eval_dir("B_CARRY_Y3M_Q20_FX2", fx2, idx2, carry_sc, "H2d", math.sqrt(2.0), days_all, mode="q20")
    rows.append(r); _rec_dv("B_CARRY_Y3M_Q20_FX2", d_cq)

    for k in (0.0, 0.25, 0.5, 1.0, 2.0):
        r, dv, tr = _eval_dir(f"FX2_MLP_SW_k{k:.2f}", fx2, idx2, p2_mlp, "H2d", math.sqrt(2.0), days_all, mode="q20", sw_k=k)
        rows.append(r)
        if k in (0.0, 0.5):
            _rec_dv(f"FX2_MLP_SW_k{k:.2f}", dv)
        if k == 0.5:
            tr_k05 = tr
    for mn, pr in (("RankIC", p2_ric), ("Ridge_1e4", p2_rdg)):
        for k in (0.0, 0.5):
            r, dv, _ = _eval_dir(f"FX2_{mn}_SW_k{k:.2f}", fx2, idx2, pr, "H2d", math.sqrt(2.0), days_all, mode="q20", sw_k=k)
            rows.append(r)

    # Per-symbol x Long/Short breakdown of FX2_MLP_SW_k0.50 on OOS 2020-2024
    print("\n  [Decomposition of FX2_MLP_SW_k0.50 on OOS 2020-2024 (spot_0x)]", flush=True)
    for sym in ("EURUSD", "USDJPY"):
        for sd, sn in ((1, "LONG"), (-1, "SHORT")):
            sub = [t for t in tr_k05 if t["day"] >= "2020" and t["sym"] == sym and t["side"] == sd]
            if sub:
                print(f"    {sym} {sn:5s} | n={len(sub):3d} mean_R0={np.mean([x['ret0'] for x in sub]):+.4f} mean_bps0={np.mean([x['bps0'] for x in sub]):+.2f} sum_R0={np.sum([x['ret0'] for x in sub]):+.1f}", flush=True)
            else:
                print(f"    {sym} {sn:5s} | n=  0", flush=True)

    # Check correlation of FX2_MLP_SW_k0.50 vs B4_LONG_USD & B_CARRY_Y3M on OOS 2020-2024
    m_oos = np.array([d >= "2020" for d in days_all])
    v_mlp0 = dv_save["FX2_MLP_SW_k0.00__0x"][m_oos]
    v_mlp5 = dv_save["FX2_MLP_SW_k0.50__0x"][m_oos]
    v_b4 = dv_save["B4_LONG_USD_FX2__0x"][m_oos]
    v_ca = dv_save["B_CARRY_Y3M_ALL_FX2__0x"][m_oos]
    print(f"\n  [OOS 2020-2024 corr(spot_0x)] MLP_k0.5 vs B4_LONG_USD={np.corrcoef(v_mlp5, v_b4)[0,1]:+.2f} | vs B_CARRY_ALL={np.corrcoef(v_mlp5, v_ca)[0,1]:+.2f} | vs MLP_k0.0={np.corrcoef(v_mlp5, v_mlp0)[0,1]:+.2f}", flush=True)

    # ---------------- BLOCK 2: EXPANSION TO 7 MAJORS & 10 G10 FX (M1 BID/ASK, $0 COST) ----------------
    print(f"\n{'='*130}\nBLOCK 2: EXPANSION TO ALL 7 FX MAJORS & 10 G10 FX (2015-2024, M1 BID/ASK)\n{'='*130}", flush=True)
    p_g10 = d_dir / "oos_fx_g10_2015_2024.parquet"
    if p_g10.exists():
        g10 = pl.read_parquet(p_g10)
        print(f"  [Cache HIT] {p_g10.name} ({g10.shape})", flush=True)
    else:
        tg = time.time()
        print("  Building oos_fx_g10_2015_2024.parquet (10 G10 pairs, 2015-2024, M1 bid/ask)...", flush=True)
        g10 = build_daily_panel("FX_G10", datetime.date(2015, 1, 1), datetime.date(2024, 12, 31), root=ROOT)
        g10 = attach_m1_bidask_labels(g10, horizons=("H1d", "H2d", "H5d"), root=ROOT, is_macro=False)
        g10.write_parquet(p_g10)
        print(f"    -> saved {g10.shape} in {time.time() - tg:.1f}s", flush=True)

    # M1-vs-tick parity check on EURUSD & USDJPY H2d across full 2015-2024!
    gm2 = g10.filter(pl.col("symbol").is_in(["EURUSD", "USDJPY"]) & (pl.col("no_data_H2d") == 0))
    jp = gm2.select("symbol", "ny_date", pl.col("r_long_noswap_H2d").alias("r_m1")).join(
        fx2.select("symbol", "ny_date", pl.col("r_long_noswap_H2d").alias("r_tk")), on=["symbol", "ny_date"], how="inner"
    )
    ok = jp["r_m1"].is_finite() & jp["r_tk"].is_finite()
    a, b = jp.filter(ok)["r_m1"].to_numpy(), jp.filter(ok)["r_tk"].to_numpy()
    p_corr = float(np.corrcoef(a, b)[0, 1])
    p_med = float(np.median(np.abs(a - b)))
    print(f"  [M1 vs Tick Parity EURUSD+USDJPY H2d 2015-2024] matched={ok.sum()} corr={p_corr:.6f} med|diff|={p_med:.2e} R", flush=True)
    if p_corr < 0.999 or p_med > 0.01:
        raise RuntimeError(f"M1-vs-tick parity FAILED: corr={p_corr}, med={p_med}")

    for uname, syms in (("FX7", FX_7_MAJORS), ("FX10", FX_G10)):
        print(f"\n  --- UNIVERSE: {uname} ({len(syms)} pairs) ---", flush=True)
        sub_u = g10.filter(pl.col("symbol").is_in(list(syms))).sort("dec_ms", "symbol")
        for H, r_mult in (("H1d", 1.0), ("H2d", math.sqrt(2.0)), ("H5d", math.sqrt(5.0))):
            df_h = sub_u.filter(pl.col(f"no_data_{H}") == 0).sort("dec_ms", "symbol")
            df_h = _attach_mkp_and_causal_swap(df_h, (H,), max_ms)
            p_mlp, idx_h = _predict_wf(df_h, DAILY_TAB_COLS, "MLP_RG", H)
            p_ric, _ = _predict_wf(df_h, DAILY_TAB_COLS, "RankIC", H)
            p_rdg, _ = _predict_wf(df_h, DAILY_TAB_COLS, "Ridge_1e4", H)

            if uname == "FX7":
                u_dir = np.array([1.0 if s in USD_BASE else -1.0 for s in df_h["symbol"].to_numpy()[idx_h]], dtype=np.float64)
                r, dv = _eval_dir(f"{uname}_{H}_B4_LONG_USD", df_h, idx_h, u_dir, H, r_mult, days_all, mode="all")[:2]
                rows.append(r)

            for mn, pr in (("RankIC", p_ric), ("MLP_RG", p_mlp)):
                for k in (0.0, 0.5):
                    r, dv, _ = _eval_dir(f"{uname}_{H}_{mn}_k{k:.1f}", df_h, idx_h, pr, H, r_mult, days_all, mode="q20", sw_k=k)
                    rows.append(r)
                    if H == "H2d" and mn == "MLP_RG":
                        _rec_dv(f"{uname}_{H}_{mn}_k{k:.1f}", dv)

            # Dollar-neutral cross-sectional XS2 (removes USD beta completely!)
            if H in ("H2d", "H5d"):
                for mn, pr in (("RankIC", p_ric), ("Ridge_1e4", p_rdg), ("MLP_RG", p_mlp)):
                    r, dv = _eval_xs2(f"{uname}_{H}_XS2_{mn}", df_h, idx_h, pr, H, r_mult, days_all)
                    rows.append(r)
                    if uname == "FX10" and H == "H2d" and mn == "MLP_RG":
                        _rec_dv("FX10_H2d_XS2_MLP_RG", dv)

    out_csv = d_dir / "audit_s1_carry_g10_2015_2024.csv"
    out_npz = d_dir / "audit_fx_pillar1_2017_2024.npz"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    np.savez(out_npz, days_all=np.asarray(days_all), **dv_save)
    print(f"\nSaved {len(rows)} rows -> {out_csv.name} & {out_npz.name} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
