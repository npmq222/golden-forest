"""
Compact, low-collinearity Tier-1 (2011/2012+) and Tier-2 (2016/2017+) cross-asset & FRED macro composite factors
(research/notes/feature_brainstorm_audit_2026-12-20.md).

Design rules:
- Never dump 31 raw symbols into CORE_PEERS: output exactly 20 orthogonal composite columns (13 Tier-1 + 7 Tier-2).
- Split / bad-tick guard on equities, ETFs, and VXXUSUSD (unadjusted splits + VXX->VXXB transition):
  a return between t0 and t1 is masked to NaN whenever any 1m or 5m bar jump |r| > 0.15 occurred in (t0, t1].
- RTH-only US ETFs/stocks at C_us_open (09:30 NY): anchor start price to `mid_open` of the 09:30-09:31 bar
  (whose `close_ms == 09:31 <= dec_ms`), requiring same NY date for start and end (never crosses overnight splits).
- FRED NFCI & STLFSI4 are full-sample standardized upstream: always transform via causal 156-week rolling z-score
  or 4-week change / 156-week rolling std.
- All loaders refuse holdout months / timestamps >= exploration_end_ms().
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path

import numpy as np
import polars as pl

from goldenforest.calendar import NY, is_us_business_day, ny_ms
from goldenforest.features import _ewm, five_min_bars, load_minute_bars, months_between
from goldenforest.seal import exploration_end_ms, is_holdout_month

ROOT = Path(__file__).resolve().parents[2]

RTH_SPLIT_GUARD_SYMS = {
    "XLFUSUSD", "XLKUSUSD", "XLEUSUSD", "GDXUSUSD", "EEMUSUSD", "FXIUSUSD", "VXXUSUSD",
    "AAPLUSUSD", "NVDAUSUSD", "MSFTUSUSD", "AMZNUSUSD",
}
FACTOR_M1_SYMS = [
    # Existing core legs needed for spreads
    "USA500IDXUSD", "USATECHIDXUSD", "DEUIDXEUR", "GBRIDXGBP", "HKGIDXHKD", "JPNIDXJPY",
    "XAUUSD", "LIGHTCMDUSD", "DXY",
    # New Tier-1 M1 symbols
    "XAGUSD", "COPPERCMDUSD", "BRENTCMDUSD",
    "AUDJPY", "EURJPY", "GBPJPY", "USDMXN", "USDZAR", "USDCNH", "NZDUSD", "EURCHF", "USDNOK",
    "FRAIDXEUR", "ESPIDXEUR", "AUSIDXAUD",
    # New Tier-2 M1 symbols (2016+/2017+)
    "XLFUSUSD", "XLKUSUSD", "XLEUSUSD", "GDXUSUSD", "EEMUSUSD", "FXIUSUSD", "VXXUSUSD",
    "AAPLUSUSD", "NVDAUSUSD", "MSFTUSUSD", "AMZNUSUSD",
    "BUNDTREUR", "UKGILTTRGBP",
]
JUMP_THRESH = 0.15
CLIP_Z = 5.0


def _load_factor_m1(symbol: str, months: list[str], root: Path = ROOT) -> pl.DataFrame:
    """Load `ts_ms`, `close_ms`, `mid_open`, `mid` (close), `ny_date_ord` with holdout guard."""
    if any(is_holdout_month(m) for m in months):
        raise PermissionError("refused: months reach the holdout")
    if symbol == "DXY":
        m = load_minute_bars("DXY", months, root=root)
        if m.height == 0:
            return pl.DataFrame(schema={"ts_ms": pl.Int64, "close_ms": pl.Int64, "mid_open": pl.Float64, "mid": pl.Float64, "ny_d": pl.Int32})
        d = m.select("ts_ms", "close_ms", pl.col("mid").alias("mid_open"), "mid")
    else:
        parts = []
        ticks_dir = root / "data" / "derived" / "m1_ticks" / symbol
        bucket_dir = root / "data" / "dukascopy_m1" / symbol
        mo_expr = ((pl.col("bid_open") + pl.col("ask_open")) / 2.0).cast(pl.Float64).alias("mid_open")
        mc_expr = ((pl.col("bid_close") + pl.col("ask_close")) / 2.0).cast(pl.Float64).alias("mid")
        for mo in months:
            ft = ticks_dir / f"{mo}.parquet"
            fb = bucket_dir / f"{mo}.parquet"
            if ft.exists():
                parts.append(
                    pl.scan_parquet(ft).select(
                        pl.col("ts_ms").cast(pl.Int64),
                        (pl.col("ts_ms").cast(pl.Int64) + 60_000).alias("close_ms"),
                        mo_expr,
                        mc_expr,
                    )
                )
            elif fb.exists():
                parts.append(
                    pl.scan_parquet(fb)
                    .filter((pl.col("bid_vol") > 0) & (pl.col("ask_vol") > 0))
                    .select(
                        pl.col("ts_ms").cast(pl.Int64),
                        (pl.col("ts_ms").cast(pl.Int64) + 60_000).alias("close_ms"),
                        mo_expr,
                        mc_expr,
                    )
                )
        if not parts:
            return pl.DataFrame(schema={"ts_ms": pl.Int64, "close_ms": pl.Int64, "mid_open": pl.Float64, "mid": pl.Float64, "ny_d": pl.Int32})
        d = (
            pl.concat(parts)
            .filter((pl.col("close_ms") <= exploration_end_ms()) & (pl.col("mid") > 0) & (pl.col("mid_open") > 0))
            .collect()
            .sort("ts_ms")
        )
    ny_d = (
        pl.from_epoch(d["ts_ms"], time_unit="ms")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
        .dt.date()
        .to_physical()
        .cast(pl.Int32)
    )
    return d.with_columns(ny_d.alias("ny_d"))


def _build_series_cache(symbol: str, months: list[str], root: Path = ROOT) -> dict | None:
    d = _load_factor_m1(symbol, months, root=root)
    if d.height == 0:
        return None
    guard_splits = symbol in RTH_SPLIT_GUARD_SYMS
    # Compute 5m bar sigma using clean consecutive bars (|r5| <= JUMP_THRESH for split-guarded symbols)
    b5 = (
        d.with_columns((pl.col("ts_ms") // 300_000).alias("b"))
        .group_by("b")
        .agg(pl.col("mid").last().alias("close"))
        .sort("b")
        .with_columns(
            ((pl.col("b") + 1) * 300_000).alias("close_ms"),
            pl.col("b").diff().alias("gap"),
            pl.col("close").log().diff().alias("r5"),
        )
    )
    if guard_splits:
        vpb = pl.when((pl.col("gap") == 1) & (pl.col("r5").abs() <= JUMP_THRESH)).then(pl.col("r5") ** 2).otherwise(None)
    else:
        bars_sp = (pl.col("close_ms") - pl.col("close_ms").shift(1)) / 300_000
        vpb = pl.when(pl.col("r5").is_not_null()).then((pl.col("r5") ** 2) / bars_sp).otherwise(None)
    sig5 = _ewm(vpb, 50, 50).sqrt()
    b5s = b5.select("close_ms", sig5.alias("sig5")).sort("close_ms")
    joined = d.sort("close_ms").join_asof(b5s, on="close_ms", strategy="backward")

    cms = joined["close_ms"].to_numpy().astype(np.int64)
    ts = joined["ts_ms"].to_numpy().astype(np.int64)
    mid = joined["mid"].to_numpy().astype(np.float64)
    mopen = joined["mid_open"].to_numpy().astype(np.float64)
    sig = joined["sig5"].to_numpy().astype(np.float64)
    ny_d = joined["ny_d"].to_numpy().astype(np.int32)
    lmid = np.log(mid)
    lmopen = np.log(mopen)
    if guard_splits:
        r1 = np.diff(lmid, prepend=lmid[0])
        jumps = (np.abs(r1) > JUMP_THRESH).astype(np.int32)
        jump_cs = np.cumsum(jumps)
    else:
        jump_cs = np.zeros(len(cms), dtype=np.int32)
    return {
        "ts": ts, "cms": cms, "lmid": lmid, "lmopen": lmopen,
        "sig": sig, "ny_d": ny_d, "jump_cs": jump_cs, "guard": guard_splits,
    }


def _z_ret(cache: dict | None, T_arr: np.ndarray, t0_arr: np.ndarray, w_min: float, max_lag_ms: int, rth_same_day: bool = False, anchor_open_on_rth: bool = False) -> np.ndarray:
    """Strictly causal clipped z-score of log return from t0 -> t1 (t0 = t0_arr, t1 = T_arr)."""
    n = len(T_arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if cache is None:
        return out
    cms, ts, lmid, lmopen, sig, ny_d, jcs = (
        cache["cms"], cache["ts"], cache["lmid"], cache["lmopen"], cache["sig"], cache["ny_d"], cache["jump_cs"]
    )
    scale = math.sqrt(max(w_min, 1.0) / 5.0)
    i1 = np.searchsorted(cms, T_arr, "right") - 1
    ok1 = (i1 >= 0) & ((T_arr - cms[np.maximum(i1, 0)]) <= max_lag_ms)
    s1 = np.maximum(i1, 0)

    if anchor_open_on_rth:
        # Find the first bar whose open ts_ms >= t0_arr (and close_ms <= T_arr!), same NY date as end bar!
        i0 = np.searchsorted(ts, t0_arr, "left")
        s0 = np.minimum(i0, len(cms) - 1)
        ok0 = (
            (i0 < len(cms))
            & (cms[s0] <= T_arr)
            & (ts[s0] <= t0_arr + 120_000)
            & (ny_d[s0] == ny_d[s1])
            & (s1 >= s0)
        )
        # Use pre-event sig5 strictly at bar strictly BEFORE open bar if available, else s0's sig (guard against split/0)
        sg_idx = np.maximum(s0 - 1, 0)
        sg = np.where(np.isfinite(sig[sg_idx]) & (sig[sg_idx] > 0), sig[sg_idx], sig[s0])
        lr = lmid[s1] - lmopen[s0]
        no_jump = (jcs[s1] == jcs[s0])
        ok = ok0 & ok1 & no_jump & np.isfinite(sg) & (sg > 0)
    else:
        i0 = np.searchsorted(cms, t0_arr, "right") - 1
        ok0 = (i0 >= 0) & ((t0_arr - cms[np.maximum(i0, 0)]) <= max_lag_ms)
        s0 = np.maximum(i0, 0)
        same_d = (ny_d[s0] == ny_d[s1]) if rth_same_day else True
        no_jump = (jcs[s1] == jcs[s0])
        sg = sig[s0]
        lr = lmid[s1] - lmid[s0]
        ok = ok0 & ok1 & same_d & no_jump & np.isfinite(sg) & (sg > 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.clip(lr / (sg * scale), -CLIP_Z, CLIP_Z)
    out[ok] = z[ok]
    return out


def _nanmean_min(arrs: list[np.ndarray], min_legs: int) -> np.ndarray:
    mat = np.vstack(arrs)
    cnt = np.sum(np.isfinite(mat), axis=0)
    s = np.nansum(mat, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt >= min_legs, s / cnt, np.nan)


def _nanmedian_min(arrs: list[np.ndarray], min_legs: int) -> np.ndarray:
    mat = np.vstack(arrs)
    cnt = np.sum(np.isfinite(mat), axis=0)
    with np.errstate(all="ignore"):
        med = np.nanmedian(mat, axis=0)
    return np.where(cnt >= min_legs, med, np.nan)


def _nanstd_min(arrs: list[np.ndarray], min_legs: int) -> np.ndarray:
    mat = np.vstack(arrs)
    cnt = np.sum(np.isfinite(mat), axis=0)
    with np.errstate(all="ignore"):
        sd = np.nanstd(mat, axis=0)
    return np.where(cnt >= min_legs, sd, np.nan)


def _next_bday_18(d: datetime.date, days: int = 1) -> int:
    x = d + datetime.timedelta(days=days)
    while not is_us_business_day(x):
        x += datetime.timedelta(days=1)
    return ny_ms(x, 18, 0)


def load_fred_group12(root: Path = ROOT) -> dict[str, pl.DataFrame]:
    """Load the 5 FRED group-12 series + treasury y10 with strictly conservative `available_ms` and causal rolling z-scores."""
    d = root / "data" / "daily"
    lim = exploration_end_ms()

    t5 = (
        pl.read_parquet(d / "fred_t5yie.parquet")
        .sort("date")
        .with_columns(
            (pl.col("value") - pl.col("value").shift(5)).alias("_d5"),
            pl.col("date").map_elements(lambda x: _next_bday_18(x, 1), return_dtype=pl.Int64).alias("avail_ms"),
        )
        .with_columns(
            (pl.col("_d5") / pl.col("_d5").rolling_std(252, min_samples=120)).alias("dy_bei_5y_chg5d_z")
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "dy_bei_5y_chg5d_z")
        .sort("avail_ms")
    )

    tr = pl.read_parquet(d / "treasury.parquet").select("date", "y10").sort("date")
    t10 = pl.read_parquet(d / "fred_t10yie.parquet").select("date", pl.col("value").alias("bei10")).sort("date")
    real = (
        tr.join(t10, on="date", how="inner")
        .sort("date")
        .with_columns(
            (pl.col("y10") - pl.col("bei10")).alias("_ry"),
            pl.col("date").map_elements(lambda x: _next_bday_18(x, 1), return_dtype=pl.Int64).alias("avail_ms"),
        )
        .with_columns((pl.col("_ry") - pl.col("_ry").shift(5)).alias("dy_real_y10_chg5d"))
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "dy_real_y10_chg5d")
        .sort("avail_ms")
    )

    def _weekly_z(fname: str, lag_days: int) -> pl.DataFrame:
        w = (
            pl.read_parquet(d / fname)
            .sort("date")
            .with_columns(
                pl.col("date").map_elements(lambda x: _next_bday_18(x, lag_days), return_dtype=pl.Int64).alias("avail_ms"),
                pl.col("value").rolling_mean(156, min_samples=52).alias("_mu"),
                pl.col("value").rolling_std(156, min_samples=52).alias("_sd"),
                (pl.col("value") - pl.col("value").shift(4)).alias("_d4"),
            )
            .with_columns(
                pl.when(pl.col("_sd") > 0).then((pl.col("value") - pl.col("_mu")) / pl.col("_sd")).alias("_z"),
                pl.when(pl.col("_sd") > 0).then(pl.col("_d4") / pl.col("_sd")).alias("_chg4"),
            )
            .filter(pl.col("avail_ms") < lim)
            .select("avail_ms", "_z", "_chg4")
            .sort("avail_ms")
        )
        return w

    nfci = _weekly_z("fred_nfci.parquet", 6).rename({"_z": "_nfci_z", "_chg4": "_nfci_c"})
    stlf = _weekly_z("fred_stlfsi4.parquet", 7).rename({"_z": "_stlf_z", "_chg4": "_stlf_c"})

    epu = (
        pl.read_parquet(d / "fred_usepuindxd.parquet")
        .sort("date")
        .with_columns(
            (pl.col("value").clip(lower_bound=0.0)).log1p().ewm_mean(span=5, adjust=False, min_samples=5).alias("_le"),
            pl.col("date").map_elements(lambda x: ny_ms(x + datetime.timedelta(days=2), 18, 0), return_dtype=pl.Int64).alias("avail_ms"),
        )
        .with_columns(
            ((pl.col("_le") - pl.col("_le").rolling_mean(252, min_samples=120)) / pl.col("_le").rolling_std(252, min_samples=120)).alias("dy_epu_z")
        )
        .filter(pl.col("avail_ms") < lim)
        .select("avail_ms", "dy_epu_z")
        .sort("avail_ms")
    )

    # Daily SP500 / 10y yield table for signed EOM/EOQ pension rebalancing proxy
    return {"t5": t5, "real": real, "nfci": nfci, "stlf": stlf, "epu": epu, "treasury_raw": tr}


def attach_composite_factors(
    ev: pl.DataFrame,
    first: datetime.date,
    last: datetime.date,
    d_min: int = 5,
    warmup_days: int = 70,
    root: Path = ROOT,
) -> pl.DataFrame:
    """Attach 13 Tier-1 + 7 Tier-2 composite factors + signed EOM/EOQ rebalancing flow to event frame `ev`."""
    if last >= datetime.date(2025, 1, 1):
        raise PermissionError("refused: last date reaches the holdout")
    mos = months_between(first - datetime.timedelta(days=warmup_days), last)
    caches = {s: _build_series_cache(s, mos, root=root) for s in FACTOR_M1_SYMS}

    T_arr = ev["T"].to_numpy().astype(np.int64)
    dec_arr = ev["dec_ms"].to_numpy().astype(np.int64)
    t_15 = T_arr - 15 * 60_000
    t_60 = T_arr - 60 * 60_000
    t_1d = T_arr - 24 * 3600_000

    # Tier 1 returns
    def z15(s): return _z_ret(caches.get(s), T_arr, t_15, 15, 300_000)
    def z60(s): return _z_ret(caches.get(s), T_arr, t_60, 60, 300_000)
    def z1d(s): return _z_ret(caches.get(s), T_arr, t_1d, 1440, 3 * 3600_000)
    def zd(s): return _z_ret(caches.get(s), dec_arr, T_arr, d_min, 300_000)

    # Tier 2 RTH returns (open-anchored at T -> dec_arr!)
    def zd_rth(s): return _z_ret(caches.get(s), dec_arr, T_arr, d_min, 300_000, rth_same_day=True, anchor_open_on_rth=True)

    cols: dict[str, np.ndarray] = {}
    cols["xm_em_fx_resid_dxy_r60"] = _nanmean_min([z60("USDMXN"), z60("USDZAR"), z60("USDCNH")], 2) - z60("DXY")
    cols["xm_carry_lead_sp_r15"] = _nanmean_min([z15("AUDJPY"), z15("EURJPY"), z15("GBPJPY")], 2) - z15("USA500IDXUSD")
    cols["xm_risk_fx_div_sp_rd"] = _nanmean_min(
        [zd("AUDJPY"), zd("NZDUSD"), zd("EURCHF"), -zd("USDMXN"), -zd("USDZAR"), -zd("USDNOK")], 4
    ) - zd("USA500IDXUSD")
    cols["xm_au_ag_r60"] = z60("XAUUSD") - z60("XAGUSD")
    cols["xm_cu_au_r1d"] = z1d("COPPERCMDUSD") - z1d("XAUUSD")
    cols["xm_brent_wti_r1d"] = z1d("BRENTCMDUSD") - z1d("LIGHTCMDUSD")

    periph_60 = z60("ESPIDXEUR") - 0.5 * (z60("DEUIDXEUR") + z60("FRAIDXEUR"))
    cols["xm_eu_stress_r60"] = -_nanmean_min([z60("EURCHF"), periph_60], 1)
    cols["xm_apac_vs_jp_r1d"] = 0.5 * (z1d("AUSIDXAUD") + z1d("HKGIDXHKD")) - z1d("JPNIDXJPY")

    # Tier 2 (2016+/2017+)
    cols["xm2_sector_disp_rd"] = _nanstd_min([zd_rth("XLKUSUSD"), zd_rth("XLFUSUSD"), zd_rth("XLEUSUSD")], 3)
    cols["xm2_tech_vs_cyc_rd"] = zd_rth("XLKUSUSD") - 0.5 * (zd_rth("XLFUSUSD") + zd_rth("XLEUSUSD"))
    cols["xm2_megacap_div_nq_rd"] = _nanmedian_min(
        [zd_rth("AAPLUSUSD"), zd_rth("NVDAUSUSD"), zd_rth("MSFTUSUSD"), zd_rth("AMZNUSUSD")], 3
    ) - zd_rth("USATECHIDXUSD")
    cols["xm2_gdx_vs_xau_rd"] = zd_rth("GDXUSUSD") - zd("XAUUSD")
    cols["xm2_vxx_vs_sp_rd"] = zd_rth("VXXUSUSD") + zd("USA500IDXUSD")
    cols["xm2_em_etf_vs_sp_rd"] = 0.5 * (zd_rth("EEMUSUSD") + zd_rth("FXIUSUSD")) - zd("USA500IDXUSD")
    cols["xm2_sov_rates_eq_r60"] = _nanmean_min(
        [z60("BUNDTREUR") + z60("DEUIDXEUR"), z60("UKGILTTRGBP") + z60("GBRIDXGBP")], 1
    )

    out = pl.concat([ev, pl.DataFrame(cols)], how="horizontal")

    # Attach 5 FRED macro composites strictly backward on avail_ms <= dec_ms
    fred = load_fred_group12(root=root)
    out = out.sort("dec_ms")
    for k in ("t5", "real", "nfci", "stlf", "epu"):
        out = out.join_asof(fred[k], left_on="dec_ms", right_on="avail_ms", strategy="backward").drop("avail_ms")
    out = out.with_columns(
        (0.5 * (pl.col("_nfci_z") + pl.col("_stlf_z"))).alias("dy_finstress_z3y"),
        (0.5 * (pl.col("_nfci_c") + pl.col("_stlf_c"))).alias("dy_finstress_chg4w"),
    ).drop("_nfci_z", "_stlf_z", "_nfci_c", "_stlf_c")

    # Signed EOM / EOQ rebalancing flow proxy: EOM * [MTD_SP500 - (-8 * Δy10_MTD)] (strictly <= T)
    sp_c = caches.get("USA500IDXUSD")
    if sp_c is not None and "cal_month_end" in out.columns:
        tr = fred["treasury_raw"].with_columns(
            pl.col("date").map_elements(lambda x: _next_bday_18(x, 1), return_dtype=pl.Int64).alias("avail_ms")
        ).sort("avail_ms")
        sp_cms, sp_lm = sp_c["cms"], sp_c["lmid"]
        y_av, y_v = tr["avail_ms"].to_numpy(), tr["y10"].to_numpy()
        days_list = out["day"].to_list()
        T_o = out["T"].to_numpy().astype(np.int64)
        eom_arr = out["cal_month_end"].to_numpy().astype(np.float64)
        eoq_arr = out["cal_quarter_end"].to_numpy().astype(np.float64) if "cal_quarter_end" in out.columns else np.zeros(len(days_list))
        eom_sig = np.zeros(len(days_list), dtype=np.float64)
        eoq_sig = np.zeros(len(days_list), dtype=np.float64)

        def _mtd_eq_minus_bond(t_now: int, anchor_date: datetime.date) -> float:
            t_anc = ny_ms(anchor_date, 0, 0)
            i1 = int(np.searchsorted(sp_cms, t_now, "right")) - 1
            i0 = int(np.searchsorted(sp_cms, t_anc, "right")) - 1
            j1 = int(np.searchsorted(y_av, t_now, "right")) - 1
            j0 = int(np.searchsorted(y_av, t_anc, "right")) - 1
            if i1 <= i0 or i0 < 0 or j1 < 0 or j0 < 0 or not (np.isfinite(y_v[j1]) and np.isfinite(y_v[j0])):
                return 0.0
            sp_ret = float(sp_lm[i1] - sp_lm[i0])
            bond_ret = -8.0 * float(y_v[j1] - y_v[j0]) / 100.0
            return sp_ret - bond_ret

        for idx, (d, t_now) in enumerate(zip(days_list, T_o)):
            if eom_arr[idx] > 0:
                m_start = d.replace(day=1)
                eom_sig[idx] = _mtd_eq_minus_bond(int(t_now), m_start)
            if eoq_arr[idx] > 0:
                qm = ((d.month - 1) // 3) * 3 + 1
                q_start = datetime.date(d.year, qm, 1)
                eoq_sig[idx] = _mtd_eq_minus_bond(int(t_now), q_start)
        out = out.with_columns(
            pl.Series("cal_eom_signed_flow", eom_sig),
            pl.Series("cal_eoq_signed_flow", eoq_sig),
        )

    out = out.sort("T", "symbol", "family").with_columns(pl.col(pl.Float64).fill_nan(None))
    float_cols = [c for c, t in out.schema.items() if t == pl.Float64]
    out = out.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c) for c in float_cols])
    return out
