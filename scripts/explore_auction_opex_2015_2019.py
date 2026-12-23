#!/usr/bin/env python3
"""
Dev-only (2015-2019) screen of two calendar-flow events, 0 ML. Grid and trade directions are fixed before the first run.

  AUC  : nominal 10Y / 30Y Treasury auctions (13:00 NY). Supply concession: bonds fall before, recover after.
         Before: short TLT, IEF, EURUSD, XAUUSD, USA500, long USDJPY. After: the opposite.
  OPEX : monthly option expiry (third Friday). Long the US indices in the expiry week, short in the week after.

Fills: M1, buy ask / sell bid at the first active bar, commission, financing by night (cfd_real unless named otherwise).
Null: every month's events are moved by a random offset (same window, asset, costs); family-wise p from the best cell.
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from goldenforest.calendar import is_bad_day, ny_ms  # noqa: E402
from goldenforest.continuous_sim import _load_symbol_m1_raw, commission_1way, financing_rate_daily  # noqa: E402
from goldenforest.fill import rollovers  # noqa: E402

D0, D1 = datetime.date(2015, 1, 1), datetime.date(2019, 12, 31)
HM = {"0935": (9, 35), "1255": (12, 55), "1305": (13, 5), "1555": (15, 55)}
# window: (entry day offset, entry time, exit day offset, exit time)
AUC_W = {"PRE3": (-3, "1555", 0, "1255"), "PRE1": (-1, "1555", 0, "1255"), "POST_ID": (0, "1305", 0, "1555"), "POST3": (0, "1305", 3, "1555")}
OPX_W = {"WEEK": (-5, "1555", 0, "1555"), "OVN": (-1, "1555", 0, "0935"), "DAY": (0, "0935", 0, "1555"), "POSTWK": (0, "1555", 5, "1555")}
AUC_A = {"TLTUSUSD": -1, "IEFUSUSD": -1, "USDJPY": 1, "EURUSD": -1, "XAUUSD": -1, "USA500IDXUSD": -1}  # side before the auction
OPX_A = ("USA500IDXUSD", "USATECHIDXUSD", "USA30IDXUSD")


def sh_events(r: np.ndarray, n_days: int) -> float:
    """Annual Sharpe of a daily series that is zero except for the event returns r."""
    r = r[np.isfinite(r)]
    if len(r) < 8:
        return float("nan")
    m = r.sum() / n_days
    return float(m / np.sqrt(((r**2).sum() - n_days * m * m) / (n_days - 1)) * np.sqrt(252))


def main() -> None:
    pan = pl.read_parquet(ROOT / "data/derived/continuous_daily_panel_2011_2019.parquet").filter((pl.col("symbol") == "XAUUSD") & (pl.col("ny_date") >= D0)).sort("ny_date")
    days = pan["ny_date"].to_list()
    y3m = pan["y3m"].to_numpy()
    n = len(days)
    pos = {d: i for i, d in enumerate(days)}
    yr = np.array([d.year for d in days])
    ym = np.array([d.year * 12 + d.month for d in days])
    months = [f"{y}-{m:02d}" for y in range(2015, 2020) for m in range(1, 13)]
    cut = int(datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

    Q: dict[str, dict] = {}
    for s in {*AUC_A, *OPX_A}:
        b = _load_symbol_m1_raw(s, months, cut)
        ts, bo, ao = (b[c].to_numpy() for c in ("ts_ms", "bid_open", "ask_open"))
        bad = np.array([is_bad_day(s, d) for d in days])
        Q[s] = {}
        for k, hm in HM.items():
            t = np.array([ny_ms(d, *hm) for d in days])
            i = np.searchsorted(ts, t)
            j = np.minimum(i, len(ts) - 1)
            ok = (i < len(ts)) & (ts[j] - t <= 15 * 60_000) & ~bad
            Q[s][k] = (np.where(ok, ts[j], -1), np.where(ok, bo[j], np.nan), np.where(ok, ao[j], np.nan))

    def table(s: str, w: tuple, side: int) -> dict[str, np.ndarray]:
        """Net return of the window for EVERY grid day used as the anchor."""
        out = {k: np.full(n, np.nan) for k in ("fut_0x", "cfd_mkp", "cfd_real")}
        (te, be, ae), (tx, bx, ax) = Q[s][w[1]], Q[s][w[3]]
        for i in range(n):
            a, z = i + w[0], i + w[2]
            if a < 0 or z >= n or (days[z] - days[a]).days > 2 * (z - a) + 3 or te[a] < 0 or tx[z] < 0:
                continue
            g = (bx[z] / ae[a] - 1) if side > 0 else (1 - ax[z] / be[a])
            g -= 2 * commission_1way(s)
            nn = rollovers(int(te[a]), int(tx[z]))
            for k in out:
                out[k][i] = g - (nn * financing_rate_daily(s, side, float(y3m[a]), k) if nn else 0.0)
        return out

    # ---- events
    au = pl.read_csv(ROOT / "research/calendar/treasury_auctions.csv", try_parse_dates=True).filter(
        (pl.col("auction_date") >= D0) & (pl.col("auction_date") <= D1) & (pl.col("inflation_index_security") == "No") & (pl.col("floating_rate") == "No"))
    ev: dict[str, np.ndarray] = {}
    for ten in ("10-Year", "30-Year"):
        a = au.filter(pl.col("original_security_term") == ten)
        a = a.filter(pl.col("announcemt_date") < pl.col("auction_date"))  # drops 2019-06-21, 11:00, announced the same day
        assert set(a["closing_time_comp"].to_list()) <= {"01:00 PM"}
        idx = [pos[d] for d in a["auction_date"].to_list() if d in pos]
        late = sum(1 for d, an in a.select("auction_date", "announcemt_date").iter_rows() if d in pos and pos[d] >= 3 and an > days[pos[d] - 3])
        print(f"{ten}: {a.height} auctions, {len(idx)} on the grid, {late} announced after the PRE3 entry day")
        ev[ten[:2] + "Y"] = np.array(idx)
    ox = []
    for y in range(2015, 2020):
        for m in range(1, 13):
            d = datetime.date(y, m, 1)
            d += datetime.timedelta(days=(4 - d.weekday()) % 7 + 14)
            if d not in pos and d.month != 12:  # Good Friday 2019: expiry on Thursday
                d -= datetime.timedelta(days=1)
            if d in pos:
                ox.append(pos[d])
    ev["OPX"] = np.array(ox)
    print("expiries:", len(ox))

    cells = {}
    for ten in ("10Y", "30Y"):
        for w, spec in AUC_W.items():
            for s, pre in AUC_A.items():
                cells[f"AUC|{ten}|{w}|{s}"] = (ten, s, spec, pre if w.startswith("PRE") else -pre)
    for w, spec in OPX_W.items():
        for s in OPX_A:
            cells[f"OPEX|ALL|{w}|{s}"] = ("OPX", s, spec, -1 if w == "POSTWK" else 1)

    tabs = {k: table(s, sp, sd) for k, (_, s, sp, sd) in cells.items()}
    rev = {k: table(s, sp, -sd)["cfd_real"] for k, (_, s, sp, sd) in cells.items()}
    rows = []
    for k, (e, *_r) in cells.items():
        R, ix = tabs[k]["cfd_real"], ev[e]
        st = int(np.argmax(np.isfinite(R)))
        nd = n - st
        r = R[ix]
        ctl = np.setdiff1d(np.arange(n), np.concatenate([ix + o for o in range(-2, 3)]))
        c = R[ctl][np.isfinite(R[ctl])]
        f = r[np.isfinite(r)]
        by = [r[yr[ix] == y] for y in range(2015, 2020)]
        top = np.sort(f)[:-3]
        rows.append({"cell": k, "side": _r[2], "n": len(f), "bp_0x": np.nanmean(tabs[k]["fut_0x"][ix]) * 1e4, "bp": f.mean() * 1e4, "med": np.median(f) * 1e4, "win": (f > 0).mean(),
                     "ctl_bp": c.mean() * 1e4, "sh_0x": sh_events(tabs[k]["fut_0x"][ix], nd), "sh_mkp": sh_events(tabs[k]["cfd_mkp"][ix], nd), "sh": sh_events(r, nd), "noT3": sh_events(top, nd),
                     "sh_rev": sh_events(rev[k][ix], nd), "by_year_bp": " ".join(f"{np.nanmean(b) * 1e4:+.0f}" if np.isfinite(b).sum() > 3 else "." for b in by)})
    T = pl.DataFrame(rows)

    rng = np.random.default_rng(0)
    names = list(cells)
    obs = T["sh"].to_numpy()
    um = np.unique(ym)
    mi = np.searchsorted(um, ym)
    st = [int(np.argmax(np.isfinite(tabs[k]["cfd_real"]))) for k in names]
    N = np.empty((2000, len(names)))
    for b in range(len(N)):
        oa, oo = rng.choice([-8, -7, -6, -5, -4, 4, 5, 6, 7, 8], len(um)), rng.choice([-10, -5, 5, 10], len(um))
        for j, k in enumerate(names):
            ix = ev[cells[k][0]]
            q = ix + (oo if k.startswith("OPEX") else oa)[mi[ix]]
            N[b, j] = sh_events(tabs[k]["cfd_real"][q[(q >= 0) & (q < n)]], n - st[j])
    p1 = ((N >= obs).sum(0) + 1) / (len(N) + 1)
    pf = np.empty(len(names))
    fam = np.array([k.split("|")[0] for k in names])
    for f in ("AUC", "OPEX"):  # studentise by cell so short histories do not dominate the maximum
        q = fam == f
        mu, sd = np.nanmean(N[:, q], 0), np.nanstd(N[:, q], 0)
        mx = np.nanmax((N[:, q] - mu) / sd, 1)
        pf[q] = [((mx >= z).sum() + 1) / (len(N) + 1) for z in (obs[q] - mu) / sd]
    T = T.with_columns(pl.Series("p_date", p1), pl.Series("p_family", pf))
    T.write_csv(ROOT / "data/derived/explore_auction_opex_2015_2019.csv")
    pl.Config.set_tbl_rows(70), pl.Config.set_tbl_width_chars(240), pl.Config.set_tbl_cols(20), pl.Config.set_float_precision(2), pl.Config.set_fmt_str_lengths(40)
    pl.Config.set_tbl_hide_column_data_types(True), pl.Config.set_tbl_formatting("ASCII_BORDERS_ONLY_CONDENSED")
    print(T)


if __name__ == "__main__":
    main()
