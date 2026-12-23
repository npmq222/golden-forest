"""
One panel and one score for every hand-made feature, FX, gold and indices, minutes to a week.

Panel (scripts/build_feature_lab.py): a 5-minute grid, Sunday 17:00 to Friday 17:00 New York. Row i is known at t[i] (UTC ms, end of the bar).
    bid, ask    last quote of the bar (NaN when there was none)
    hi, lo      highest and lowest one-minute mid of the bar        rv   sum of squared one-minute log returns of the bar
    sig         daily volatility from the 24-hour returns up to the last finished 17:00 New York (EWMA, 20 days)
    bid1, ask1  the quote one minute later: fills only, never a feature
    week, slot  week number and 5-minute slot of the week in New York time, so that slot k is the same weekday and clock in every week

A feature is a list of decisions: rows `i`, symbols `s`, values `v` (positive = the price should rise; the size is the conviction).
Holding time `h`: minutes as int, or "close" (15:55 New York), "1d", "2d", "5d" (same clock, that many weekdays later).

    evaluate(P, i, s, v, h, first, last)
        ic      uncentred correlation of v with the mid return in units of sig, entry and exit one minute after the row
        p       share of whole-week shifts of the outcomes with an ic at least as high (weekday, clock and cross-section are kept)
        years   ic by year        gross, net   bp for each trade in the direction of v; net pays both spreads, commission and financing
        strong  gross and net for the half of the decisions with the larger |v|
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FIELDS = ("bid", "ask", "hi", "lo", "rv", "sig", "bid1", "ask1")
SLOTS = 5 * 288
NIGHT_BP = 0.6  # financing markup for one night, both directions (about 2% a year)
COMMISSION_BP = {"fx": 0.25, "metal": 0.375, "index": 0.0}  # each side


def kind(sym: str) -> str:
    return "metal" if sym.startswith(("XAU", "XAG")) else "index" if "IDX" in sym else "fx"


@dataclass
class Panel:
    t: np.ndarray
    week: np.ndarray
    slot: np.ndarray
    date: np.ndarray  # New York date of the bar end, datetime64[D]
    minute: np.ndarray  # New York minute of the day of the bar end
    symbols: list[str]
    f: dict[str, np.ndarray]  # field -> rows x symbols

    def __getattr__(self, k: str) -> np.ndarray:
        try:
            return self.__dict__["f"][k]
        except KeyError:
            raise AttributeError(k) from None

    def s(self, sym: str) -> int:
        return self.symbols.index(sym)

    def mid(self, sym: str) -> np.ndarray:
        j = self.s(sym)
        return 0.5 * (self.f["bid"][:, j].astype(float) + self.f["ask"][:, j])

    def upto(self, n: int) -> Panel:
        """The first n rows: what was known at row n-1 (bid1 and ask1 of that row excepted)."""
        return Panel(self.t[:n], self.week[:n], self.slot[:n], self.date[:n], self.minute[:n], self.symbols, {k: v[:n] for k, v in self.f.items()})


def load(folder: str | Path) -> Panel:
    d = Path(folder)
    g = np.load(d / "grid.npz")
    return Panel(g["t"], g["week"], g["slot"], g["date"], g["minute"], json.loads((d / "symbols.json").read_text()),
                 {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in FIELDS})


def _rows(P: Panel) -> np.ndarray:
    """week x slot -> row; the grid is complete, so this is arithmetic."""
    w0 = int(P.week[0])
    r = np.full((int(P.week[-1]) - w0 + 1, SLOTS), -1, np.int64)
    r[P.week - w0, P.slot] = np.arange(len(P.t))
    return r


def exit_rows(P: Panel, i: np.ndarray, h: int | str) -> tuple[np.ndarray, np.ndarray]:
    """(exit row or -1, nights held)."""
    i = np.asarray(i)
    r, w, k = _rows(P), P.week[i] - P.week[0], P.slot[i].astype(np.int64)
    day = k // 288  # 0: Sunday 17:00 to Monday 17:00
    if h == "close":
        q = day * 288 + (15 * 60 + 55 + 7 * 60) // 5 - 1  # slot q ends (q + 1) * 5 minutes after 17:00
        ok, nights = q > k, np.zeros(len(i))
    elif isinstance(h, str):
        n = int(h[:-1])
        q = k + n * 288
        ok, nights = np.ones(len(i), bool), np.full(len(i), float(n)) + 2.0 * (q >= SLOTS)
    else:
        q = k + int(h) // 5
        ok, nights = (q < SLOTS) & (q // 288 == day), np.zeros(len(i))  # intraday trades do not cross 17:00
    w, q = w + q // SLOTS, q % SLOTS
    ok &= w < len(r)
    return np.where(ok, r[np.minimum(w, len(r) - 1), q], -1), nights


def outcomes(P: Panel, i: np.ndarray, s: np.ndarray, h: int | str) -> dict[str, np.ndarray]:
    """z: mid return / sig. up, dn: net bp of a long and of a short. mid: mid return in bp. NaN where a quote is missing."""
    i, s = np.asarray(i), np.asarray(s)
    j, nights = exit_rows(P, i, h)
    ok = j >= 0
    j = np.where(ok, j, 0)
    b0, a0, b1, a1 = (P.f[k][r, s].astype(float) for k, r in (("bid1", i), ("ask1", i), ("bid1", j), ("ask1", j)))
    m0 = 0.5 * (a0 + b0)
    r = np.where(ok, 0.5 * (a1 + b1) / m0 - 1, np.nan)
    fee = 2 * np.array([COMMISSION_BP[kind(x)] for x in P.symbols])[s] + NIGHT_BP * nights
    return {"z": r / P.f["sig"][i, s], "mid": 1e4 * r, "up": 1e4 * (b1 - a0) / m0 - fee + 0 * r, "dn": 1e4 * (b0 - a1) / m0 - fee + 0 * r}


def _ic(v: np.ndarray, z: np.ndarray) -> float:
    ok = np.isfinite(z)
    v, z = v[ok], np.clip(z[ok], -6, 6)
    d = np.sqrt((v @ v) * (z @ z))
    return float(v @ z / d) if d > 0 else float("nan")


def evaluate(P: Panel, i, s, v, h: int | str, first: str, last: str, min_shift: int = 6, min_n: int = 30) -> dict:
    i, s, v = np.asarray(i, np.int64), np.asarray(s, np.int64), np.asarray(v, float)
    d = P.date[i]
    k = np.isfinite(v) & (v != 0) & (d >= np.datetime64(first)) & (d <= np.datetime64(last))
    i, s, v, d = i[k], s[k], v[k], d[k]
    if len(i) < min_n:
        return {"n": int(len(i))}
    v = np.clip(v / np.sqrt(np.mean(v**2)), -4, 4)
    o = outcomes(P, i, s, h)
    ic = _ic(v, o["z"])
    # null: the same decisions in other weeks of the same period
    r, w0, w, slot = _rows(P), int(P.week[0]), P.week[i], P.slot[i]
    a, b = int(P.week[np.searchsorted(P.date, np.datetime64(first))]), int(P.week[np.searchsorted(P.date, np.datetime64(last), "right") - 1])
    n = b - a + 1
    null = []
    for c in range(min_shift, n - min_shift + 1):
        q = r[(w - a + c) % n + a - w0, slot]
        z = np.full(len(q), np.nan)
        z[q >= 0] = outcomes(P, q[q >= 0], s[q >= 0], h)["z"]
        null.append(_ic(v, z))
    null = np.array(null)
    up = v > 0
    g, net = np.where(up, o["mid"], -o["mid"]), np.where(up, o["up"], o["dn"])
    big = np.abs(v) >= np.median(np.abs(v))
    y = d.astype("datetime64[Y]").astype(int) + 1970
    return {"n": int(np.isfinite(o["z"]).sum()), "days": int(len(np.unique(d))), "ic": round(ic, 4),
            "p": round(float((1 + np.sum(null >= ic)) / (1 + len(null))), 4), "null_mean": round(float(null.mean()), 4), "null_sd": round(float(null.std()), 4),
            "years": {int(q): round(_ic(v[y == q], o["z"][y == q]), 3) for q in np.unique(y)},
            "gross": round(float(np.nanmean(g)), 2), "net": round(float(np.nanmean(net)), 2),
            "strong_gross": round(float(np.nanmean(g[big])), 2), "strong_net": round(float(np.nanmean(net[big])), 2)}


def check_causal(P: Panel, build, cuts: tuple[float, ...] = (0.45, 0.7, 0.9)) -> None:
    """build(P) -> {name: (i, s, v, h)}. Rows decided before a cut must not change when everything after the cut is gone."""
    full = build(P)
    for c in cuts:
        n = int(len(P.t) * c)
        part = build(P.upto(n))
        for name, (i, s, v, _h) in full.items():
            i, s, v = np.asarray(i), np.asarray(s), np.asarray(v, float)
            k = i < n
            i2, s2, v2 = (np.asarray(x) for x in part[name][:3])
            a, b = np.lexsort((s[k], i[k])), np.lexsort((s2, i2))
            if not (len(a) == len(b) and np.array_equal(i[k][a], i2[b]) and np.array_equal(s[k][a], s2[b])
                    and np.allclose(v[k][a], np.asarray(v2, float)[b], rtol=1e-6, atol=1e-9, equal_nan=True)):
                raise AssertionError(f"{name}: values before row {n} change when later data is removed")


def score(P: Panel, i, s, v, h, name: str, ledger: str | Path, first: str = "2012-01-01", last: str = "2016-12-31") -> dict:
    """evaluate() plus one line in a ledger: every configuration that was looked at counts."""
    out = {"name": name, "h": h} | evaluate(P, i, s, v, h, first, last)
    with Path(ledger).open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out) + "\n")
    return out
