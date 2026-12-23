"""
Selling the volatility premium with VIX futures, Dev only (2007-04 .. 2019-11). Rules fixed and committed before the first run.

    python scripts/explore_vix_premium_2007_2019.py

Contract: the nearest monthly contract that still has at least 10 sessions to its expiry on the day it is traded.
Decision after the settlement of session t, trade at the settlement of t+1, first return t+1 -> t+2.

    CURVE   short when the next contract settles above the held one (upward curve), else flat. No model.
    MODEL   short when the held contract settles above the forecast VIX at its expiry, else flat. Forecast: walk-forward regression of
            log VIX at expiry on log VIX and log realised variance of the S&P 500 (each: last day, 5 and 22 day means), one regression
            for every remaining life, at least 500 finished targets; from 2014-01.
    ALWAYS  always short. A yardstick, not a candidate.

Size: 10% a year / max(EWMA20, expanding mean) of the contract's volatility, so quiet times do not raise the position above its long-run
size. Traded when the contract or the signal changes or the size is off by more than a quarter. Cost for each side: half a tick-wide spread
(0.025 points) plus 0.002 points of commission. No financing (futures).

Hedged: minus the causal 250-day beta of the contract to the S&P 500, held as S&P exposure, 0.5 bp for each unit traded; from 2012-10.

Fixed decision
    CURVE is kept if its net Sharpe is >= 0.50, both halves (split 2013-08-31) are positive and the hedged Sharpe is positive.
    MODEL is kept over CURVE if its Sharpe on 2014-01 .. 2019-11 is higher, both halves (split 2016-12-31) and the hedged Sharpe are positive
    and the Sharpe is >= 0.50.
    Neither: the direction is closed.
Reported next to it, not used for the decision: interval by day blocks, timing p-value (the on/off signal moved in time), drawdown, worst days,
fit with the five sleeves 2017-2019.
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

START, END = dt.date(2007, 4, 2), dt.date(2019, 12, 18)
HALF, MODEL_FROM, MODEL_HALF, HEDGE_FROM = dt.date(2013, 8, 31), dt.date(2014, 1, 1), dt.date(2016, 12, 31), dt.date(2012, 10, 1)
MIN_LIFE, TARGET, BAND, COST, HEDGE_COST = 10, 0.10, 0.25, 0.027, 0.5e-4
SLEEVES = ("FX2_MLP_SW_k0.50", "G1a_GOTOBI_S", "PF_CORE3", "BTCUSD_T4_BRK_d10", "PRE_CPI_XAUUSD")


def sharpe(v: np.ndarray) -> float:
    return float(v.mean() / v.std(ddof=1) * np.sqrt(252)) if len(v) > 2 and v.std() > 0 else float("nan")


def sessions() -> tuple[list[dt.date], np.ndarray]:
    """NYSE sessions and the UTC ms of close + 15 minutes, when VIX futures settle."""
    import exchange_calendars as ec
    c = ec.get_calendar("XNYS").schedule.loc[str(START):str(END)]
    return [d.date() for d in c.index], np.array([int(t.timestamp() * 1000) for t in c["close"]]) + 15 * 60_000


def curve(days: list[dt.date], min_life: int = MIN_LIFE) -> dict[str, np.ndarray]:
    """
    For every session i: the contract to hold when trading at i (exp[i], position of its expiry on the grid), its settlement f1[i], the next
    contract's f2[i], and the return of that same contract to the next session (r[i], i -> i+1). prev1[i], prev2[i]: settlements at i-1 of
    the contracts to hold at i, all that a decision for i may use.
    """
    x = pl.read_parquet(ROOT / "data/daily/vx_futures.parquet").filter(pl.col("settle") > 0)
    s = {(d, e): v for d, e, v in x.select("date", "expiry", "settle").iter_rows()}
    pos = {d: i for i, d in enumerate(days)}
    exps = sorted(e for e in x["expiry"].unique() if e in pos and pos[e] >= min_life)
    n = len(days)
    o = {k: np.full(n, np.nan) for k in ("exp", "f1", "f2", "r", "prev1", "prev2")}
    for i, d in enumerate(days):
        k = next((j for j, e in enumerate(exps) if pos[e] - i >= min_life), None)
        if k is None or k + 1 >= len(exps):
            break
        a, b = exps[k], exps[k + 1]
        o["exp"][i] = pos[a]
        o["f1"][i], o["f2"][i] = s.get((d, a), np.nan), s.get((d, b), np.nan)
        if i + 1 < n:
            o["r"][i] = s.get((days[i + 1], a), np.nan) / o["f1"][i] - 1
        if i:
            o["prev1"][i], o["prev2"][i] = s.get((days[i - 1], a), np.nan), s.get((days[i - 1], b), np.nan)
    return o


def sizes(r: np.ndarray, min_n: int = 60) -> np.ndarray:
    """Notional for a position traded at i, from returns finished by i-1 (r[j] ends at j+1, so j <= i-2)."""
    n, out = len(r), np.full(len(r), np.nan)
    v = tot = 0.0
    m = 0
    for i in range(2, n):
        q = r[i - 2]
        if np.isfinite(q):
            m += 1
            tot += q * q
            v = q * q if m == 1 else v + (q * q - v) * 2 / 21
        if m >= min_n:
            out[i] = TARGET / np.sqrt(252 * max(v, tot / m))
    return out


def book(on: np.ndarray, c: dict[str, np.ndarray], size: np.ndarray, cost: float = COST) -> dict[str, np.ndarray]:
    """on[i]: short when trading at i. pnl[i]: return over i -> i+1 less the trades made at i."""
    n = len(on)
    w, pnl, tc = np.zeros(n), np.zeros(n), np.zeros(n)
    cur, ex, f_old = 0.0, np.nan, np.nan
    for i in range(n):
        want = -size[i] if on[i] and np.isfinite(size[i]) and np.isfinite(c["r"][i]) else 0.0
        if ex != c["exp"][i]:  # roll: close the old contract at its price, open the new one
            if cur:
                tc[i] += abs(cur) * cost / f_old
            cur = 0.0
        if want == 0.0 or cur == 0.0 or abs(want / cur - 1) > BAND:
            if want != cur:
                tc[i] += abs(want - cur) * cost / c["f1"][i]
            cur = want
        w[i] = cur
        pnl[i] = (cur * c["r"][i] if cur else 0.0) - tc[i]
        ex = c["exp"][i]
        f_old = c["f1"][i] * (1 + c["r"][i]) if np.isfinite(c["r"][i]) else np.nan
        if cur:
            cur *= 1 + c["r"][i]
    return {"w": w, "pnl": pnl, "tc": tc}


def vix_model(vix: np.ndarray, rv: np.ndarray, life: np.ndarray, min_train: int = 500) -> np.ndarray:
    """
    fc[i]: forecast made after session i-1 of VIX at the expiry of the contract to hold at i. life[i]: sessions from i-1 to the last
    session before that expiry. A row s enters the fit only when its target s + life <= i-1.
    """
    n = len(vix)
    lv, lr = np.log(vix), np.log(rv)

    def avg(x: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n, np.nan)
        for i in range(k - 1, n):
            q = x[i - k + 1:i + 1]
            if np.isfinite(q).sum() >= 0.8 * k:
                o[i] = np.nanmean(q)
        return o

    X = np.column_stack([np.ones(n), lv, avg(lv, 5), avg(lv, 22), lr, avg(lr, 5), avg(lr, 22)])
    good = np.isfinite(X).all(1)
    fc = np.full(n, np.nan)
    for i in range(1, n):
        t = i - 1
        if not good[t] or not np.isfinite(life[i]):
            continue
        h = int(life[i])
        tr = np.flatnonzero(good[:max(t - h + 1, 0)])
        tr = tr[np.isfinite(lv[tr + h])]
        if len(tr) < min_train:
            continue
        y = lv[tr + h]
        b = np.linalg.lstsq(X[tr], y, rcond=None)[0]
        fc[i] = np.exp(X[t] @ b + np.var(y - X[tr] @ b) / 2)
    return fc


def hedge(w: np.ndarray, r: np.ndarray, sp: np.ndarray, win: int = 250) -> np.ndarray:
    """PnL of the S&P position that offsets the beta. sp[i]: S&P return i -> i+1; the beta uses returns finished by i-1."""
    n, out, last = len(w), np.zeros(len(w)), 0.0
    for i in range(win + 2, n):
        a, b = r[i - 1 - win:i - 1], sp[i - 1 - win:i - 1]
        ok = np.isfinite(a) & np.isfinite(b)
        h = 0.0
        if w[i] and ok.sum() >= 200:
            h = -w[i] * np.cov(a[ok], b[ok])[0, 1] / b[ok].var(ddof=1)
        out[i] = (h * sp[i] if np.isfinite(sp[i]) else 0.0) - HEDGE_COST * abs(h - last)
        last = h
    return out


def load() -> dict:
    from goldenforest.continuous_sim import _load_symbol_m1_raw
    from goldenforest.volforecast import realized_var
    days, ms = sessions()
    c = curve(days)
    v = pl.read_parquet(ROOT / "data/daily/vix.parquet").filter(pl.col("date") <= END)
    vm = dict(zip(v["date"].cast(pl.Date).to_list(), v["close"].to_list()))
    vix = np.array([vm.get(d) or np.nan for d in days], float)
    months = sorted({f"{d:%Y-%m}" for d in days if d >= dt.date(2011, 9, 1)})
    cut = int(dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)
    rv = realized_var("USA500IDXUSD", ms, months, cut)
    b = _load_symbol_m1_raw("USA500IDXUSD", months, cut, ROOT)
    t, p = b["close_ms"].to_numpy(), 0.5 * (b["bid_close"].to_numpy() + b["ask_close"].to_numpy())
    j = np.searchsorted(t, ms, "right") - 1
    px = np.where((j >= 0) & (ms - t[np.maximum(j, 0)] < 3_600_000), p[np.maximum(j, 0)], np.nan)
    sp = np.r_[px[1:] / px[:-1] - 1, np.nan]
    return {"days": np.array(days), "c": c, "vix": vix, "rv": rv, "sp": sp}


def signals(D: dict) -> dict[str, np.ndarray]:
    c = D["c"]
    life = c["exp"] - np.arange(len(c["exp"]))  # from i-1 to the session before expiry
    fc = vix_model(D["vix"], D["rv"], life)
    return {"CURVE": c["prev2"] > c["prev1"], "MODEL": c["prev1"] > fc, "ALWAYS": np.isfinite(c["prev1"]), "_fc": fc}


def boot(v: np.ndarray, n: int = 5000, block: int = 21) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = len(v)
    s = [sharpe(v[((rng.integers(0, m, m // block + 1)[:, None] + np.arange(block)) % m).ravel()[:m]]) for _ in range(n)]
    return tuple(np.quantile(s, [0.05, 0.95]))


def main() -> None:
    from goldenforest.validate import p_right, paired_sharpe
    D = load()
    days, c = D["days"], D["c"]
    size = sizes(c["r"])
    S = signals(D)
    live = np.isfinite(size) & np.isfinite(c["r"])
    a0, a1 = np.flatnonzero(live)[[0, -1]]
    full = (np.arange(len(days)) >= a0) & (np.arange(len(days)) <= a1)
    mod, hed = full & (days >= MODEL_FROM), full & (days >= HEDGE_FROM)
    print(f"window {days[a0]} .. {days[a1]}, {full.sum()} sessions; S&P returns missing from 2012-10: {(~np.isfinite(D['sp'][hed])).sum()}; "
          f"forecasts missing from 2014: {(~np.isfinite(S['_fc'][mod])).sum()}")
    R = {}
    for k in ("CURVE", "MODEL", "ALWAYS"):
        m = mod if k == "MODEL" else full
        b = book(S[k] & m, c, size)
        h = hedge(b["w"], c["r"], D["sp"])
        R[k] = b | {"hedged": b["pnl"] + h, "m": m}
        v, cut = b["pnl"][m], MODEL_HALF if k == "MODEL" else HALF
        eq = np.cumsum(v)
        mh = m & hed
        R[k]["stat"] = dict(sh=sharpe(v), h1=sharpe(b["pnl"][m & (days <= cut)]), h2=sharpe(b["pnl"][m & (days > cut)]), hedged=sharpe(R[k]["hedged"][mh]))
        lo, hi = boot(v)
        print(f"\n{k}: net Sharpe {R[k]['stat']['sh']:+.2f} [{lo:+.2f}, {hi:+.2f}], gross {sharpe((b['pnl'] + b['tc'])[m]):+.2f}; halves {R[k]['stat']['h1']:+.2f} / {R[k]['stat']['h2']:+.2f}; "
              f"hedged {R[k]['stat']['hedged']:+.2f} (unhedged same days {sharpe(b['pnl'][mh]):+.2f})")
        print(f"   a year {v.mean() * 252:+.1%}, vol {v.std() * 252 ** .5:.1%}, cost {b['tc'][m].mean() * 252:.1%}, in market {np.mean(b['w'][m] != 0):.0%}, max drawdown {(np.maximum.accumulate(eq) - eq).max():.1%}, worst "
              + ", ".join(f"{days[i]} {b['pnl'][i]:+.1%}" for i in np.argsort(np.where(m, b['pnl'], 9))[:3]))
        print("   by year", {y: round(sharpe(b["pnl"][m & np.array([d.year == y for d in days])]), 2) for y in range(2007, 2020) if (m & np.array([d.year == y for d in days])).sum() > 60})
        if k != "ALWAYS":
            rng, i = np.random.default_rng(1), np.flatnonzero(m)
            null = []
            for _ in range(1000):
                on = np.zeros(len(days), bool)
                on[i] = np.roll(S[k][i], int(rng.integers(60, len(i) - 60)))
                null.append(sharpe(book(on, c, size)["pnl"][m]))
            print(f"   timing p {p_right(R[k]['stat']['sh'], np.array(null)):.3f}, moved signals average {np.mean(null):+.2f}")
    cm = book(S["CURVE"] & mod, c, size)["pnl"][mod]
    am = book(S["ALWAYS"] & mod, c, size)["pnl"][mod]
    print(f"\n2014-2019: CURVE {sharpe(cm):+.2f}, MODEL {R['MODEL']['stat']['sh']:+.2f}, ALWAYS {sharpe(am):+.2f}; MODEL - CURVE {paired_sharpe(R['MODEL']['pnl'][mod], cm)}")

    def ok(s: dict) -> bool:
        return s["sh"] >= 0.5 and min(s["h1"], s["h2"], s["hedged"]) > 0

    c_ok, m_ok = ok(R["CURVE"]["stat"]), ok(R["MODEL"]["stat"]) and R["MODEL"]["stat"]["sh"] > sharpe(cm)
    print("DECISION:", "keep MODEL" if m_ok else "keep CURVE" if c_ok else "close the direction", f"(CURVE passes {c_ok}, MODEL passes and beats CURVE {m_ok})")

    import run_trial_int1_btc_fomc_oos as A
    z = np.load(ROOT / "data/derived/fixes_5sleeves_2017_2019.npz", allow_pickle=True)
    g = [dt.date.fromisoformat(str(d)[:10]) for d in z["dates"]]
    five = [z[f"{s}__cfd_real"] for s in SLEEVES]

    def combo(L: list) -> str:
        return f"InvVol {sharpe(A._inv_vol_series(L, 120)):+.2f}, EW {sharpe(np.mean([x / x.std(ddof=1) for x in L], 0)):+.2f}"

    print("\nfive sleeves 2017-2019:", combo(five))
    for k in ("CURVE", "MODEL"):
        for tag in ("pnl", "hedged"):
            q = dict(zip(days[1:], R[k][tag][:-1]))  # booked on the day the return ends
            v = np.array([q.get(d, 0.0) for d in g])
            print(f"  + {k} {tag}: alone {sharpe(v):+.2f}, correlations", [round(float(np.corrcoef(v, x)[0, 1]), 2) for x in five], combo(five + [v]))
    np.savez_compressed(ROOT / "data/derived/vix_premium_2007_2019.npz", days=np.array([str(d) for d in days]), **{f"{k}_{t}": R[k][t] for k in R for t in ("w", "pnl", "tc", "hedged")}, fc=S["_fc"])


if __name__ == "__main__":
    main()
