"""
Fill simulation of one trade on bid/ask ticks (PLAN section 4).

Rules (pessimistic where the data cannot tell):
- An order placed at decision time t is live from t + latency_ms. A market entry fills at the first tick at or after
  that time: a buy at its ask, a sell at its bid.
- A limit entry fills only when the opposite side trades through the limit by at least one tick (buy: ask <= limit -
  tick; sell: bid >= limit + tick), at the limit price; the position in the queue is unknown, so touching is not
  enough. An unfilled limit expires at the entry deadline.
- Take-profit is a resting limit: a long exits when bid >= tp + tick, at tp (a short when ask <= tp - tick).
- Stop-loss is a stop market order: a long triggers when bid <= sl and fills at the worst bid from the trigger tick
  through trigger + stop_latency_ms (a short: ask >= sl, worst ask).
- If the take-profit and the stop could both be met on the same tick, the stop wins. Ticks are processed in time
  order; ticks with the same millisecond are processed in file order.
- Time exit: at the first tick at or after exit_ms, at the bid for a long and the ask for a short. Callers set exit_ms
  to respect the rules of section 3 (flat before 16:00 NY, no holding through the rollover or a weekend); helpers below.
- Costs: commission is charged per side as a fraction of notional (USD per million / 1e6); swap per rollover crossed.
  The trade's return is the price return of the position minus these, as a fraction of the entry notional.

`simulate` (numpy) and `simulate_reference` (plain loop, the specification) must agree; tests/test_fill.py checks it.
"""

from __future__ import annotations

import dataclasses
import datetime
from zoneinfo import ZoneInfo

import numpy as np

NY = ZoneInfo("America/New_York")


@dataclasses.dataclass(frozen=True)
class Order:
    side: int                       # +1 long, -1 short
    decision_ms: int
    exit_ms: int                    # time exit (latest exit)
    limit: float | None = None      # None: market entry
    entry_deadline_ms: int | None = None  # limit entries: cancel if not filled by then (default exit_ms)
    tp: float | None = None
    sl: float | None = None


@dataclasses.dataclass(frozen=True)
class Costs:
    tick: float                     # minimum price increment used for the trade-through rule
    commission_per_m: float = 37.5  # USD per million notional per side (Dukascopy >= $25k, indices/metals)
    swap_per_night: float = 0.0     # fraction of notional per rollover crossed, sign included (negative = paid)
    latency_ms: int = 1000
    stop_latency_ms: int = 1000


@dataclasses.dataclass(frozen=True)
class Fill:
    filled: bool
    entry_ms: int | None = None
    entry_px: float | None = None
    exit_ms: int | None = None
    exit_px: float | None = None
    reason: str = "no_fill"         # tp, sl, time, no_fill, no_data
    gross: float = 0.0              # side * (exit - entry) / entry
    cost: float = 0.0               # commission both sides + swap (positive = cost)
    net: float = 0.0


def rollovers(entry_ms: int, exit_ms: int) -> int:
    """Number of 17:00 New York rollovers in (entry_ms, exit_ms]."""
    a = datetime.datetime.fromtimestamp(entry_ms / 1000, NY)
    b = datetime.datetime.fromtimestamp(exit_ms / 1000, NY)
    n, d = 0, a.date()
    while True:
        r = datetime.datetime(d.year, d.month, d.day, 17, tzinfo=NY)
        if r > b:
            return n
        if r > a:
            n += 1
        d += datetime.timedelta(days=1)


def in_rollover(decision_ms: int, close_hm: tuple[int, int] = (15, 59), reopen_hm: tuple[int, int] = (18, 0)) -> bool:
    """True when the decision falls between close_hm and reopen_hm New York time: no new trade then."""
    d = datetime.datetime.fromtimestamp(decision_ms / 1000, NY)
    return close_hm <= (d.hour, d.minute) < reopen_hm


def flat_by(decision_ms: int, horizon_min: int, close_hm: tuple[int, int] = (15, 59)) -> int:
    """exit_ms for a horizon, cut at the next close_hm New York time (default one minute before 16:00): no trade is held
    through the 16:00-18:00 NY rollover, and so not over a weekend either. A decision after close_hm is cut at the next
    day's close_hm (callers skip decisions inside the rollover, see in_rollover)."""
    t = decision_ms + horizon_min * 60_000
    d = datetime.datetime.fromtimestamp(decision_ms / 1000, NY)
    cut = datetime.datetime(d.year, d.month, d.day, *close_hm, tzinfo=NY)
    if decision_ms >= cut.timestamp() * 1000:
        nd = d.date() + datetime.timedelta(days=1)
        cut = datetime.datetime(nd.year, nd.month, nd.day, *close_hm, tzinfo=NY)
    return min(t, int(cut.timestamp() * 1000))


def _finish(o: Order, c: Costs, e_ms, e_px, x_ms, x_px, reason) -> Fill:
    gross = float(o.side * (x_px - e_px) / e_px)
    cost = 2 * c.commission_per_m / 1e6 - c.swap_per_night * rollovers(e_ms, x_ms)
    return Fill(True, int(e_ms), float(e_px), int(x_ms), float(x_px), reason, gross, cost, gross - cost)


def simulate_reference(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray, o: Order, c: Costs) -> Fill:
    live = o.decision_ms + c.latency_ms
    deadline = o.exit_ms if o.entry_deadline_ms is None else min(o.entry_deadline_ms, o.exit_ms)
    n = len(ts)
    i = 0
    while i < n and ts[i] < live:
        i += 1
    entry = None
    while i < n:
        if o.limit is None:
            if ts[i] > o.exit_ms:
                return Fill(False, reason="no_data")
            entry = (ts[i], ask[i] if o.side > 0 else bid[i])
            break
        if ts[i] > deadline:
            return Fill(False)
        if o.side > 0 and ask[i] <= o.limit - c.tick or o.side < 0 and bid[i] >= o.limit + c.tick:
            entry = (ts[i], o.limit)
            break
        i += 1
    if entry is None:
        return Fill(False, reason="no_data" if o.limit is None else "no_fill")
    e_ms, e_px = entry
    j = i + 1 if o.limit is None else i + 1
    # the entry tick itself cannot also exit
    while j < n:
        if ts[j] >= o.exit_ms:
            return _finish(o, c, e_ms, e_px, ts[j], bid[j] if o.side > 0 else ask[j], "time")
        mine = bid[j] if o.side > 0 else ask[j]
        if o.sl is not None and (o.side > 0 and mine <= o.sl or o.side < 0 and mine >= o.sl):
            worst, k = mine, j
            while k < n and ts[k] <= ts[j] + c.stop_latency_ms:
                v = bid[k] if o.side > 0 else ask[k]
                worst = min(worst, v) if o.side > 0 else max(worst, v)
                k += 1
            return _finish(o, c, e_ms, e_px, ts[j], worst, "sl")
        if o.tp is not None and (o.side > 0 and bid[j] >= o.tp + c.tick or o.side < 0 and ask[j] <= o.tp - c.tick):
            return _finish(o, c, e_ms, e_px, ts[j], o.tp, "tp")
        j += 1
    return Fill(False, int(e_ms), float(e_px), reason="no_data")  # ran out of ticks before the exit


def simulate(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray, o: Order, c: Costs) -> Fill:
    live = o.decision_ms + c.latency_ms
    deadline = o.exit_ms if o.entry_deadline_ms is None else min(o.entry_deadline_ms, o.exit_ms)
    i0 = int(np.searchsorted(ts, live, "left"))
    if i0 >= len(ts):
        return Fill(False, reason="no_data" if o.limit is None else "no_fill")
    if o.limit is None:
        if ts[i0] > o.exit_ms:
            return Fill(False, reason="no_data")
        i = i0
        e_px = ask[i] if o.side > 0 else bid[i]
    else:
        i1 = int(np.searchsorted(ts, deadline, "right"))
        seg = ask[i0:i1] <= o.limit - c.tick if o.side > 0 else bid[i0:i1] >= o.limit + c.tick
        if not seg.any():
            return Fill(False)
        i = i0 + int(seg.argmax())
        e_px = o.limit
    e_ms = ts[i]
    j0 = i + 1
    jx = int(np.searchsorted(ts, o.exit_ms, "left"))
    jx = max(jx, j0)
    mine = bid[j0:jx] if o.side > 0 else ask[j0:jx]
    first = jx - j0
    hit_sl = hit_tp = first
    if o.sl is not None and first:
        m = mine <= o.sl if o.side > 0 else mine >= o.sl
        if m.any():
            hit_sl = int(m.argmax())
    if o.tp is not None and first:
        m = bid[j0:jx] >= o.tp + c.tick if o.side > 0 else ask[j0:jx] <= o.tp - c.tick
        if m.any():
            hit_tp = int(m.argmax())
    if hit_sl < first and hit_sl <= hit_tp:
        j = j0 + hit_sl
        k = int(np.searchsorted(ts, ts[j] + c.stop_latency_ms, "right"))
        win = bid[j:k] if o.side > 0 else ask[j:k]
        return _finish(o, c, e_ms, e_px, ts[j], win.min() if o.side > 0 else win.max(), "sl")
    if hit_tp < first:
        return _finish(o, c, e_ms, e_px, ts[j0 + hit_tp], o.tp, "tp")
    if jx < len(ts):
        return _finish(o, c, e_ms, e_px, ts[jx], bid[jx] if o.side > 0 else ask[jx], "time")
    return Fill(False, int(e_ms), float(e_px), reason="no_data")
