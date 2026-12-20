"""
FX trading calendar.

The FX trading day rolls at 17:00 America/New_York (DST aware): a tick at or after 17:00 NY belongs to the next
trading day. Swap / overnight financing is charged on a position held through a rollover; the Wednesday rollover
charges three nights (spot settles T+2, so it covers the weekend). Index CFDs follow the same 17:00 NY rollover at
most brokers; their weekend charge day differs by broker, so `triple_weekday` is a parameter.
"""

import datetime
import functools
from zoneinfo import ZoneInfo

import numpy as np

NY = ZoneInfo("America/New_York")
UTC = datetime.timezone.utc
ROLL_HOUR = 17
WEDNESDAY = 2


def _ny(ms: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(ms / 1000, UTC).astimezone(NY)


def trading_day(ms: int) -> datetime.date:
    """Trading day of a UTC millisecond timestamp: the NY calendar date, plus one day from 17:00 NY on."""
    t = _ny(ms)
    d = t.date()
    return d + datetime.timedelta(days=1) if t.hour >= ROLL_HOUR else d


def trading_days(ms: np.ndarray) -> np.ndarray:
    """Vectorised `trading_day` (as numpy datetime64[D])."""
    return np.array([np.datetime64(trading_day(int(x)), "D") for x in ms])


def rollover_ms(day: datetime.date) -> int:
    """UTC ms of the 17:00 NY rollover that closes trading day `day` (it falls on NY date `day`)."""
    t = datetime.datetime(day.year, day.month, day.day, ROLL_HOUR, tzinfo=NY)
    return int(t.timestamp() * 1000)


def swap_nights(entry_ms: int, exit_ms: int, triple_weekday: int = WEDNESDAY) -> int:
    """
    Nights of swap for a position open over [entry_ms, exit_ms): each rollover strictly after the entry and at or
    before the exit counts 1, the one on `triple_weekday` (NY date) counts 3. Weekend days have no rollover.
    """
    if exit_ms <= entry_ms:
        return 0
    nights = 0
    day = trading_day(entry_ms)  # the first rollover that can fall inside is the one closing this trading day
    while True:
        r = rollover_ms(day)
        if r > exit_ms:
            break
        if r > entry_ms and day.weekday() < 5:
            nights += 3 if day.weekday() == triple_weekday else 1
        day += datetime.timedelta(days=1)
    return nights


# ---------------------------------------------------------------- US federal holidays (publication lags)

def _nth_weekday(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """n-th `weekday` (0 = Monday) of the month; n = -1 is the last."""
    if n > 0:
        d = datetime.date(year, month, 1)
        d += datetime.timedelta(days=(weekday - d.weekday()) % 7)
        return d + datetime.timedelta(weeks=n - 1)
    d = (datetime.date(year, month, 28) + datetime.timedelta(days=4)).replace(day=1) - datetime.timedelta(days=1)
    return d - datetime.timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: datetime.date) -> datetime.date:
    return d - datetime.timedelta(days=1) if d.weekday() == 5 else d + datetime.timedelta(days=1) if d.weekday() == 6 else d


def us_federal_holidays(year: int) -> set[datetime.date]:
    """Observed US federal holidays (5 U.S.C. 6103) of `year`: the days federal agencies (CFTC, the Fed) do not publish.
    Juneteenth from 2021. One-off closures (national days of mourning) are not included."""
    fixed = [(1, 1), (7, 4), (11, 11), (12, 25)] + ([(6, 19)] if year >= 2021 else [])
    days = {_observed(datetime.date(year, m, d)) for m, d in fixed}
    days |= {_nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3), _nth_weekday(year, 5, 0, -1),
             _nth_weekday(year, 9, 0, 1), _nth_weekday(year, 10, 0, 2), _nth_weekday(year, 11, 3, 4)}
    nxt = _observed(datetime.date(year + 1, 1, 1))  # New Year on a Saturday is observed on Dec 31
    if nxt.year == year:
        days.add(nxt)
    return days


def is_us_business_day(d: datetime.date) -> bool:
    return d.weekday() < 5 and d not in us_federal_holidays(d.year)


def add_us_business_days(d: datetime.date, n: int) -> datetime.date:
    """The n-th US business day after d (n >= 1)."""
    while n > 0:
        d += datetime.timedelta(days=1)
        if is_us_business_day(d):
            n -= 1
    return d


def ny_ms(day: datetime.date, hour: int, minute: int = 0) -> int:
    """UTC ms of hour:minute New York time on NY date `day`."""
    return int(datetime.datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY).timestamp() * 1000)


# ---------------------------------------------------------------- exchange sessions and skipped days

CAL_START, CAL_END = "2008-01-01", "2030-12-31"


@functools.lru_cache(maxsize=1)
def _xnys() -> tuple[frozenset, frozenset]:
    """NYSE sessions and early-close dates (exchange_calendars XNYS: holidays, 13:00 closes, one-off closures)."""
    import exchange_calendars as xc
    cal = xc.get_calendar("XNYS", start=CAL_START, end=CAL_END)
    return (frozenset(d.date() for d in cal.sessions), frozenset(d.date() for d in cal.early_closes))


def _good_friday(year: int) -> datetime.date:
    a, b, c = year % 19, year // 100, year % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * l) // 451
    easter = datetime.date(year, (h + l - 7 * m + 114) // 31, (h + l - 7 * m + 114) % 31 + 1)
    return easter - datetime.timedelta(days=2)


def _check_range(d: datetime.date) -> None:
    if not (datetime.date.fromisoformat(CAL_START) <= d <= datetime.date.fromisoformat(CAL_END)):
        raise ValueError(f"{d} is outside the exchange calendar range {CAL_START}..{CAL_END}")


def is_nyse_session(d: datetime.date) -> bool:
    """NYSE is open on NY date d (a weekday that is no holiday or one-off closure)."""
    _check_range(d)
    return d in _xnys()[0]


def is_nyse_early_close(d: datetime.date) -> bool:
    """NYSE closes early (13:00 NY) on d."""
    _check_range(d)
    return d in _xnys()[1]


def is_us_bond_holiday(d: datetime.date) -> bool:
    """US bond market closed or thin: federal holidays (Columbus and Veterans Day included) and Good Friday.
    Approximates the SIFMA recommendation (which sometimes sets an early close instead on Good Friday)."""
    return d in us_federal_holidays(d.year) or d == _good_friday(d.year)


def is_year_end(d: datetime.date) -> bool:
    """December 22 .. January 2."""
    return (d.month == 12 and d.day >= 22) or (d.month == 1 and d.day <= 2)


def skip_day(d: datetime.date, market: str = "index") -> bool:
    """
    A NY date on which no event is taken (PLAN section 3): volatility is known in advance to be low and liquidity thin.
    Weekends; NYSE closures; NYSE early closes; December 22 .. January 2. market="fx" (FX and gold) adds US bond holidays.
    Measured on the development domain 2015-2024, 09:30-13:00 NY: sigma x0.3 on NYSE closures, x0.6-0.7 on early
    closes and the year-end days; USDJPY x0.67 on Columbus and Veterans Day.
    """
    if market not in ("index", "fx"):
        raise ValueError(market)
    if d.weekday() >= 5 or not is_nyse_session(d) or is_nyse_early_close(d) or is_year_end(d):
        return True
    return market == "fx" and is_us_bond_holiday(d)


# ---------------------------------------------------------------- data defects

@functools.lru_cache(maxsize=1)
def _bad_days() -> frozenset:
    import csv
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "research" / "calendar" / "bad_days.csv"
    if not f.exists():
        return frozenset()
    with f.open(encoding="utf-8") as h:
        return frozenset((r["symbol"], datetime.date.fromisoformat(r["day"])) for r in csv.DictReader(h))


def is_bad_day(symbol: str, d: datetime.date) -> bool:
    """True for a symbol-day listed in research/calendar/bad_days.csv (scripts/build_bad_days.py): feed outage or
    flickering quotes in the core window."""
    return (symbol, d) in _bad_days()
