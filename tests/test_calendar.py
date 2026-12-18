import datetime

from goldenforest.calendar import rollover_ms, swap_nights, trading_day

UTC = datetime.timezone.utc


def ms(*a):
    return int(datetime.datetime(*a, tzinfo=UTC).timestamp() * 1000)


def test_trading_day_rolls_at_17_ny_with_dst():
    # summer (EDT, UTC-4): 17:00 NY = 21:00 UTC
    assert trading_day(ms(2024, 7, 10, 20, 59)) == datetime.date(2024, 7, 10)
    assert trading_day(ms(2024, 7, 10, 21, 0)) == datetime.date(2024, 7, 11)
    # winter (EST, UTC-5): 17:00 NY = 22:00 UTC
    assert trading_day(ms(2024, 1, 10, 21, 30)) == datetime.date(2024, 1, 10)
    assert trading_day(ms(2024, 1, 10, 22, 0)) == datetime.date(2024, 1, 11)


def test_rollover_ms():
    assert rollover_ms(datetime.date(2024, 7, 10)) == ms(2024, 7, 10, 21)
    assert rollover_ms(datetime.date(2024, 1, 10)) == ms(2024, 1, 10, 22)


def test_swap_nights_counts_wednesday_triple_and_skips_weekend():
    assert swap_nights(ms(2024, 7, 9, 20), ms(2024, 7, 9, 22)) == 1  # Tue rollover
    assert swap_nights(ms(2024, 7, 10, 20), ms(2024, 7, 10, 22)) == 3  # Wed rollover
    assert swap_nights(ms(2024, 7, 10, 12), ms(2024, 7, 10, 20)) == 0  # intraday
    # Fri 20:00 UTC -> Mon 12:00 UTC: only Friday's rollover (Sat, Sun have none)
    assert swap_nights(ms(2024, 7, 12, 20), ms(2024, 7, 15, 12)) == 1
    # Mon -> Fri same hour: Mon 1 + Tue 1 + Wed 3 + Thu 1
    assert swap_nights(ms(2024, 7, 8, 12), ms(2024, 7, 12, 12)) == 6
    assert swap_nights(ms(2024, 7, 10, 22), ms(2024, 7, 10, 21)) == 0
