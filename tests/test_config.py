from datetime import date

from pantryload import config


def test_week_zero_is_a_monday():
    assert config.week_start(0) == date(2023, 1, 2)
    assert config.week_start(0).weekday() == 0
    assert config.week_start(155) == date(2025, 12, 22)


def test_week_index_round_trips_for_every_weekday():
    for week in (0, 5, 77, 155):
        for offset in range(7):
            day = date.fromordinal(config.week_start(week).toordinal() + offset)
            assert config.week_index(day) == week


def test_holiday_weeks_match_the_calendar():
    weeks = config.holiday_weeks()
    assert weeks["big_game"] == [5, 57, 109]  # second Sunday of February
    assert weeks["july4"] == [26, 78, 130]
    assert weeks["thanksgiving"] == [46, 99, 151]  # fourth Thursday of November
    assert weeks["christmas"] == [51, 103, 155]


def test_all_holiday_weeks_is_the_union():
    assert len(config.all_holiday_weeks()) == 12
