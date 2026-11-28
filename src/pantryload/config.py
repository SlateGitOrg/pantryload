"""Constants shared by the simulator and the analysis."""

from __future__ import annotations

from datetime import date, timedelta

START = date(2023, 1, 2)  # a Monday
N_WEEKS = 156
PERIOD = 52.18  # weeks per year used by the Fourier terms
FOURIER_K = 3
POST_WINDOW = 2  # weeks after the last promoted week
PRE_WEEKS = 4  # weeks before an event used by the naive method
FUNDED_SHARE = 0.70  # share of the TPR discount the manufacturer funds
RETAILERS = ("R1", "R2", "R3")
HOLIDAYS = ("big_game", "july4", "thanksgiving", "christmas")


def week_start(week: int) -> date:
    """Monday of week index ``week`` (0 is the week of ``START``)."""
    return START + timedelta(weeks=week)


def week_index(day: date) -> int:
    """Index of the Monday-based week that contains ``day``."""
    return (day - START).days // 7


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def holiday_weeks() -> dict[str, list[int]]:
    """Week indices of the four holiday weeks inside the horizon, by holiday."""
    out: dict[str, list[int]] = {name: [] for name in HOLIDAYS}
    for year in range(START.year, START.year + N_WEEKS // 52 + 2):
        days = {
            "big_game": _nth_weekday(year, 2, 6, 2),  # second Sunday of February
            "july4": date(year, 7, 4),
            "thanksgiving": _nth_weekday(year, 11, 3, 4),  # fourth Thursday of November
            "christmas": date(year, 12, 25),
        }
        for name, day in days.items():
            w = week_index(day)
            if 0 <= w < N_WEEKS:
                out[name].append(w)
    return out


def all_holiday_weeks() -> set[int]:
    return {w for weeks in holiday_weeks().values() for w in weeks}
