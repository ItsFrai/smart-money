"""
NYSE trading-day helpers with no extra dependencies.

Used by the CI quality gate (quality_gate.py) to decide which session's close the
build must contain, and by build_static_site.py to give the browser the holiday
list it needs for the "data is late" banner.

Rules follow the NYSE full-day holiday schedule: New Year's Day, Martin Luther King Jr.
Day, Washington's Birthday, Good Friday, Memorial Day, Juneteenth, Independence Day,
Labor Day, Thanksgiving and Christmas. A Saturday holiday is observed the Friday before,
a Sunday holiday the Monday after, except that NYSE does not close for New Year's Day
when 1 January falls on a Saturday. Early-close days (1 PM) still produce a daily bar,
so they count as normal sessions. One-off closures (for example a national day of
mourning) are not predictable: add them to EXTRA_CLOSURES when announced.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")

# Daily bars from Yahoo settle shortly after the 16:00 ET close. Before this time,
# the latest *completed* session is the previous trading day.
SESSION_DATA_READY_ET = time(16, 30)

# Unscheduled full-day closures, as ISO dates.
EXTRA_CLOSURES: frozenset[str] = frozenset()


def _easter_sunday(year: int) -> date:
    """Gregorian Easter (Anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th (1-based) weekday (Mon=0) of a month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    nxt = date(year + (month // 12), month % 12 + 1, 1)
    last = nxt - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def nyse_holidays(year: int) -> set[date]:
    """Full-day NYSE closures observed in calendar `year`."""
    hol: set[date] = set()
    new_year = date(year, 1, 1)
    if new_year.weekday() != 5:  # Saturday New Year's Day is not observed on the Friday before
        hol.add(_observed(new_year))
    hol.add(_nth_weekday(year, 1, 0, 3))   # MLK Day
    hol.add(_nth_weekday(year, 2, 0, 3))   # Washington's Birthday
    hol.add(_easter_sunday(year) - timedelta(days=2))  # Good Friday
    hol.add(_last_weekday(year, 5, 0))     # Memorial Day
    if year >= 2022:
        hol.add(_observed(date(year, 6, 19)))  # Juneteenth
    hol.add(_observed(date(year, 7, 4)))
    hol.add(_nth_weekday(year, 9, 0, 1))   # Labor Day
    hol.add(_nth_weekday(year, 11, 3, 4))  # Thanksgiving
    hol.add(_observed(date(year, 12, 25)))
    for iso in EXTRA_CLOSURES:
        d = date.fromisoformat(iso)
        if d.year == year:
            hol.add(d)
    return hol


def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def previous_trading_day(d: date) -> date:
    d = d - timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def last_completed_session(now: datetime | None = None) -> date:
    """
    The most recent session whose daily close should be available at `now`.
    A naive `now` is treated as UTC.
    """
    if now is None:
        now = datetime.now(tz=NY_TZ)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=ZoneInfo("UTC"))
    now_et = now.astimezone(NY_TZ)
    today = now_et.date()
    if is_trading_day(today) and now_et.time() >= SESSION_DATA_READY_ET:
        return today
    return previous_trading_day(today)


def sessions_between(older: date, newer: date) -> int:
    """Number of trading sessions after `older` up to and including `newer` (0 if older >= newer)."""
    n = 0
    d = older
    while d < newer:
        d += timedelta(days=1)
        if is_trading_day(d):
            n += 1
    return n


def holiday_list(years: list[int]) -> list[str]:
    """Sorted ISO holiday dates for the given years (for the browser's late-data banner)."""
    out: set[date] = set()
    for y in years:
        out |= nyse_holidays(y)
    return sorted(d.isoformat() for d in out)
