import os
import sys
import unittest
from datetime import date, datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from market_calendar import (  # noqa: E402
    is_trading_day,
    last_completed_session,
    nyse_holidays,
    previous_trading_day,
    sessions_between,
)


def utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


class NyseHolidayTests(unittest.TestCase):
    def test_2026_schedule(self):
        # NYSE Group press release: 2026 full-day closures.
        expected = {
            date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3),
            date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
            date(2026, 11, 26), date(2026, 12, 25),
        }
        self.assertEqual(nyse_holidays(2026), expected)

    def test_2027_and_2028_match_published_calendar(self):
        # NYSE Group press release, 2026-2028 holiday calendar.
        self.assertEqual(nyse_holidays(2027), {
            date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26),
            date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6),
            date(2027, 11, 25), date(2027, 12, 24),
        })
        # 1 Jan 2028 is a Saturday: no New Year's holiday is observed.
        self.assertEqual(nyse_holidays(2028), {
            date(2028, 1, 17), date(2028, 2, 21), date(2028, 4, 14), date(2028, 5, 29),
            date(2028, 6, 19), date(2028, 7, 4), date(2028, 9, 4), date(2028, 11, 23),
            date(2028, 12, 25),
        })

    def test_trading_days(self):
        self.assertTrue(is_trading_day(date(2026, 12, 11)))   # Friday
        self.assertFalse(is_trading_day(date(2026, 12, 12)))  # Saturday
        self.assertFalse(is_trading_day(date(2026, 12, 25)))  # Christmas
        self.assertEqual(previous_trading_day(date(2026, 12, 28)), date(2026, 12, 24))


class LastCompletedSessionTests(unittest.TestCase):
    def test_weekend_points_to_friday(self):
        self.assertEqual(last_completed_session(utc(2026, 12, 13, 20, 0)), date(2026, 12, 11))

    def test_before_and_after_close(self):
        # 14 Dec 2026 is a Monday; EST so 16:30 ET = 21:30 UTC.
        self.assertEqual(last_completed_session(utc(2026, 12, 14, 21, 0)), date(2026, 12, 11))
        self.assertEqual(last_completed_session(utc(2026, 12, 14, 21, 45)), date(2026, 12, 14))

    def test_delayed_morning_run_uses_previous_day(self):
        # The late scheduled runs start ~11:50 UTC (6:50 AM ET), before the open.
        self.assertEqual(last_completed_session(utc(2026, 12, 11, 11, 52)), date(2026, 12, 10))

    def test_holiday(self):
        self.assertEqual(last_completed_session(utc(2026, 11, 26, 23, 0)), date(2026, 11, 25))

    def test_sessions_between(self):
        self.assertEqual(sessions_between(date(2026, 12, 11), date(2026, 12, 11)), 0)
        self.assertEqual(sessions_between(date(2026, 12, 11), date(2026, 12, 14)), 1)
        self.assertEqual(sessions_between(date(2026, 12, 4), date(2026, 12, 11)), 5)
        self.assertEqual(sessions_between(date(2026, 12, 23), date(2026, 12, 28)), 2)


if __name__ == "__main__":
    unittest.main()
