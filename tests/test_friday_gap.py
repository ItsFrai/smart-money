"""Friday-night Buy gap: a finished week's live point also carries its history-mode Conviction (conv_hist),
equal to what that week scores once it is a normal history bar. Synthetic data only."""
import datetime as dt
import os
import sys
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dca_engine as de  # noqa: E402
from tests.synthetic import daily_universe, fundamentals, screener_rows  # noqa: E402


class WeekCompleteTest(unittest.TestCase):
    def test_friday_close_finishes_the_week(self):
        self.assertTrue(de.weekly_bar_complete(dt.date(2026, 12, 18), dt.date(2026, 12, 18)))

    def test_midweek_is_unfinished(self):
        self.assertFalse(de.weekly_bar_complete(dt.date(2026, 12, 16), dt.date(2026, 12, 18)))

    def test_good_friday_week_ends_thursday(self):
        self.assertTrue(de.weekly_bar_complete(dt.date(2026, 4, 2), dt.date(2026, 4, 3)))


class ConvHistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tickers, f, _ = daily_universe(8)
        cls.tk = tk = tickers[1]
        cls.ohlcv = pd.DataFrame({k: f[k][tk] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
        cls.meta = dict(screener_rows(tickers)[tk], sector="Information Technology", qualified_setup=False,
                        cyclical_trap=False, value_trap=False)
        cls.fund = fundamentals([tk])
        # without val_df every stock is treated as an ETF (tech-only scores)
        cls.val = pd.DataFrame({"sector_yf": ["Technology"], "fcf_yield": [0.04], "net_debt_ebitda": [1.0],
                                "rev_growth_live": [0.1], "fwd_eps_growth": [0.1], "op_margin_live": [0.2],
                                "trail_pe": [25.0], "fwd_pe": [20.0]}, index=[tk])

    def _last_two(self, end):
        o = self.ohlcv[self.ohlcv.index <= end]
        ss = de.build_dca_chart_payload(o, self.tk, tf="W", years=5, stock_meta=self.meta, fund_df=self.fund, val_df=self.val)["score_series"]
        return ss[-2], ss[-1]

    def _fridays(self):
        idx = self.ohlcv.index
        return [d for d in idx if d.weekday() == 4 and (idx > d).any()]

    def test_finished_week_matches_its_later_history_value(self):
        fri = self._fridays()[-3]
        _, live = self._last_two(fri)
        self.assertEqual(live["fund_mode"], "live")
        self.assertIn("conv_hist", live)
        nxt = self.ohlcv.index[self.ohlcv.index > fri][0]  # one more trading day starts the next week
        hist, _ = self._last_two(nxt)
        self.assertEqual(hist["d"], live["d"])
        self.assertEqual(hist["fund_mode"], "pit")
        self.assertEqual(live["conv_hist"], hist["conv"])

    def test_unfinished_week_has_no_history_value(self):
        fri = self._fridays()[-3]
        wed = fri - pd.Timedelta(days=2)
        _, live = self._last_two(self.ohlcv.index[self.ohlcv.index <= wed][-1])
        self.assertNotIn("conv_hist", live)


if __name__ == "__main__":
    unittest.main()
