"""
One A+ rule everywhere (PR 2 of the A+ Signal Record plan).

A+ = qualified setup, no trap, Conviction >= 70, Exhaustion >= 10. These tests cover the shared
Python helper, the history ("PIT") version of "qualified setup", the "New A+" trigger fix for a
stock that is already 70+ and becomes qualified today, and the chart payload's per-bar `aplus` flag.
All data is synthetic; nothing reads data/.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import dca_engine as de  # noqa: E402
import smart_money_sniper as sniper  # noqa: E402
import tests.test_scoring_audit_fixes as audit_tests  # noqa: E402


class FullAplusRuleTest(unittest.TestCase):
    def test_rule_table(self):
        f = de.is_full_aplus
        self.assertTrue(f(True, False, 70, 10))
        self.assertFalse(f(False, False, 90, 40), "not qualified")
        self.assertFalse(f(True, True, 90, 40), "trap")
        self.assertFalse(f(True, False, 69, 40), "conviction below 70")
        self.assertFalse(f(True, False, 90, 9), "exhaustion below 10")
        self.assertFalse(f(True, False, None, 40), "no conviction")

    def test_thresholds_match_the_screener(self):
        self.assertEqual(de.QUAL_MIN_REV_GROWTH, sniper.MIN_REV_GROWTH)
        self.assertEqual(de.QUAL_MIN_OP_MARGIN, sniper.MIN_OP_MARGIN)
        self.assertEqual(de.QUAL_MIN_FCF_MARGIN, sniper.MIN_FCF_MARGIN)
        self.assertEqual(de.QUAL_MIN_DRAWDOWN, sniper.MIN_DRAWDOWN)

    def test_web_rule_uses_the_same_numbers(self):
        html = open(os.path.join(REPO_ROOT, "web_ui.html"), encoding="utf-8").read()
        start = html.index("function isFullAplus")
        body = html[start:start + 400]
        self.assertIn(f">= {de.APLUS_MIN_CONVICTION}", body)
        self.assertIn(f">= {de.APLUS_MIN_EXHAUSTION}", body)
        self.assertIn("ss[i].aplus === true", html)  # chart dots read the server's per-bar A+ flag


def _filings(ticker, **over):
    row = {
        "ticker": ticker, "fye": pd.Timestamp("2022-12-31"), "available_date": pd.Timestamp("2023-03-15"),
        "revenue": 1e9, "net_income": 1e8, "fcf": 1.5e8, "op_margin": 0.20, "fcf_margin": 0.15,
        "rev_growth_yoy": 0.10,
    }
    row.update(over)
    return pd.DataFrame([row])


class PitQualifiedTest(unittest.TestCase):
    dates = pd.DatetimeIndex(["2023-03-01", "2023-03-15", "2023-06-01"])

    def ok(self, fund, sector="Technology"):
        return de.pit_fund_ok_for_dates(self.dates, "T", sector, fund).tolist()

    def test_only_uses_filings_already_public(self):
        self.assertEqual(self.ok(_filings("T")), [False, True, True])  # filed 15 Mar: not usable on 1 Mar

    def test_each_screener_condition_blocks(self):
        self.assertEqual(self.ok(_filings("T", rev_growth_yoy=-0.01))[2], False)
        self.assertEqual(self.ok(_filings("T", net_income=-1.0))[2], False)
        self.assertEqual(self.ok(_filings("T", op_margin=0.05, fcf_margin=0.05))[2], False)
        self.assertEqual(self.ok(_filings("T", rev_growth_yoy=np.nan))[2], False)
        # either margin is enough for a non-financial
        self.assertEqual(self.ok(_filings("T", op_margin=0.05, fcf_margin=0.12))[2], True)

    def test_financials_use_operating_margin_only(self):
        self.assertEqual(self.ok(_filings("T", op_margin=0.05, fcf_margin=0.12), "Financials")[2], False)
        self.assertEqual(self.ok(_filings("T"), "Financials")[2], True)

    def test_unknown_ticker_is_never_qualified(self):
        self.assertEqual(de.pit_fund_ok_for_dates(self.dates, "ZZZ", "Technology", _filings("T")).tolist(), [False] * 3)

    def test_daily_flag_needs_price_liquidity_and_a_pullback(self):
        idx = pd.bdate_range("2022-01-03", periods=400)
        fund = _filings("T", available_date=pd.Timestamp("2022-01-01"))
        vol = np.full(400, 1e6)
        # flat then a 20% drop: only the drop days are pulled back 15%+ from the 252-day high
        close = np.concatenate([np.full(300, 100.0), np.full(100, 80.0)])
        q = de.pit_qualified_daily(idx, close, vol, "T", "Technology", fund)
        self.assertFalse(q[:300].any())
        self.assertTrue(q[310:].all())
        # penny price: not eligible even though pulled back
        self.assertFalse(de.pit_qualified_daily(idx, close / 100.0 * 4.0, vol, "T", "Technology", fund)[310:].any())
        # thin volume: not eligible
        self.assertFalse(de.pit_qualified_daily(idx, close, np.full(400, 1e3), "T", "Technology", fund)[310:].any())


class NewAplusTriggerGapTest(unittest.TestCase):
    """A stock already scoring 70+/10+ that becomes qualified today must still get "New A+"."""

    def setUp(self):
        self.helper = audit_tests.NewTriggerTest()
        self.arrs = self.helper._arrays([60.0] * 12, [60.0] * 13)  # 13 daily bars, window = last 6
        self._orig = (de._eval_zone_bar_incremental, de.compute_technical_and_conviction)
        de._eval_zone_bar_incremental = lambda *a, **k: ("1X DCA", -0.1, 50.0, 1.0)
        de.compute_technical_and_conviction = lambda **k: {"conviction": 80, "exhaustion": 15}

    def tearDown(self):
        de._eval_zone_bar_incremental, de.compute_technical_and_conviction = self._orig

    def run_trigger(self, qual_hist, qualified=True):
        return de.detect_new_trigger_5d(
            **self.arrs, cur_zone="1X DCA", cur_exh=15, cur_conv=80, fund_score=80, is_trap=False,
            is_crypto_or_etf=False, win=5, qualified=qualified, qual_hist=qual_hist,
        )

    def test_becoming_qualified_today_is_new(self):
        qh = np.array([False] * 9 + [True] * 4)  # unqualified earlier in the window, qualified now
        self.assertEqual(self.run_trigger(qh), (True, "New A+"))

    def test_qualified_all_week_is_not_new(self):
        self.assertEqual(self.run_trigger(np.ones(13, dtype=bool)), (False, None))

    def test_without_history_flags_behaves_as_before(self):
        self.assertEqual(self.run_trigger(None), (False, None))

    def test_history_rule_disagreeing_with_live_today_cannot_fake_a_trigger(self):
        qh = np.zeros(13, dtype=bool)  # history never says qualified, but the live screener does
        self.assertEqual(self.run_trigger(qh), (False, None))

    def test_not_qualified_live_is_never_new(self):
        qh = np.array([False] * 9 + [True] * 4)
        self.assertEqual(self.run_trigger(qh, qualified=False), (False, None))


class ChartPayloadAplusFlagTest(unittest.TestCase):
    def _payload(self, qualified):
        from tests.synthetic import daily_universe, fundamentals, screener_rows

        tickers, f, _bench = daily_universe(8)
        tk = tickers[1]  # no late listing or halt
        ohlcv = pd.DataFrame({k: f[k][tk] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
        meta = dict(screener_rows(tickers)[tk], sector="Information Technology", qualified_setup=qualified,
                    cyclical_trap=False, value_trap=False)
        return de.build_dca_chart_payload(ohlcv, tk, tf="W", years=5, stock_meta=meta, fund_df=fundamentals([tk]))

    def test_every_bar_has_a_flag_that_follows_the_rule(self):
        pay = self._payload(qualified=True)
        ss = pay["score_series"]
        self.assertTrue(ss and all(isinstance(r["aplus"], bool) for r in ss))
        for r in ss[:-1]:
            if r["aplus"]:
                self.assertGreaterEqual(r["conv"], 70)
                self.assertGreaterEqual(r["exh"], 10)

    def test_last_bar_uses_the_live_qualified_flag(self):
        last = lambda p: p["score_series"][-1]
        yes, no = last(self._payload(True)), last(self._payload(False))
        self.assertFalse(no["aplus"])
        self.assertEqual(yes["aplus"], de.is_full_aplus(True, False, yes["conv"], yes["exh"]))

    def test_unqualified_bars_never_get_a_dot(self):
        # Old dots only needed conviction >= 70 and exhaustion >= 10; the full rule can only remove dots.
        pay = self._payload(qualified=True)
        old = [r for r in pay["score_series"][:-1] if r["conv"] is not None and r["conv"] >= 70 and r["exh"] >= 10]
        new = [r for r in pay["score_series"][:-1] if r["aplus"]]
        self.assertLessEqual(len(new), len(old))


if __name__ == "__main__":
    unittest.main()
