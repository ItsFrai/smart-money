"""
Regression tests for the math and scoring audit fixes (Dec 2026).

Every test uses small synthetic data, never the real data/ folder, so it runs in seconds.
Run with:  python -m pytest tests   or   python -m unittest discover tests
"""

import gc
import os
import re
import shutil
import subprocess
import sys
import json
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import dca_engine as de  # noqa: E402
import macro_pulse as mp  # noqa: E402
import validate_conviction as vc  # noqa: E402
from smart_money_sniper import is_shrinking_eps_trap  # noqa: E402

NAN = float("nan")


# ---------------------------------------------------------------------------
# Issue 1: "Shrinking forward EPS" trap
# ---------------------------------------------------------------------------
class ShrinkingEpsTrapTest(unittest.TestCase):
    def test_grower_with_gaap_vs_adjusted_gap_is_not_a_trap(self):
        # AMZN-like: forward EPS looks 20% below trailing GAAP EPS, but sales grow 11%,
        # FY+1 revenue grows and estimates are rising.
        self.assertFalse(is_shrinking_eps_trap(-0.20, 0.11, rev_pct_90d_y1=0.04, fwd_rev_g_y1=0.10))

    def test_estimate_cut_keeps_the_trap(self):
        self.assertTrue(is_shrinking_eps_trap(-0.20, 0.11, rev_pct_90d_y1=-0.05, fwd_rev_g_y1=0.10))

    def test_shrinking_fy1_revenue_keeps_the_trap(self):
        self.assertTrue(is_shrinking_eps_trap(-0.20, 0.11, rev_pct_90d_y1=0.0, fwd_rev_g_y1=-0.02))

    def test_slow_sales_keeps_the_trap(self):
        self.assertTrue(is_shrinking_eps_trap(-0.20, 0.01))
        self.assertTrue(is_shrinking_eps_trap(-0.20, NAN))

    def test_small_gap_or_missing_forward_eps_is_never_a_trap(self):
        self.assertFalse(is_shrinking_eps_trap(-0.05, 0.0))
        self.assertFalse(is_shrinking_eps_trap(NAN, 0.0))


# ---------------------------------------------------------------------------
# Issue 2: history (PIT) score uses the live trap penalties and quality cap
# ---------------------------------------------------------------------------
class PitTrapFlagsTest(unittest.TestCase):
    def flags(self, **kw):
        args = dict(rev_g=0.15, rev_g_prev=0.15, op_margin=0.25, ni=100.0, fcf=90.0,
                    vs_3y_px=0.10, vs_self=0.0, is_fin=False)
        args.update(kw)
        return de.pit_trap_flags(**args)

    def test_clean_company_has_no_trap(self):
        self.assertEqual(self.flags(), (False, False))

    def test_cyclical_extended_price_with_expanded_multiple(self):
        self.assertEqual(self.flags(vs_3y_px=1.30, vs_self=0.20), (True, False))
        self.assertEqual(self.flags(vs_3y_px=1.30, vs_self=0.10), (False, False))
        self.assertEqual(self.flags(vs_3y_px=1.30, vs_self=NAN), (False, False))

    def test_cyclical_revenue_spike(self):
        self.assertEqual(self.flags(rev_g=1.60), (True, False))

    def test_distressed_negative_fcf(self):
        self.assertEqual(self.flags(fcf=-10.0, op_margin=0.10), (False, True))
        self.assertEqual(self.flags(fcf=-10.0, rev_g=0.02), (False, True))
        # Healthy grower investing through negative FCF is not distressed (live calls it a CapEx cycle)
        self.assertEqual(self.flags(fcf=-10.0), (False, False))
        # Financials are exempt from the FCF test
        self.assertEqual(self.flags(fcf=-10.0, op_margin=0.10, is_fin=True), (False, False))

    def test_sharp_revenue_deceleration(self):
        self.assertEqual(self.flags(rev_g=0.03, rev_g_prev=0.20), (False, True))
        self.assertEqual(self.flags(rev_g=0.03, rev_g_prev=0.10), (False, False))

    def test_slow_growth_downtrend(self):
        self.assertEqual(self.flags(rev_g=0.05, vs_3y_px=-0.20), (False, True))
        self.assertEqual(self.flags(rev_g=0.05, vs_3y_px=NAN), (False, False))

    def test_quality_cap(self):
        self.assertEqual(de.pit_quality_cap(80.0, 0.10, 0.05, 15.0, False), 60.0)  # thin margins
        self.assertEqual(de.pit_quality_cap(80.0, 0.30, 0.20, 5.4, False), 60.0)  # weak health (<6 after rounding)
        self.assertEqual(de.pit_quality_cap(80.0, 0.30, 0.20, 5.6, False), 80.0)
        self.assertEqual(de.pit_quality_cap(80.0, 0.10, 0.05, 2.0, True), 80.0)  # Financials exempt
        self.assertEqual(de.pit_quality_cap(50.0, 0.10, 0.05, 2.0, False), 50.0)  # never raises a score


def _synthetic_fundamentals():
    """Annual filings 2014-2025 for tickers built to hit each PIT trap path."""
    rows = []
    profiles = {
        # ticker: list of (rev_growth, op_margin, fcf_margin) per year
        "CLEAN": [(0.15, 0.30, 0.25)] * 12,
        "SPIKE": [(0.10, 0.30, 0.20)] * 6 + [(2.00, 0.30, 0.20)] + [(0.10, 0.30, 0.20)] * 5,
        "DECEL": [(0.30, 0.25, 0.20)] * 6 + [(0.02, 0.25, 0.20)] + [(0.30, 0.25, 0.20)] * 5,
        "BURN": [(0.12, 0.20, 0.15)] * 5 + [(0.02, 0.20, -0.05)] * 7,
        "THIN": [(0.06, 0.10, 0.12)] * 12,
        "BANK": [(0.05, 0.35, -0.02)] * 12,
    }
    for tk, prof in profiles.items():
        rev = 1000.0
        for k, (rg, om, fm) in enumerate(prof):
            rev *= 1.0 + rg
            fye = pd.Timestamp(f"{2014 + k}-12-31")
            ni = rev * om * 0.75
            rows.append({
                "ticker": tk, "fye": fye, "available_date": fye + pd.Timedelta(days=65),
                "revenue": rev, "net_income": ni, "fcf": rev * fm, "op_margin": om,
                "gross_margin": 0.55, "fcf_margin": fm, "rev_growth_yoy": rg,
            })
    return pd.DataFrame(rows)


def _synthetic_weekly_closes(tickers, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-02", "2025-12-26", freq="W-FRI")
    data = {}
    for i, t in enumerate(tickers):
        drift = 0.004 if i % 2 == 0 else -0.002
        data[t] = 50.0 * np.exp(np.cumsum(rng.normal(drift, 0.035, len(idx))))
    return pd.DataFrame(data, index=idx)


class PitCopiesAgreeTest(unittest.TestCase):
    def test_dca_engine_and_validate_conviction_give_identical_scores_and_traps(self):
        fund = _synthetic_fundamentals()
        tickers = sorted(fund["ticker"].unique())
        w = _synthetic_weekly_closes(tickers)
        sectors = {t: ("Financials" if t == "BANK" else "Information Technology") for t in tickers}
        dd = pd.DataFrame(-0.30, index=w.index, columns=w.columns)  # every week counts as a pullback
        rsi = pd.DataFrame(40.0, index=w.index, columns=w.columns)
        _, f_new, _, trap = vc._build_pit_fund_scores(fund, w.index, w, dd, rsi, sectors)

        compared = traps_seen = capped = 0
        for t in tickers:
            m = np.isfinite(f_new[t])
            fa, tr = de.compute_pit_fund_for_dates(t, w.index, w.index, w[t].values.astype(float), sectors[t], fund_df=fund)
            np.testing.assert_array_equal(fa[m], f_new[t][m], err_msg=t)
            np.testing.assert_array_equal(tr[m], trap[t][m], err_msg=t)
            compared += int(m.sum())
            traps_seen += int(tr[m].sum())
            if t == "THIN":
                capped += int((fa[np.isfinite(fa)] <= 60).all())
        self.assertGreater(compared, 1000)
        self.assertGreater(traps_seen, 0)  # the trap paths are exercised, not just clean rows
        self.assertEqual(capped, 1)

    def test_trap_penalties_match_live(self):
        self.assertEqual(de.PIT_CYCLICAL_PENALTY, 25.0)
        self.assertEqual(de.PIT_VALUE_TRAP_PENALTY, 18.0)


# ---------------------------------------------------------------------------
# Issues 9 and 11: RSI rules
# ---------------------------------------------------------------------------
class RsiTest(unittest.TestCase):
    def test_rsi_from_wilder_avgs_edge_cases(self):
        gain = pd.Series([NAN, 1.0, 0.0, 1.0, 0.5])
        loss = pd.Series([NAN, 0.0, 0.0, 1.0, 1.5])
        out = de.rsi_from_wilder_avgs(gain, loss).tolist()
        self.assertEqual(out[0], 50.0)  # warm-up
        self.assertEqual(out[1], 100.0)  # gains, no losses
        self.assertEqual(out[2], 50.0)  # flat
        self.assertAlmostEqual(out[3], 50.0)
        self.assertAlmostEqual(out[4], 25.0)

    def test_candle_zone_rsi_is_100_for_a_series_that_only_rises(self):
        idx = pd.date_range("2020-01-03", periods=80, freq="W-FRI")
        c = pd.Series(np.linspace(10, 50, 80), index=idx)
        w = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6})
        z = de.compute_candle_zones(w, "W")
        self.assertEqual(float(z["rsi"].iloc[-1]), 100.0)

    def test_incremental_and_full_rsi_agree_when_there_are_no_losses(self):
        closes = np.linspace(10, 50, 40)
        g, l, cnt = de._precompute_ewm_rsi_state(closes, 14)
        rets = np.r_[np.nan, closes[1:] / closes[:-1] - 1.0]
        _, _, rsi_inc, _ = de._eval_zone_bar_incremental(closes, closes * 1.01, rets, g, l, cnt, 39, 50.5, 51.0, is_m=False)
        self.assertEqual(rsi_inc, 100.0)

    def test_list_daily_rsi_matches_chart_rsi_after_a_missing_day(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2025-01-01", periods=140)
        c = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 140))), index=idx)
        c.iloc[120] = np.nan  # one missing day for this ticker only
        other = pd.Series(np.linspace(50, 60, 140), index=idx)
        mat = de.daily_rsi_matrix(pd.DataFrame({"X": c, "Y": other}))
        chart_rsi, _ = de.compute_daily_rsi_and_bull_div(c.values)
        self.assertAlmostEqual(round(float(mat["X"].iloc[-1]), 1), chart_rsi, places=6)
        self.assertTrue(np.isnan(mat["X"].iloc[120]))
        self.assertEqual(float(mat["Y"].iloc[-1]), 100.0)


# ---------------------------------------------------------------------------
# Issue 5: Bull Div only on confirmed lows
# ---------------------------------------------------------------------------
class BullDivTest(unittest.TestCase):
    BASE = list(np.linspace(100, 80, 40)) + [70, 66, 64, 68, 72, 74, 73, 72, 71, 70, 69, 68.5,
                                              68, 67.5, 67, 66.5, 66, 65.5, 65, 64.5, 64.2, 63.9]

    def run_div(self, closes):
        c = np.array(closes, float)
        return de.compute_daily_rsi_and_bull_div(c, c * 0.995)[1]

    def test_no_signal_while_price_is_still_making_new_lows(self):
        self.assertFalse(self.run_div(self.BASE))

    def test_signal_once_a_higher_low_confirms_the_second_low(self):
        self.assertTrue(self.run_div(self.BASE + [64.6]))

    def test_no_signal_during_an_accelerating_crash(self):
        crash = list(np.linspace(100, 80, 40)) + [78, 77, 76, 75, 74, 73, 74, 75, 74, 73, 72, 70, 67, 63, 58, 52, 47, 44, 42]
        self.assertFalse(self.run_div(crash))


# ---------------------------------------------------------------------------
# Issue 6: caches keyed by id()
# ---------------------------------------------------------------------------
class IdentityCacheTest(unittest.TestCase):
    def test_new_series_never_gets_a_freed_series_cached_values(self):
        idx = pd.date_range("2024-01-05", periods=30, freq="W-FRI")
        target = idx.values.astype("datetime64[ns]")
        for k in range(300):  # CPython reuses ids of freed same-size objects all the time
            ser = pd.Series(float(k), index=idx)
            out = de._align_series_ns(ser, target)
            self.assertTrue(np.all(out == float(k)), f"iteration {k} got another series' values")
            del ser

    def test_entries_are_dropped_when_the_object_is_freed(self):
        idx = pd.date_range("2024-01-05", periods=5, freq="W-FRI")
        ser = pd.Series(1.0, index=idx)
        de._align_series_ns(ser, idx.values.astype("datetime64[ns]"))
        key = ("ser_ns", id(ser))
        self.assertIn(key, de._IDENTITY_CACHE)
        del ser
        gc.collect()
        self.assertNotIn(key, de._IDENTITY_CACHE)

    def test_grouped_fundamentals_follow_the_dataframe_passed_in(self):
        f1 = _synthetic_fundamentals()
        g1 = de._get_grouped_fundamentals(f1)
        self.assertIs(de._get_grouped_fundamentals(f1), g1)  # still memoized
        f2 = f1.copy()
        f2["revenue"] = f2["revenue"] * 2
        g2 = de._get_grouped_fundamentals(f2)
        self.assertAlmostEqual(float(g2["CLEAN"]["revenue"].iloc[0]), 2 * float(g1["CLEAN"]["revenue"].iloc[0]))


# ---------------------------------------------------------------------------
# Issue 7: Fib pocket relaxed 20% rule on the full-history lookback
# ---------------------------------------------------------------------------
def _fib_case():
    """Low 100 (bar 25) -> high 125 (bar 50) -> 105 now: a 25% move, inside both lookbacks."""
    closes = [101.0] * 25 + [100.0] + list(np.linspace(101, 125, 25)) + list(np.linspace(124, 105, 20))
    idx = pd.date_range("2023-01-06", periods=len(closes), freq="W-FRI")
    c = pd.Series(closes, index=idx)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6})


class FibZoneTest(unittest.TestCase):
    def test_relaxed_rule_applies_when_the_same_low_failed_the_strict_rule(self):
        df = _fib_case()
        z = de.detect_fib_smart_money_zone(df, view_df=df, tf="W")
        self.assertIsNotNone(z)
        self.assertEqual(z["swing_low"], 100.0)
        self.assertEqual(z["swing_high"], 125.0)
        self.assertAlmostEqual(z["low"], round(125 - 0.843 * 25, 2))

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_web_page_copy_matches_python(self):
        html = open(os.path.join(REPO_ROOT, "web_ui.html"), encoding="utf-8").read()
        js_fn = re.search(r"function computeFibZoneJS\(.*?(?=\nfunction )", html, re.S).group(0)
        df = _fib_case()
        candles = [{"d": str(d.date()), "o": r.open, "h": r.high, "l": r.low, "c": r.close} for d, r in df.iterrows()]
        script = (
            "const isNum = v => v !== null && v !== undefined && !Number.isNaN(Number(v)) && Number.isFinite(Number(v));\n"
            + js_fn
            + f"\nconst cs = {json.dumps(candles)};\nconsole.log(JSON.stringify(computeFibZoneJS(cs, cs, 'W')));\n"
        )
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout
        js = json.loads(out)
        py = de.detect_fib_smart_money_zone(df, view_df=df, tf="W")
        self.assertIsNotNone(js)
        self.assertAlmostEqual(js["low"], py["low"], places=2)
        self.assertAlmostEqual(js["high"], py["high"], places=2)


# ---------------------------------------------------------------------------
# Issues 4 and 8: New A+ uses the full A+ rule; New 3X/4X ignores mid-week wobbles
# ---------------------------------------------------------------------------
class NewTriggerTest(unittest.TestCase):
    def _arrays(self, w_closes, d_closes):
        """10 prior weeks + the given weekly closes (Fridays), then daily bars for the last weeks."""
        w_idx = pd.date_range("2025-01-03", periods=len(w_closes), freq="W-FRI")
        d_idx = pd.bdate_range(w_idx[-1] - pd.Timedelta(days=4), periods=len(d_closes))
        w = np.asarray(w_closes, float)
        d = np.asarray(d_closes, float)
        return dict(
            d_ns=d_idx.values.astype("datetime64[ns]"), d_dow=d_idx.day_of_week.values,
            d_open=d, d_high=d, d_low=d, d_close=d, d_vol=np.full(len(d), 1e6),
            w_ns=w_idx.values.astype("datetime64[ns]"), w_open=w, w_high=w, w_low=w, w_close=w,
            w_vol=np.full(len(w), 1e6), m_ns=np.array([], dtype="datetime64[ns]"),
            m_high=np.array([]), m_close=np.array([]),
        )

    def _run(self, anchor_close, d_closes, monkey_zone):
        # 12 weekly bars; the last one is the week containing the first daily bars (anchor week).
        w_closes = [60.0] * 11 + [anchor_close]
        arrs = self._arrays(w_closes, d_closes)
        orig = de._eval_zone_bar_incremental
        de._eval_zone_bar_incremental = monkey_zone
        try:
            return de.detect_new_trigger_5d(
                **arrs, cur_zone="3X DCA", cur_exh=0, cur_conv=None, fund_score=None, is_trap=False,
                is_crypto_or_etf=False, win=5,
            )
        finally:
            de._eval_zone_bar_incremental = orig

    @staticmethod
    def _zone_by_price(hist_closes, hist_highs, hist_rets, g, l, cnt, hist_end, cur_c, cur_h, is_m):
        return ("3X DCA" if cur_c < 50 else "2X DCA"), -0.3, 40.0, 1.0

    def test_mid_week_wobble_after_a_deep_weekly_close_is_not_new(self):
        # Daily bars: anchor Fri (40), then Mon..Fri, Mon..Wed. The 5-day window starts on the
        # second Wednesday. Deep at every weekly close; one mid-week day pops out to 2X.
        d = [40, 40, 40, 40, 40, 40, 40, 60, 40, 40, 40, 40, 40]
        self.assertEqual(self._run(40.0, d, self._zone_by_price), (False, None))

    def test_out_of_zone_at_a_weekly_close_then_back_in_is_new(self):
        d = [40, 40, 40, 40, 40, 40, 40, 40, 40, 60, 40, 40, 40]  # Friday close out of 3X
        self.assertEqual(self._run(40.0, d, self._zone_by_price), (True, "New 3X"))

    def test_crossing_from_a_shallow_weekly_close_is_new(self):
        d = [60, 60, 60, 60, 60, 60, 60, 60, 60, 60, 40, 40, 40]
        self.assertEqual(self._run(60.0, d, self._zone_by_price), (True, "New 3X"))

    def test_new_aplus_requires_a_qualified_setup_and_exhaustion(self):
        arrs = self._arrays([60.0] * 12, [60.0] * 13)
        common = dict(cur_zone="1X DCA", cur_conv=80, fund_score=80, is_trap=False, is_crypto_or_etf=False, win=5)
        # Not qualified (ETF/crypto/non-screener) -> never "New A+", and nothing else to check
        self.assertEqual(de.detect_new_trigger_5d(**arrs, cur_exh=15, qualified=False, **common), (False, None))
        # Qualified but Exhaustion < 10 -> not A+ now, so no "New A+"
        self.assertEqual(de.detect_new_trigger_5d(**arrs, cur_exh=5, qualified=True, **common), (False, None))


# ---------------------------------------------------------------------------
# Issue 10: breadth denominators
# ---------------------------------------------------------------------------
class BreadthTest(unittest.TestCase):
    def test_new_listing_without_enough_history_is_left_out(self):
        idx = pd.bdate_range("2024-01-01", periods=300)
        df = pd.DataFrame({f"S{i}": np.linspace(50, 100, 300) * (1 + i / 10) for i in range(4)}, index=idx)
        df["NEW"] = np.nan
        df.iloc[-30:, 4] = np.linspace(10, 20, 30)  # listed 30 days ago, rising
        _, breadth, _ = mp._eval_sentiment_and_breadth(df, {}, pd.Series(15.0, index=idx))
        self.assertEqual(breadth["above_50d_pct"], 100.0)  # was 80.0 (4 of 5)
        self.assertEqual(breadth["above_200d_pct"], 100.0)


# ---------------------------------------------------------------------------
# Docs that state numbers must match the code
# ---------------------------------------------------------------------------
class DocsMatchCodeTest(unittest.TestCase):
    def test_exhaustion_weights_in_conviction_docstring(self):
        self.assertEqual(de.EXH_WEIGHTS, (12, 12, 12))
        self.assertIn("Vol-Absorb (0-12) + RS-Sec (0-12) + RS-SPY (0-12)", de.compute_technical_and_conviction.__doc__)

    def test_web_page_quality_cap_text_matches_code(self):
        html = open(os.path.join(REPO_ROOT, "web_ui.html"), encoding="utf-8").read()
        # The long formula text left with the old Wiki pop-up; a stale cap number must not come back.
        self.assertNotIn("Operating Margin &lt;10%", html)


if __name__ == "__main__":
    unittest.main()
