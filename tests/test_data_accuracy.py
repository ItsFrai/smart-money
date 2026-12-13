"""Tests for the data-accuracy fixes: one 52-week-high definition, earnings-date backfill,
post-earnings catch-up and the fundamentals "as of" label.

Run with:  python -m pytest tests/ -q
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dca_engine  # noqa: E402
import refresh_incremental as ri  # noqa: E402
from dca_engine import _dd52_or, closing_high_drawdown_pct  # noqa: E402


# ---------- one definition of "% off 52-week high" ----------

def _sniper_off_52wh(closes: pd.Series) -> float:
    """The screener's formula (smart_money_sniper.run_screener), evaluated at the last bar."""
    high_252 = closes.rolling(252, min_periods=150).max()
    return round(float((closes / high_252 - 1.0).iloc[-1]) * 100.0, 1)


def test_closing_high_matches_screener_formula():
    rng = np.random.default_rng(7)
    closes = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0, 0.02, 600))))
    assert closing_high_drawdown_pct(closes.values) == pytest.approx(_sniper_off_52wh(closes), abs=0.05)


def test_closing_high_ignores_intraday_highs_and_old_peaks():
    # Old peak of 500 is outside the 252-bar window; the in-window closing high is 120.
    closes = np.r_[np.full(100, 500.0), np.full(200, 120.0), np.full(100, 90.0)]
    assert closing_high_drawdown_pct(closes) == -25.0


def test_closing_high_needs_enough_history():
    assert closing_high_drawdown_pct(np.full(100, 10.0)) is None
    assert closing_high_drawdown_pct([]) is None
    assert closing_high_drawdown_pct(np.r_[np.full(200, 10.0), np.nan]) is None  # no close today


def test_crypto_window_uses_365_days():
    closes = np.r_[np.full(50, 200.0), np.full(300, 100.0), np.full(20, 80.0)]
    # 252-bar window misses the 200 peak, 365-bar window includes it.
    assert closing_high_drawdown_pct(closes) == -20.0
    assert closing_high_drawdown_pct(closes, window=dca_engine.HIGH_52W_WINDOW_BARS_24_7) == -60.0


def test_dd52_fallback():
    assert _dd52_or(-12.3, -0.5) == -12.3
    assert _dd52_or(None, -0.5) == -50.0
    assert _dd52_or(None, float("nan")) == 0.0
    assert _dd52_or(None, float("nan"), default=None) is None


# ---------- earnings dates ----------

TODAY = pd.Timestamp("2026-12-13")


def test_merge_keeps_just_reported_date_as_last_date():
    old = {"date": "2026-12-09", "days": -4}
    new = {"date": "2027-03-03", "days": 80}
    out = ri.merge_earnings_entry(old, new, TODAY)
    assert out["date"] == "2027-03-03"
    assert out["last_date"] == "2026-12-09"


def test_merge_without_past_date_adds_no_last_date():
    out = ri.merge_earnings_entry({"date": "2027-01-28"}, {"date": "2027-01-29"}, TODAY)
    assert "last_date" not in out
    assert ri.merge_earnings_entry(None, {"date": "2027-01-29"}, TODAY) == {"date": "2027-01-29"}


def test_earnings_from_valuations_fills_only_missing_or_past():
    ts = lambda d: pd.Timestamp(d + " 21:00", tz="UTC").timestamp()  # 4 PM New York
    val = pd.DataFrame({
        "ticker": ["NKE", "AAPL", "OLD", "NAN"],
        "earnings_ts": [ts("2026-12-17"), ts("2027-02-01"), ts("2026-11-01"), np.nan],
    })
    earn = {"AAPL": {"date": "2027-01-28"}}
    added = ri.earnings_from_valuations(val, earn, ["NKE", "AAPL", "OLD", "NAN"], TODAY)
    assert added == 1
    assert earn["NKE"]["date"] == "2026-12-17" and earn["NKE"]["days"] == 4
    assert earn["AAPL"]["date"] == "2027-01-28"  # existing upcoming date is kept
    assert "OLD" not in earn and "NAN" not in earn


def test_backfill_breaker_ignores_no_date_answers():
    calls = []

    def fake(tkr):
        calls.append(tkr)
        if tkr.startswith("NONE"):
            return "none", None
        return "ok", {"date": "2026-12-20", "days": 7, "eps_est": None}

    targets = [f"NONE{i}" for i in range(10)] + ["GOOD"]
    earn: dict = {}
    added = ri._backfill_missing_earnings(targets, earn, max_workers=1, fetch_func=fake, today=TODAY)
    assert added == 1 and "GOOD" in earn
    assert len(calls) == 11  # ten "no date" answers did not stop the run


def test_backfill_breaker_trips_on_request_errors():
    def fake(tkr):
        return "error", None

    earn: dict = {}
    added = ri._backfill_missing_earnings([f"T{i}" for i in range(20)], earn, max_workers=1, max_consec_fail=5, fetch_func=fake, today=TODAY)
    assert added == 0 and earn == {}


# ---------- post-earnings catch-up ----------

def _select(earn, fetched):
    val = pd.DataFrame({"ticker": list(fetched), "fetched_date": list(fetched.values())})
    eq = list(fetched)
    return ri._select_targets(
        eq, val, earn, TODAY, trickle_n=0, tier2_max=0,
        deep_dca_set=set(), top150_conv_set=set(), conv_map={}, scr_set=set(),
    )


def test_rolled_forward_report_with_stale_eps_is_refreshed():
    # AVGO case: reported 12-09, next date already rolled to March, valuations from 12-08.
    earn = {"AVGO": {"date": "2027-03-03", "last_date": "2026-12-09"}}
    post, _, _, _ = _select(earn, {"AVGO": "2026-12-08"})
    assert post == ["AVGO"]


def test_rolled_forward_report_already_refreshed_is_skipped():
    earn = {"AVGO": {"date": "2027-03-03", "last_date": "2026-12-09"}}
    post, _, _, _ = _select(earn, {"AVGO": "2026-12-11"})
    assert post == []


def test_classic_post_earnings_window_still_works():
    earn = {"ADBE": {"date": "2026-12-11"}}
    post, roll, _, _ = _select(earn, {"ADBE": "2026-12-01"})
    assert post == ["ADBE"] and roll == []


# ---------- fundamentals "as of" ----------

def test_fundamentals_as_of_uses_older_date(monkeypatch):
    val = pd.DataFrame({"fetched_date": ["2026-12-08"]}, index=["AVGO"])
    monkeypatch.setattr(dca_engine, "_get_history_fetched_dates", lambda: {"AVGO": "2026-12-12"})
    assert dca_engine._resolve_fundamentals_as_of("AVGO", val, None) == "2026-12-08"
