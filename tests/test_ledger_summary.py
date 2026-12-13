"""Tests for the forward signal ledger summary (run with: python -m pytest tests)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import signal_ledger as sl  # noqa: E402


def _ledger(rows):
    df = pd.DataFrame(rows)
    for col in sl.LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[sl.LEDGER_COLUMNS]


def test_reports_excess_over_spy_not_raw_win_rate():
    # Every stock is up, but every stock trails SPY: a raw win rate would say 100%.
    rows = [
        {"entry_date": f"2027-01-{d:02d}", "ticker": f"T{d}", "r90": 5.0, "spy90": 8.0}
        for d in range(1, 31)
    ]
    out = sl._horizon_stats(_ledger(rows), 90)
    assert out["n_90d"] == 30
    assert out["beat_spy_90d"] == 0.0
    assert out["med_excess_90d"] == -3.0
    assert out["mean_excess_90d"] == -3.0


def test_not_reportable_until_enough_independent_dates():
    # 40 matured entries, but all logged on one day: one market move, not 40 results.
    rows = [{"entry_date": "2027-01-04", "ticker": f"T{i}", "r90": 10.0, "spy90": 2.0} for i in range(40)]
    out = sl._horizon_stats(_ledger(rows), 90)
    assert out["n_90d"] == 40
    assert out["dates_90d"] == 1
    assert out["reportable_90d"] is False


def test_reportable_with_enough_entries_and_dates():
    rows = [
        {"entry_date": f"2027-01-{(i % 12) + 1:02d}", "ticker": f"T{i}", "r90": 4.0 if i % 2 else -1.0, "spy90": 1.0}
        for i in range(30)
    ]
    out = sl._horizon_stats(_ledger(rows), 90)
    assert out["dates_90d"] == 12
    assert out["reportable_90d"] is True
    assert out["beat_spy_90d"] == 50.0


def test_unmatured_entries_are_ignored():
    rows = [{"entry_date": "2027-01-04", "ticker": "A", "r90": None, "spy90": None}]
    out = sl._horizon_stats(_ledger(rows), 90)
    assert out["n_90d"] == 0
    assert out["beat_spy_90d"] is None
    assert out["reportable_90d"] is False
