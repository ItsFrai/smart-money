"""Summary statistics for the A+ Signal Record (run with: python -m pytest tests)."""
import pytest

import ledger_verify as lv
import signal_ledger as sl


def _rows(n, dates=None, r=5.0, spy=8.0, univ=None, h=90):
    out = []
    for i in range(n):
        d = dates[i % len(dates)] if dates else f"2027-01-{(i % 28) + 1:02d}"
        row = {"signal_date": d, "ticker": f"T{i}", f"r{h}": str(r), f"spy{h}": str(spy), "status": "open"}
        if univ is not None:
            row[f"univ{h}"] = str(univ)
        out.append(row)
    return out


def test_reports_excess_over_spy_not_raw_win_rate():
    # Every stock is up, but every stock trails SPY: a raw win rate would say 100%.
    out = sl._horizon_stats(_rows(30), 90)
    assert out["n_90d"] == 30
    assert out["beat_spy_90d"] == 0.0
    assert out["med_excess_90d"] == -3.0
    assert out["mean_excess_90d"] == -3.0


def test_not_reportable_until_enough_independent_dates():
    out = sl._horizon_stats(_rows(40, dates=["2027-01-04"]), 90)
    assert out["n_90d"] == 40 and out["dates_90d"] == 1
    assert out["reportable_90d"] is False


def test_threshold_is_30_picks_and_10_dates():
    dates = [f"2027-01-{d:02d}" for d in range(1, 13)]
    assert sl.MIN_REPORT_N == 30 and sl.MIN_REPORT_DATES == 10
    assert sl._horizon_stats(_rows(30, dates=dates), 90)["reportable_90d"] is True
    assert sl._horizon_stats(_rows(29, dates=dates), 90)["reportable_90d"] is False
    assert sl._horizon_stats(_rows(30, dates=dates[:9]), 90)["reportable_90d"] is False


def test_unmatured_entries_are_ignored():
    out = sl._horizon_stats([{"signal_date": "2027-01-04", "ticker": "A", "r90": "", "spy90": ""}], 90)
    assert out["n_90d"] == 0 and out["beat_spy_90d"] is None and out["reportable_90d"] is False


def test_na_cells_are_ignored_not_counted_as_zero():
    rows = _rows(5) + [{"signal_date": "2027-02-01", "ticker": "X", "r90": lv.NA, "spy90": "1.0"}]
    assert sl._horizon_stats(rows, 90)["n_90d"] == 5


def test_ten_picks_on_one_date_count_as_one_date_in_the_by_date_view():
    # One day with 10 winners (+10 excess) and 3 other days with a single loser each (-1 excess).
    rows = _rows(10, dates=["2027-01-04"], r=12.0, spy=2.0)
    for i, d in enumerate(["2027-01-11", "2027-01-18", "2027-01-25"]):
        rows += [{"signal_date": d, "ticker": f"L{i}", "r90": "0.0", "spy90": "1.0"}]
    out = sl._horizon_stats(rows, 90)
    assert out["dates_90d"] == 4
    assert out["beat_spy_90d"] == pytest.approx(10 / 13 * 100, abs=0.1)   # by pick: looks great
    assert out["dates_beat_spy_pct_90d"] == 25.0                            # by date: 1 of 4
    assert out["by_date_med_excess_90d"] == -1.0


def test_without_top_3_drops_the_three_largest_excess_returns():
    rows = [{"signal_date": f"2027-01-{i + 1:02d}", "ticker": f"T{i}", "r90": str(v), "spy90": "0"}
            for i, v in enumerate([100, 90, 80, 2, 1, -1, -2])]
    out = sl._horizon_stats(rows, 90)
    assert out["med_excess_90d"] == 2.0
    assert out["med_excess_ex_top3_90d"] == -0.0 + (1 + -1) / 2  # median of [2, 1, -1, -2] = 0
    assert out["med_excess_ex_top3_90d"] == 0.0


def test_without_top_3_needs_more_than_three_picks():
    assert sl._horizon_stats(_rows(3), 90)["med_excess_ex_top3_90d"] is None


def test_universe_excess_is_reported_separately():
    out = sl._horizon_stats(_rows(30, r=10.0, spy=2.0, univ=7.0), 90)
    assert out["med_excess_90d"] == 8.0
    assert out["med_excess_univ_90d"] == 3.0
    assert out["n_univ_90d"] == 30


def test_summary_of_an_empty_record_is_safe(tmp_path):
    out = sl.summarize_ledger(str(tmp_path / "signal_ledger.csv"))
    assert out["total_logged"] == 0 and out["recent"] == [] and out["days_checked"] == 0


def test_summary_counts_checked_days_and_lists_missed_ones(tmp_path):
    import pandas as pd

    days = pd.bdate_range("2026-12-01", "2027-02-26")
    rec = {"ledger": [], "outcomes": [], "days": [], "migrated": False,
           "paths": sl.sibling_paths(str(tmp_path / "signal_ledger.csv")), "held": {"ledger": 0, "outcomes": 0, "days": 0}}
    sl.append_day(rec, "2026-12-10", "x", [{"ticker": "AAA", "signal_close": 10, "conviction": 80,
                                            "fund_score": 70, "tech_score": 70, "exh_score": 20, "dca_zone": "3X DCA"}],
                  ["AAA"], "CLEAR", 700.0, days)
    sl.append_day(rec, "2026-12-14", "x", [], ["AAA"], "CLEAR", 700.0, days)  # Friday 2026-12-11 was missed
    sl.save_record(rec)
    out = sl.summarize_ledger(str(tmp_path / "signal_ledger.csv"))
    assert out["days_checked"] == 2
    assert out["days_missed"] == ["2026-12-11"]
    assert out["total_logged"] == 1 and out["open_count"] == 1
    assert out["latest_row_hash"] == rec["ledger"][-1]["row_hash"]
    assert out["first_30d_date"] == "2027-01-10"
