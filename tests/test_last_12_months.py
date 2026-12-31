"""The "Last 12 mo" business bar: never part of the yearly rows or scores."""
import os

import numpy as np
import pandas as pd

import dca_engine
from fetch_history_metrics import REQUIRED_COLS, TTM_COLS, ttm_metrics
from refresh_incremental import annual_due

QTRS = ["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31"]


def _t(rows: dict, cols=("2026-09-30",)) -> pd.DataFrame:
    return pd.DataFrame({pd.Timestamp(c): [v[i] for v in rows.values()] for i, c in enumerate(cols)}, index=list(rows))


ANNUAL = _t({"Total Revenue": [40], "Net Income": [4]}, ("2025-12-31",))
TTM_INC = _t({"Total Revenue": [46], "Net Income": [8]})
TTM_CF = _t({"Free Cash Flow": [6]})
Q_INC = _t({"Total Revenue": [13, 12, 11, 10], "Net Income": [2, 2, 2, 2]}, QTRS)
Q_CF = _t({"Free Cash Flow": [2, 2, 1, 1]}, QTRS)


def test_matches_four_quarters():
    r = ttm_metrics(ANNUAL, TTM_INC, TTM_CF, Q_INC, Q_CF)
    assert (r["ttm_end"], r["ttm_rev"], r["ttm_ni"], r["ttm_fcf"]) == ("2026-09-30", 46, 8, 6)


def test_disputed_number_is_dropped_alone():
    r = ttm_metrics(ANNUAL, _t({"Total Revenue": [46], "Net Income": [-115]}), TTM_CF,
                    _t({"Total Revenue": [13, 12, 11, 10], "Net Income": [5, 4, 3, 3]}, QTRS), Q_CF)
    assert np.isnan(r["ttm_ni"]) and r["ttm_rev"] == 46


def test_missing_quarter_skips_the_check():
    q = _t({"Total Revenue": [13, np.nan, 11, 10], "Net Income": [2, 2, 2, 2]}, QTRS)
    assert ttm_metrics(ANNUAL, TTM_INC, TTM_CF, q, Q_CF)["ttm_rev"] == 46


def test_uses_the_same_revenue_row_as_the_yearly_bars():
    r = ttm_metrics(_t({"Operating Revenue": [40]}), _t({"Total Revenue": [99], "Operating Revenue": [46]}), None, None, None)
    assert r["ttm_rev"] == 46


def test_cash_flow_from_another_period_is_dropped():
    r = ttm_metrics(ANNUAL, TTM_INC, _t({"Free Cash Flow": [6]}, ("2026-06-30",)), None, None)
    assert np.isnan(r["ttm_fcf"]) and r["ttm_rev"] == 46


def test_empty_input_has_every_key():
    r = ttm_metrics(None, None, None, None, pd.DataFrame())
    assert tuple(r) == TTM_COLS and all(pd.isna(v) for v in r.values())


def test_not_required():
    assert not set(TTM_COLS) & set(REQUIRED_COLS)


FUND = pd.DataFrame([{"ticker": "X", "fye": "2025-12-31", "available_date": "2026-03-01", "revenue": 40.0, "net_income": 4.0, "fcf": 5.0, "op_margin": 0.2}])
MAP = {"X": {"end": "2026-09-30", "rev": 100.0, "ni": np.nan, "fcf": -6.0}}


def test_bar_when_newer_than_the_last_year():
    assert dca_engine.extract_financials_ttm("X", fund_df=FUND, ttm_map=MAP) == {"end": "2026-09-30", "rev": 100, "ni": None, "fcf": -6}


def test_early_marks_a_year_that_ended_two_quarters_ago_or_less():
    early = lambda end: dca_engine.extract_financials_ttm("X", fund_df=FUND, ttm_map={"X": {**MAP["X"], "end": end}}).get("early")
    assert early("2026-03-31") and early("2026-06-30") and early("2026-09-30") is None


def test_no_bar_when_the_year_is_the_last_12_months():
    for end in ("2025-12-31", "2025-09-30"):
        assert dca_engine.extract_financials_ttm("X", fund_df=FUND, ttm_map={"X": {**MAP["X"], "end": end}}) is None


def test_exchange_rate_applied():
    val = pd.DataFrame({"fx_to_usd": [1.1]}, index=["X"])
    assert dca_engine.extract_financials_ttm("X", fund_df=FUND, val_df=val, ttm_map=MAP)["rev"] == 110


def test_yearly_rows_do_not_move(monkeypatch):
    rows = dca_engine.extract_financials_4y("X", fund_df=FUND)
    monkeypatch.setattr(dca_engine, "_get_history_ttm", lambda: MAP)
    assert dca_engine.extract_financials_4y("X", fund_df=FUND) == rows


def test_old_file_without_the_columns_is_fine(tmp_path, monkeypatch):
    p = tmp_path / "history_metrics.parquet"
    pd.DataFrame([{"ticker": "X", "roic": 0.1}]).to_parquet(p)
    monkeypatch.setattr(dca_engine, "HISTORY_METRICS_PATH", str(p))
    assert dca_engine._get_history_ttm() == {}
    assert dca_engine.extract_financials_ttm("X", fund_df=FUND) is None


def test_annual_due():
    hist = pd.DataFrame({"ticker": ["OLD", "NEW"], "ttm_end": ["2026-12-31", "2026-09-30"]})
    fund = pd.DataFrame({"ticker": ["OLD", "NEW"], "fye": ["2025-12-31", "2025-12-31"]})
    assert annual_due(hist, fund) == {"OLD"}
    assert annual_due(hist.drop(columns="ttm_end"), fund) == set()


def test_manual_run_can_refetch_everything():
    wf = open(os.path.join(os.path.dirname(__file__), "..", ".github", "workflows", "update_site.yml"), encoding="utf-8").read()
    assert 'default: "240"' in wf and 'full:' in wf
    assert "TRICKLE: ${{ inputs.trickle || '240' }}" in wf
    assert 'run: python refresh_incremental.py "$TRICKLE"' in wf
