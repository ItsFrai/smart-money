"""Price against the stock's own 4 years reads the last 12 months, today and in history (23 Dec)."""

import numpy as np
import pandas as pd
import pytest

from smart_money_sniper import SELF_BAND_LAG_DAYS, _twelve_month_series, compute_historical_self_bands

FYE = pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"])
CAL = pd.bdate_range("2022-12-23", "2026-12-22")


def _at(day, *a):
    d = pd.Timestamp(day) + pd.Timedelta(days=SELF_BAND_LAG_DAYS)
    return _twelve_month_series(pd.DatetimeIndex([d]), pd.Series(FYE), *a)[0]


def test_year_ends_are_exact_and_days_between_are_joined_by_a_straight_line():
    a = (pd.Series([100.0, 200.0, 400.0, 300.0]), "2026-09-30", 900.0)
    assert _at("2023-12-31", *a) == 200 and _at("2025-12-31", *a) == 300 and _at("2026-09-30", *a) == 900
    assert _at("2024-07-01", *a) == pytest.approx(300, abs=1)  # half-way through the year
    assert _at("2026-12-01", *a) == 900  # nothing newer: hold the last known total
    assert np.isnan(_at("2022-12-30", *a))  # before the first period


def test_without_a_newer_12_month_total_the_last_fiscal_year_stands():
    fy = pd.Series([100.0, 200.0, 400.0, 300.0])
    for end, val in ((None, None), ("2026-09-30", np.nan), ("2025-09-30", 900.0)):  # missing, empty, older than the year
        assert _at("2026-11-01", fy, end, val) == 300
    assert np.isnan(_at("2026-11-01", pd.Series([np.nan] * 4), None, None))


def _bands(ttm):
    close = pd.DataFrame({"X": np.full(len(CAL), 50.0)}, index=CAL)
    fund = pd.DataFrame({"ticker": "X", "fye": FYE, "available_date": FYE + pd.Timedelta(days=65),
                         "revenue": [1000.0] * 4, "net_income": [100.0, 100.0, 100.0, 40.0], "fcf": [90.0] * 4})
    val = pd.DataFrame({"shares_out": [20.0], "fx_to_usd": [1.0]}, index=["X"])
    return compute_historical_self_bands(close, fund, val, ["X"], ttm)["X"]


def test_a_recovered_profit_is_not_called_dear_and_a_fall_is_not_called_cheap():
    # Capital One, 23 Dec: one bad fiscal year, since recovered. The old way said 56% above its usual.
    assert _bands(None)["pe_cur"] == 25  # last fiscal year: 50 * 20 / 40
    b = _bands({"X": {"end": "2026-09-30", "rev": 1000.0, "ni": 110.0, "fcf": 90.0}})
    assert b["pe_cur"] == pytest.approx(9.09, abs=0.01) and b["pe_cur"] < b["pe_med"]
    b = _bands({"X": {"end": "2026-09-30", "rev": 1000.0, "ni": 10.0, "fcf": 90.0}})
    assert b["pe_cur"] == 100 and b["pe_cur"] > 5 * b["pe_med"]


def test_a_loss_over_the_last_12_months_has_no_price_to_earnings():
    b = _bands({"X": {"end": "2026-09-30", "rev": 1000.0, "ni": -5.0, "fcf": -1.0}})
    assert "pe_med" in b and "pe_cur" not in b and "pfcf_cur" not in b
