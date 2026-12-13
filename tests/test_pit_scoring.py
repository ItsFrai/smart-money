"""
Historical (point-in-time) fundamental scores: the two historical copies must agree, and a
score for date T may only use data available on or before T.

The live score in smart_money_sniper.run_screener differs on purpose in places (it has inputs
history lacks); how close it should be is being settled separately, so it is not tested here.
"""

import numpy as np
import pandas as pd
import pytest

import dca_engine as de
import validate_conviction as vc
from synthetic import daily_universe, fundamentals

TICKERS, FRAMES, _ = daily_universe(12, seed=21)
W_CLOSE = FRAMES["close"].resample("W-FRI").last()
W_DATES = W_CLOSE.index
FUND = fundamentals(TICKERS)
SECTORS = {t: ("Financials" if i % 4 == 0 else "Information Technology") for i, t in enumerate(TICKERS)}


def test_both_historical_copies_give_the_same_score():
    dd = pd.DataFrame(-0.30, index=W_DATES, columns=W_CLOSE.columns)  # every week is a pullback
    rsi = pd.DataFrame(40.0, index=W_DATES, columns=W_CLOSE.columns)
    ok, f_new, _, trap = vc._build_pit_fund_scores(FUND, W_DATES, W_CLOSE, dd, rsi, SECTORS)
    compared = 0
    for t in TICKERS:
        fund_arr, trap_arr = de.compute_pit_fund_for_dates(
            t, W_DATES, W_DATES, W_CLOSE[t].values.astype(float), SECTORS[t], fund_df=FUND
        )
        idx = np.where(ok[t])[0]
        compared += len(idx)
        np.testing.assert_array_equal(fund_arr[idx], f_new[t][idx], err_msg=t)
        np.testing.assert_array_equal(trap_arr[idx], trap[t][idx], err_msg=t)
    assert compared > 1000


@pytest.mark.parametrize("cut", ["2019-06-28", "2022-03-25", "2025-11-28"])
def test_score_at_t_uses_no_later_data(cut):
    cut_ts = pd.Timestamp(cut)
    fund_cut = FUND[FUND["available_date"] <= cut_ts]
    w_cut = W_DATES[W_DATES <= cut_ts]
    for t in TICKERS:
        w_close = W_CLOSE[t].values.astype(float)
        full, _ = de.compute_pit_fund_for_dates(t, w_cut, W_DATES, w_close, SECTORS[t], fund_df=FUND)
        cut_only, _ = de.compute_pit_fund_for_dates(
            t, w_cut, w_cut, w_close[: len(w_cut)], SECTORS[t], fund_df=fund_cut
        )
        np.testing.assert_array_equal(full, cut_only, err_msg=f"{t} at {cut}")
