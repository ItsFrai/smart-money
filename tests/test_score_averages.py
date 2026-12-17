"""Payload fields conv_hist / fund_hist (Python). The averages table itself was removed from the page on 17 Dec (Fraidoon)."""

import json
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import dca_engine as de  # noqa: E402

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")


def _payload(etf=False):
    from tests.synthetic import daily_universe, fundamentals, screener_rows

    tickers, f, _bench = daily_universe(8)
    tk = tickers[1]
    ohlcv = pd.DataFrame({k: f[k][tk] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
    meta = dict(screener_rows(tickers)[tk], sector="Index ETF" if etf else "Information Technology",
                qualified_setup=False, cyclical_trap=False, value_trap=False)
    val_df = pd.DataFrame({"sector_yf": ["Technology"], "fcf_yield": [0.04], "net_debt_ebitda": [1.0],
                           "rev_growth_live": [0.1], "fwd_eps_growth": [0.1], "op_margin_live": [0.2],
                           "trail_pe": [25.0], "fwd_pe": [20.0]}, index=[tk])
    fund = fundamentals([tk])
    p = de.build_dca_chart_payload(ohlcv, tk, tf="W", years=5, stock_meta=meta, fund_df=fund, val_df=val_df)
    return p, tk, fund


def test_last_daily_point_carries_history_scores_and_matches_the_chart_path():
    p, tk, fund = _payload()
    ds = p["daily_score_series"]
    assert p["quality_grade"] not in ("ETF / Custom", "Crypto")
    last = ds[-1]
    assert "fund_hist" in last and "conv_hist" in last
    assert all("fund_hist" not in r and "conv_hist" not in r for r in ds[:-1])
    # fund_hist is the same number compute_pit_fund_for_dates gives for that date
    from tests.synthetic import daily_universe
    _t, f, _b = daily_universe(8)
    d_idx = pd.DatetimeIndex(pd.to_datetime([r["d"] for r in ds]))
    wk = pd.DataFrame({"c": f["close"][tk].dropna()}).resample("W-FRI").last().dropna()
    pit_f, _tr = de.compute_pit_fund_for_dates(ticker=tk, target_dates=d_idx[-1:], w_dates=wk.index,
                                               w_close=wk["c"].values, sector=p["meta"].get("sector", "Information Technology"),
                                               fund_df=fund)
    if np.isfinite(pit_f[0]):
        assert last["fund_hist"] == int(pit_f[0])
    # live fields are still the live scores
    assert last["fund_mode"] == "live"
    assert last["conv"] is not None


def test_etf_payload_has_neither_field():
    p, _tk, _f = _payload(etf=True)
    last = p["daily_score_series"][-1]
    assert "fund_hist" not in last and "conv_hist" not in last
    assert last["fund_mode"] == "tech_only"


# ---------------- Node: scoreAverages / scoreAvgHtml ----------------
