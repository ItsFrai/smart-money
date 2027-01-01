"""Blank latest close repair (price_repair.py) and the deploy workflow's page-only check. No network."""

import os
import re
from datetime import date, datetime

import numpy as np
import pandas as pd

import price_repair as pr

SESSION = date(2026, 12, 15)


def ts(y, m, d, hh, mm):
    return int(datetime(y, m, d, hh, mm, tzinfo=pr.NY_TZ).timestamp())


def frame(last_closes):
    """Two-day yf.download-style frame: 14 Dec has closes, 15 Dec has `last_closes` (NaN = blank)."""
    idx = pd.to_datetime(["2026-12-14", "2026-12-15"])
    tickers = list(last_closes)
    cols = pd.MultiIndex.from_product([["Close", "Volume"], tickers])
    data = {}
    for t, c in last_closes.items():
        data[("Close", t)] = [100.0, c]
        data[("Volume", t)] = [10.0, 5.0]
    return pd.DataFrame(data, index=idx, columns=cols)


def test_is_session_close_rules():
    assert pr.is_session_close(101.5, ts(2026, 12, 15, 16, 0), SESSION)
    assert pr.is_session_close(101.5, ts(2026, 12, 15, 19, 59), SESSION)
    assert not pr.is_session_close(101.5, ts(2026, 12, 15, 15, 59), SESSION)   # intraday
    assert not pr.is_session_close(101.5, ts(2026, 12, 14, 16, 0), SESSION)    # older session
    assert not pr.is_session_close(101.5, ts(2026, 12, 16, 10, 0), SESSION)    # newer day
    assert not pr.is_session_close(float("nan"), ts(2026, 12, 15, 16, 0), SESSION)
    assert not pr.is_session_close(0, ts(2026, 12, 15, 16, 0), SESSION)
    assert not pr.is_session_close(None, None, SESSION)


def test_fills_only_blank_latest_close_and_only_when_stamped_after_close():
    raw = frame({"AAA": np.nan, "BBB": np.nan, "CCC": np.nan, "DDD": 55.0})
    metas = {
        "AAA": (123.0, ts(2026, 12, 15, 16, 0)),    # good
        "BBB": (124.0, ts(2026, 12, 15, 14, 30)),   # intraday: refuse
        "CCC": None,                                  # fetch failed: stay blank
    }
    calls = []

    def fetch(sym):
        calls.append(sym)
        return metas.get(sym)

    out, n = pr.repair_latest_close(raw, SESSION, fetch)
    assert n == 1
    last = out.loc["2026-12-15", "Close"]
    assert last["AAA"] == 123.0
    assert pd.isna(last["BBB"]) and pd.isna(last["CCC"])
    assert last["DDD"] == 55.0                       # real close never overwritten
    assert "DDD" not in calls                        # and never even looked up
    assert out.loc["2026-12-14", "Close"].tolist() == [100.0] * 4   # earlier rows untouched
    assert out["Volume"].equals(raw["Volume"])
    assert pd.isna(raw.loc["2026-12-15", ("Close", "AAA")])        # input not modified


def test_a_symbol_that_failed_to_download_stays_empty_so_it_is_fetched_again():
    raw = frame({"SPY": np.nan, "QQQ": np.nan})
    raw[("Close", "SPY")] = np.nan  # 30 Dec 2026: "database is locked"; one filled day left SPY a 1-day history
    out, n = pr.repair_latest_close(raw, SESSION, lambda s: (123.0, ts(2026, 12, 15, 16, 0)))
    assert n == 1 and out[("Close", "SPY")].isna().all() and out[("Close", "QQQ")].iloc[-1] == 123.0


def test_ignores_frame_without_the_session_row():
    raw = frame({"AAA": np.nan}).iloc[:1]           # only 14 Dec
    out, n = pr.repair_latest_close(raw, SESSION, lambda s: (1.0, ts(2026, 12, 15, 16, 0)))
    assert n == 0 and out.equals(raw)


def test_single_ticker_plain_columns():
    idx = pd.to_datetime(["2026-12-14", "2026-12-15"])
    raw = pd.DataFrame({"Open": [1.0, 2.0], "Close": [100.0, np.nan]}, index=idx)
    out, n = pr.repair_single(raw, "SPY", SESSION, lambda s: (101.0, ts(2026, 12, 15, 16, 0)))
    assert n == 1 and out["Close"].iloc[-1] == 101.0
    out2, n2 = pr.repair_single(raw, "SPY", SESSION, lambda s: (101.0, ts(2026, 12, 15, 11, 0)))
    assert n2 == 0 and pd.isna(out2["Close"].iloc[-1])


def test_download_wrapper_skips_crypto_and_non_daily(monkeypatch):
    import pytest

    pytest.importorskip("yfinance")
    import expand_universe as eu

    raw = frame({"AAA": np.nan, "BTC-USD": np.nan})
    monkeypatch.setattr(eu, "_expected_latest_trading_day", lambda: pd.Timestamp("2026-12-15"))
    seen = []
    monkeypatch.setattr(pr, "fetch_chart_meta", lambda s: seen.append(s) or (9.0, ts(2026, 12, 15, 16, 5)))
    out = eu._repair_blank_latest_close(raw, ("AAA",), {})
    assert out.loc["2026-12-15", ("Close", "AAA")] == 9.0
    assert pd.isna(out.loc["2026-12-15", ("Close", "BTC-USD")])
    assert seen == ["AAA"]
    same = eu._repair_blank_latest_close(raw, ("AAA",), {"interval": "1h"})
    assert same is raw


def test_workflow_fetches_the_before_commit():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    wf = open(os.path.join(root, ".github", "workflows", "update_site.yml"), encoding="utf-8").read()
    # the broken `cond && 0 || 1` expression (always 1) must not come back
    assert not re.search(r"fetch-depth:\s*\$\{\{[^}]*&&\s*0\s*\|\|", wf)
    decide = wf.split("name: Decide - full build or page-only", 1)[1].split("- name:", 1)[0]
    assert 'fetch --no-tags --depth=1 origin "$BEFORE"' in decide
    assert decide.index("fetch --no-tags") < decide.index("git diff --name-only")
