"""
The DCA zone is computed by three copies: the chart (compute_candle_zones), the live partial
bar (_eval_zone_bar_incremental) and the stock table (build_universe_directory). They must agree.
"""

import numpy as np
import pandas as pd
import pytest

import dca_engine as de
from synthetic import daily_universe, weekly_ohlcv


def _incremental_mismatches(df: pd.DataFrame, tf: str) -> list[tuple]:
    z = de.compute_candle_zones(df, tf=tf)
    if z.empty:
        return []
    closes, highs = df["close"].values, df["high"].values
    rets = pd.Series(closes).pct_change().values
    g, lo, cnt = de._precompute_ewm_rsi_state(closes, de.ZONE_PARAMS[tf]["rsi_n"])
    bad = []
    for i in range(14, len(df)):
        zi = de._eval_zone_bar_incremental(closes, highs, rets, g, lo, cnt, i, closes[i], highs[i], tf == "M")[0]
        if zi != z["zone"].iloc[i]:
            bad.append((tf, i, z["zone"].iloc[i], zi))
    return bad


@pytest.mark.parametrize("seed", range(12))
def test_live_bar_matches_chart_on_established_tickers(seed):
    df = weekly_ohlcv(seed, 260)
    bad = [b for b in _incremental_mismatches(df, "W") + _incremental_mismatches(df, "M") if b[1] >= 18]
    assert bad == []


@pytest.mark.xfail(strict=True, reason="Known drift: with no down bar yet the chart uses RSI 50, the live bar 100")
def test_live_bar_matches_chart_when_no_down_bar_yet():
    assert _incremental_mismatches(weekly_ohlcv(0, 60, rally_start=True), "W") == []


@pytest.mark.xfail(strict=True, reason="Known drift: the chart needs 17 weekly highs for drawdown, the live bar does not")
def test_live_bar_matches_chart_on_new_listings():
    bad = []
    for seed in range(20):
        bad += [b for b in _incremental_mismatches(weekly_ohlcv(seed, 40), "W") if b[1] < 18]
    assert bad == []


def test_stock_table_zone_matches_chart(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "DATA_DIR", str(tmp_path))  # never read the real data/ folder
    tickers, f, bench = daily_universe(40)
    dirs = de.build_universe_directory(
        f["open"], f["high"], f["low"], f["close"], bench, pd.DataFrame(),
        {t: "Information Technology" for t in tickers}, {}, s_vol=f["volume"], crypto_ohlcv={},
    )
    table = {d["ticker"]: d["dca_zone"] for d in dirs}
    checked = 0
    for t in tickers:
        w = de.resample_ohlcv(f["open"][t], f["high"][t], f["low"][t], f["close"][t], f["volume"][t], "W")
        z = de.compute_candle_zones(w, "W")
        if z.empty or t not in table:
            continue
        checked += 1
        assert table[t] == z["zone"].iloc[-1], t
    assert checked >= 35
