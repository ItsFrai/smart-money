"""Price against the stock's own 4 years reads the last 12 months, today and in history (23 Dec)."""

import numpy as np
import pandas as pd
import pytest

from smart_money_sniper import SELF_BAND_LAG_DAYS, _twelve_month_series, compute_historical_self_bands

FYE = pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"])
CAL = pd.bdate_range("2022-12-23", "2026-12-22")


def _at(day, *a):
    d = pd.Timestamp(day) + pd.Timedelta(days=SELF_BAND_LAG_DAYS)
    return _twelve_month_series(pd.DatetimeIndex([d, d + pd.Timedelta(days=1)]), pd.Series(FYE), *a)[0]  # [1] is "today"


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


def test_today_uses_the_newest_total_without_the_wait():
    # A bank reports 31 Dec results on 15 Jan: "Now" must not blend them with last year until mid-February.
    days = pd.bdate_range("2026-06-01", "2027-01-20")
    out = _twelve_month_series(days, pd.Series(FYE), pd.Series([100.0, 200.0, 400.0, 300.0]), "2026-12-31", 900.0)
    assert out[-1] == 900 and 300 < out[-2] < 900


@pytest.fixture()
def screener(tmp_path, monkeypatch):
    """The real run_screener on made-up files: T001 has recovered, T002 is now losing money and burning cash."""
    import dca_engine
    import fetch_history_metrics as fhm
    import smart_money_sniper as sms
    from tests.synthetic import daily_universe, fundamentals

    tickers, frames, bench = daily_universe(6)
    # Yahoo's own shares, trailing P/E and cash flow stay positive for all: the old fallbacks would have used them.
    val = pd.DataFrame({"ticker": tickers, "short_name": tickers, "industry": "Software", "sector_yf": "Technology", "shares_out": 1e9,
                        "fx_to_usd": 1.0, "fwd_pe": 20.0, "trail_pe": 25.0, "trail_eps": 1.0, "fwd_eps": 2.0, "ps_ratio": 3.0,
                        "pb_ratio": 4.0, "ev_ebitda": 12.0, "fcf_yield": 0.05, "roe": 0.2, "op_margin_live": 0.2, "rev_growth_live": 0.1,
                        "net_debt_ebitda": 1.0, "analyst_upside": 0.1, "fwd_eps_growth": 0.1})
    fund = fundamentals(tickers).assign(net_income=1e9, fcf=1e9, net_income_pos=True, fcf_pos=True)
    hist = pd.DataFrame({"ticker": tickers, **{c: np.nan for c in fhm.REQUIRED_COLS}, "ttm_end": "2026-09-30",
                         "ttm_rev": 9e9, "ttm_ni": 1e9, "ttm_fcf": 1e9}).set_index("ticker", drop=False)
    hist.loc["T001", "ttm_ni"], hist.loc["T002", ["ttm_ni", "ttm_fcf"]] = 4e9, [-1e9, -1e9]
    for k in ("open", "high", "low", "close", "volume"):
        frames[k].to_pickle(tmp_path / f"sniper_{k}.pkl")
    bench = {k: df.assign(**{"QQQ": df["SPY"], "SHY": 80.0, "^IRX": 4.0, "^VIX": 17.0}) for k, df in bench.items()}
    pd.to_pickle(bench, tmp_path / "benchmarks.pkl")
    pd.DataFrame({"Symbol": tickers, "GICS Sector": "Information Technology"}).to_csv(tmp_path / "universe_meta.csv", index=False)
    for name, df in (("fundamentals", fund), ("valuations_full", val), ("history_metrics", hist)):
        df.reset_index(drop=True).to_parquet(tmp_path / f"{name}.parquet")
    monkeypatch.setattr(sms, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(sms, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(sms, "FUNDAMENTALS_PATH", str(tmp_path / "fundamentals.parquet"))
    monkeypatch.setattr(sms, "VALUATIONS_PATH", str(tmp_path / "valuations_full.parquet"))
    monkeypatch.setattr(fhm, "HIST_METRICS_PATH", str(tmp_path / "history_metrics.parquet"))
    monkeypatch.setattr(dca_engine, "HISTORY_METRICS_PATH", str(tmp_path / "history_metrics.parquet"))
    out = sms.run_screener(open_browser=False, start_server=False, offline=True)
    return {s["ticker"]: s for s in out["stocks"]}


def test_the_screener_reads_the_12_month_totals(screener):
    pe = {t: {b["name"]: b["val"] for b in s["val_bands"]} for t, s in screener.items()}
    px = {t: s["price"] for t, s in screener.items()}
    assert pe["T001"]["Annual P/E"] == pytest.approx(px["T001"] / 4, abs=0.06)  # 4 dollars a share, not last year's 1
    assert pe["T003"]["Annual P/E"] == pytest.approx(px["T003"], abs=0.06)


def test_a_12_month_loss_or_cash_burn_never_falls_back_to_yahoo_ratios(screener):
    s = screener["T002"]
    names = {b["name"] for b in s["val_bands"]}
    assert "Annual P/E" not in names and "Price / FCF" not in names and "Price / Sales" in names
    assert s["vs_self_pe"] is None and s["vs_self_pfcf"] is None and s["trail_pe"] > 0
