"""Added stocks (`Source` == "Extra") are measured against the original group and never move it: its scores, the
market numbers, the volatility labels and both nightly records are the same with and without them."""
import contextlib
import io
import os

import numpy as np
import pandas as pd
import pytest

import build_static_site
import data_store
import signal_ledger
import smart_money_sniper
import web_app
from dca_engine import volatility_thirds

DATES = pd.bdate_range(end="2030-06-07", periods=900)
BASE = [f"B{i:02d}" for i in range(16)]
EXTRA = [f"X{i:02d}" for i in range(16)]
SECTOR = "Health Care"


def _prices(tickers):
    out = {}
    for t in tickers:
        rng = np.random.default_rng(int(t[1:]) + (1000 if t[0] == "X" else 0))
        vol = 0.05 if t[0] == "X" else 0.015  # extras are far wilder, so they would move every cut
        out[t] = 100 * np.exp(np.cumsum(rng.normal(-0.001 if t[0] == "X" else 0.0004, vol, len(DATES))))
    return pd.DataFrame(out, index=DATES)


def _write(root, tickers):
    data, results = root / "data", root / "results"
    data.mkdir(parents=True), results.mkdir()
    close = _prices(tickers)
    for name, df in (("open", close), ("high", close * 1.01), ("low", close * 0.99), ("close", close),
                     ("volume", close * 0 + 5e6)):
        df.to_pickle(data / f"sniper_{name}.pkl")
    bench = close[["B00"]].rename(columns={"B00": "SPY"}).assign(QQQ=lambda d: d.SPY, **{"^IRX": 4.0, "^VIX": 18.0})
    pd.to_pickle({k: bench for k in ("open", "high", "low", "close", "volume")}, data / "benchmarks.pkl")
    pd.DataFrame([{"Symbol": t, "Security": t, "GICS Sector": SECTOR,
                   "Source": "Extra" if t[0] == "X" else "SP500", "AssetType": "equity"} for t in tickers]
                 ).to_csv(data / "universe_meta.csv", index=False)
    val, fund = [], []
    for t in tickers:
        i, x = int(t[1:]), t[0] == "X"
        val.append({"ticker": t, "short_name": t, "sector_yf": SECTOR, "industry": "Biotech",
                    "fwd_pe": 90.0 if x else 10.0 + i, "trail_pe": 100.0 if x else 12.0 + i, "ev_ebitda": 8.0 + i,
                    "ps_ratio": 40.0 if x else 2.0 + i / 10, "pb_ratio": 3.0, "roe": 0.2, "op_margin_live": 0.25,
                    "fcf_yield": -0.4 if x else 0.05, "net_debt_ebitda": 20.0 if x else 1.0 + i / 10,
                    "rev_growth_live": 0.1, "fwd_eps_growth": 0.1, "shares_out": 1e8, "mcap": 1e10})
        for y in range(2026, 2030):
            fund.append({"ticker": t, "fye": pd.Timestamp(f"{y}-12-31"), "available_date": pd.Timestamp(f"{y + 1}-02-15"),
                         "revenue": 1e9 * 1.1 ** (y - 2026), "op_income": 2e8, "net_income": 1.5e8,
                         "gross_profit": 5e8, "fcf": 1e8, "rev_growth_yoy": 0.1, "op_margin": 0.2,
                         "gross_margin": 0.5, "fcf_margin": 0.1, "net_income_pos": True, "fcf_pos": True})
    pd.DataFrame(val).to_parquet(data / "valuations_full.parquet")
    pd.DataFrame(fund).to_parquet(data / "fundamentals.parquet")
    return data, results


def _build(root, tickers, monkeypatch):
    data, results = _write(root, tickers)
    monkeypatch.setattr(data_store, "UNIVERSE_META_PATH", str(data / "universe_meta.csv"))
    monkeypatch.setattr(data_store, "VALUATIONS_PATH", str(data / "valuations_full.parquet"))
    for mod in (smart_money_sniper, web_app):
        monkeypatch.setattr(mod, "DATA_DIR", str(data))
        monkeypatch.setattr(mod, "RESULTS_DIR", str(results))
        monkeypatch.setattr(mod, "VALUATIONS_PATH", str(data / "valuations_full.parquet"))
        monkeypatch.setattr(mod, "FUNDAMENTALS_PATH", str(data / "fundamentals.parquet"))
    monkeypatch.setattr(signal_ledger, "DATA_DIR", str(data))
    monkeypatch.setattr(signal_ledger, "RESULTS_DIR", str(results))
    with contextlib.redirect_stdout(io.StringIO()):
        screener = smart_money_sniper.run_screener(open_browser=False, start_server=False, offline=True)
    state = web_app.AppState()
    vols = build_static_site.compute_vol_labels(state)
    close = pd.read_pickle(data / "sniper_close.pkl")
    bench = pd.read_pickle(data / "benchmarks.pkl")
    universe = signal_ledger._todays_picks(close, bench)[1]
    strip = lambda rows: {r["ticker"]: {k: v for k, v in r.items() if k != "earnings"} for r in rows if r["ticker"][0] == "B"}
    return {
        "screener": strip(screener["stocks"]),
        "directory": strip(state.directory),
        "pulse": state.market_pulse,
        "sectors": state.sectors,
        "vol": {t: v for t, v in vols.items() if t[0] == "B"},
        "universe": universe,
    }, state, vols


def test_added_stocks_change_nothing_for_the_original_group(tmp_path, monkeypatch):
    alone, _, _ = _build(tmp_path / "a", BASE, monkeypatch)
    both, state, vols = _build(tmp_path / "b", BASE + EXTRA, monkeypatch)
    for key in alone:
        assert both[key] == alone[key], key
    assert all(state.dir_by_ticker[t].get("extra") == 1 and t in vols for t in EXTRA)
    assert not any(state.dir_by_ticker[t].get("extra") for t in BASE)


def test_volatility_of_an_added_stock_uses_the_original_cuts():
    vols = {"A": 0.1, "B": 0.2, "C": 0.3, "LOW": 0.01, "HIGH": 9.0, "MID": 0.25}
    out = volatility_thirds(vols, frozenset({"LOW", "HIGH", "MID"}))
    assert out == {"A": "s", "B": "n", "C": "v", "LOW": "s", "MID": "v", "HIGH": "v"}
