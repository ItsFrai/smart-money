"""expand_universe re-fetches a benchmark that a threaded batch download left empty."""

import numpy as np
import pandas as pd

import expand_universe as eu

IDX = pd.bdate_range("2026-12-01", "2026-12-11")


def _fields(with_vix: bool) -> dict:
    cols = ["SPY", "QQQ", "^VIX"]
    out = {}
    for f in eu.OHLCV_COLS:
        df = pd.DataFrame(100.0, index=IDX, columns=cols)
        if not with_vix:
            df["^VIX"] = np.nan  # what the batch returns after "database is locked"
        out[f] = df
    return out


def _single(sym):
    return pd.DataFrame({c: 23.2 for c in eu.OHLCV_COLS}, index=IDX)


def test_empty_symbol_is_refetched_single_threaded(monkeypatch):
    calls = []

    def fake_download(sym, **kw):
        calls.append((sym, kw.get("threads")))
        return _single(sym)

    monkeypatch.setattr(eu, "_yf_download_with_retry", fake_download)
    out = eu._fill_missing_symbols(_fields(with_vix=False), ["SPY", "QQQ", "^VIX"], "2026-12-12")
    assert calls == [("^VIX", False)]
    assert out["Close"]["^VIX"].iloc[-1] == 23.2
    assert out["Close"]["SPY"].iloc[-1] == 100.0


def test_missing_column_is_added(monkeypatch):
    monkeypatch.setattr(eu, "_yf_download_with_retry", lambda sym, **kw: _single(sym))
    f = _fields(with_vix=True)
    f = {k: v.drop(columns=["^VIX"]) for k, v in f.items()}
    out = eu._fill_missing_symbols(f, ["SPY", "^VIX"], "2026-12-12")
    assert out["Close"]["^VIX"].notna().all()


def test_nothing_refetched_when_complete(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("should not download")

    monkeypatch.setattr(eu, "_yf_download_with_retry", boom)
    f = _fields(with_vix=True)
    assert eu._fill_missing_symbols(f, ["SPY", "QQQ", "^VIX"], "2026-12-12") is f


def test_still_empty_stays_missing(monkeypatch):
    monkeypatch.setattr(eu, "_yf_download_with_retry", lambda sym, **kw: pd.DataFrame())
    out = eu._fill_missing_symbols(_fields(with_vix=False), ["^VIX"], "2026-12-12")
    assert out["Close"]["^VIX"].isna().all()  # the quality gate then blocks the deploy
