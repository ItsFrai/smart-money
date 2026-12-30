"""Building four stocks at a time writes the same files and returns the same rows as one at a time."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

import build_static_site as bss


def _ohlcv(seed):
    idx = pd.bdate_range(end="2030-06-07", periods=600)
    c = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, len(idx)))), index=idx)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6})


def test_workers_match_one_at_a_time(tmp_path, monkeypatch):
    tickers = [f"T{i}" for i in range(20)] + ["SHORT"]
    data = {t: _ohlcv(i) for i, t in enumerate(tickers)}
    data["SHORT"] = data["SHORT"].head(10)
    state = SimpleNamespace(
        get_ohlcv_and_meta=lambda t: (data[t], {"ticker": t, "sector": "Energy"}),
        dir_by_ticker={}, val_df=pd.DataFrame(), fund_df=pd.DataFrame(),
    )
    monkeypatch.setattr(bss, "_SHARED", (state, {}, None, None, {}, {}))

    def build(workers):
        out = tmp_path / str(workers)
        out.mkdir()
        monkeypatch.setattr(bss, "OUT_DCA", str(out))
        monkeypatch.setenv("BUILD_WORKERS", str(workers))
        rows = list(bss._map_stocks(tickers))
        return rows, {p.name: p.read_bytes() for p in out.iterdir()}

    rows, files = build(1)
    assert rows[-1] is None and len(files) == 20
    assert build(4) == (rows, files)
