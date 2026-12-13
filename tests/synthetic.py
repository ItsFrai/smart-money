"""Seeded synthetic market data for tests. No network, no data/*.pkl files."""

from __future__ import annotations

import numpy as np
import pandas as pd


def weekly_ohlcv(seed: int, n: int, *, rally_start: bool = False, volume: str = "normal") -> pd.DataFrame:
    """One ticker's weekly candles. volume: 'normal', 'zero' (like an index) or 'gaps' (3 missing values)."""
    rng = np.random.default_rng(seed)
    c = 50 * np.exp(np.cumsum(rng.normal(rng.uniform(-0.01, 0.01), rng.uniform(0.02, 0.09), n)))
    if rally_start:
        c[: min(20, n)] = np.linspace(10, 30, min(20, n))
    h = c * (1 + rng.uniform(0, 0.05, n))
    lo = c * (1 - rng.uniform(0, 0.05, n))
    v = rng.uniform(1e5, 1e7, n)
    if volume == "zero":
        v[:] = 0.0
    elif volume == "gaps":
        v[rng.integers(0, n, 3)] = np.nan
    idx = pd.date_range("2012-01-06", periods=n, freq="W-FRI")
    return pd.DataFrame({"open": c, "high": h, "low": lo, "close": c, "volume": v}, index=idx)


def daily_universe(n_tickers: int = 30, seed: int = 3):
    """Daily OHLCV frames for a small universe plus SPY benchmarks, ending on a fixed date."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-04", "2026-12-11")
    n = len(idx)
    tickers = [f"T{i:03d}" for i in range(n_tickers)]
    cols = {k: {} for k in ("open", "high", "low", "close", "volume")}
    for k, t in enumerate(tickers):
        c = 30 * np.exp(np.cumsum(rng.normal(rng.uniform(-3e-4, 8e-4), rng.uniform(0.01, 0.035), n)))
        if k % 5 == 0:  # late listing
            c[: int(rng.integers(500, n - 200))] = np.nan
        if k % 7 == 0:  # two-week trading halt
            g = int(rng.integers(1000, n - 100))
            c[g : g + 10] = np.nan
        cols["close"][t] = c
        cols["open"][t] = c
        cols["high"][t] = c * 1.01
        cols["low"][t] = c * 0.99
        cols["volume"][t] = np.where(np.isfinite(c), 1e6, np.nan)
    frames = {k: pd.DataFrame(v, index=idx) for k, v in cols.items()}
    spy = 400 * np.exp(np.cumsum(rng.normal(3e-4, 0.01, n)))
    bench = {
        k: pd.DataFrame({"SPY": v}, index=idx)
        for k, v in (("open", spy), ("high", spy * 1.005), ("low", spy * 0.995), ("close", spy), ("volume", np.full(n, 1e8)))
    }
    return tickers, frames, bench


def screener_rows(tickers: list[str], seed: int = 5) -> dict[str, dict]:
    """Minimal screener records so the directory computes conviction."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, t in enumerate(tickers):
        out[t] = {
            "ticker": t, "short_name": t, "industry": "Software", "fwd_pe": 20.0,
            "score": int(rng.integers(35, 95)),
            "cyclical_trap": k % 11 == 0, "value_trap": False,
            "qualified_setup": k % 3 != 0, "setup_note": "Qualified",
            "dilution_warning": False,
        }
    return out


def fundamentals(tickers: list[str], seed: int = 9) -> pd.DataFrame:
    """Annual filings in the fundamentals.pkl layout, available 75 days after fiscal year end."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in tickers:
        rev = rng.uniform(1e9, 5e10)
        ni_m = rng.uniform(0.05, 0.25)
        for y in range(2014, 2026):
            rev *= 1 + rng.normal(0.08, 0.08)
            om = float(np.clip(ni_m + rng.normal(0.05, 0.03), -0.1, 0.5))
            fm = float(np.clip(om + rng.normal(0, 0.04), -0.1, 0.45))
            ni = rev * float(np.clip(ni_m + rng.normal(0, 0.03), -0.05, 0.4))
            fye = pd.Timestamp(f"{y}-12-31")
            rows.append({
                "ticker": t, "fye": fye, "available_date": fye + pd.Timedelta(days=75),
                "revenue": rev, "net_income": ni, "fcf": rev * fm, "op_margin": om,
                "gross_margin": om + 0.3, "fcf_margin": fm, "rev_growth_yoy": float(rng.normal(0.08, 0.08)),
            })
    return pd.DataFrame(rows)
