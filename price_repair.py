"""
Fill ONE known Yahoo gap: the latest session's daily bar arrives with a blank close.

On 15 Dec 2026 `yf.download` returned the 15 Dec row for every ticker with an empty Close, so
the stale-data gate in quality_gate.py refused every build. Yahoo's chart endpoint already had
the real closing price in `meta.regularMarketPrice`, so for that one row we copy it over.

Guard rails (an earlier loosening of the gate once published OLDER prices over newer live ones):
  - only the row dated `session` (the last completed NYSE session) is touched
  - only a blank Close is filled; real numbers are never overwritten, no other row changes
  - the price counts only if its timestamp falls on `session` at or after 16:00 New York time,
    so an intraday or previous-day price can never pose as the close
  - a ticker whose price cannot be fetched or is not stamped that way stays blank, and the
    gate fails exactly as before
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time
from typing import Callable
from zoneinfo import ZoneInfo

import pandas as pd
import requests

NY_TZ = ZoneInfo("America/New_York")
CLOSE_ET = time(16, 0)
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SmartMoneyResearch/1.0"}

# (price, unix timestamp) or None
MetaFetcher = Callable[[str], "tuple[float, int] | None"]


def fetch_chart_meta(sym: str, timeout: float = 10.0) -> tuple[float, int] | None:
    """(regularMarketPrice, regularMarketTime) from Yahoo's chart endpoint, or None."""
    try:
        r = requests.get(
            CHART_URL.format(sym=sym), params={"range": "1d", "interval": "1d"},
            headers=HEADERS, timeout=timeout,
        )
        r.raise_for_status()
        meta = r.json()["chart"]["result"][0]["meta"]
        return float(meta["regularMarketPrice"]), int(meta["regularMarketTime"])
    except Exception:
        return None


def is_session_close(price, ts, session: date) -> bool:
    """True when `price` is a usable number stamped on `session` at or after 16:00 ET."""
    try:
        p = float(price)
        t = datetime.fromtimestamp(int(ts), NY_TZ)
    except (TypeError, ValueError, OverflowError, OSError):
        return False
    if not math.isfinite(p) or p <= 0:
        return False
    return t.date() == session and t.time() >= CLOSE_ET


def _close_columns(raw: pd.DataFrame) -> list:
    """Column keys of every Close series in a yf.download frame (MultiIndex or single level)."""
    if isinstance(raw.columns, pd.MultiIndex):
        return [c for c in raw.columns if str(c[0]).lower() == "close"]
    return [c for c in raw.columns if str(c).lower() == "close"]


def repair_latest_close(
    raw: pd.DataFrame,
    session: date,
    fetch: MetaFetcher | None = None,
    max_workers: int = 16,
) -> tuple[pd.DataFrame, int]:
    """Return (frame, number of closes filled). The input frame is not modified."""
    fetch = fetch or fetch_chart_meta
    if raw is None or raw.empty or not len(raw.index):
        return raw, 0
    idx = pd.to_datetime(raw.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    rows = [i for i, d in enumerate(idx.normalize()) if d.date() == session]
    if not rows:
        return raw, 0
    row = rows[-1]

    blanks = []  # (column key, ticker)
    for col in _close_columns(raw):
        # A symbol with no closes at all failed to download: one filled day would hide that from the retry.
        if pd.isna(raw.iloc[row][col]) and raw[col].notna().any():
            sym = col[1] if isinstance(col, tuple) else None
            blanks.append((col, sym))
    if not blanks:
        return raw, 0
    # A single-ticker download has no ticker level: the caller must pass it via `_single`.
    syms = [s for _, s in blanks]
    if any(s is None for s in syms):
        return raw, 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        metas = list(ex.map(fetch, syms))
    out = raw.copy()
    filled = 0
    for (col, _sym), meta in zip(blanks, metas):
        if meta and is_session_close(meta[0], meta[1], session):
            out.iloc[row, out.columns.get_loc(col)] = meta[0]
            filled += 1
    return out, filled


def repair_single(
    raw: pd.DataFrame, sym: str, session: date, fetch: MetaFetcher | None = None
) -> tuple[pd.DataFrame, int]:
    """Same as repair_latest_close for a one-ticker download with plain columns."""
    if raw is None or raw.empty or isinstance(raw.columns, pd.MultiIndex):
        return raw, 0
    wide = raw.copy()
    wide.columns = pd.MultiIndex.from_product([wide.columns, [sym]])
    fixed, n = repair_latest_close(wide, session, fetch)
    if n:
        fixed.columns = fixed.columns.get_level_values(0)
        return fixed, n
    return raw, 0
