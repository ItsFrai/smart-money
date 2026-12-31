"""Safe on-disk format for the metadata tables that are tracked in git.

`data/fundamentals`, `data/valuations_full` and `data/history_metrics` used to be
Python pickles. Loading a pickle runs code, and a pickle's diff can't be reviewed
in a pull request, so a swapped file could run anything in CI or on a laptop.
Parquet holds only data, so these three tables are stored as Parquet instead.

The large price caches (`data/sniper_*.pkl`, `benchmarks.pkl`, ...) stay pickles:
they are gitignored and only ever written by this machine's own pipeline run.
"""

from __future__ import annotations

import os

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

FUNDAMENTALS_PATH = os.path.join(DATA_DIR, "fundamentals.parquet")
VALUATIONS_PATH = os.path.join(DATA_DIR, "valuations_full.parquet")
HISTORY_METRICS_PATH = os.path.join(DATA_DIR, "history_metrics.parquet")


UNIVERSE_META_PATH = os.path.join(DATA_DIR, "universe_meta.csv")
_extra_cache: tuple = (None, frozenset())


def extra_tickers() -> frozenset:
    """Stocks added beyond the original group (`Source` == "Extra" in universe_meta.csv). The original group stays
    the yardstick: extras are measured against it but never move a median, a cut or the nightly records."""
    global _extra_cache
    try:
        key = (UNIVERSE_META_PATH, os.stat(UNIVERSE_META_PATH).st_mtime_ns)
    except OSError:
        return frozenset()
    if _extra_cache[0] != key:
        meta = pd.read_csv(UNIVERSE_META_PATH)
        found = meta.loc[meta["Source"] == "Extra", "Symbol"] if "Source" in meta.columns else []
        _extra_cache = (key, frozenset(found))
    return _extra_cache[1]


def read_table(path: str) -> pd.DataFrame:
    """Read a tracked metadata table. Missing file -> empty DataFrame."""
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_parquet(path)


def _coerce_mixed_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Make object columns Parquet-friendly: all-numeric -> float, otherwise -> str (NaN kept)."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype != object:
            continue
        num = pd.to_numeric(out[col], errors="coerce")
        if num.notna().sum() == out[col].notna().sum():
            out[col] = num
        else:
            out[col] = out[col].map(lambda v: v if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))
    return out


def write_table(df: pd.DataFrame, path: str) -> None:
    """Write a tracked metadata table atomically (temp file, then rename)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    try:
        df.to_parquet(tmp)
    except Exception:
        # A fetch can return an odd mix of types in one column (e.g. str and int);
        # Parquet needs one type per column, so normalise and try once more.
        _coerce_mixed_object_columns(df).to_parquet(tmp)
    os.replace(tmp, path)
