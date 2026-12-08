"""Fetch and clean S&P 500 constituent metadata and historical OHLCV data."""

import io
import os
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
START_DATE = "2014-06-01"
END_DATE = "2026-12-08"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def fetch_sp500_metadata() -> pd.DataFrame:
    """Fetch current S&P 500 symbols, sectors, and date added from Wikipedia."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    resp = requests.get(WIKI_URL, headers=headers, timeout=30)
    resp.raise_for_status()
    tables = pd.read_html(io.StringIO(resp.text))
    df = None
    for tbl in tables:
        cols = [str(c).strip() for c in tbl.columns]
        if "Symbol" in cols and "GICS Sector" in cols:
            df = tbl.copy()
            df.columns = cols
            break
    if df is None:
        raise RuntimeError("Could not locate S&P 500 table on Wikipedia page.")

    meta = pd.DataFrame({
        "Symbol": df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False),
        "Security": df["Security"].astype(str).str.strip() if "Security" in df.columns else "",
        "GICS Sector": df["GICS Sector"].astype(str).str.strip(),
        "Date added": df["Date added"].astype(str).str.strip() if "Date added" in df.columns else "",
    })
    meta = meta.drop_duplicates(subset=["Symbol"]).reset_index(drop=True)
    return meta


def download_batch(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download auto-adjusted OHLCV for a batch of tickers."""
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,
        threads=True,
        progress=False,
        group_by="column",
    )
    fields = {"Open": {}, "High": {}, "Low": {}, "Close": {}, "Volume": {}}
    if raw is None or raw.empty:
        return {k: pd.DataFrame() for k in fields}

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for field in fields:
            if field in lvl0:
                sub = raw[field].copy()
                if isinstance(sub, pd.Series):
                    sub = sub.to_frame(name=tickers[0])
                fields[field] = sub
    else:
        # Single ticker returned flat columns
        t = tickers[0]
        for field in fields:
            if field in raw.columns:
                fields[field] = raw[[field]].rename(columns={field: t})

    return {k: pd.DataFrame(v) for k, v in fields.items()}


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DatetimeIndex is timezone-naive and sorted."""
    if df.empty:
        return df
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Fetching S&P 500 metadata from Wikipedia...")
    meta = fetch_sp500_metadata()
    meta_path = os.path.join(DATA_DIR, "sp500_meta.csv")
    meta.to_csv(meta_path, index=False)
    print(f"Saved {len(meta)} constituents to {meta_path}")

    parsed_dates = pd.to_datetime(meta["Date added"], errors="coerce")
    print(f"Parseable 'Date added' count: {parsed_dates.notna().sum()} / {len(meta)}")

    print("Downloading benchmarks (SPY, QQQ, SHY, ^IRX)...")
    bench_tickers = ["SPY", "QQQ", "SHY", "^IRX"]
    bench_raw = yf.download(
        tickers=bench_tickers,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        threads=True,
        progress=False,
        group_by="column",
    )
    bench_close = normalize_index(bench_raw["Close"].copy())
    bench_open = normalize_index(bench_raw["Open"].copy())
    bench_high = normalize_index(bench_raw["High"].copy())
    bench_low = normalize_index(bench_raw["Low"].copy())
    bench_vol = normalize_index(bench_raw["Volume"].copy())

    spy_calendar = bench_close["SPY"].dropna().index
    print(
        f"SPY calendar: {spy_calendar.min().date()} to {spy_calendar.max().date()} "
        f"({len(spy_calendar)} trading days)"
    )

    benchmarks = {
        "open": bench_open.reindex(spy_calendar),
        "high": bench_high.reindex(spy_calendar),
        "low": bench_low.reindex(spy_calendar),
        "close": bench_close.reindex(spy_calendar),
        "volume": bench_vol.reindex(spy_calendar),
    }

    tickers = meta["Symbol"].tolist()
    batch_size = 50
    all_fields = {"Open": [], "High": [], "Low": [], "Close": [], "Volume": []}

    print(f"Downloading {len(tickers)} S&P 500 tickers in batches of {batch_size}...")
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        print(f"  Batch {i // batch_size + 1}/{(len(tickers) + batch_size - 1) // batch_size}: {batch[0]}..{batch[-1]}")
        res = download_batch(batch, START_DATE, END_DATE)
        for field, df in res.items():
            if not df.empty:
                df = normalize_index(df)
                all_fields[field].append(df)
        time.sleep(0.3)

    open_df = pd.concat(all_fields["Open"], axis=1).reindex(spy_calendar)
    high_df = pd.concat(all_fields["High"], axis=1).reindex(spy_calendar)
    low_df = pd.concat(all_fields["Low"], axis=1).reindex(spy_calendar)
    close_df = pd.concat(all_fields["Close"], axis=1).reindex(spy_calendar)
    vol_df = pd.concat(all_fields["Volume"], axis=1).reindex(spy_calendar)

    # Deduplicate columns if any
    open_df = open_df.loc[:, ~open_df.columns.duplicated()]
    high_df = high_df.loc[:, ~high_df.columns.duplicated()]
    low_df = low_df.loc[:, ~low_df.columns.duplicated()]
    close_df = close_df.loc[:, ~close_df.columns.duplicated()]
    vol_df = vol_df.loc[:, ~vol_df.columns.duplicated()]

    # Keep tickers with at least 20 valid close prices
    valid_cols = [c for c in close_df.columns if close_df[c].notna().sum() >= 20]
    open_df = open_df[valid_cols]
    high_df = high_df[valid_cols]
    low_df = low_df[valid_cols]
    close_df = close_df[valid_cols]
    vol_df = vol_df[valid_cols]

    # Clean non-positive prices
    non_pos = (close_df <= 0) | (open_df <= 0) | (high_df <= 0) | (low_df <= 0)
    if non_pos.values.any():
        count_np = int(non_pos.values.sum())
        print(f"Masking {count_np} non-positive OHLC cells to NaN.")
        open_df = open_df.mask(non_pos)
        high_df = high_df.mask(non_pos)
        low_df = low_df.mask(non_pos)
        close_df = close_df.mask(non_pos)

    # Detect corrupt single-day spikes (> +150% or < -80%)
    daily_ret = close_df.pct_change(fill_method=None)
    spikes = (daily_ret > 1.50) | (daily_ret < -0.80)
    spike_counts = spikes.sum(axis=0)
    glitch_tickers = spike_counts[spike_counts > 0]
    drop_tickers = []
    masked_log = []

    for t, cnt in glitch_tickers.items():
        if cnt > 3:
            drop_tickers.append(t)
        else:
            bad_dates = spikes.index[spikes[t]].tolist()
            for d in bad_dates:
                r = daily_ret.at[d, t]
                masked_log.append((t, str(d.date()), f"{r:.2%}"))
            open_df.loc[spikes[t], t] = np.nan
            high_df.loc[spikes[t], t] = np.nan
            low_df.loc[spikes[t], t] = np.nan
            close_df.loc[spikes[t], t] = np.nan

    if masked_log:
        print(f"Masked {len(masked_log)} extreme single-day spike rows: {masked_log[:20]}")
    if drop_tickers:
        print(f"Dropping {len(drop_tickers)} tickers with >3 extreme glitches: {drop_tickers}")
        open_df = open_df.drop(columns=drop_tickers)
        high_df = high_df.drop(columns=drop_tickers)
        low_df = low_df.drop(columns=drop_tickers)
        close_df = close_df.drop(columns=drop_tickers)
        vol_df = vol_df.drop(columns=drop_tickers)

    open_df.to_pickle(os.path.join(DATA_DIR, "open.pkl"))
    high_df.to_pickle(os.path.join(DATA_DIR, "high.pkl"))
    low_df.to_pickle(os.path.join(DATA_DIR, "low.pkl"))
    close_df.to_pickle(os.path.join(DATA_DIR, "close.pkl"))
    vol_df.to_pickle(os.path.join(DATA_DIR, "volume.pkl"))
    pd.to_pickle(benchmarks, os.path.join(DATA_DIR, "benchmarks.pkl"))

    print(f"Final clean universe: {close_df.shape[1]} tickers x {close_df.shape[0]} days.")
    for b in ["SPY", "QQQ", "SHY"]:
        s = benchmarks["close"][b].dropna()
        print(f"  {b}: {s.index.min().date()} -> {s.index.max().date()} ({len(s)} days), last={s.iloc[-1]:.2f}")


if __name__ == "__main__":
    main()
