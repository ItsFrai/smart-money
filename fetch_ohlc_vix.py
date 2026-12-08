r"""
Build complete OHLC (sniper_high.pkl, sniper_low.pkl) across all 513 tickers and fetch ^VIX
for Market Sentiment (Fear & Greed) calculation.
"""

import os
import pandas as pd
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def _norm_idx(df):
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def main():
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    sp_high = pd.read_pickle(os.path.join(DATA_DIR, "high.pkl"))
    sp_low = pd.read_pickle(os.path.join(DATA_DIR, "low.pkl"))

    missing = [c for c in s_close.columns if c not in sp_high.columns]
    print(f"Fetching High/Low for {len(missing)} extra tickers ({missing}) + ^VIX...")

    start_dt = "2014-06-01"
    end_dt = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    vix_raw = yf.download("^VIX", start=start_dt, end=end_dt, auto_adjust=False, progress=False)
    vix_c = vix_raw["Close"]
    if isinstance(vix_c, pd.DataFrame):
        vix_c = vix_c.iloc[:, 0]
    vix_s = _norm_idx(vix_c.dropna().to_frame("VIX"))["VIX"]
    vix_s.to_pickle(os.path.join(DATA_DIR, "vix.pkl"))
    print(f"Saved ^VIX: {len(vix_s)} days, latest={vix_s.iloc[-1]:.2f} ({vix_s.index[-1].date()})")

    extra_h = pd.DataFrame(index=s_close.index)
    extra_l = pd.DataFrame(index=s_close.index)
    if missing:
        raw = yf.download(missing, start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
        if raw is not None and not raw.empty:
            extra_h = _norm_idx(raw["High"]).reindex(s_close.index)
            extra_l = _norm_idx(raw["Low"]).reindex(s_close.index)

    full_high = pd.concat([sp_high.reindex(s_close.index), extra_h], axis=1)
    full_high = full_high.loc[:, ~full_high.columns.duplicated()].reindex(columns=s_close.columns)
    full_low = pd.concat([sp_low.reindex(s_close.index), extra_l], axis=1)
    full_low = full_low.loc[:, ~full_low.columns.duplicated()].reindex(columns=s_close.columns)

    # Sanity guard: High >= Close and Low <= Close
    full_high = full_high.combine(s_close, lambda h, c: h.where(h >= c, c))
    full_low = full_low.combine(s_close, lambda l, c: l.where(l <= c, c))

    full_high.to_pickle(os.path.join(DATA_DIR, "sniper_high.pkl"))
    full_low.to_pickle(os.path.join(DATA_DIR, "sniper_low.pkl"))
    print(f"Saved sniper_high.pkl & sniper_low.pkl: shape={full_high.shape}")


if __name__ == "__main__":
    main()
