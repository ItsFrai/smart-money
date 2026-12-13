"""Fetch full S&P 500 (503) + extra growth leaders OHLCV & historical annual fundamentals (zero lookahead)."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import time
import numpy as np
import pandas as pd
from data_store import FUNDAMENTALS_PATH, read_table, write_table
import yfinance as yf

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
START_DATE = "2014-06-01"
END_DATE = (pd.Timestamp.today().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

EXTRA_LEADERS = [
    "MSFT", "META", "APP", "NVDA", "AAPL", "AMZN", "GOOGL", "AVGO", "NFLX",
    "PLTR", "TSLA", "AMD", "CRWD", "PANW", "NOW", "CRM", "ORCL", "UBER",
    "ANET", "COST", "LLY", "V", "MA", "AXON", "SHOP", "MELI", "SPOT",
    "ASML", "ARM", "DDOG", "NET", "SNOW", "ZS", "TEAM", "DUOL",
]


def _pick_row(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    idx_lower = {str(i).strip().lower(): i for i in df.index}
    for cand in candidates:
        key = cand.lower()
        if key in idx_lower:
            return pd.to_numeric(df.loc[idx_lower[key]], errors="coerce")
    return pd.Series(dtype=float)


def fetch_one_fundamental(ticker: str) -> pd.DataFrame:
    """Fetch annual income statement + cashflow ratios with 65-day filing lag."""
    for attempt in range(2):
        try:
            tk = yf.Ticker(ticker)
            inc = tk.income_stmt
            cf = tk.cashflow
            if inc is None or inc.empty:
                return pd.DataFrame()

            rev = _pick_row(inc, ["Total Revenue", "Operating Revenue", "Revenue"])
            op_inc = _pick_row(inc, ["Operating Income", "EBIT", "Total Operating Income As Reported"])
            net_inc = _pick_row(inc, ["Net Income", "Net Income Common Stockholders"])
            gross_p = _pick_row(inc, ["Gross Profit"])

            fcf = _pick_row(cf, ["Free Cash Flow"])
            if fcf.empty and cf is not None and not cf.empty:
                ocf = _pick_row(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
                capex = _pick_row(cf, ["Capital Expenditure", "Purchase Of PPE"])
                if not ocf.empty and not capex.empty:
                    capex_aligned = capex.reindex(ocf.index).fillna(0.0)
                    fcf = ocf + capex_aligned.where(capex_aligned <= 0, -capex_aligned)
                elif not ocf.empty:
                    fcf = ocf

            cols = pd.to_datetime(inc.columns, errors="coerce")
            valid_mask = cols.notna()
            if not valid_mask.any():
                return pd.DataFrame()

            fye_dates = sorted(set(cols[valid_mask].tz_localize(None).normalize()))
            rows = []
            for fye in fye_dates:
                orig_col = [c for c in inc.columns if pd.to_datetime(c).tz_localize(None).normalize() == fye][0]
                r_val = float(rev.get(orig_col, np.nan)) if orig_col in rev.index else np.nan
                op_val = float(op_inc.get(orig_col, np.nan)) if orig_col in op_inc.index else np.nan
                ni_val = float(net_inc.get(orig_col, np.nan)) if orig_col in net_inc.index else np.nan
                gp_val = float(gross_p.get(orig_col, np.nan)) if orig_col in gross_p.index else np.nan

                fcf_val = np.nan
                if not fcf.empty:
                    cf_matches = [c for c in fcf.index if pd.to_datetime(c).tz_localize(None).normalize() == fye]
                    if cf_matches:
                        fcf_val = float(fcf.get(cf_matches[0], np.nan))

                rows.append({
                    "ticker": ticker,
                    "fye": fye,
                    "available_date": fye + pd.Timedelta(days=65),
                    "revenue": r_val,
                    "op_income": op_val,
                    "net_income": ni_val,
                    "gross_profit": gp_val,
                    "fcf": fcf_val,
                })

            out = pd.DataFrame(rows).sort_values("fye").reset_index(drop=True)
            out["rev_growth_yoy"] = out["revenue"].pct_change(fill_method=None)
            out["op_margin"] = out["op_income"] / out["revenue"].replace(0.0, np.nan)
            out["gross_margin"] = out["gross_profit"] / out["revenue"].replace(0.0, np.nan)
            out["fcf_margin"] = out["fcf"] / out["revenue"].replace(0.0, np.nan)
            out["net_income_pos"] = out["net_income"] > 0
            out["fcf_pos"] = out["fcf"] > 0
            return out
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-fetch fundamentals for ALL tickers (ignore existing cache)")
    args = parser.parse_args()

    old_sniper_c_path = os.path.join(DATA_DIR, "sniper_close.pkl")
    meta_path = os.path.join(DATA_DIR, "universe_meta.csv")
    crypto_set = {"BTC-USD", "ETH-USD", "SOL-USD"}
    if os.path.exists(meta_path):
        meta_df = pd.read_csv(meta_path)
        crypto_set |= set(meta_df.loc[meta_df["GICS Sector"] == "Crypto", "Symbol"].astype(str))

    if os.path.exists(old_sniper_c_path):
        s_close = pd.read_pickle(old_sniper_c_path)
        universe = [t for t in s_close.columns if t not in crypto_set and not str(t).endswith("-USD")]
    else:
        close_df = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
        universe = list(dict.fromkeys(list(close_df.columns) + EXTRA_LEADERS))

    # Fetch fundamentals (incremental unless --force)
    fund_path = FUNDAMENTALS_PATH
    existing_fund = read_table(fund_path) if not args.force else pd.DataFrame()
    cached_tickers = set(existing_fund["ticker"].unique()) if not existing_fund.empty else set()
    to_fetch = [t for t in universe if t not in cached_tickers]

    print(f"Fundamentals cache has {len(cached_tickers)} tickers; fetching {len(to_fetch)} remaining tickers...")
    fund_frames = [existing_fund] if not existing_fund.empty else []

    if to_fetch:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(fetch_one_fundamental, t): t for t in to_fetch}
            done_cnt = 0
            for fut in as_completed(futs):
                done_cnt += 1
                df_f = fut.result()
                if not df_f.empty:
                    fund_frames.append(df_f)
                if done_cnt % 50 == 0 or done_cnt == len(to_fetch):
                    print(f"  Fundamentals progress: {done_cnt}/{len(to_fetch)}")

    fund_all = pd.concat(fund_frames, ignore_index=True) if fund_frames else pd.DataFrame()
    fund_all = fund_all.drop_duplicates(subset=["ticker", "fye"], keep="last").reset_index(drop=True)
    write_table(fund_all, fund_path)

    with_growth = fund_all.dropna(subset=["rev_growth_yoy"])
    print(f"Total tickers with multi-year YoY growth fundamentals: {with_growth['ticker'].nunique()} / {len(universe)}")


if __name__ == "__main__":
    main()
