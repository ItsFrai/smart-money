r"""
Fetch full-universe valuation, sub-industry, and balance-sheet metrics for all 513 stocks
from Yahoo Finance and cache daily to data/valuations_full.parquet.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import time
import numpy as np
import pandas as pd
from data_store import VALUATIONS_PATH, read_table, write_table
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VAL_FULL_PATH = VALUATIONS_PATH


def _safe_float(val) -> float:
    try:
        if val is None:
            return np.nan
        f = float(val)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


_FX_FALLBACK = {
    "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "CNY": 0.138, "RMB": 0.138, "JPY": 0.0066,
    "CAD": 0.72, "CHF": 1.13, "TWD": 0.031, "KRW": 0.00072, "INR": 0.0118,
    "SEK": 0.095, "DKK": 0.145, "AUD": 0.65, "BRL": 0.17, "ILS": 0.27, "HKD": 0.128,
}
_fx_cache: dict[str, float] = {"USD": 1.0}


def get_fx_to_usd(ccy: str) -> float:
    c = str(ccy or "USD").upper().strip()
    if not c or c == "USD":
        return 1.0
    if c in _fx_cache:
        return _fx_cache[c]
    try:
        hist = yf.Ticker(f"{c}USD=X").history(period="5d")
        if hist is not None and not hist.empty:
            val = float(hist["Close"].dropna().iloc[-1])
            if np.isfinite(val) and val > 0:
                _fx_cache[c] = val
                return val
    except Exception:
        pass
    val = _FX_FALLBACK.get(c, 1.0)
    _fx_cache[c] = val
    return val


def _fetch_one(ticker: str) -> dict:
    for attempt in range(2):
        try:
            info = yf.Ticker(ticker).info or {}
            if not info:
                time.sleep(0.25)
                continue
            ccy = str(info.get("currency") or "USD").upper().strip()
            fin_ccy = str(info.get("financialCurrency") or ccy or "USD").upper().strip()
            fx_to_usd = get_fx_to_usd(fin_ccy) if fin_ccy != ccy else 1.0

            mcap = _safe_float(info.get("marketCap"))
            fcf = _safe_float(info.get("freeCashflow"))
            fcf_usd = (fcf * fx_to_usd) if np.isfinite(fcf) else np.nan
            total_debt = _safe_float(info.get("totalDebt"))
            total_cash = _safe_float(info.get("totalCash"))
            ebitda = _safe_float(info.get("ebitda"))
            fwd_eps = _safe_float(info.get("forwardEps"))
            trail_eps = _safe_float(info.get("trailingEps"))
            cur_px = _safe_float(info.get("currentPrice") or info.get("regularMarketPrice"))
            target_px = _safe_float(info.get("targetMeanPrice"))
            ps_raw = _safe_float(info.get("priceToSalesTrailing12Months"))
            ps_ratio = (ps_raw / fx_to_usd) if (np.isfinite(ps_raw) and fx_to_usd > 0 and fin_ccy != ccy and ps_raw < 1.5) else ps_raw

            fcf_yield = (fcf_usd / mcap) if (np.isfinite(mcap) and np.isfinite(fcf_usd) and mcap > 0) else np.nan
            net_debt = (total_debt - total_cash) if (np.isfinite(total_debt) and np.isfinite(total_cash)) else np.nan
            net_debt_ebitda = (net_debt / ebitda) if (np.isfinite(net_debt) and np.isfinite(ebitda) and ebitda > 0) else np.nan
            fwd_eps_growth = ((fwd_eps / trail_eps) - 1.0) if (np.isfinite(fwd_eps) and np.isfinite(trail_eps) and trail_eps > 0) else np.nan
            analyst_upside = ((target_px / cur_px) - 1.0) if (np.isfinite(target_px) and np.isfinite(cur_px) and cur_px > 0) else np.nan

            return {
                "ticker": ticker,
                "short_name": str(info.get("shortName") or ticker),
                "sector_yf": str(info.get("sector") or ""),
                "industry": str(info.get("industry") or ""),
                "currency": ccy,
                "financial_currency": fin_ccy,
                "fx_to_usd": fx_to_usd,
                "cached_px": cur_px,
                "fwd_pe": _safe_float(info.get("forwardPE")),
                "trail_pe": _safe_float(info.get("trailingPE")),
                "ev_ebitda": _safe_float(info.get("enterpriseToEbitda")),
                "ps_ratio": ps_ratio,
                "pb_ratio": _safe_float(info.get("priceToBook")),
                "roe": _safe_float(info.get("returnOnEquity")),
                "op_margin_live": _safe_float(info.get("operatingMargins")),
                "profit_margin_live": _safe_float(info.get("profitMargins")),
                "fcf_yield": fcf_yield,
                "fcf_live": fcf_usd,
                "mcap": mcap,
                "mcap_b": (mcap / 1e9) if np.isfinite(mcap) else np.nan,
                "shares_out": _safe_float(info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")),
                "total_debt": total_debt,
                "total_cash": total_cash,
                "ebitda": ebitda,
                "net_debt_ebitda": net_debt_ebitda,
                "debt_to_equity": _safe_float(info.get("debtToEquity")),
                "fwd_eps": fwd_eps,
                "trail_eps": trail_eps,
                "fwd_eps_growth": fwd_eps_growth,
                "rev_growth_live": _safe_float(info.get("revenueGrowth")),
                "earn_growth_live": _safe_float(info.get("earningsGrowth")),
                "analyst_upside": analyst_upside,
                "recommendation": str(info.get("recommendationKey") or ""),
                "earnings_ts": _safe_float(info.get("earningsTimestampStart") or info.get("earningsTimestamp")),
            }
        except Exception:
            time.sleep(0.25)
    return {"ticker": ticker}


def load_or_fetch_full_valuations(tickers: list[str], force: bool = False, max_workers: int = 10) -> pd.DataFrame:
    today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
    cached = pd.DataFrame()
    if os.path.exists(VAL_FULL_PATH):
        try:
            cached = read_table(VAL_FULL_PATH)
        except Exception:
            cached = pd.DataFrame()

    if not force and not cached.empty and os.path.exists(VAL_FULL_PATH):
        age_hours = (time.time() - os.path.getmtime(VAL_FULL_PATH)) / 3600.0
        if age_hours < 18.0:
            fresh = cached.copy()
            have = set(fresh["ticker"])
            missing = [t for t in tickers if t not in have]
        elif "fetched_date" in cached.columns:
            fresh = cached[cached["fetched_date"] == today_str]
            have = set(fresh["ticker"])
            missing = [t for t in tickers if t not in have]
        else:
            fresh = pd.DataFrame()
            missing = list(tickers)
    else:
        fresh = pd.DataFrame()
        missing = list(tickers)

    if not missing:
        return fresh.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")

    print(f"Fetching full-universe valuations, sub-industries & balance sheets for {len(missing)} stocks...")
    rows = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_one, t): t for t in missing}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            if len(res) > 1:
                res["fetched_date"] = today_str
                rows.append(res)
            if done % 100 == 0 or done == len(missing):
                print(f"  Progress: {done}/{len(missing)} fetched ({len(rows)} valid)")

    if rows:
        new_df = pd.DataFrame(rows)
        if not cached.empty:
            combined = pd.concat([cached, new_df], ignore_index=True).drop_duplicates(subset=["ticker"], keep="last")
        else:
            combined = new_df
        write_table(combined, VAL_FULL_PATH)
        return combined.set_index("ticker")

    if not cached.empty:
        return cached.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
    return pd.DataFrame()


if __name__ == "__main__":
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    force_flag = "--force" in sys.argv
    df = load_or_fetch_full_valuations(list(s_close.columns), force=force_flag)
    print(f"Saved {len(df)} tickers to {VAL_FULL_PATH}")
    if not df.empty:
        print("Non-null counts:", df[["industry", "fwd_pe", "net_debt_ebitda", "fcf_yield", "fwd_eps_growth", "roe"]].notna().sum().to_dict())
