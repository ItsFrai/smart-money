r"""
Smart Money Screener — Interactive Deep-Value Compounder, Relative Valuation & Macro GUI (513 Stocks).

Just run:
    python c:\Smart_Money\smart_money_sniper.py

Upgrades included:
  1. Full 513-stock valuation cache (true full-S&P sector & sub-industry medians, refreshed daily).
  2. Sub-industry peer comparison (e.g., Semiconductors vs Semiconductors, Software vs Software).
  3. Balance-sheet, earnings-contraction & data-anomaly Value-Trap Guard (separate from Cyclical Traps).
  4. True 4-year historical self-valuation bands (P/E percentile & median + P/S + P/FCF) & clean Financials ROE scoring.
  5. Point-in-time historical factor validation summary embedded in the dashboard.
  6. Unslop-crafted quiet graphite dashboard UI (4px grid, sentence case, tabular figures, interactive SVG chart & valuation band).
"""

from datetime import datetime
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from data_store import FUNDAMENTALS_PATH, VALUATIONS_PATH, read_table, extra_tickers
import yfinance as yf

from backtest_engine import compute_rsi, compute_sma
from dca_engine import EXTRA_SECTOR_OVERRIDES, _get_history_ttm, compute_balance_sheet_health, compute_dilution_warning
from fetch_valuations import load_or_fetch_full_valuations
from sniper_backtest import build_point_in_time_fundamentals

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

MIN_REV_GROWTH = 0.00
MIN_OP_MARGIN = 0.15
MIN_FCF_MARGIN = 0.10
MIN_FIN_ROE = 0.10
MIN_DRAWDOWN = -0.15
DUPLICATE_SHARE_CLASSES = {"GOOG", "FOX", "NWS"}

# "Shrinking forward EPS" trap: forward EPS this far below trailing EPS...
SHRINK_EPS_GAP = -0.10
# ...only counts when the business itself confirms it (see is_shrinking_eps_trap).
SHRINK_EPS_REV_CUT = -0.03      # 90d FY+1 EPS estimate revision at or below -3%
SHRINK_EPS_MIN_REV_G = 0.03     # or revenue growth below +3%


def is_shrinking_eps_trap(
    fwd_eps_g: float,
    best_rev_g: float,
    rev_pct_90d_y1: float = float("nan"),
    fwd_rev_g_y1: float = float("nan"),
) -> bool:
    """
    True when forward EPS sits >10% below trailing EPS AND the drop is confirmed by the business:
    analysts cut FY+1 EPS by >=3% over 90 days, OR consensus FY+1 revenue contracts, OR current
    revenue growth is below +3%.

    Why the confirmation: Yahoo's trailing EPS is GAAP and can include one-off gains (for example
    marks on private investments), while forward EPS is a consensus estimate. A growing company with
    stable estimates (AMZN, GOOGL in Dec 2026) then shows a large "drop" that is only a base-year
    effect, not an earnings contraction.
    """
    if not (np.isfinite(fwd_eps_g) and fwd_eps_g < SHRINK_EPS_GAP):
        return False
    cut = bool(np.isfinite(rev_pct_90d_y1) and rev_pct_90d_y1 <= SHRINK_EPS_REV_CUT)
    rev_shrinking = bool(np.isfinite(fwd_rev_g_y1) and fwd_rev_g_y1 < 0.0)
    slow_sales = bool((not np.isfinite(best_rev_g)) or best_rev_g < SHRINK_EPS_MIN_REV_G)
    return cut or rev_shrinking or slow_sales


def _norm_idx(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def auto_refresh_prices_and_fundamentals() -> None:
    """Auto-refresh fundamentals weekly (>7d) and daily prices once per trading day."""
    fund_path = FUNDAMENTALS_PATH
    close_path = os.path.join(DATA_DIR, "sniper_close.pkl")
    open_path = os.path.join(DATA_DIR, "sniper_open.pkl")
    high_path = os.path.join(DATA_DIR, "sniper_high.pkl")
    low_path = os.path.join(DATA_DIR, "sniper_low.pkl")
    vol_path = os.path.join(DATA_DIR, "sniper_volume.pkl")
    bench_path = os.path.join(DATA_DIR, "benchmarks.pkl")

    if os.path.exists(fund_path):
        age_days = (datetime.now().timestamp() - os.path.getmtime(fund_path)) / 86400.0
        if age_days > 7.0:
            print("Refreshing weekly fundamentals from Yahoo Finance...")
            try:
                subprocess.run([sys.executable, os.path.join(BASE_DIR, "fetch_fundamentals.py"), "--force"], check=True)
            except Exception as e:
                print(f"  (Skipped fundamentals refresh: {e})")

    s_close = pd.read_pickle(close_path)
    last_cached = s_close.index[-1].normalize()
    now_dt = pd.Timestamp.now()
    today = now_dt.normalize()
    # Before market close (4:30 PM), latest completed trading close is the previous weekday
    if today.weekday() == 5:
        expected_latest = today - pd.Timedelta(days=1)
    elif today.weekday() == 6:
        expected_latest = today - pd.Timedelta(days=2)
    elif now_dt.hour < 16 or (now_dt.hour == 16 and now_dt.minute < 30):
        expected_latest = today - pd.Timedelta(days=3 if today.weekday() == 0 else 1)
    else:
        expected_latest = today
    if last_cached >= expected_latest:
        return

    tickers = list(s_close.columns)
    start_dt = "2014-06-01"
    end_dt = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Updating daily prices for {len(tickers)} stocks + benchmarks through {today.date()}...")
    try:
        b_raw = yf.download(["SPY", "QQQ", "SHY", "^IRX", "^VIX"], start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
        if b_raw is None or b_raw.empty:
            return
        b_close = _norm_idx(b_raw["Close"])
        spy_cal = b_close["SPY"].dropna().index
        pd.to_pickle({
            "open": _norm_idx(b_raw["Open"]).reindex(spy_cal),
            "high": _norm_idx(b_raw["High"]).reindex(spy_cal),
            "low": _norm_idx(b_raw["Low"]).reindex(spy_cal),
            "close": b_close.reindex(spy_cal),
            "volume": _norm_idx(b_raw["Volume"]).reindex(spy_cal),
        }, bench_path)

        o_parts, h_parts, l_parts, c_parts, v_parts = [], [], [], [], []
        for i in range(0, len(tickers), 50):
            batch = tickers[i : i + 50]
            raw = yf.download(tickers=batch, start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
            if raw is None or raw.empty:
                continue
            for field, bucket in [("Open", o_parts), ("High", h_parts), ("Low", l_parts), ("Close", c_parts), ("Volume", v_parts)]:
                sub = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: batch[0]})
                if isinstance(sub, pd.Series):
                    sub = sub.to_frame(name=batch[0])
                bucket.append(_norm_idx(sub))

        new_open = pd.concat(o_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_high = pd.concat(h_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_low = pd.concat(l_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_close = pd.concat(c_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_vol = pd.concat(v_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        non_pos = (new_close <= 0) | (new_open <= 0)
        new_open, new_high, new_low, new_close = new_open.mask(non_pos), new_high.mask(non_pos), new_low.mask(non_pos), new_close.mask(non_pos)
        r = new_close.pct_change(fill_method=None)
        spikes = (r > 1.50) | (r < -0.80)
        if spikes.values.any():
            new_open, new_high, new_low, new_close = new_open.mask(spikes), new_high.mask(spikes), new_low.mask(spikes), new_close.mask(spikes)
        new_open.to_pickle(open_path)
        new_high.to_pickle(high_path)
        new_low.to_pickle(low_path)
        new_close.to_pickle(close_path)
        new_vol.to_pickle(vol_path)

        sec_path = os.path.join(DATA_DIR, "sector_etfs.pkl")
        sec_syms = ["XLK", "XLF", "XLV", "XLY", "XLC", "XLI", "XLP", "XLE", "XLU", "XLRE", "XLB"]
        sec_raw = yf.download(sec_syms, start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
        if sec_raw is not None and not sec_raw.empty:
            pd.to_pickle({f.lower(): _norm_idx(sec_raw[f]).reindex(spy_cal) for f in ("Open", "High", "Low", "Close", "Volume")}, sec_path)
    except Exception as e:
        print(f"  (Using cached prices through {last_cached.date()}: {e})")


def compute_macro_snapshot(benchmarks: dict, s_close: pd.DataFrame, sma200: pd.DataFrame, dd252: pd.DataFrame) -> dict:
    b_c = benchmarks["close"]
    spy = b_c["SPY"].dropna()
    qqq = b_c["QQQ"].dropna()
    irx = b_c["^IRX"].dropna() if "^IRX" in b_c.columns else pd.Series([4.0])

    spy_px = float(spy.iloc[-1])
    spy_200 = float(spy.rolling(200).mean().iloc[-1])
    spy_dd = float(spy_px / spy.rolling(252).max().iloc[-1] - 1.0)
    spy_vs200 = spy_px / spy_200 - 1.0

    qqq_px = float(qqq.iloc[-1])
    qqq_200 = float(qqq.rolling(200).mean().iloc[-1])
    qqq_dd = float(qqq_px / qqq.rolling(252).max().iloc[-1] - 1.0)
    qqq_vs200 = qqq_px / qqq_200 - 1.0

    last_c = s_close.iloc[-1]
    last_s200 = sma200.iloc[-1]
    valid_b = last_c.notna() & last_s200.notna()
    breadth_above_200 = float((last_c[valid_b] > last_s200[valid_b]).mean())
    pct_in_bear = float((dd252.iloc[-1].dropna() <= -0.20).mean())
    tbill_rate = float(irx.iloc[-1])

    if spy_vs200 < 0 and breadth_above_200 < 0.45:
        regime = "Broad market fear"
        guidance = "Most of the market is below its 200-day average. Scale in slowly in tranches and stick to clean balance sheets."
        tone = "negative"
    elif pct_in_bear >= 0.35 or qqq_dd <= -0.10 or breadth_above_200 < 0.55:
        regime = "Tech & growth pullback"
        guidance = "SPY is holding near highs while tech and growth stocks have sold off deeply — good setup for picking individual bargains."
        tone = "caution"
    else:
        regime = "Healthy uptrend"
        guidance = "Most stocks are trending up. Be picky and wait for clear discounts vs. peers and multi-year history."
        tone = "positive"

    return {
        "as_of": str(s_close.index[-1].date()),
        "spy_px": round(spy_px, 2),
        "spy_dd": round(spy_dd * 100, 1),
        "spy_vs200": round(spy_vs200 * 100, 1),
        "qqq_px": round(qqq_px, 2),
        "qqq_dd": round(qqq_dd * 100, 1),
        "qqq_vs200": round(qqq_vs200 * 100, 1),
        "breadth_200": round(breadth_above_200 * 100, 1),
        "pct_bear": round(pct_in_bear * 100, 1),
        "tbill": round(tbill_rate, 2),
        "regime": regime,
        "guidance": guidance,
        "tone": tone,
    }


SELF_BAND_LAG_DAYS = 45  # a period's numbers count from 45 days after it ends


def _twelve_month_series(cal_idx: pd.DatetimeIndex, fye: pd.Series, annual: pd.Series, ttm_end, ttm_val) -> np.ndarray:
    """Last-12-months total for every day in `cal_idx`: the fiscal years plus the latest 12-month total, joined by
    straight lines. Quarterly history isn't stored; against SEC filings this lands about 4 points from the real number."""
    pts = pd.Series(pd.to_numeric(annual, errors="coerce").values, index=pd.to_datetime(fye.values)).dropna()
    pts = pts[~pts.index.duplicated(keep="last")].sort_index()
    end = pd.to_datetime(ttm_end, errors="coerce")
    val = pd.to_numeric(ttm_val, errors="coerce")
    if pd.notna(end) and pd.notna(val) and (pts.empty or end > pts.index[-1]):
        pts.loc[end] = float(val)
    if pts.empty:
        return np.full(len(cal_idx), np.nan)
    days = (cal_idx - pd.Timedelta(days=SELF_BAND_LAG_DAYS) - pts.index[0]).days.values.astype(float)
    out = np.interp(days, (pts.index - pts.index[0]).days.values.astype(float), pts.values.astype(float), left=np.nan)
    out[-1] = pts.iloc[-1]  # today: the newest total is already published, so it doesn't wait out the lag
    return out


def compute_historical_self_bands(
    s_close: pd.DataFrame,
    fund_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tickers: list[str],
    ttm_map: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Daily P/E, P/S and P/FCF over the past 4 years per ticker, on last-12-months numbers today and in history.

    `ttm_map`: {ticker: {end, rev, ni, fcf}}. Without an entry the last fiscal year stands in for the last 12 months."""
    cal_idx = s_close.index[s_close.index >= (s_close.index[-1] - pd.Timedelta(days=1460))]
    sub_close = s_close.loc[cal_idx]

    grouped = {t: g.sort_values("fye") for t, g in fund_df.groupby("ticker")}
    bands: dict[str, dict] = {}

    for t in tickers:
        if t not in grouped or t not in sub_close.columns or val_df.empty or t not in val_df.index:
            continue
        shares = float(val_df.at[t, "shares_out"]) if "shares_out" in val_df.columns and pd.notna(val_df.at[t, "shares_out"]) else np.nan
        if not np.isfinite(shares) or shares <= 0:
            continue
        fx = float(val_df.at[t, "fx_to_usd"]) if ("fx_to_usd" in val_df.columns and pd.notna(val_df.at[t, "fx_to_usd"]) and float(val_df.at[t, "fx_to_usd"]) > 0) else 1.0
        g = grouped[t]
        ttm = (ttm_map or {}).get(t) or {}
        px_s = sub_close[t].values
        mcap_s = px_s * shares
        ni_s, rev_s, fcf_s = (
            _twelve_month_series(cal_idx, g["fye"], g[col], ttm.get("end"), ttm.get(k)) * fx
            for col, k in (("net_income", "ni"), ("revenue", "rev"), ("fcf", "fcf"))
        )

        out = {}
        # Historical P/E band (only set pe_cur if the last 12 months are profitable)
        valid_pe = np.isfinite(mcap_s) & np.isfinite(ni_s) & (ni_s > 0)
        if valid_pe.sum() >= 120:
            pe_arr = np.clip(mcap_s[valid_pe] / ni_s[valid_pe], 2.0, 150.0)
            p5, p50, p95 = float(np.percentile(pe_arr, 5)), float(np.median(pe_arr)), float(np.percentile(pe_arr, 95))
            if p95 > p5:
                out["pe_low"], out["pe_med"], out["pe_high"] = p5, p50, p95
                if bool(valid_pe[-1]):
                    out["pe_cur"] = float(pe_arr[-1])
                out["pe_arr"] = pe_arr

        # Historical P/S band (only set ps_cur if latest day has valid positive revenue)
        valid_ps = np.isfinite(mcap_s) & np.isfinite(rev_s) & (rev_s > 0)
        if valid_ps.sum() >= 120:
            ps_arr = np.clip(mcap_s[valid_ps] / rev_s[valid_ps], 0.1, 80.0)
            p5, p50, p95 = float(np.percentile(ps_arr, 5)), float(np.median(ps_arr)), float(np.percentile(ps_arr, 95))
            if p95 > p5:
                out["ps_low"], out["ps_med"], out["ps_high"] = p5, p50, p95
                if bool(valid_ps[-1]):
                    out["ps_cur"] = float(ps_arr[-1])
                out["ps_arr"] = ps_arr

        # Historical P/FCF band (only set pfcf_cur if latest day actually has positive FCF — never an older year's FCF)
        valid_pf = np.isfinite(mcap_s) & np.isfinite(fcf_s) & (fcf_s > 0)
        if valid_pf.sum() >= 120:
            pf_arr = np.clip(mcap_s[valid_pf] / fcf_s[valid_pf], 2.0, 150.0)
            p5, p50, p95 = float(np.percentile(pf_arr, 5)), float(np.median(pf_arr)), float(np.percentile(pf_arr, 95))
            if p95 > p5:
                out["pfcf_low"], out["pfcf_med"], out["pfcf_high"] = p5, p50, p95
                if bool(valid_pf[-1]):
                    out["pfcf_cur"] = float(pf_arr[-1])
                out["pfcf_arr"] = pf_arr

        if out:
            bands[t] = out
    return bands


def run_screener(open_browser: bool = True, start_server: bool = True, force_valuations: bool = False, offline: bool = False) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    offline = offline or ("--offline" in sys.argv)
    if not offline:
        auto_refresh_prices_and_fundamentals()

    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))

    if s_close is None or s_close.empty or len(s_close.index) == 0:
        raise RuntimeError("sniper_close.pkl is empty or has no rows; aborting screener run.")
        
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    fund_df = read_table(FUNDAMENTALS_PATH)
    sp_meta_path = os.path.join(DATA_DIR, "universe_meta.csv")
    if not os.path.exists(sp_meta_path):
        sp_meta_path = os.path.join(DATA_DIR, "sp500_meta.csv")
    sp_meta = pd.read_csv(sp_meta_path)
    crypto_set = set(sp_meta[sp_meta["AssetType"] == "crypto"]["Symbol"]) if "AssetType" in sp_meta.columns else {"BTC-USD", "ETH-USD", "SOL-USD"}

    # Upgrade 1: Full equity universe valuations (skip duplicate share classes & crypto!)
    all_tickers = [t for t in s_close.columns if t not in DUPLICATE_SHARE_CLASSES and t not in crypto_set]
    val_path = VALUATIONS_PATH
    if offline and os.path.exists(val_path):
        val_df = read_table(val_path)
        if "ticker" in val_df.columns:
            val_df = val_df.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
    else:
        val_df = load_or_fetch_full_valuations(all_tickers, force=force_valuations)

    sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
    sector_map.update(EXTRA_SECTOR_OVERRIDES)
    extra = extra_tickers()  # never counted in a median or in market breadth

    high_252 = s_close.rolling(252, min_periods=150).max()
    dd252 = s_close / high_252 - 1.0
    low_126 = s_close.rolling(126, min_periods=80).min()
    med_3y = s_close.rolling(756, min_periods=252).median()
    sma200 = compute_sma(s_close, 200)
    rsi14 = compute_rsi(s_close, 14)
    med_dv20 = (s_close * s_vol).rolling(20, min_periods=10).median()
    elig = s_close.notna() & (s_close > 5.0) & (med_dv20 > 10_000_000.0)
    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)

    # Build GAAP annual FCF & Revenue lookup (eliminates Yahoo info['freeCashflow'] levered-FCF bugs like MSFT/GOOGL/MELI/BHF!)
    latest_fund = fund_df.sort_values("fye").groupby("ticker").last() if not fund_df.empty else pd.DataFrame()
    last_close_row = s_close.iloc[-1]

    def _clean_eps_growth(fwd_eg: float, rg_ref: float, tpe: float, fpe: float) -> float:
        if not np.isfinite(fwd_eg):
            return np.nan
        val = float(fwd_eg)
        # Cap Non-GAAP vs GAAP EPS distortion (high-SBC SaaS or extreme outliers > 60%) before final clip
        has_pe_gap = bool(np.isfinite(tpe) and np.isfinite(fpe) and fpe > 0 and (tpe / fpe) > 2.0 and val > 0)
        if has_pe_gap or val > 0.60:
            cap_g = max((rg_ref * 1.5 if np.isfinite(rg_ref) and rg_ref > 0 else 0.15), 0.25)
            val = min(val, cap_g)
        return float(np.clip(val, -0.60, 1.00))

    def _live_metrics(t: str, row_v) -> dict:
        px_l = float(last_close_row[t]) if (t in last_close_row.index and pd.notna(last_close_row[t])) else np.nan
        fx = float(row_v["fx_to_usd"]) if ("fx_to_usd" in row_v and pd.notna(row_v["fx_to_usd"]) and float(row_v["fx_to_usd"]) > 0) else 1.0
        sh = float(row_v["shares_out"]) if ("shares_out" in row_v and pd.notna(row_v["shares_out"]) and float(row_v["shares_out"]) > 0) else np.nan
        feps = float(row_v["fwd_eps"]) if ("fwd_eps" in row_v and pd.notna(row_v["fwd_eps"]) and float(row_v["fwd_eps"]) > 0) else np.nan
        teps = float(row_v["trail_eps"]) if ("trail_eps" in row_v and pd.notna(row_v["trail_eps"]) and float(row_v["trail_eps"]) > 0) else np.nan

        mcap_c = float(row_v["mcap"]) if ("mcap" in row_v and pd.notna(row_v["mcap"]) and float(row_v["mcap"]) > 0) else np.nan
        mcap_l = (px_l * sh) if (np.isfinite(px_l) and np.isfinite(sh) and px_l > 0) else mcap_c
        # Sanity check: only use px*sh if within 25% of Yahoo mcap (protects dual-class share structures like GOOGL/META!)
        if np.isfinite(mcap_c) and np.isfinite(mcap_l) and not (0.75 <= mcap_l / mcap_c <= 1.25):
            cpx = float(row_v["cached_px"]) if ("cached_px" in row_v and pd.notna(row_v["cached_px"]) and float(row_v["cached_px"]) > 0) else np.nan
            mcap_l = (mcap_c * (px_l / cpx)) if (np.isfinite(px_l) and np.isfinite(cpx)) else mcap_c

        fpe = (px_l / feps) if (np.isfinite(px_l) and np.isfinite(feps)) else (float(row_v["fwd_pe"]) if ("fwd_pe" in row_v and pd.notna(row_v["fwd_pe"]) and float(row_v["fwd_pe"]) > 0) else np.nan)
        tpe = (px_l / teps) if (np.isfinite(px_l) and np.isfinite(teps)) else (float(row_v["trail_pe"]) if ("trail_pe" in row_v and pd.notna(row_v["trail_pe"]) and float(row_v["trail_pe"]) > 0) else np.nan)
        ps_c = float(row_v["ps_ratio"]) if ("ps_ratio" in row_v and pd.notna(row_v["ps_ratio"]) and float(row_v["ps_ratio"]) > 0) else np.nan
        if np.isfinite(mcap_l) and np.isfinite(mcap_c) and mcap_c > 0 and np.isfinite(ps_c):
            ps_l = ps_c * (mcap_l / mcap_c)
        else:
            ps_l = ps_c

        # Prefer GAAP Cashflow Statement FCF (converted to USD) over broken Yahoo info['freeCashflow']!
        fcf_y_l = np.nan
        if not latest_fund.empty and t in latest_fund.index and pd.notna(latest_fund.at[t, "fcf"]) and np.isfinite(mcap_l) and mcap_l > 0:
            gaap_fcf_usd = float(latest_fund.at[t, "fcf"]) * fx
            fcf_y_l = gaap_fcf_usd / mcap_l
        if not np.isfinite(fcf_y_l):
            fcf_y_l = float(row_v["fcf_yield"]) if ("fcf_yield" in row_v and pd.notna(row_v["fcf_yield"])) else np.nan

        return {"mcap": mcap_l, "mcap_b": (mcap_l / 1e9) if np.isfinite(mcap_l) else np.nan, "fwd_pe": fpe, "trail_pe": tpe, "ps_ratio": ps_l, "fcf_yield": fcf_y_l, "fx": fx}

    # Upgrade 1 & 3: Compute TRUE full-universe Sub-Industry & GICS Sector Peer Distributions for ALL 7 metrics
    peer_metrics = ["fwd_pe", "trail_pe", "ps_ratio", "ev_ebitda", "pb_ratio", "peg", "p_fcf"]
    ind_dist: dict[str, dict[str, list[float]]] = {m: {} for m in peer_metrics}
    sec_dist: dict[str, dict[str, list[float]]] = {m: {} for m in peer_metrics}
    glob_dist: dict[str, list[float]] = {m: [] for m in peer_metrics}
    bounds = {
        "fwd_pe": (1.5, 120.0), "trail_pe": (1.5, 150.0), "ps_ratio": (0.1, 60.0),
        "ev_ebitda": (1.5, 90.0), "pb_ratio": (0.2, 60.0), "peg": (0.1, 8.0), "p_fcf": (2.0, 150.0),
    }

    live_cache: dict[str, dict] = {}
    if not val_df.empty:
        for t in all_tickers:
            if t not in val_df.index:
                continue
            row_v = val_df.loc[t]
            lm = _live_metrics(t, row_v)
            live_cache[t] = lm
            if t in extra:
                continue
            sec = sector_map.get(t, str(row_v.get("sector_yf") or "Other"))
            ind = str(row_v.get("industry") or "")
            fpe, tpe = lm["fwd_pe"], lm["trail_pe"]
            rg_l = float(row_v["rev_growth_live"]) if ("rev_growth_live" in row_v and pd.notna(row_v["rev_growth_live"])) else np.nan
            eg_raw = float(row_v["fwd_eps_growth"]) if ("fwd_eps_growth" in row_v and pd.notna(row_v["fwd_eps_growth"])) else np.nan
            eg_clean = _clean_eps_growth(eg_raw, rg_l, tpe, fpe)
            g_parts = [x for x in [rg_l, eg_clean] if np.isfinite(x) and x > 0]
            best_g_pct = min(40.0, float(np.mean(g_parts)) * 100.0) if g_parts else 0.0
            peg_v = (fpe / best_g_pct) if (np.isfinite(fpe) and fpe > 0 and best_g_pct >= 4.0) else np.nan

            fy_v = lm.get("fcf_yield", np.nan)
            pfcf_v = (1.0 / fy_v) if (np.isfinite(fy_v) and fy_v > 0.005) else np.nan
            vals_t = {
                "fwd_pe": fpe,
                "trail_pe": tpe,
                "ps_ratio": lm["ps_ratio"],
                "ev_ebitda": float(row_v["ev_ebitda"]) if ("ev_ebitda" in row_v and pd.notna(row_v["ev_ebitda"])) else np.nan,
                "pb_ratio": float(row_v["pb_ratio"]) if ("pb_ratio" in row_v and pd.notna(row_v["pb_ratio"])) else np.nan,
                "peg": peg_v,
                "p_fcf": pfcf_v,
            }
            for m_k, v_num in vals_t.items():
                lo_b, hi_b = bounds[m_k]
                if np.isfinite(v_num) and lo_b < v_num < hi_b:
                    if ind:
                        ind_dist[m_k].setdefault(ind, []).append(v_num)
                    sec_dist[m_k].setdefault(sec, []).append(v_num)
                    glob_dist[m_k].append(v_num)

    def _peer_stats(m_k: str, ind: str, sec: str) -> tuple[np.ndarray, str, str]:
        if ind and len(ind_dist[m_k].get(ind, [])) >= 4:
            return np.array(ind_dist[m_k][ind], dtype=float), ind, "Sub-industry"
        if len(sec_dist[m_k].get(sec, [])) >= 4:
            return np.array(sec_dist[m_k][sec], dtype=float), sec, "Sector"
        arr = np.array(glob_dist[m_k], dtype=float) if glob_dist[m_k] else np.array([18.0])
        return arr, "S&P 1500", "Market"

    global_med_pe = float(np.median(glob_dist["fwd_pe"])) if glob_dist["fwd_pe"] else 20.0
    sector_med_pe = {sec: (float(np.median(vals)), len(vals)) for sec, vals in sec_dist["fwd_pe"].items() if len(vals) >= 4}
    industry_med_pe = {ind: (float(np.median(vals)), len(vals)) for ind, vals in ind_dist["fwd_pe"].items() if len(vals) >= 4}

    # Sector-relative GAAP FCF yield & Leverage baselines across full universe (zero hardcoded sector exemptions!)
    sec_fcf_med: dict[str, float] = {}
    sec_debt_med: dict[str, float] = {}
    if not val_df.empty:
        sec_fcf_lists: dict[str, list[float]] = {}
        sec_debt_lists: dict[str, list[float]] = {}
        for t in all_tickers:
            if t not in val_df.index or t in extra:
                continue
            sec_t = sector_map.get(t, str(val_df.at[t, "sector_yf"]) or "Other")
            fy_t = live_cache.get(t, {}).get("fcf_yield", np.nan)
            nd_t = float(val_df.at[t, "net_debt_ebitda"]) if pd.notna(val_df.at[t, "net_debt_ebitda"]) else np.nan
            if np.isfinite(fy_t) and -0.50 < fy_t < 0.35:
                sec_fcf_lists.setdefault(sec_t, []).append(fy_t)
            if np.isfinite(nd_t) and -10.0 < nd_t < 25.0:
                sec_debt_lists.setdefault(sec_t, []).append(nd_t)
        for sec_name, vals in sec_fcf_lists.items():
            if len(vals) >= 4:
                sec_fcf_med[sec_name] = float(np.median(vals))
        for sec_name, vals in sec_debt_lists.items():
            if len(vals) >= 4:
                sec_debt_med[sec_name] = float(np.median(vals))

    i = len(s_close.index) - 1
    base = [t for t in s_close.columns if t not in extra]
    macro = compute_macro_snapshot(benchmarks, s_close[base], sma200[base], dd252[base])

    all_equities = []
    n_eligible = 0
    n_pullback = 0
    n_prof_growth = 0
    for j, ticker in enumerate(s_close.columns):
        if ticker in DUPLICATE_SHARE_CLASSES or ticker in crypto_set:
            continue
        px_raw = float(s_close.iat[i, j])
        if np.isfinite(px_raw) and px_raw > 0:
            px = px_raw
        else:
            recent_px = s_close.iloc[max(0, i - 4) : i + 1, j].dropna()
            if recent_px.empty or float(recent_px.iloc[-1]) <= 0:
                continue
            px = float(recent_px.iloc[-1])

        is_elig = bool(np.isfinite(px_raw) and bool(elig.iat[i, j]))
        if is_elig:
            n_eligible += 1
        dd = float(dd252.iat[i, j])
        is_pullback = bool(is_elig and np.isfinite(dd) and dd <= MIN_DRAWDOWN)
        if is_pullback:
            n_pullback += 1

        rev_g = float(pit["rev_growth_yoy"].iat[i, j])
        op_m = float(pit["op_margin"].iat[i, j])
        fcf_m = float(pit["fcf_margin"].iat[i, j])
        ni_ok = bool(pit["net_income_pos"].iat[i, j])
        sec = sector_map.get(ticker, "Other")
        is_fin = sec == "Financials"

        v = val_df.loc[ticker] if (not val_df.empty and ticker in val_df.index) else {}
        roe = float(v["roe"]) if ("roe" in v and pd.notna(v["roe"])) else np.nan
        rev_live = float(v["rev_growth_live"]) if ("rev_growth_live" in v and pd.notna(v["rev_growth_live"])) else np.nan
        best_rev_g = rev_g if np.isfinite(rev_g) else rev_live

        if is_fin:
            fund_ok = (np.isfinite(best_rev_g) and best_rev_g >= MIN_REV_GROWTH) and ni_ok and (
                (np.isfinite(roe) and roe >= MIN_FIN_ROE) or (np.isfinite(op_m) and op_m >= MIN_OP_MARGIN)
            )
        else:
            fund_ok = (
                np.isfinite(best_rev_g) and best_rev_g >= MIN_REV_GROWTH
                and ((np.isfinite(op_m) and op_m >= MIN_OP_MARGIN) or (np.isfinite(fcf_m) and fcf_m >= MIN_FCF_MARGIN))
                and ni_ok
            )
        if is_pullback and fund_ok:
            n_prof_growth += 1
        all_equities.append((j, ticker, px, dd, best_rev_g, op_m, fcf_m, sec, is_fin, is_elig, is_pullback, fund_ok, ni_ok, roe))

    # Upgrade 4: True 4-year historical self-valuation bands (P/E, P/S, P/FCF) + 4Y margin trends + ROIC/dilution/revisions
    cand_tickers = [x[1] for x in all_equities]
    ttm_map = _get_history_ttm()
    print(f"Price vs own 4 years: {sum(t in ttm_map for t in cand_tickers)} of {len(cand_tickers)} stocks have a last-12-months total")
    hist_bands = compute_historical_self_bands(s_close, fund_df, val_df, cand_tickers, ttm_map)
    rev_3y_stats = fund_df.dropna(subset=["revenue"]).groupby("ticker")["revenue"].agg(["mean", "last"])

    # 4-year operating & gross margin trends directly from cached annual financials
    mgn_trends: dict[str, tuple[float, float]] = {}
    if not fund_df.empty:
        for t_m, g_m in fund_df.sort_values("fye").groupby("ticker"):
            om_s = pd.to_numeric(g_m["op_margin"], errors="coerce").dropna()
            gm_s = pd.to_numeric(g_m["gross_margin"], errors="coerce").dropna()
            om_tr = float(np.clip(om_s.iloc[-1] - om_s.iloc[0], -0.40, 0.40)) if len(om_s) >= 2 else np.nan
            gm_tr = float(np.clip(gm_s.iloc[-1] - gm_s.iloc[0], -0.40, 0.40)) if len(gm_s) >= 2 else np.nan
            mgn_trends[t_m] = (om_tr, gm_tr)

    hist_metrics_df = pd.DataFrame()
    try:
        from fetch_history_metrics import load_or_fetch_history_metrics
        hist_metrics_df = load_or_fetch_history_metrics(cand_tickers, force=force_valuations, allow_network=False)
    except Exception:
        hist_metrics_df = pd.DataFrame()

    stocks_payload = []
    for j, ticker, px, dd, rev_g, op_m, fcf_m, sec, is_fin, is_elig, is_pullback, fund_ok, ni_ok, roe_chk in all_equities:
        v = val_df.loc[ticker] if (not val_df.empty and ticker in val_df.index) else {}
        lm = live_cache.get(ticker, {})
        short_name = str(v["short_name"]) if ("short_name" in v and pd.notna(v["short_name"])) else ticker
        ind = str(v["industry"]) if ("industry" in v and pd.notna(v["industry"])) else ""
        fwd_pe = lm.get("fwd_pe", np.nan)
        trail_pe = lm.get("trail_pe", np.nan)
        ev_eb = float(v["ev_ebitda"]) if ("ev_ebitda" in v and pd.notna(v["ev_ebitda"]) and float(v["ev_ebitda"]) > 0) else np.nan
        ps_ratio = lm.get("ps_ratio", np.nan)
        pb_ratio = float(v["pb_ratio"]) if ("pb_ratio" in v and pd.notna(v["pb_ratio"]) and float(v["pb_ratio"]) > 0) else np.nan
        roe = float(v["roe"]) if ("roe" in v and pd.notna(v["roe"])) else np.nan
        fcf_y = lm.get("fcf_yield", np.nan)
        net_debt_eb = float(v["net_debt_ebitda"]) if ("net_debt_ebitda" in v and pd.notna(v["net_debt_ebitda"])) else np.nan
        fwd_eps_g_raw = float(v["fwd_eps_growth"]) if ("fwd_eps_growth" in v and pd.notna(v["fwd_eps_growth"])) else np.nan
        mcap_b = lm.get("mcap_b", np.nan)
        rev_live = float(v["rev_growth_live"]) if ("rev_growth_live" in v and pd.notna(v["rev_growth_live"])) else np.nan
        op_m_live = float(v["op_margin_live"]) if ("op_margin_live" in v and pd.notna(v["op_margin_live"])) else np.nan
        op_m_eff = op_m_live if np.isfinite(op_m_live) else op_m

        # Use latest live quarterly growth instead of blindly taking max(stale_annual, live) — catches decelerators like BSX (+20% -> +1.4%)!
        if np.isfinite(rev_live) and np.isfinite(rev_g):
            best_rg = rev_live if rev_live < rev_g else (0.65 * rev_live + 0.35 * rev_g)
        elif np.isfinite(rev_live):
            best_rg = rev_live
        else:
            best_rg = rev_g
        rev_decel = bool(np.isfinite(rev_live) and np.isfinite(rev_g) and (rev_g - rev_live >= 0.12) and (rev_live < 0.05))
        fwd_eps_g = _clean_eps_growth(fwd_eps_g_raw, best_rg, trail_pe, fwd_pe)

        # Sub-industry peer lookup (fallback to GICS sector median)
        if ind and ind in industry_med_pe:
            peer_pe, peer_n = industry_med_pe[ind]
            peer_group = ind
            peer_level = "Sub-industry"
        elif sec in sector_med_pe:
            peer_pe, peer_n = sector_med_pe[sec]
            peer_group = sec
            peer_level = "Sector"
        else:
            peer_pe, peer_n = global_med_pe, len(glob_dist["fwd_pe"])
            peer_group = "S&P 1500"
            peer_level = "Market"

        vs_peers_pe = (fwd_pe / peer_pe - 1.0) if (np.isfinite(fwd_pe) and peer_pe > 0) else np.nan

        # True Apples-to-Apples 4-Year Self-Valuation (last-12-months P/E & P/S on the exact same basis as the 4Y band!)
        hb = hist_bands.get(ticker, {})
        hist_pe_low = hb.get("pe_low", np.nan)
        hist_pe_med = hb.get("pe_med", np.nan)
        hist_pe_high = hb.get("pe_high", np.nan)
        pe_cur_band = hb.get("pe_cur", np.nan)
        ps_cur_band = hb.get("ps_cur", np.nan)
        pe_pctile = np.nan
        vs_self_pe = np.nan
        if np.isfinite(pe_cur_band) and "pe_arr" in hb and np.isfinite(hist_pe_med) and hist_pe_med > 0:
            vs_self_pe = pe_cur_band / hist_pe_med - 1.0
            pe_pctile = float(np.clip((hb["pe_arr"] <= pe_cur_band).mean() * 100.0, 1.0, 99.0))

        m3y = float(med_3y.iat[i, j])
        vs_3y_price = (px / m3y - 1.0) if (np.isfinite(m3y) and m3y > 0) else np.nan
        vs_self_ps = np.nan
        ps_pctile = np.nan
        if np.isfinite(ps_cur_band) and "ps_arr" in hb and hb["ps_med"] > 0:
            vs_self_ps = ps_cur_band / hb["ps_med"] - 1.0
            ps_pctile = float(np.clip((hb["ps_arr"] <= ps_cur_band).mean() * 100.0, 1.0, 99.0))
        elif np.isfinite(ps_ratio) and "ps_arr" in hb and hb["ps_med"] > 0:
            vs_self_ps = ps_ratio / hb["ps_med"] - 1.0
            ps_pctile = float(np.clip((hb["ps_arr"] <= ps_ratio).mean() * 100.0, 1.0, 99.0))
        elif np.isfinite(m3y) and m3y > 0 and ticker in rev_3y_stats.index:
            r_mean = float(rev_3y_stats.at[ticker, "mean"])
            r_last = float(rev_3y_stats.at[ticker, "last"])
            if r_mean > 0 and r_last > 0:
                vs_self_ps = (px / m3y) / (r_last / r_mean) - 1.0

        # Build 5 crisp apples-to-apples valuation comparison bands (vs own 4Y history & vs sub-industry peers)
        g_parts_s = [x for x in [best_rg, fwd_eps_g] if np.isfinite(x) and x > 0]
        best_g_pct = min(40.0, float(np.mean(g_parts_s)) * 100.0) if g_parts_s else 0.0
        peg_val = (fwd_pe / best_g_pct) if (np.isfinite(fwd_pe) and fwd_pe > 0 and best_g_pct >= 4.0) else np.nan

        val_bands = []
        # 1. Forward P/E vs Sub-Industry Peers
        if np.isfinite(fwd_pe):
            arr, pg, _ = _peer_stats("fwd_pe", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= fwd_pe).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "Forward P/E", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(fwd_pe, 1), "low": round(p_lo, 1), "med": round(p_med, 1), "high": round(p_hi, 1),
                "peer": round(p_med, 1), "rank_pct": int(round(np.clip((arr <= fwd_pe).mean() * 100.0, 1.0, 99.0))),
                "tag": f"Cheaper than {cheaper_pct}% of peers" if fwd_pe <= p_med else f"Pricier than {100 - cheaper_pct}% of peers",
                "cheap": fwd_pe <= p_med,
            })

        # 2. Trailing P/E vs Own 4-Year Trailing P/E (exact apples-to-apples!)
        pe_disp = pe_cur_band  # no profit over the last 12 months: no row, never Yahoo's own trailing P/E
        if np.isfinite(pe_disp) and "pe_arr" in hb and np.isfinite(hist_pe_med):
            arr_p, _, _ = _peer_stats("trail_pe", ind, sec)
            peer_tpe = float(np.median(arr_p))
            p_rank = int(round(pe_pctile))
            val_bands.append({
                "name": "Annual P/E", "basis": "vs own 4Y history", "unit": "x",
                "val": round(pe_disp, 1), "low": round(hist_pe_low, 1), "med": round(hist_pe_med, 1), "high": round(hist_pe_high, 1),
                "peer": round(peer_tpe, 1), "rank_pct": p_rank,
                "tag": f"Bottom {p_rank}% of 4Y range" if p_rank <= 40 else (f"Top {100 - p_rank}% of 4Y range" if p_rank >= 65 else "Mid 4Y range"),
                "cheap": pe_disp <= hist_pe_med,
            })

        # 3. PEG Ratio (Fwd P/E / Clean Growth %) vs Peers
        if np.isfinite(peg_val) and peg_val < 8.0:
            arr, pg, _ = _peer_stats("peg", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= peg_val).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "PEG ratio", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(peg_val, 2), "low": round(p_lo, 2), "med": round(p_med, 2), "high": round(p_hi, 2),
                "peer": round(p_med, 2), "rank_pct": int(round(np.clip((arr <= peg_val).mean() * 100.0, 1.0, 99.0))),
                "tag": "Under 1.0x growth bargain" if peg_val <= 1.0 else (f"Cheaper than {cheaper_pct}% of peers" if peg_val <= p_med else f"Above peer med ({p_med:.2f}x)"),
                "cheap": peg_val <= min(p_med, 1.5),
            })

        # 4. Price / FCF vs Own 4-Year P/FCF (non-financials with positive cash flow over the last 12 months only)
        pfcf_cur = hb.get("pfcf_cur", np.nan) if not is_fin else np.nan
        vs_self_pfcf = np.nan
        pfcf_pctile = np.nan
        if not is_fin and np.isfinite(pfcf_cur) and "pfcf_arr" in hb and hb.get("pfcf_med", 0) > 0:
            vs_self_pfcf = pfcf_cur / hb["pfcf_med"] - 1.0
            pfcf_pctile = float(np.clip((hb["pfcf_arr"] <= pfcf_cur).mean() * 100.0, 1.0, 99.0))
            arr_p, _, _ = _peer_stats("p_fcf", ind, sec)
            peer_pfcf = float(np.median(arr_p))
            p_rank = int(round(pfcf_pctile))
            val_bands.append({
                "name": "Price / FCF", "basis": "vs own 4Y history", "unit": "x",
                "val": round(pfcf_cur, 1), "low": round(hb["pfcf_low"], 1), "med": round(hb["pfcf_med"], 1), "high": round(hb["pfcf_high"], 1),
                "peer": round(peer_pfcf, 1), "rank_pct": p_rank,
                "tag": f"Bottom {p_rank}% of 4Y range" if p_rank <= 40 else (f"Top {100 - p_rank}% of 4Y range" if p_rank >= 65 else "Mid 4Y range"),
                "cheap": pfcf_cur <= hb["pfcf_med"],
            })

        # 5. Price / Sales vs Own 4-Year P/S (exact apples-to-apples!)
        ps_disp = ps_cur_band if np.isfinite(ps_cur_band) else ps_ratio
        if np.isfinite(ps_disp) and "ps_arr" in hb:
            arr_p, _, _ = _peer_stats("ps_ratio", ind, sec)
            peer_ps = float(np.median(arr_p))
            p_rank = int(round(ps_pctile))
            val_bands.append({
                "name": "Price / Sales", "basis": "vs own 4Y history", "unit": "x",
                "val": round(ps_disp, 1), "low": round(hb["ps_low"], 1), "med": round(hb["ps_med"], 1), "high": round(hb["ps_high"], 1),
                "peer": round(peer_ps, 1), "rank_pct": p_rank,
                "tag": f"Bottom {p_rank}% of 4Y range" if p_rank <= 40 else (f"Top {100 - p_rank}% of 4Y range" if p_rank >= 65 else "Mid 4Y range"),
                "cheap": ps_disp <= hb["ps_med"],
            })
            # Unrounded comparison for the page's "Cheap for its sales". The Yahoo fallback is on another basis.
            if np.isfinite(ps_cur_band) and hb["ps_med"] > 0:
                val_bands[-1]["vs_med"] = round((ps_cur_band / hb["ps_med"] - 1.0) * 100.0, 1)

        # 6. EV / EBITDA (or Price / Book for Financials) vs Sub-Industry Peers
        if is_fin and np.isfinite(pb_ratio):
            arr, pg, _ = _peer_stats("pb_ratio", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= pb_ratio).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "Price / Book", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(pb_ratio, 2), "low": round(p_lo, 2), "med": round(p_med, 2), "high": round(p_hi, 2),
                "peer": round(p_med, 2), "rank_pct": int(round(np.clip((arr <= pb_ratio).mean() * 100.0, 1.0, 99.0))),
                "tag": f"Cheaper than {cheaper_pct}% of peers" if pb_ratio <= p_med else f"Above peer med ({p_med:.2f}x)",
                "cheap": pb_ratio <= p_med,
            })
        elif not is_fin and np.isfinite(ev_eb) and ev_eb < 90.0:
            arr, pg, _ = _peer_stats("ev_ebitda", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= ev_eb).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "EV / EBITDA", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(ev_eb, 1), "low": round(p_lo, 1), "med": round(p_med, 1), "high": round(p_hi, 1),
                "peer": round(p_med, 1), "rank_pct": int(round(np.clip((arr <= ev_eb).mean() * 100.0, 1.0, 99.0))),
                "tag": f"Cheaper than {cheaper_pct}% of peers" if ev_eb <= p_med else f"Above peer med ({p_med:.1f}x)",
                "cheap": ev_eb <= p_med,
            })

        # Blend self-valuation: 4Y P/E (45%) + 4Y P/FCF (35%) + 4Y P/S (20%) with graceful fallback
        sv_parts = []
        if np.isfinite(vs_self_pe):
            sv_parts.append((0.45, vs_self_pe))
        if np.isfinite(vs_self_pfcf):
            sv_parts.append((0.35, vs_self_pfcf))
        if np.isfinite(vs_self_ps):
            sv_parts.append((0.20, vs_self_ps))
        if sv_parts:
            w_sum = sum(w for w, _ in sv_parts)
            vs_self_val = sum(w * v_s for w, v_s in sv_parts) / w_sum
        else:
            vs_self_val = np.nan

        # Historical Moat, Margin Trend, Dilution, Cash Conversion & Forward Consensus Metrics
        hm = hist_metrics_df.loc[ticker] if (not hist_metrics_df.empty and ticker in hist_metrics_df.index) else {}
        roic_v = float(hm["roic"]) if ("roic" in hm and pd.notna(hm["roic"])) else np.nan
        roic_med = float(hm["roic_4y_med"]) if ("roic_4y_med" in hm and pd.notna(hm["roic_4y_med"])) else np.nan
        roic_tr = float(hm["roic_trend"]) if ("roic_trend" in hm and pd.notna(hm["roic_trend"])) else np.nan
        share_cagr = float(hm["share_cagr_3y"]) if ("share_cagr_3y" in hm and pd.notna(hm["share_cagr_3y"])) else np.nan
        def _hmf(col):
            return float(hm[col]) if (col in hm and pd.notna(hm[col])) else np.nan
        sh_new = {c: _hmf(c) for c in ("sh_qoq", "sh_yoy", "sh_fytd", "sh_fytd_q", "sh_last_fy")}
        sh_last_fy_label = str(hm["sh_last_fy_label"]) if ("sh_last_fy_label" in hm and pd.notna(hm["sh_last_fy_label"])) else None
        sh_asof = str(hm["sh_asof"]) if ("sh_asof" in hm and pd.notna(hm["sh_asof"])) else None
        rev_up = float(hm["eps_rev_up_30d"]) if ("eps_rev_up_30d" in hm and pd.notna(hm["eps_rev_up_30d"])) else np.nan
        rev_dn = float(hm["eps_rev_down_30d"]) if ("eps_rev_down_30d" in hm and pd.notna(hm["eps_rev_down_30d"])) else np.nan
        beat_4q = float(hm["eps_beat_4q"]) if ("eps_beat_4q" in hm and pd.notna(hm["eps_beat_4q"])) else np.nan
        beat_n = float(hm["eps_beat_n"]) if ("eps_beat_n" in hm and pd.notna(hm["eps_beat_n"])) else np.nan
        rev_pct_30d_y0 = float(hm["eps_rev_pct_30d_y0"]) if ("eps_rev_pct_30d_y0" in hm and pd.notna(hm["eps_rev_pct_30d_y0"])) else np.nan
        rev_pct_90d_y0 = float(hm["eps_rev_pct_90d_y0"]) if ("eps_rev_pct_90d_y0" in hm and pd.notna(hm["eps_rev_pct_90d_y0"])) else np.nan
        rev_pct_30d_y1 = float(hm["eps_rev_pct_30d_y1"]) if ("eps_rev_pct_30d_y1" in hm and pd.notna(hm["eps_rev_pct_30d_y1"])) else np.nan
        rev_pct_90d_y1 = float(hm["eps_rev_pct_90d_y1"]) if ("eps_rev_pct_90d_y1" in hm and pd.notna(hm["eps_rev_pct_90d_y1"])) else np.nan
        fwd_rev_y0 = float(hm["fwd_rev_g_y0"]) if ("fwd_rev_g_y0" in hm and pd.notna(hm["fwd_rev_g_y0"])) else np.nan
        fwd_rev_y1 = float(hm["fwd_rev_g_y1"]) if ("fwd_rev_g_y1" in hm and pd.notna(hm["fwd_rev_g_y1"])) else np.nan
        fwd_eps_y0 = float(hm["fwd_eps_g_y0"]) if ("fwd_eps_g_y0" in hm and pd.notna(hm["fwd_eps_g_y0"])) else np.nan
        fwd_eps_y1 = float(hm["fwd_eps_g_y1"]) if ("fwd_eps_g_y1" in hm and pd.notna(hm["fwd_eps_g_y1"])) else np.nan
        fwd_mgn_d_y1 = float(hm["fwd_margin_delta_y1"]) if ("fwd_margin_delta_y1" in hm and pd.notna(hm["fwd_margin_delta_y1"])) else np.nan
        op_mgn_tr, gross_mgn_tr = mgn_trends.get(ticker, (np.nan, np.nan))

        # Cash conversion (FCF / Net Income) & Balance Sheet Health / Dilution Warning from cached files
        fcf_to_ni = np.nan
        lf_row = None
        if not latest_fund.empty and ticker in latest_fund.index:
            lf_row = latest_fund.loc[ticker]
            if not is_fin:
                lf_fcf = lf_row["fcf"]
                lf_ni = lf_row["net_income"]
                if pd.notna(lf_fcf) and pd.notna(lf_ni) and float(lf_ni) > 0:
                    fcf_to_ni = float(np.clip(float(lf_fcf) / float(lf_ni), -0.5, 2.0))
        balance_sheet = compute_balance_sheet_health(val_row=v, fund_row=lf_row, is_fin=is_fin, is_crypto_or_etf=False)
        dilution_warning = compute_dilution_warning(share_cagr, is_pct=False, sh_yoy=sh_new["sh_yoy"])

        # Guard A: Surgical Cyclical / Extended Peak Traps (Extended price + EXPANDED multiple, or extreme spike)
        cyc_reasons = []
        if np.isfinite(vs_3y_price) and vs_3y_price > 1.25 and (
            (np.isfinite(vs_self_ps) and vs_self_ps > 0.15) or (np.isfinite(vs_self_pe) and vs_self_pe > 0.15)
        ):
            cyc_reasons.append(f"Extended price (+{vs_3y_price*100:.0f}% vs 3Y med) with expanded multiple")
        if best_rg > 1.50:
            cyc_reasons.append(f"Peak cyclical/M&A rev spike (+{best_rg*100:.0f}%)")
        cyclical_trap = len(cyc_reasons) > 0

        # Guard B: Sector-Relative Balance-Sheet, Deceleration & Earnings Value Traps (data-driven, zero overfitting!)
        val_reasons = []
        capex_cycle = False
        s_fcf_m = sec_fcf_med.get(sec, 0.03)
        s_debt_m = sec_debt_med.get(sec, 1.8)
        debt_limit = max(3.5, s_debt_m + 1.5)
        fcf_floor = (s_fcf_m - 0.05) if s_fcf_m < 0.0 else 0.0  # Sectors where median FCF is negative (e.g. Utilities -7.8%) only flag extreme outliers below sector norm
        if not is_fin and np.isfinite(net_debt_eb) and net_debt_eb > debt_limit:
            val_reasons.append(f"High leverage ({net_debt_eb:.1f}x vs {sec} med {s_debt_m:.1f}x)")
        if not is_fin and np.isfinite(fcf_y) and fcf_y < fcf_floor:
            distressed_burn = (
                (not np.isfinite(op_m_eff) or op_m_eff < 0.15)
                or (not ni_ok)
                or (not np.isfinite(best_rg) or best_rg < 0.05)
                or (np.isfinite(net_debt_eb) and net_debt_eb > debt_limit + 1.0)
            )
            if distressed_burn:
                val_reasons.append(f"Negative FCF ({fcf_y*100:.1f}% vs {sec} med {s_fcf_m*100:.1f}%)")
            else:
                capex_cycle = True
        if is_shrinking_eps_trap(fwd_eps_g, best_rg, rev_pct_90d_y1, fwd_rev_y1):
            val_reasons.append(f"Shrinking forward EPS ({fwd_eps_g*100:.0f}% vs trailing)")
        if rev_decel:
            val_reasons.append(f"Sharp revenue deceleration ({rev_g*100:+.0f}% annual -> {rev_live*100:+.1f}% latest)")
        if np.isfinite(best_rg) and best_rg < 0.08 and np.isfinite(vs_3y_price) and vs_3y_price < -0.15:
            val_reasons.append(f"Slow-growth downtrend (Rev {best_rg*100:+.1f}%, {vs_3y_price*100:.0f}% vs 3Y med)")
        if np.isfinite(fcf_y) and fcf_y > 0.25:
            val_reasons.append(f"Anomalous FCF yield ({fcf_y*100:.1f}% — check M&A/divestiture)")
        if sec != "Real Estate" and np.isfinite(trail_pe) and np.isfinite(fwd_pe) and (trail_pe / fwd_pe > 3.5) and (
            (np.isfinite(op_m_eff) and op_m_eff < 0.12) or (np.isfinite(best_rg) and best_rg < 0.10)
        ):
            val_reasons.append(f"Wide Trailing/Fwd P/E gap ({trail_pe:.1f}x vs {fwd_pe:.1f}x with thin margin/slow growth)")
        if np.isfinite(rev_pct_90d_y1) and rev_pct_90d_y1 <= -0.12:
            val_reasons.append(f"Severe estimate slash ({rev_pct_90d_y1*100:+.1f}% 90d FY+1 EPS rev)")
        if np.isfinite(fwd_rev_y1) and fwd_rev_y1 < 0.0 and np.isfinite(rev_pct_90d_y1) and rev_pct_90d_y1 < -0.03:
            val_reasons.append(f"Contracting FY+1 rev ({fwd_rev_y1*100:+.1f}%) with negative EPS rev ({rev_pct_90d_y1*100:+.1f}%)")
        value_trap = len(val_reasons) > 0
        lev_exempt = is_fin or (s_debt_m > 3.0)

        # Technical Support Context (Sentence case)
        s200 = float(sma200.iat[i, j])
        l126 = float(low_126.iat[i, j])
        h252 = float(high_252.iat[i, j])
        r14 = float(rsi14.iat[i, j])
        dist_supp = (px / l126 - 1.0) if (np.isfinite(l126) and l126 > 0) else np.nan
        vs_200 = (px / s200 - 1.0) if (np.isfinite(s200) and s200 > 0) else np.nan

        if np.isfinite(r14) and r14 < 35 and np.isfinite(dist_supp) and dist_supp <= 0.08:
            tech_zone = "At support, oversold"
        elif np.isfinite(dist_supp) and dist_supp <= 0.10:
            tech_zone = "Approaching support"
        elif np.isfinite(r14) and r14 < 40:
            tech_zone = "Oversold"
        elif np.isfinite(vs_200) and -0.05 <= vs_200 <= 0.05:
            tech_zone = "At 200d average"
        else:
            tech_zone = "Basing"

        # Growth & Cash Flow Valuation Power
        fcf_eff = np.clip(fcf_y * 100.0, 0.0, 15.0) if np.isfinite(fcf_y) else (np.clip(roe * 40.0, 0.0, 12.0) if (is_fin and np.isfinite(roe)) else np.clip(np.nan_to_num(fcf_m, nan=0.0) * 15.0, 0.0, 12.0))
        growth_cf_power = np.clip(best_rg * 100.0, 2.0, 55.0) + fcf_eff
        pe_to_power = (fwd_pe / growth_cf_power) if (np.isfinite(fwd_pe) and fwd_pe > 0 and fwd_pe < 120.0) else np.nan
        val_cap_ok = not (np.isfinite(fwd_pe) and fwd_pe > 45.0 and (not np.isfinite(pe_to_power) or pe_to_power > 1.0))
        qualified_setup = bool(is_elig and is_pullback and fund_ok and val_cap_ok)
        if qualified_setup:
            setup_note = "Qualified"
        elif not is_elig:
            setup_note = f"Price <= $5 (${px:.2f})" if px <= 5.0 else "Low liquidity (<$10M/d)"
        elif not is_pullback:
            setup_note = f"Not pulled back ({dd*100:.0f}%)" if np.isfinite(dd) else "Insufficient price history"
        elif not fund_ok:
            if not ni_ok:
                setup_note = "Negative net income"
            elif not np.isfinite(rev_g) or rev_g < MIN_REV_GROWTH:
                setup_note = f"Negative rev growth ({rev_g*100:+.0f}%)" if np.isfinite(rev_g) else "Missing revenue growth"
            else:
                setup_note = "Low ROE & thin margin" if is_fin else "Thin margins"
        else:
            setup_note = f"Expensive (Fwd P/E {fwd_pe:.0f}x)"

        # Calibrated Institutional Compounder Score (orthogonal pillars A/B/C/D, zero quadratic growth double-count)
        rg_clean = best_rg if np.isfinite(best_rg) else 0.0
        # Softened growth gate for peer/self discounts: negative growth -> 0.50, 0% -> 0.70, >=10% -> 1.00
        growth_gate = float(np.clip(0.70 + 0.30 * (rg_clean / 0.10), 0.50, 1.00))

        # Pillar A: Growth Power (0-30) — Pure Revenue + Clean Fwd EPS growth (no analyst double-counting)
        growth_sc = float(np.clip(rg_clean * 14.0, 0.0, 4.2))
        eps_sc = float(np.clip(np.nan_to_num(fwd_eps_g, nan=0.0) * 3.5, -1.0, 1.4))
        p_growth_f = float(np.clip((growth_sc + max(0.0, eps_sc)) / 5.6 * 30.0, 0.0, 30.0))

        # Pillar B: Valuation Discount (0-30) — cheap_sc already divides by growth+FCF (no double-gate); peer/self softened
        cheap_sc = (1.6 / max(pe_to_power, 0.36)) if (np.isfinite(pe_to_power) and pe_to_power > 0) else 0.0
        peer_sc = (float(np.clip(-vs_peers_pe * 4.0, -1.5, 2.0)) if np.isfinite(vs_peers_pe) else 0.0) * growth_gate
        self_sc = (float(np.clip(-vs_self_val * 3.8, -1.8, 2.2)) if np.isfinite(vs_self_val) else 0.0) * growth_gate
        p_val_f = float(np.clip((cheap_sc + peer_sc + self_sc) / 7.2 * 30.0, 0.0, 30.0))

        # Pillar C: Moat, Cash Flow & Health (0-25) — GAAP FCF + Margins + ROIC + 4Y Margin Trend + Buybacks/Dilution + Cash Conversion + Debt
        share_nudge = float(np.clip(-share_cagr * 12.0, -0.50, 0.35)) if np.isfinite(share_cagr) else 0.0
        mgn_nudge = float(np.clip(op_mgn_tr * 5.0, -0.45, 0.35)) if np.isfinite(op_mgn_tr) else 0.0
        if is_fin:
            fcf_sc = float(np.clip((np.nan_to_num(roe, nan=0.12) - 0.08) * 10.0, 0.0, 2.0))
            qual_sc = float(np.clip(np.nan_to_num(roe, nan=0.12) * 7.0, 0.0, 2.0))
            debt_sc = 0.0
            p_health_f = float(np.clip((fcf_sc + qual_sc + share_nudge) / 4.15 * 25.0, 0.0, 25.0))
        else:
            fcf_sc = float(np.clip(np.nan_to_num(fcf_y, nan=0.0) * 18.0, -1.5, 1.8))
            qual_sc = float(np.clip(np.nan_to_num(op_m_eff, nan=0.0), 0.0, 0.42) * 2.15 + np.clip(np.nan_to_num(fcf_m, nan=0.0), 0.0, 0.35) * 1.60)
            debt_sc = float(np.clip((1.5 - net_debt_eb) * 0.35, -0.8, 0.50)) if (not lev_exempt and np.isfinite(net_debt_eb)) else 0.0
            if np.isfinite(fcf_to_ni):
                conv_nudge = 0.30 if fcf_to_ni >= 0.90 else (0.0 if fcf_to_ni >= 0.65 else -0.45)
                conv_denom = 0.30
            else:
                conv_nudge = 0.0
                conv_denom = 0.0
            if np.isfinite(roic_v):
                roic_eff = (0.50 * roic_v + 0.50 * roic_med) if np.isfinite(roic_med) else roic_v
                roic_sc = float(np.clip(roic_eff * 3.2, -0.3, 1.05))
                raw_h = max(0.0, fcf_sc) + qual_sc + roic_sc + mgn_nudge + share_nudge + conv_nudge + max(-0.4, debt_sc)
                p_health_f = float(np.clip(raw_h / (5.0 + conv_denom) * 25.0, 0.0, 25.0))
            else:
                raw_h = max(0.0, fcf_sc) + qual_sc + mgn_nudge + share_nudge + conv_nudge + max(-0.4, debt_sc)
                p_health_f = float(np.clip(raw_h / (4.2 + conv_denom) * 25.0, 0.0, 25.0))

        # Pillar D: Forward Consensus & Revision Momentum (0-15) — strictly orthogonal to Pillar A!
        # 1. Revision Trend (0-9 pts, neutral fallback 4.5)
        rt_parts = []
        if np.isfinite(rev_pct_90d_y1):
            rt_parts.append((0.50, rev_pct_90d_y1))
        if np.isfinite(rev_pct_30d_y1):
            rt_parts.append((0.30, rev_pct_30d_y1))
        if np.isfinite(rev_pct_90d_y0):
            rt_parts.append((0.20, rev_pct_90d_y0))
        if rt_parts:
            rev_trend_blend = sum(w * v_rt for w, v_rt in rt_parts) / sum(w for w, _ in rt_parts)
            rev_trend_pts = float(np.clip((rev_trend_blend + 0.10) / 0.20 * 9.0, 0.0, 9.0))
        elif np.isfinite(rev_up) and np.isfinite(rev_dn) and (rev_up + rev_dn) >= 3.0:
            rev_trend_blend = np.nan
            breadth_r = (rev_up - rev_dn) / (rev_up + rev_dn)
            rev_trend_pts = float(np.clip((breadth_r + 1.0) / 2.0 * 9.0, 0.0, 9.0))
        else:
            rev_trend_blend = np.nan
            rev_trend_pts = 4.5

        # 2. Forward Margin Delta (0-3 pts: >=+3% -> 3.0, >=0% -> 1.5, <0% -> 0.0, neutral 1.5)
        if np.isfinite(fwd_mgn_d_y1):
            fwd_mgn_pts = 3.0 if fwd_mgn_d_y1 >= 0.03 else (1.5 if fwd_mgn_d_y1 >= 0.0 else 0.0)
        else:
            fwd_mgn_pts = 1.5

        # 3. 4Q Beat Consistency (0-3 pts: >=75% on >=3q -> 3.0, >=50% on >=2q -> 1.5, neutral 1.5)
        beat_rate = (beat_4q / beat_n) if (np.isfinite(beat_4q) and np.isfinite(beat_n) and beat_n > 0) else np.nan
        if np.isfinite(beat_n) and beat_n >= 3.0 and np.isfinite(beat_rate) and beat_rate >= 0.75:
            beat_pts = 3.0
        elif np.isfinite(beat_n) and beat_n >= 2.0 and np.isfinite(beat_rate) and beat_rate >= 0.50:
            beat_pts = 1.5
        elif not np.isfinite(beat_n) or beat_n < 2.0:
            beat_pts = 1.5
        else:
            beat_pts = 0.0

        p_forward_f = float(np.clip(rev_trend_pts + fwd_mgn_pts + beat_pts, 0.0, 15.0))

        p_growth = int(round(p_growth_f))
        p_val = int(round(p_val_f))
        p_health = int(round(p_health_f))
        p_forward = int(round(p_forward_f))
        trap_deduct = (25 if cyclical_trap else 0) + (18 if value_trap else 0)
        total_score = float(p_growth_f + p_val_f + p_health_f + p_forward_f - trap_deduct)
        raw_int_score = p_growth + p_val + p_health + p_forward - trap_deduct
        uncapped_score = int(np.clip(raw_int_score, 1, 99))
        score_100 = uncapped_score
        score_cap_reason: str | None = None
        # Prevent thin-margin / weak-health non-qualified leakage (e.g. DY/HPE)
        if not is_fin:
            thin_mgn = bool(np.isfinite(op_m_eff) and op_m_eff < 0.12 and (not np.isfinite(fcf_m) or fcf_m < 0.08))
            weak_health = bool(p_health < 6)
            if (thin_mgn or weak_health) and score_100 > 60:
                score_100 = 60
                if thin_mgn and weak_health:
                    score_cap_reason = f"Low quality cap <=60 (OpMgn {op_m_eff*100:.1f}%, Health {p_health}/25)"
                elif thin_mgn:
                    score_cap_reason = f"Thin margin cap <=60 (OpMgn {op_m_eff*100:.1f}% < 12%, FCF Mgn < 8%)"
                else:
                    score_cap_reason = f"Weak health cap <=60 (Health {p_health}/25 < 6)"
        cap_deduct = int(raw_int_score - score_100) if score_100 < uncapped_score else 0
        score_parts = {
            "growth": p_growth,
            "valuation": p_val,
            "health": p_health,
            "forward": p_forward,
            "penalty": trap_deduct,
            "cap_deduct": cap_deduct,
        }

        def _r(val, mult=1.0):
            return round(float(val) * mult, 2) if (val is not None and np.isfinite(val)) else None

        stocks_payload.append({
            "ticker": ticker,
            "short_name": short_name,
            "sector": sec,
            "industry": ind,
            "is_fin": is_fin,
            "price": round(px, 2),
            "high_52w": _r(h252),
            "off_52wh": _r(dd, 100),
            "fwd_pe": _r(fwd_pe),
            "trail_pe": _r(trail_pe),
            "peer_pe": _r(peer_pe),
            "peer_group": peer_group,
            "peer_level": peer_level,
            "peer_n": int(peer_n),
            "vs_peers_pe": _r(vs_peers_pe, 100),
            "ev_ebitda": _r(ev_eb),
            "pb_ratio": _r(pb_ratio),
            "roe": _r(roe, 100),
            "fcf_yield": _r(fcf_y, 100),
            "net_debt_ebitda": _r(net_debt_eb),
            "fwd_eps_growth": _r(fwd_eps_g, 100),
            "rev_gr": _r(best_rg, 100),
            "op_mgn": _r(op_m_eff, 100),
            "fcf_mgn": _r(fcf_m, 100),
            "med_3y_price": round(m3y, 2) if np.isfinite(m3y) else round(px, 2),
            "vs_3y_price": _r(vs_3y_price, 100),
            "vs_self_pe": _r(vs_self_pe, 100),
            "vs_self_ps": _r(vs_self_ps, 100),
            "vs_self_pfcf": _r(vs_self_pfcf, 100),
            "vs_self_val": _r(vs_self_val, 100),
            "p_fcf": _r(pfcf_cur),
            "roic": _r(roic_v, 100),
            "roic_4y_med": _r(roic_med, 100),
            "roic_trend": _r(roic_tr, 100),
            "op_mgn_trend": _r(op_mgn_tr, 100),
            "gross_mgn_trend": _r(gross_mgn_tr, 100),
            "share_cagr_3y": _r(share_cagr, 100),
            "sh_qoq": _r(sh_new["sh_qoq"], 100),
            "sh_yoy": _r(sh_new["sh_yoy"], 100),
            "sh_fytd": _r(sh_new["sh_fytd"], 100),
            "sh_fytd_q": int(sh_new["sh_fytd_q"]) if np.isfinite(sh_new["sh_fytd_q"]) else None,
            "sh_last_fy": _r(sh_new["sh_last_fy"], 100),
            "sh_last_fy_label": sh_last_fy_label,
            "sh_asof": sh_asof,
            "eps_rev_up_30d": int(round(rev_up)) if np.isfinite(rev_up) else None,
            "eps_rev_down_30d": int(round(rev_dn)) if np.isfinite(rev_dn) else None,
            "eps_beat_4q": int(round(beat_4q)) if np.isfinite(beat_4q) else None,
            "eps_beat_n": int(round(beat_n)) if np.isfinite(beat_n) else None,
            "rev_trend_30d_y0": _r(rev_pct_30d_y0, 100),
            "rev_trend_90d_y0": _r(rev_pct_90d_y0, 100),
            "rev_trend_30d_y1": _r(rev_pct_30d_y1, 100),
            "rev_trend_90d_y1": _r(rev_pct_90d_y1, 100),
            "rev_trend_blend": _r(rev_trend_blend, 100),
            "fwd_rev_g_y0": _r(fwd_rev_y0, 100),
            "fwd_rev_g_y1": _r(fwd_rev_y1, 100),
            "fwd_eps_g_y0": _r(fwd_eps_y0, 100),
            "fwd_eps_g_y1": _r(fwd_eps_y1, 100),
            "fwd_margin_delta_y1": _r(fwd_mgn_d_y1, 100),
            "fcf_to_ni": _r(fcf_to_ni),
            "balance_sheet": balance_sheet,
            "dilution_warning": dilution_warning,
            "hist_pe_low": _r(hist_pe_low),
            "hist_pe_med": _r(hist_pe_med),
            "hist_pe_high": _r(hist_pe_high),
            "pe_pctile": _r(pe_pctile),
            "rsi14": _r(r14),
            "sma200": _r(s200),
            "supp_6m": _r(l126),
            "dist_supp": _r(dist_supp, 100),
            "mcap_b": _r(mcap_b),
            "zone": tech_zone,
            "cyclical_trap": cyclical_trap,
            "cyc_reason": "; ".join(cyc_reasons),
            "value_trap": value_trap,
            "val_reason": "; ".join(val_reasons),
            "capex_cycle": capex_cycle,
            "score": score_100,
            "score_cap_reason": score_cap_reason,
            "raw_score": round(float(total_score), 2),
            "score_parts": score_parts,
            "val_bands": val_bands,
            "qualified_setup": qualified_setup,
            "setup_note": setup_note,
        })

    stocks_payload.sort(key=lambda x: x["score"], reverse=True)

    qualified_stocks = [s for s in stocks_payload if s["qualified_setup"]]
    clean_count = sum(1 for s in qualified_stocks if not s["cyclical_trap"] and not s["value_trap"])
    cyc_count = sum(1 for s in qualified_stocks if s["cyclical_trap"])
    val_count = sum(1 for s in qualified_stocks if s["value_trap"])

    payload = {
        "macro": macro,
        "universe": {
            "total_scanned": len(all_tickers),
            "total_scored": len(stocks_payload),
            "peer_groups": len(industry_med_pe) + len(sector_med_pe),
            "passed_gate": len(qualified_stocks),
            "clean_count": clean_count,
            "cyc_count": cyc_count,
            "val_count": val_count,
            "funnel": {
                "scanned": len(all_tickers),
                "eligible": n_eligible,
                "pullback": n_pullback,
                "profitable_growth": n_prof_growth,
                "passed_val_cap": len(qualified_stocks),
                "clean_compounders": clean_count,
                "traps_filtered": len(qualified_stocks) - clean_count,
            },
        },
        "stocks": stocks_payload,
    }

    def _sanitize(obj):
        if isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    json_path = os.path.join(RESULTS_DIR, "screener_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize(payload), f, allow_nan=False)

    # Crisp terminal printout
    secular = [s for s in qualified_stocks if not s["cyclical_trap"] and not s["value_trap"]][:15]
    cyc_list = [s["ticker"] for s in qualified_stocks if s["cyclical_trap"]][:10]
    val_list = [s["ticker"] for s in qualified_stocks if s["value_trap"] and not s["cyclical_trap"]][:10]

    print(f"\n=== SMART MONEY SCREENER | {macro['as_of']} | MACRO: {macro['regime']} ===")
    print(f"SPY: ${macro['spy_px']} ({macro['spy_vs200']:+.1f}% vs 200d) | QQQ: ${macro['qqq_px']} ({macro['qqq_vs200']:+.1f}% vs 200d) | Breadth >200d: {macro['breadth_200']:.1f}% | 3M T-Bill: {macro['tbill']:.2f}%")
    print(f"Scanned {len(all_tickers)} stocks ({len(stocks_payload)} scored) -> {len(qualified_stocks)} discounted quality -> {clean_count} clean secular compounders\n")
    t_rows = [{
        "Ticker": s["ticker"], "Price": f"${s['price']:.2f}", "Off52w": f"{s['off_52wh']:.0f}%",
        "FwdPE": f"{s['fwd_pe']:.1f}x" if s["fwd_pe"] else "-",
        "vsPeers": f"{s['vs_peers_pe']:+.0f}%" if s["vs_peers_pe"] is not None else "-",
        "vsSelf4Y": f"{s['vs_self_val']:+.0f}%" if s["vs_self_val"] is not None else "-",
        "PE%ile": f"{s['pe_pctile']:.0f}%" if s["pe_pctile"] is not None else "-",
        "FCFYld": f"{s['fcf_yield']:.1f}%" if s["fcf_yield"] is not None else "-",
        "Debt/EB": "Fin" if s["is_fin"] else (f"{s['net_debt_ebitda']:.1f}x" if s["net_debt_ebitda"] is not None else "-"),
        "RevGr": f"{s['rev_gr']:+.0f}%", "Zone": s["zone"], "Score": f"{s['score']:.1f}",
    } for s in secular]
    pd.set_option("display.max_columns", 16)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(t_rows).to_string(index=False))
    print(f"\nCyclical traps hidden by default: {', '.join(cyc_list)}")
    print(f"Balance-sheet / value traps hidden by default: {', '.join(val_list)}")
    print(f"Screener JSON saved to: {json_path}")

    if start_server and "--no-server" not in sys.argv:
        from web_app import serve_app
        serve_app(port=8765, open_browser=(open_browser and "--no-browser" not in sys.argv))
    return payload


if __name__ == "__main__":
    run_screener(open_browser=True, start_server=True)
