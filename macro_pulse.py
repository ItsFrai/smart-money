r"""
Macro Pulse & Monthly Bear Signal Engine.

Provides:
  - Strictly causal Monthly Bear Market Signal (CLEAR / WARNING / BEAR) computed ONLY on
    completed month-end bars (resample("ME")), excluding the unclosed current month from
    confirmed signals and providing an intra-month daily preview note.
  - Full 10-section Market Pulse payload (`build_market_pulse`) covering:
      as_of, vix, climate, temperature, bear_signal, sentiment, breadth,
      sectors, index_zones, cross_assets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from dca_engine import SECTOR_ETF_MAP, _dd52_or, closing_high_drawdown_pct, compute_candle_zones, resample_ohlcv

BEAR_INDEX_ORDER = ["^GSPC", "^NDX", "^RUT", "^DJI"]
BEAR_INDEX_PROXY = {
    "^GSPC": "SPY",
    "^NDX": "QQQ",
    "^RUT": "IWM",
    "^DJI": "DIA",
}
PROXY_TO_BEAR_INDEX = {v: k for k, v in BEAR_INDEX_PROXY.items()}
BEAR_INDEX_NAMES = {
    "^GSPC": "S&P 500",
    "^NDX": "Nasdaq-100",
    "^RUT": "Russell 2000",
    "^DJI": "Dow 30",
}

CROSS_ASSET_META = [
    ("^TNX", "10Y Treasury Yield", "%", True),
    ("^IRX", "3M T-Bill Yield", "%", True),
    ("DX-Y.NYB", "US Dollar Index", "idx", False),
    ("GLD", "Gold (GLD)", "$", False),
    ("CL=F", "WTI Crude Oil", "$", False),
    ("BTC-USD", "Bitcoin", "$", False),
]

DUP_TICKERS = {"GOOG", "FOX", "NWS"}


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy/pandas scalars into strict JSON-safe Python values."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def _extract_close_series(df: pd.DataFrame | None) -> pd.Series:
    """Extract sorted, tz-naive, deduplicated daily Close series from an OHLCV DataFrame."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.Series(dtype=float)
    col = "Close" if "Close" in df.columns else ("close" if "close" in df.columns else None)
    if col is None:
        return pd.Series(dtype=float)
    s = df[col].dropna().astype(float)
    if s.empty:
        return s
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s = pd.Series(s.values, index=idx.normalize())
    return s[~s.index.duplicated(keep="last")].sort_index()


def _extract_ohlcv_df(df: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize an OHLCV DataFrame to lowercase open/high/low/close/volume with clean DatetimeIndex."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    col_map = {c.lower(): c for c in df.columns}
    if "close" not in col_map:
        return pd.DataFrame()
    c = df[col_map["close"]].astype(float)
    out = pd.DataFrame({
        "open": df[col_map["open"]].astype(float) if "open" in col_map else c,
        "high": df[col_map["high"]].astype(float) if "high" in col_map else c,
        "low": df[col_map["low"]].astype(float) if "low" in col_map else c,
        "close": c,
        "volume": df[col_map["volume"]].astype(float) if "volume" in col_map else 0.0,
    }).dropna(subset=["close"])
    if out.empty:
        return out
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    return out[~out.index.duplicated(keep="last")].sort_index()


def resample_completed_monthly(
    daily_df: pd.DataFrame | None,
    reference_today: pd.Timestamp | None = None,
) -> tuple[pd.Series, pd.Timestamp | None, float | None]:
    """
    Resample daily Close bars strictly via `resample("ME")`, excluding any unclosed
    current month from the confirmed monthly close series.

    Returns:
        (completed_monthly_close, latest_daily_dt, latest_daily_close)
    """
    c = _extract_close_series(daily_df)
    if c.empty:
        return pd.Series(dtype=float), None, None

    latest_dt = pd.Timestamp(c.index[-1])
    latest_close = float(c.iloc[-1])
    monthly = c.resample("ME").last().dropna()
    if monthly.empty:
        return monthly, latest_dt, latest_close

    m_end = pd.Timestamp(monthly.index[-1])
    # Last weekday (Mon-Fri) of latest_dt's calendar month
    last_bday = m_end if m_end.weekday() < 5 else (m_end - pd.Timedelta(days=m_end.weekday() - 4))
    today_norm = (reference_today if reference_today is not None else pd.Timestamp.today()).normalize()

    # Month is closed once daily data reaches the final US trading weekday of that month
    # (e.g., Friday Oct 30 when Oct 31 is Saturday), or once wall-clock has moved past month-end
    # with data within 2 days of last_bday (e.g., month-end market holiday).
    is_closed = (latest_dt >= last_bday) or (
        today_norm > m_end and (last_bday - latest_dt).days <= 2
    )
    if not is_closed:
        monthly = monthly[monthly.index < m_end]

    return monthly, latest_dt, latest_close


def compute_monthly_bear_states(monthly_close: pd.Series) -> pd.DataFrame:
    """
    Strictly causal Monthly Bear Market Signal on completed month-end closes
    with a 1.0% downside deadband around the 10-month SMA (prevents knife-edge flips):
      - Below trend: Monthly close < 10-month SMA * 0.99 (increments consec_below)
      - Exit to CLEAR: Monthly close >= 10-month SMA * 1.00 (resets consec_below & in_bear)
      - Deadband [0.99 * SMA10, 1.00 * SMA10): holds prior state without triggering new flip
      - WARNING: at least 1 close below 0.99 * 10M SMA since the last close at/above the SMA
                 (drawdown plays no part in WARNING)
      - BEAR:    2+ completed monthly closes < 0.99 * 10M SMA since the last close at/above the
                 SMA (deadband months neither add to nor reset the count, so the closes need not
                 be back-to-back) AND trailing 12-month drawdown <= -10%. Remains BEAR until a
                 completed monthly close >= 10-month SMA.
    """
    if monthly_close is None or monthly_close.empty:
        return pd.DataFrame(columns=["close", "sma10", "hi12", "dd12", "state"])

    m = monthly_close.astype(float).sort_index()
    sma10 = m.rolling(10, min_periods=10).mean()
    hi12 = m.rolling(12, min_periods=10).max()
    dd12 = m / hi12 - 1.0

    states = []
    consec_below = 0
    in_bear = False

    for i in range(len(m)):
        s10 = sma10.iat[i]
        d12 = dd12.iat[i]
        if not np.isfinite(s10) or not np.isfinite(d12):
            states.append("CLEAR")
            continue

        px = m.iat[i]
        if px < s10 * 0.99:
            consec_below += 1
        elif px >= s10:
            consec_below = 0
            in_bear = False

        if in_bear or (consec_below >= 2 and d12 <= -0.10):
            in_bear = True
            states.append("BEAR")
        elif consec_below >= 1:
            states.append("WARNING")
        else:
            states.append("CLEAR")

    return pd.DataFrame(
        {
            "close": m.values,
            "sma10": sma10.values,
            "hi12": hi12.values,
            "dd12": dd12.values,
            "state": states,
        },
        index=m.index,
    )


def _eval_bear_signal(bear_indices: dict | None) -> dict:
    """Compute confirmed completed-month bear signal + unclosed intra-month preview."""
    result: dict[str, Any] = {
        "status": "CLEAR",
        "as_of_month": None,
        "preview_note": "Bear indices unavailable",
    }

    if not bear_indices or not isinstance(bear_indices, dict):
        for sym in BEAR_INDEX_ORDER:
            proxy = BEAR_INDEX_PROXY[sym]
            result[proxy] = {
                "symbol": sym,
                "proxy": proxy,
                "name": BEAR_INDEX_NAMES[sym],
                "state": None,
                "months_in_state": 0,
                "since": None,
                "last_completed_month": None,
                "close": None,
                "sma_10m": None,
                "vs_sma10_pct": None,
                "dd_12m_pct": None,
                "preview_state": None,
                "preview_date": None,
                "preview_close": None,
                "preview_note": "Unavailable",
            }
        return result

    proxy_states: dict[str, str] = {}
    preview_bits: list[str] = []
    latest_completed_dates: list[pd.Timestamp] = []
    latest_preview_dates: list[str] = []

    for sym in BEAR_INDEX_ORDER:
        proxy = BEAR_INDEX_PROXY[sym]
        name = BEAR_INDEX_NAMES[sym]
        raw_df = bear_indices.get(sym)
        completed_m, latest_dt, latest_close = resample_completed_monthly(raw_df)

        if completed_m.empty or len(completed_m) < 12:
            result[proxy] = {
                "symbol": sym,
                "proxy": proxy,
                "name": name,
                "state": None,
                "months_in_state": 0,
                "since": None,
                "last_completed_month": None,
                "close": None,
                "sma_10m": None,
                "vs_sma10_pct": None,
                "dd_12m_pct": None,
                "preview_state": None,
                "preview_date": latest_dt.strftime("%Y-%m-%d") if latest_dt is not None else None,
                "preview_close": round(latest_close, 2) if latest_close is not None else None,
                "preview_note": "Insufficient monthly history",
            }
            continue

        st_df = compute_monthly_bear_states(completed_m)
        cur_state = str(st_df["state"].iloc[-1])
        proxy_states[proxy] = cur_state

        last_m_dt = pd.Timestamp(st_df.index[-1])
        latest_completed_dates.append(last_m_dt)

        since_idx = len(st_df) - 1
        while since_idx > 0 and st_df["state"].iloc[since_idx - 1] == cur_state:
            since_idx -= 1
        months_in_state = len(st_df) - since_idx
        since_dt = pd.Timestamp(st_df.index[since_idx]).strftime("%Y-%m-%d")

        last_c = float(st_df["close"].iloc[-1])
        last_s10 = float(st_df["sma10"].iloc[-1])
        last_dd12 = float(st_df["dd12"].iloc[-1])
        vs_s10 = (last_c / last_s10 - 1.0) * 100.0 if np.isfinite(last_s10) and last_s10 > 0 else 0.0

        # Intra-month daily preview (strictly excluded from confirmed state)
        p_state = cur_state
        p_note = f"No unclosed intra-month bar after {last_m_dt.strftime('%Y-%m-%d')}"
        p_date_str = latest_dt.strftime("%Y-%m-%d") if latest_dt is not None else None

        if latest_dt is not None and latest_close is not None and latest_dt > last_m_dt:
            latest_preview_dates.append(p_date_str)
            tentative_end = latest_dt + pd.offsets.MonthEnd(0)
            tentative_m = pd.concat([
                completed_m,
                pd.Series([latest_close], index=pd.DatetimeIndex([tentative_end])),
            ])
            tentative_st = compute_monthly_bear_states(tentative_m)
            p_state = str(tentative_st["state"].iloc[-1])
            p_s10 = float(tentative_st["sma10"].iloc[-1])
            p_dd12 = float(tentative_st["dd12"].iloc[-1])
            p_vs = (latest_close / p_s10 - 1.0) * 100.0 if np.isfinite(p_s10) and p_s10 > 0 else 0.0
            month_lbl = latest_dt.strftime("%b")
            p_note = (
                f"{p_date_str} intra-month close {latest_close:,.2f} "
                f"({p_vs:+.1f}% vs 10M SMA {p_s10:,.2f}, {p_dd12 * 100.0:+.1f}% 12M DD) "
                f"tracking {p_state} if {month_lbl} closes here; unclosed month excluded from confirmed signal"
            )
            preview_bits.append(f"{proxy} {p_state} ({p_vs:+.1f}% vs 10M)")

        result[proxy] = {
            "symbol": sym,
            "proxy": proxy,
            "name": name,
            "state": cur_state,
            "months_in_state": int(months_in_state),
            "since": since_dt,
            "last_completed_month": last_m_dt.strftime("%Y-%m-%d"),
            "close": round(last_c, 2),
            "sma_10m": round(last_s10, 2) if np.isfinite(last_s10) else None,
            "vs_sma10_pct": round(vs_s10, 2),
            "dd_12m_pct": round(last_dd12 * 100.0, 2) if np.isfinite(last_dd12) else None,
            "preview_state": p_state,
            "preview_date": p_date_str,
            "preview_close": round(latest_close, 2) if latest_close is not None else None,
            "preview_note": p_note,
        }

    # Keep IWM (^RUT) in payload as informational only so small-cap whipsaws cannot trigger aggregate BEAR/WARNING
    spy_st = proxy_states.get("SPY")
    qqq_st = proxy_states.get("QQQ")
    dia_st = proxy_states.get("DIA")

    if spy_st == "BEAR" or (qqq_st == "BEAR" and dia_st == "BEAR"):
        agg = "BEAR"
    elif (
        spy_st == "WARNING"
        or qqq_st == "BEAR"
        or dia_st == "BEAR"
        or (qqq_st == "WARNING" and dia_st == "WARNING")
    ):
        agg = "WARNING"
    else:
        agg = "CLEAR"

    result["status"] = agg
    result["as_of_month"] = max(latest_completed_dates).strftime("%Y-%m-%d") if latest_completed_dates else None
    if preview_bits:
        p_dt_lbl = max(latest_preview_dates) if latest_preview_dates else "latest"
        result["preview_note"] = (
            f"Intra-month ({p_dt_lbl}, unclosed — excluded from confirmed signals): "
            + " · ".join(preview_bits)
        )
    else:
        result["preview_note"] = "Confirmed through latest completed month-end."

    return result


def _eval_vix_and_climate(
    vix_s: pd.Series | None,
    benchmarks: dict | None,
    s_close: pd.DataFrame | None,
) -> tuple[dict, dict, pd.Series]:
    """Compute VIX metrics (level, 1Y percentile, band) and daily Market Climate (Calm/Chop/Storm)."""
    b_c = benchmarks.get("close", pd.DataFrame()) if isinstance(benchmarks, dict) else pd.DataFrame()
    spy = pd.Series(dtype=float)
    if isinstance(b_c, pd.DataFrame) and "SPY" in b_c.columns:
        spy = b_c["SPY"].dropna().astype(float)
    elif s_close is not None and not s_close.empty:
        spy = s_close.mean(axis=1).dropna().astype(float)

    vix_raw = pd.Series(dtype=float)
    if vix_s is not None and not vix_s.empty:
        vix_raw = vix_s.dropna().astype(float)
    elif isinstance(b_c, pd.DataFrame) and "^VIX" in b_c.columns:
        vix_raw = b_c["^VIX"].dropna().astype(float)

    if not vix_raw.empty:
        idx = pd.to_datetime(vix_raw.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        vix_raw = pd.Series(vix_raw.values, index=idx.normalize())
        vix_raw = vix_raw[~vix_raw.index.duplicated(keep="last")].sort_index()
        cur_vix = float(vix_raw.iloc[-1])
        vix_1y = vix_raw.tail(252)
        pct_1y = round(float((vix_1y <= cur_vix).mean() * 100.0), 1)
        if cur_vix < 15.0:
            band = "Calm"
        elif cur_vix < 20.0:
            band = "Normal"
        elif cur_vix < 28.0:
            band = "Elevated"
        else:
            band = "High"
        vix_obj = {"level": round(cur_vix, 1), "pct_1y": pct_1y, "band": band}
    else:
        # VIX download failed: say so instead of implying a calm market. cur_vix keeps the
        # neutral 18.0 so the climate math still runs; quality_gate.py blocks the deploy.
        cur_vix = 18.0
        vix_obj = {"level": None, "pct_1y": None, "band": "Unavailable"}

    # Daily climate series on SPY index
    if spy.empty:
        climate_obj = {
            "state": "Chop",
            "since": None,
            "days_in_state": 0,
            "investors_note": "Benchmark data unavailable; stay disciplined with staged DCA entries.",
            "traders_note": "Benchmark data unavailable; wait for confirmation before sizing up.",
        }
        return vix_obj, climate_obj, vix_raw

    idx_s = pd.to_datetime(spy.index)
    if idx_s.tz is not None:
        idx_s = idx_s.tz_localize(None)
    spy = pd.Series(spy.values, index=idx_s.normalize())
    spy = spy[~spy.index.duplicated(keep="last")].sort_index()

    vix_aligned = vix_raw.reindex(spy.index).ffill().fillna(18.0) if not vix_raw.empty else pd.Series(18.0, index=spy.index)
    spy_sma50 = spy.rolling(50, min_periods=20).mean()
    spy_hi252 = spy.rolling(252, min_periods=60).max()
    spy_dd = spy / spy_hi252 - 1.0
    rvol_20 = spy.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)

    c_states = []
    for i in range(len(spy)):
        v = float(vix_aligned.iat[i]) if np.isfinite(vix_aligned.iat[i]) else 18.0
        px = float(spy.iat[i])
        ma50 = float(spy_sma50.iat[i]) if np.isfinite(spy_sma50.iat[i]) else px
        dd = float(spy_dd.iat[i]) if np.isfinite(spy_dd.iat[i]) else 0.0
        rv = float(rvol_20.iat[i]) if np.isfinite(rvol_20.iat[i]) else 0.14

        if v >= 26.0 or (v >= 22.0 and px < ma50 and rv >= 0.22) or dd <= -0.12:
            c_states.append("Storm")
        elif v < 17.0 and px >= ma50 and rv < 0.15:
            c_states.append("Calm")
        else:
            c_states.append("Chop")

    cur_cl = c_states[-1]
    since_i = len(c_states) - 1
    while since_i > 0 and c_states[since_i - 1] == cur_cl:
        since_i -= 1
    since_dt = pd.Timestamp(spy.index[since_i])
    last_dt = pd.Timestamp(spy.index[-1])
    days_in_state = int((last_dt - since_dt).days)

    vix_txt = f"VIX {vix_obj['level']}" if vix_obj["level"] is not None else "VIX N/A"
    if cur_cl == "Calm":
        inv_note = f"Low volatility ({vix_txt}) above trend; stick to routine 1X DCA and avoid chasing extended leaders."
        trd_note = f"Trend-friendly tape ({vix_txt}); breakouts and momentum pullbacks to rising averages hold reliably."
    elif cur_cl == "Storm":
        inv_note = f"Elevated stress ({vix_txt}); deploy 2X-4X DCA only into high-conviction quality with confirmed exhaustion."
        trd_note = f"High realized volatility ({vix_txt}); reduce gross exposure, widen stops, and respect gap risk."
    else:
        inv_note = f"Range-bound or transitional tape ({vix_txt}); accumulate selectively in 2X-3X DCA zones with strong fundamentals."
        trd_note = f"Two-way chop ({vix_txt}); fade extremes, take quicker partials, and avoid mid-range entries."

    climate_obj = {
        "state": cur_cl,
        "since": since_dt.strftime("%b %d, %Y"),
        "days_in_state": days_in_state,
        "investors_note": inv_note,
        "traders_note": trd_note,
    }
    return vix_obj, climate_obj, vix_raw


def _normalize_ts_index(idx: pd.Index) -> pd.DatetimeIndex:
    dt = pd.to_datetime(idx)
    if dt.tz is not None:
        dt = dt.tz_localize(None)
    return dt.normalize()


def _year_percentile(ser: pd.Series, i: int, window: int = 252) -> int | None:
    """Display only: share of the past year's days (up to and including day i) at or below today's value, 0-100."""
    try:
        w = ser.iloc[max(0, i - window + 1): i + 1].dropna().astype(float)
    except Exception:
        return None
    if len(w) < 60:
        return None
    return int(round(float((w <= w.iloc[-1]).mean() * 100.0)))


def _eval_sentiment_and_breadth(
    s_close: pd.DataFrame | None,
    benchmarks: dict | None,
    vix_raw: pd.Series,
    as_of_ts: pd.Timestamp | None = None,
) -> tuple[dict, dict, pd.Series]:
    """
    Compute 5-factor Sentiment (now, prev, week_ago, month_ago, year_ago) and Equity Breadth.
    Each component is evaluated on its own latest available date up to `as_of_ts`:
      - VIX & benchmark momentum use `vix_raw` and `benchmarks` at `as_of_ts`
      - Equity breadth uses the latest `s_close` date, recording `breadth_date` if `s_close` lags `as_of_ts`
    Guarantees `sentiment.now.vix == vix.level` and `sentiment.now.date == as_of`.
    """
    b_c = benchmarks.get("close", pd.DataFrame()) if isinstance(benchmarks, dict) else pd.DataFrame()
    has_eq_df = s_close is not None and not s_close.empty

    if not has_eq_df and (not isinstance(b_c, pd.DataFrame) or b_c.empty):
        as_of_str = as_of_ts.strftime("%Y-%m-%d") if as_of_ts is not None else None
        v_fallback = round(float(vix_raw.iloc[-1]), 1) if (vix_raw is not None and not vix_raw.empty) else 18.0
        empty_pt = {"score": 50, "label": "Neutral", "date": as_of_str, "vix": v_fallback}
        sent = {
            "now": {**empty_pt, "components": []},
            "prev": empty_pt,
            "week_ago": empty_pt,
            "month_ago": empty_pt,
            "year_ago": empty_pt,
        }
        breadth = {"above_200d_pct": None, "above_50d_pct": None, "total_equities": 0, "breadth_date": None}
        return sent, breadth, pd.Series(dtype=float)

    def _clean_ser(ser: pd.Series) -> pd.Series:
        s = ser.dropna().astype(float)
        if s.empty:
            return s
        s = pd.Series(s.values, index=_normalize_ts_index(s.index))
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if as_of_ts is not None:
            s = s[s.index <= as_of_ts]
        return s

    # Native equity close matrix & breadth components
    eq_last_date: str | None = None
    breadth50_nat = pd.Series(dtype=float)
    breadth200_nat = pd.Series(dtype=float)
    pct_near_hi_nat = pd.Series(dtype=float)
    pct_bear_nat = pd.Series(dtype=float)
    last_eq_valid = 0
    eq_mean_nat = pd.Series(dtype=float)

    if has_eq_df:
        eq_cols = [c for c in s_close.columns if c not in DUP_TICKERS and not str(c).endswith("-USD")]
        eq_close = s_close[eq_cols].copy() if eq_cols else s_close.copy()
        eq_close.index = _normalize_ts_index(eq_close.index)
        eq_close = eq_close[~eq_close.index.duplicated(keep="last")].sort_index()
        if as_of_ts is not None:
            eq_close = eq_close[eq_close.index <= as_of_ts]
        if not eq_close.empty:
            eq_last_date = pd.Timestamp(eq_close.index[-1]).strftime("%Y-%m-%d")
            last_eq_valid = int(eq_close.iloc[-1].notna().sum())
            eq_mean_nat = eq_close.mean(axis=1).dropna()

            # Denominator = stocks that have both a close and a moving average that day. Stocks
            # without enough history (new listings) are left out instead of counting as "below".
            sma50_all = eq_close.rolling(50, min_periods=35).mean()
            valid50 = (eq_close.notna() & sma50_all.notna()).sum(axis=1).replace(0, np.nan)
            breadth50_nat = (eq_close > sma50_all).sum(axis=1) / valid50

            sma200_all = eq_close.rolling(200, min_periods=120).mean()
            valid200 = (eq_close.notna() & sma200_all.notna()).sum(axis=1).replace(0, np.nan)
            breadth200_nat = (eq_close > sma200_all).sum(axis=1) / valid200

            hi252_all = eq_close.rolling(252, min_periods=120).max()
            dd252_all = eq_close / hi252_all - 1.0
            valid_dd = dd252_all.notna().sum(axis=1).replace(0, np.nan)
            pct_near_hi_nat = (dd252_all >= -0.08).sum(axis=1) / valid_dd
            pct_bear_nat = (dd252_all <= -0.20).sum(axis=1) / valid_dd

    # Native benchmark & VIX components up to as_of_ts
    spy_nat = _clean_ser(b_c["SPY"]) if (isinstance(b_c, pd.DataFrame) and "SPY" in b_c.columns) else eq_mean_nat
    qqq_nat = _clean_ser(b_c["QQQ"]) if (isinstance(b_c, pd.DataFrame) and "QQQ" in b_c.columns) else spy_nat
    shy_nat = _clean_ser(b_c["SHY"]) if (isinstance(b_c, pd.DataFrame) and "SHY" in b_c.columns) else pd.Series(dtype=float)
    vix_nat = _clean_ser(vix_raw) if (vix_raw is not None and not vix_raw.empty) else pd.Series(dtype=float)

    # Build clean trading-day evaluation calendar ending at as_of_ts
    idx_parts: list[pd.DatetimeIndex] = []
    for ser in (spy_nat, vix_nat, breadth50_nat):
        if not ser.empty:
            idx_parts.append(ser.index)
    eval_idx = idx_parts[0]
    for extra in idx_parts[1:]:
        eval_idx = eval_idx.union(extra)
    eval_idx = eval_idx[eval_idx.dayofweek < 5]
    if as_of_ts is not None:
        eval_idx = eval_idx[eval_idx <= as_of_ts]
        if len(eval_idx) == 0 or eval_idx[-1] < as_of_ts:
            eval_idx = eval_idx.union(pd.DatetimeIndex([as_of_ts]))
    eval_idx = eval_idx.sort_values().unique()

    # Compute rolling stats on native series, then align to eval_idx
    spy_50_nat = spy_nat.rolling(50, min_periods=30).mean()
    qqq_50_nat = qqq_nat.rolling(50, min_periods=30).mean()
    spy_125_nat = spy_nat.rolling(125, min_periods=60).mean()
    qqq_125_nat = qqq_nat.rolling(125, min_periods=60).mean()
    if not shy_nat.empty and not spy_nat.empty:
        shy_on_spy = shy_nat.reindex(spy_nat.index).ffill()
        safe_haven_nat = (spy_nat.pct_change(20, fill_method=None) - shy_on_spy.pct_change(20, fill_method=None)).fillna(0.0)
    else:
        safe_haven_nat = pd.Series(0.0, index=eval_idx)
    vix_50_nat = vix_nat.rolling(50, min_periods=20).mean()

    spy = spy_nat.reindex(eval_idx).ffill()
    qqq = qqq_nat.reindex(eval_idx).ffill()
    spy_50 = spy_50_nat.reindex(eval_idx).ffill()
    qqq_50 = qqq_50_nat.reindex(eval_idx).ffill()
    spy_125 = spy_125_nat.reindex(eval_idx).ffill()
    qqq_125 = qqq_125_nat.reindex(eval_idx).ffill()
    safe_haven = safe_haven_nat.reindex(eval_idx).ffill().fillna(0.0)
    vix = vix_nat.reindex(eval_idx).ffill() if not vix_nat.empty else pd.Series(18.0, index=eval_idx)
    vix_50 = vix_50_nat.reindex(eval_idx).ffill() if not vix_50_nat.empty else vix
    breadth50 = breadth50_nat.reindex(eval_idx).ffill() if not breadth50_nat.empty else pd.Series(0.50, index=eval_idx)
    breadth200 = breadth200_nat.reindex(eval_idx).ffill() if not breadth200_nat.empty else pd.Series(dtype=float)
    pct_near_hi = pct_near_hi_nat.reindex(eval_idx).ffill() if not pct_near_hi_nat.empty else pd.Series(0.25, index=eval_idx)
    pct_bear = pct_bear_nat.reindex(eval_idx).ffill() if not pct_bear_nat.empty else pd.Series(0.25, index=eval_idx)

    as_of_str = pd.Timestamp(eval_idx[-1]).strftime("%Y-%m-%d")
    breadth_lags = bool(eq_last_date is not None and eq_last_date != as_of_str)

    def _sentiment_at(idx_i: int, include_components: bool = False) -> dict:
        idx_i = max(0, min(len(eval_idx) - 1, idx_i))
        v = float(vix.iat[idx_i]) if np.isfinite(vix.iat[idx_i]) else 18.0
        v50 = float(vix_50.iat[idx_i]) if np.isfinite(vix_50.iat[idx_i]) else v
        b50 = float(breadth50.iat[idx_i]) if np.isfinite(breadth50.iat[idx_i]) else 0.50
        nh = float(pct_near_hi.iat[idx_i]) if np.isfinite(pct_near_hi.iat[idx_i]) else 0.25
        pb = float(pct_bear.iat[idx_i]) if np.isfinite(pct_bear.iat[idx_i]) else 0.25
        sm = (
            float(((spy.iat[idx_i] / spy_50.iat[idx_i] - 1.0) + (qqq.iat[idx_i] / qqq_50.iat[idx_i] - 1.0)) / 2.0)
            if np.isfinite(spy_50.iat[idx_i]) and np.isfinite(qqq_50.iat[idx_i]) and spy_50.iat[idx_i] > 0 and qqq_50.iat[idx_i] > 0
            else 0.0
        )
        sm125 = (
            float(((spy.iat[idx_i] / spy_125.iat[idx_i] - 1.0) + (qqq.iat[idx_i] / qqq_125.iat[idx_i] - 1.0)) / 2.0)
            if np.isfinite(spy_125.iat[idx_i]) and np.isfinite(qqq_125.iat[idx_i]) and spy_125.iat[idx_i] > 0 and qqq_125.iat[idx_i] > 0
            else 0.0
        )
        sh = float(safe_haven.iat[idx_i]) if np.isfinite(safe_haven.iat[idx_i]) else 0.0

        vix_lvl = float(np.clip(100.0 - (v - 11.0) / 19.0 * 100.0, 0.0, 100.0))
        vix_spk = float(np.clip(50.0 - (v / max(10.0, v50) - 1.0) * 140.0, 0.0, 100.0))
        c_vix = 0.65 * vix_lvl + 0.35 * vix_spk
        c_breadth = float(np.clip((b50 - 0.15) / 0.70 * 100.0, 0.0, 100.0))
        c_hl = float(np.clip(50.0 + (nh - pb) * 115.0, 0.0, 100.0))
        c_mom = float(np.clip(50.0 + (0.6 * sm + 0.4 * sm125) * 650.0, 0.0, 100.0))
        c_safe = float(np.clip(50.0 + sh * 650.0, 0.0, 100.0))

        val = int(round(0.28 * c_vix + 0.24 * c_breadth + 0.18 * c_hl + 0.18 * c_mom + 0.12 * c_safe))
        if val < 25:
            lbl = "Extreme Fear"
        elif val < 45:
            lbl = "Fear"
        elif val <= 55:
            lbl = "Neutral"
        elif val <= 75:
            lbl = "Greed"
        else:
            lbl = "Extreme Greed"

        out: dict[str, Any] = {
            "score": val,
            "label": lbl,
            "date": str(pd.Timestamp(eval_idx[idx_i]).date()),
            "vix": round(v, 1),
        }
        if include_components:
            if breadth_lags:
                out["breadth_date"] = eq_last_date
            br_suf = f" (as of {eq_last_date})" if breadth_lags else ""
            vix_pct = _year_percentile(vix, idx_i)
            br_pct = _year_percentile(breadth50, idx_i)
            out["components"] = [
                {"name": "VIX volatility", "score": int(round(c_vix)), "detail": f"VIX {v:.1f} (50d avg {v50:.1f})", "pct_1y": vix_pct},
                {"name": "50-day breadth", "score": int(round(c_breadth)), "detail": f"{b50 * 100:.0f}% of equities above 50d avg{br_suf}", "pct_1y": br_pct},
                {"name": "Highs vs washout", "score": int(round(c_hl)), "detail": f"{nh * 100:.0f}% near highs vs {pb * 100:.0f}% down 20%+ {br_suf}".strip()},
                {"name": "SPY/QQQ momentum", "score": int(round(c_mom)), "detail": f"{sm * 100:+.1f}% avg vs 50d SMA"},
                {"name": "Stocks vs bonds", "score": int(round(c_safe)), "detail": f"SPY {sh * 100:+.1f}% vs Treasuries (20d)"},
            ]
        return out

    last_i = len(eval_idx) - 1
    sent = {
        "now": _sentiment_at(last_i, include_components=True),
        "prev": _sentiment_at(max(0, last_i - 1)),
        "week_ago": _sentiment_at(max(0, last_i - 5)),
        "month_ago": _sentiment_at(max(0, last_i - 21)),
        "year_ago": _sentiment_at(max(0, last_i - 252)),
    }

    b200_latest = round(float(breadth200_nat.iloc[-1] * 100.0), 1) if (not breadth200_nat.empty and np.isfinite(breadth200_nat.iloc[-1])) else None
    b50_latest = round(float(breadth50_nat.iloc[-1] * 100.0), 1) if (not breadth50_nat.empty and np.isfinite(breadth50_nat.iloc[-1])) else None
    breadth: dict[str, Any] = {
        "above_200d_pct": b200_latest,
        "above_50d_pct": b50_latest,
        "total_equities": last_eq_valid,
    }
    if eq_last_date is not None:
        breadth["breadth_date"] = eq_last_date
    return sent, breadth, breadth200_nat


def _clamp_last_bar_label(df: pd.DataFrame, last_trading_day: Any) -> pd.DataFrame:
    """Weekly bars are labelled with their Friday, so a week still in progress carries a future date
    ("Since 2026-12-18" on a Monday). Relabel only that last bar with the latest real trading day."""
    if df is None or df.empty or last_trading_day is None:
        return df
    last = pd.Timestamp(last_trading_day)
    if pd.Timestamp(df.index[-1]) <= last:
        return df
    out = df.copy()
    idx = list(out.index)
    idx[-1] = last
    out.index = pd.DatetimeIndex(idx, name=df.index.name)
    return out


def _eval_index_weekly_status(
    sym: str,
    benchmarks: dict | None,
    bear_indices: dict | None,
) -> tuple[pd.Series, pd.DataFrame, str]:
    """Return (weekly_close, weekly_zones_df, source) for SPY/QQQ/IWM/DIA with bear_indices fallback."""
    if isinstance(benchmarks, dict) and isinstance(benchmarks.get("close"), pd.DataFrame):
        b_c = benchmarks["close"]
        if sym in b_c.columns and b_c[sym].dropna().shape[0] >= 20:
            b_o = benchmarks.get("open", b_c)
            b_h = benchmarks.get("high", b_c)
            b_l = benchmarks.get("low", b_c)
            b_v = benchmarks.get("volume")
            v_ser = b_v[sym] if (isinstance(b_v, pd.DataFrame) and sym in b_v.columns) else None
            w_df = resample_ohlcv(b_o[sym], b_h[sym], b_l[sym], b_c[sym], v_ser, "W")
            z_df = compute_candle_zones(w_df, "W")
            last_day = b_c[sym].dropna().index[-1]
            return _clamp_last_bar_label(w_df, last_day)["close"], _clamp_last_bar_label(z_df, last_day), "etf"

    proxy_sym = PROXY_TO_BEAR_INDEX.get(sym)
    if proxy_sym and isinstance(bear_indices, dict) and proxy_sym in bear_indices:
        df = _extract_ohlcv_df(bear_indices[proxy_sym])
        if len(df) >= 70:
            w_df = resample_ohlcv(df["open"], df["high"], df["low"], df["close"], df["volume"], "W")
            z_df = compute_candle_zones(w_df, "W")
            last_day = df.index[-1]
            return _clamp_last_bar_label(w_df, last_day)["close"], _clamp_last_bar_label(z_df, last_day), "index_proxy"

    return pd.Series(dtype=float), pd.DataFrame(), "unavailable"


def _eval_temperature(
    benchmarks: dict | None,
    bear_indices: dict | None,
    breadth200: pd.Series,
) -> dict:
    """Compute 3-state Weekly Market Temperature + per-index snapshot (SPY, QQQ, IWM)."""
    spy_w, _, _ = _eval_index_weekly_status("SPY", benchmarks, bear_indices)
    qqq_w, _, _ = _eval_index_weekly_status("QQQ", benchmarks, bear_indices)
    iwm_w, _, _ = _eval_index_weekly_status("IWM", benchmarks, bear_indices)

    if spy_w.empty or qqq_w.empty:
        return {
            "status": "Neutral",
            "since": None,
            "subtitle": "Benchmark weekly history unavailable",
            "states": ["Bearish", "Neutral", "Bullish"],
            "components": [],
            "qqq_dd": None,
            "indices": {"SPY": None, "QQQ": None, "IWM": None},
        }

    spy_20w = spy_w.rolling(20, min_periods=10).mean()
    qqq_20w = qqq_w.rolling(20, min_periods=10).mean()
    qqq_dd = qqq_w / qqq_w.rolling(52, min_periods=16).max() - 1.0

    if not breadth200.empty:
        br_w = breadth200.resample("W-FRI").last().dropna().reindex(spy_w.index).ffill()
    else:
        br_w = pd.Series(0.55, index=spy_w.index)

    qqq_aligned = qqq_w.reindex(spy_w.index).ffill()
    qqq_20w_a = qqq_20w.reindex(spy_w.index).ffill()
    qqq_dd_a = qqq_dd.reindex(spy_w.index).ffill()

    temps = []
    for k in range(len(spy_w)):
        s_above = bool(spy_w.iat[k] >= spy_20w.iat[k]) if np.isfinite(spy_20w.iat[k]) else True
        q_above = bool(qqq_aligned.iat[k] >= qqq_20w_a.iat[k]) if np.isfinite(qqq_20w_a.iat[k]) else True
        br = float(br_w.iat[k]) if np.isfinite(br_w.iat[k]) else 0.55
        qd = float(qqq_dd_a.iat[k]) if np.isfinite(qqq_dd_a.iat[k]) else 0.0

        if (not s_above and not q_above) or (qd <= -0.10 and not q_above):
            temps.append("Bearish")
        elif s_above and q_above and br >= 0.52:
            temps.append("Bullish")
        else:
            temps.append("Neutral")

    cur_temp = temps[-1] if temps else "Neutral"
    since_idx = len(temps) - 1
    while since_idx > 0 and temps[since_idx - 1] == cur_temp:
        since_idx -= 1
    since_date = pd.Timestamp(spy_w.index[since_idx]).strftime("%b %d, %Y")

    temp_sub = {
        "Bearish": f"Pullback or correction since {since_date}",
        "Neutral": f"Mixed rotation since {since_date}",
        "Bullish": f"Healthy weekly uptrend since {since_date}",
    }[cur_temp]

    spy_vs_20w = round(float((spy_w.iloc[-1] / spy_20w.iloc[-1] - 1.0) * 100.0), 1) if np.isfinite(spy_20w.iloc[-1]) else 0.0
    qqq_vs_20w = round(float((qqq_aligned.iloc[-1] / qqq_20w_a.iloc[-1] - 1.0) * 100.0), 1) if np.isfinite(qqq_20w_a.iloc[-1]) else 0.0
    br_latest = round(float(br_w.iloc[-1] * 100.0), 0) if np.isfinite(br_w.iloc[-1]) else 55.0
    qqq_dd_latest = round(float(qqq_dd_a.iloc[-1] * 100.0), 1) if np.isfinite(qqq_dd_a.iloc[-1]) else 0.0

    def _idx_snap(w_ser: pd.Series, src_sym: str) -> dict | None:
        if w_ser.empty:
            return None
        ma20 = w_ser.rolling(20, min_periods=10).mean()
        dd52 = w_ser / w_ser.rolling(52, min_periods=16).max() - 1.0
        px = float(w_ser.iloc[-1])
        m20 = float(ma20.iloc[-1]) if np.isfinite(ma20.iloc[-1]) else px
        vs20 = (px / m20 - 1.0) * 100.0 if m20 > 0 else 0.0
        d52 = float(dd52.iloc[-1] * 100.0) if np.isfinite(dd52.iloc[-1]) else 0.0
        st = "Bullish" if vs20 >= 0 else ("Bearish" if d52 <= -10.0 else "Neutral")
        return {
            "symbol": src_sym,
            "status": st,
            "close": round(px, 2),
            "sma_20w": round(m20, 2),
            "vs_20w_pct": round(vs20, 1),
            "dd_52w_pct": round(d52, 1),
        }

    return {
        "status": cur_temp,
        "since": since_date,
        "subtitle": temp_sub,
        "states": ["Bearish", "Neutral", "Bullish"],
        "components": [
            {
                "name": "SPY vs 20w",
                "val": f"{spy_vs_20w:+.1f}%",
                "ok": spy_vs_20w >= 0,
                "tag": "Above" if spy_vs_20w >= 0 else "Below",
                "detail": "S&P 500 ETF distance from its 20-week moving average",
            },
            {
                "name": "QQQ vs 20w",
                "val": f"{qqq_vs_20w:+.1f}%",
                "ok": qqq_vs_20w >= 0,
                "tag": "Above" if qqq_vs_20w >= 0 else "Below",
                "detail": "Nasdaq-100 ETF distance from its 20-week moving average",
            },
            {
                "name": "Stocks > 200d",
                "val": f"{br_latest:.0f}%",
                "ok": br_latest >= 52,
                "tag": "Healthy" if br_latest >= 52 else "Weak",
                "detail": f"{br_latest:.0f}% of tracked stocks trading above their 200-day avg (breadth; >=52% = healthy)",
            },
        ],
        "qqq_dd": qqq_dd_latest,
        "indices": {
            "SPY": _idx_snap(spy_w, "SPY"),
            "QQQ": _idx_snap(qqq_w, "QQQ"),
            "IWM": _idx_snap(iwm_w, "IWM"),
        },
    }


def _index_daily_closes(sym: str, benchmarks: dict | None) -> np.ndarray:
    """Daily closes for an index ETF from benchmarks.pkl (empty when unavailable)."""
    if isinstance(benchmarks, dict) and isinstance(benchmarks.get("close"), pd.DataFrame) and sym in benchmarks["close"].columns:
        return benchmarks["close"][sym].dropna().astype(float).values
    return np.asarray([], dtype=float)


def _eval_index_zones(benchmarks: dict | None, bear_indices: dict | None) -> dict:
    """Compute current weekly DCA zone + exact 'since' date for SPY, QQQ, IWM, DIA."""
    out: dict[str, Any] = {}
    for sym in ("SPY", "QQQ", "IWM", "DIA"):
        _, z_df, source = _eval_index_weekly_status(sym, benchmarks, bear_indices)
        if z_df.empty:
            out[sym] = {
                "zone": None,
                "zone_m": None,
                "since": None,
                "weeks_in_zone": 0,
                "price": None,
                "dd52": None,
                "rsi": None,
                "source": "unavailable",
            }
            continue

        cur_zone = str(z_df["zone"].iloc[-1])
        since_idx = len(z_df) - 1
        while since_idx > 0 and str(z_df["zone"].iloc[since_idx - 1]) == cur_zone:
            since_idx -= 1
        since_dt = pd.Timestamp(z_df.index[since_idx]).strftime("%Y-%m-%d")

        # Also check monthly zone
        cur_zone_m = None
        if isinstance(benchmarks, dict) and isinstance(benchmarks.get("close"), pd.DataFrame) and sym in benchmarks["close"].columns:
            b_o = benchmarks.get("open", benchmarks["close"])
            b_h = benchmarks.get("high", benchmarks["close"])
            b_l = benchmarks.get("low", benchmarks["close"])
            b_c = benchmarks["close"]
            m_z = compute_candle_zones(resample_ohlcv(b_o[sym], b_h[sym], b_l[sym], b_c[sym], None, "M"), "M")
            if not m_z.empty:
                cur_zone_m = str(m_z["zone"].iloc[-1])
        elif PROXY_TO_BEAR_INDEX.get(sym) and isinstance(bear_indices, dict):
            p_sym = PROXY_TO_BEAR_INDEX[sym]
            if p_sym in bear_indices:
                df = _extract_ohlcv_df(bear_indices[p_sym])
                if len(df) >= 200:
                    m_z = compute_candle_zones(resample_ohlcv(df["open"], df["high"], df["low"], df["close"], df["volume"], "M"), "M")
                    if not m_z.empty:
                        cur_zone_m = str(m_z["zone"].iloc[-1])

        cw = z_df.iloc[-1]
        out[sym] = {
            "zone": cur_zone,
            "zone_m": cur_zone_m,
            "since": since_dt,
            "weeks_in_zone": int(len(z_df) - since_idx),
            "price": round(float(cw["close"]), 2),
            "dd52": _dd52_or(closing_high_drawdown_pct(_index_daily_closes(sym, benchmarks)), cw["dd_1y"], default=None),
            "rsi": round(float(cw["rsi"]), 1) if np.isfinite(cw["rsi"]) else None,
            "source": source,
        }
    return out


def _calendar_1m_and_ytd_baseline(s: pd.Series) -> tuple[float | None, float | None]:
    """Return (price_1m_ago, price_prev_year_end) cleanly using calendar timestamps."""
    if s.empty:
        return None, None
    last_dt = pd.Timestamp(s.index[-1])
    target_1m = last_dt - pd.Timedelta(days=30)
    prior_1m = s.loc[:target_1m]
    p_1m = float(prior_1m.iloc[-1]) if not prior_1m.empty else (float(s.iloc[0]) if len(s) > 1 else None)

    prev_yr = s[s.index.year < last_dt.year]
    p_ytd = float(prev_yr.iloc[-1]) if not prev_yr.empty else float(s.iloc[0])
    return p_1m, p_ytd


def _eval_sectors(
    sector_etfs: dict | None,
    s_close: pd.DataFrame | None,
    sector_map: dict | None,
    directory: list[dict] | None,
) -> dict:
    """Compute 11-sector 1M/YTD returns, DCA zones, and leaders/laggards."""
    if not sector_etfs or not isinstance(sector_etfs, dict) or "close" not in sector_etfs:
        return {"leaders": [], "laggards": [], "all": []}

    sc = sector_etfs["close"]
    so = sector_etfs.get("open", sc)
    sh = sector_etfs.get("high", sc)
    sl = sector_etfs.get("low", sc)
    if not isinstance(sc, pd.DataFrame) or sc.empty:
        return {"leaders": [], "laggards": [], "all": []}

    has_eq = s_close is not None and not s_close.empty
    if has_eq:
        sma200 = s_close.rolling(200, min_periods=120).mean()
        last_c = s_close.iloc[-1]
        last_200 = sma200.iloc[-1]

    dir_by_sec: dict[str, list[dict]] = {}
    for d in (directory or []):
        dir_by_sec.setdefault(d.get("sector", ""), []).append(d)

    items = []
    for etf, gics, short_lbl in SECTOR_ETF_MAP:
        if etf not in sc.columns:
            continue
        cs = sc[etf].dropna().astype(float)
        if len(cs) < 30:
            continue
        w_z = compute_candle_zones(resample_ohlcv(so[etf], sh[etf], sl[etf], sc[etf], None, "W"), "W")
        m_z = compute_candle_zones(resample_ohlcv(so[etf], sh[etf], sl[etf], sc[etf], None, "M"), "M")
        if w_z.empty:
            continue
        cw = w_z.iloc[-1]
        cm = m_z.iloc[-1] if not m_z.empty else cw

        px = float(cs.iloc[-1])
        p_1m, p_ytd = _calendar_1m_and_ytd_baseline(cs)
        ret_1m = round((px / p_1m - 1.0) * 100.0, 1) if (p_1m and p_1m > 0) else 0.0
        ret_ytd = round((px / p_ytd - 1.0) * 100.0, 1) if (p_ytd and p_ytd > 0) else 0.0

        breadth_200d = None
        if has_eq and sector_map:
            sec_cols = [col for col in s_close.columns if sector_map.get(col) == gics]
            if sec_cols:
                valid = last_c[sec_cols].notna() & last_200[sec_cols].notna()
                if valid.any():
                    breadth_200d = int(round(float((last_c[sec_cols][valid] > last_200[sec_cols][valid]).mean()) * 100.0))

        sec_dirs = dir_by_sec.get(gics, [])
        n_stk = len(sec_dirs)
        n_deep = sum(1 for d in sec_dirs if d.get("dca_zone") in ("3X DCA", "4X DCA"))

        items.append({
            "etf": etf,
            "sector": gics,
            "label": short_lbl,
            "price": round(px, 2),
            "ret_1m": ret_1m,
            "ret_ytd": ret_ytd,
            "dca_zone": str(cw["zone"]),
            "dca_zone_m": str(cm["zone"]),
            "dd52": _dd52_or(closing_high_drawdown_pct(cs.values), cw["dd_1y"], default=None),
            "rsi": round(float(cw["rsi"]), 1) if np.isfinite(cw["rsi"]) else None,
            "breadth_200d": breadth_200d,
            "stock_count": n_stk,
            "deep_count": n_deep,
        })

    ranked = sorted(items, key=lambda x: (x["ret_1m"], x["ret_ytd"]), reverse=True)
    return {
        "leaders": ranked[:3],
        "laggards": list(reversed(ranked[-3:])) if len(ranked) >= 3 else list(reversed(ranked)),
        "all": ranked,
    }


def _eval_cross_assets(
    macro_assets: dict | None,
    s_close: pd.DataFrame | None,
    benchmarks: dict | None,
) -> dict:
    """Compute price/level, 1M/YTD change, and trend note for 6 cross-asset macro series."""
    out: dict[str, Any] = {}
    ma = macro_assets if isinstance(macro_assets, dict) else {}

    for sym, name, unit, is_yield in CROSS_ASSET_META:
        s = pd.Series(dtype=float)
        if sym in ma:
            s = _extract_close_series(ma[sym])
        if s.empty and sym == "BTC-USD" and s_close is not None and "BTC-USD" in s_close.columns:
            s = s_close["BTC-USD"].dropna().astype(float)
            idx = pd.to_datetime(s.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            s = pd.Series(s.values, index=idx.normalize())
            s = s[~s.index.duplicated(keep="last")].sort_index()
        if s.empty and sym == "^IRX" and isinstance(benchmarks, dict) and isinstance(benchmarks.get("close"), pd.DataFrame):
            if "^IRX" in benchmarks["close"].columns:
                s = benchmarks["close"]["^IRX"].dropna().astype(float)

        if s.empty:
            out[sym] = {
                "symbol": sym,
                "name": name,
                "unit": unit,
                "price": None,
                "level": None,
                "as_of": None,
                "chg_1m": None,
                "chg_ytd": None,
                "chg_unit": "pp" if is_yield else "%",
                "trend": "Unavailable",
                "trend_note": "Data unavailable",
            }
            continue

        px = float(s.iloc[-1])
        p_1m, p_ytd = _calendar_1m_and_ytd_baseline(s)

        if is_yield:
            chg_1m = round(px - p_1m, 2) if p_1m is not None else 0.0
            chg_ytd = round(px - p_ytd, 2) if p_ytd is not None else 0.0
            chg_1m_pct = round((px / p_1m - 1.0) * 100.0, 1) if (p_1m and p_1m > 0) else None
            chg_ytd_pct = round((px / p_ytd - 1.0) * 100.0, 1) if (p_ytd and p_ytd > 0) else None
            chg_unit = "pp"
        else:
            chg_1m = round((px / p_1m - 1.0) * 100.0, 1) if (p_1m and p_1m > 0) else 0.0
            chg_ytd = round((px / p_ytd - 1.0) * 100.0, 1) if (p_ytd and p_ytd > 0) else 0.0
            chg_1m_pct = chg_1m
            chg_ytd_pct = chg_ytd
            chg_unit = "%"

        sma50 = float(s.rolling(50, min_periods=20).mean().iloc[-1]) if len(s) >= 20 else px
        sma200 = float(s.rolling(200, min_periods=60).mean().iloc[-1]) if len(s) >= 60 else sma50
        vs_50 = round((px / sma50 - 1.0) * 100.0, 1) if sma50 > 0 else 0.0
        vs_200 = round((px / sma200 - 1.0) * 100.0, 1) if sma200 > 0 else 0.0

        if px > sma50 and sma50 >= sma200:
            trend = "Uptrend"
            pos_txt = "Above 50d & 200d SMA"
        elif px < sma50 and sma50 <= sma200:
            trend = "Downtrend"
            pos_txt = "Below 50d & 200d SMA"
        elif px >= sma200:
            trend = "Consolidating"
            pos_txt = "Above 200d SMA, below 50d"
        else:
            trend = "Rebounding"
            pos_txt = "Below 200d SMA, above 50d"

        if is_yield:
            chg_txt = f"{chg_1m:+.2f}pp 1M ({chg_ytd:+.2f}pp YTD)"
        else:
            chg_txt = f"{chg_1m:+.1f}% 1M ({chg_ytd:+.1f}% YTD)"

        decimals = 3 if is_yield else (0 if px >= 1000 else 2)
        out[sym] = {
            "symbol": sym,
            "name": name,
            "unit": unit,
            "price": round(px, decimals),
            "level": round(px, decimals),
            "as_of": pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d"),
            "chg_1m": chg_1m,
            "chg_ytd": chg_ytd,
            "chg_1m_pct": chg_1m_pct,
            "chg_ytd_pct": chg_ytd_pct,
            "chg_unit": chg_unit,
            "vs_50d_pct": vs_50,
            "vs_200d_pct": vs_200,
            "trend": trend,
            "trend_note": f"{pos_txt} · {chg_txt}",
        }

    return out


def build_market_pulse(
    s_close: pd.DataFrame,
    benchmarks: dict,
    bear_indices: dict | None,
    macro_assets: dict | None,
    vix_s: pd.Series | None = None,
    sector_etfs: dict | None = None,
    sector_map: dict | None = None,
    directory: list[dict] | None = None,
) -> dict:
    """
    Build the unified Market Pulse payload across sentiment, VIX, climate,
    temperature, completed-month bear signal, equity breadth, 11 sectors,
    index DCA zones, and cross-asset macro indicators.
    """
    vix_obj, climate_obj, vix_raw = _eval_vix_and_climate(vix_s, benchmarks, s_close)

    # Determine latest trading as_of timestamp across benchmarks, VIX, and equities
    cand_ts: list[pd.Timestamp] = []
    if isinstance(benchmarks, dict) and isinstance(benchmarks.get("close"), pd.DataFrame) and not benchmarks["close"].empty:
        cand_ts.append(_normalize_ts_index(benchmarks["close"].index).max())
    if vix_raw is not None and not vix_raw.empty:
        cand_ts.append(pd.Timestamp(vix_raw.index.max()).normalize())
    if s_close is not None and not s_close.empty:
        eq_idx = _normalize_ts_index(s_close.index)
        eq_wk = eq_idx[eq_idx.dayofweek < 5]
        cand_ts.append(eq_wk.max() if len(eq_wk) else eq_idx.max())
    as_of_ts = max(cand_ts) if cand_ts else pd.Timestamp.today().normalize()
    as_of = as_of_ts.strftime("%Y-%m-%d")

    sentiment_obj, breadth_obj, breadth200 = _eval_sentiment_and_breadth(
        s_close, benchmarks, vix_raw, as_of_ts=as_of_ts,
    )
    temperature_obj = _eval_temperature(benchmarks, bear_indices, breadth200)
    bear_signal_obj = _eval_bear_signal(bear_indices)
    sectors_obj = _eval_sectors(sector_etfs, s_close, sector_map, directory)
    index_zones_obj = _eval_index_zones(benchmarks, bear_indices)
    cross_assets_obj = _eval_cross_assets(macro_assets, s_close, benchmarks)

    payload = {
        "as_of": as_of,
        "vix": vix_obj,
        "climate": climate_obj,
        "temperature": temperature_obj,
        "bear_signal": bear_signal_obj,
        "sentiment": sentiment_obj,
        "breadth": breadth_obj,
        "sectors": sectors_obj,
        "index_zones": index_zones_obj,
        "cross_assets": cross_assets_obj,
    }
    return _sanitize_json(payload)
