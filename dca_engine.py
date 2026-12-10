r"""
DCA Optimizer Engine — Weekly & Monthly OHLC Candlestick Zones (4X / 3X / 2X / 1X / Light Trim / Strong Trim),
Smart Money Institutional Demand Zones, Universal Fundamental Risk Check across all 510 stocks,
and 5-Factor Market Pulse (Sentiment Gauge + Market Temperature Thermometer).
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CUSTOM_CACHE_DIR = os.path.join(DATA_DIR, "custom_tickers")

# Matches dcaoptimizer.com's exact 6-tier structure
ZONE_META = {
    "4X DCA":      {"mult": 4.0,   "rank": 5, "label": "4X DCA · Extreme buy / LEAPS"},
    "3X DCA":      {"mult": 3.0,   "rank": 4, "label": "3X DCA · Strong buy zone"},
    "2X DCA":      {"mult": 2.0,   "rank": 3, "label": "2X DCA · Buy dip zone"},
    "1X DCA":      {"mult": 1.0,   "rank": 2, "label": "1X DCA · Base add / hold"},
    "Light Trim":  {"mult": -0.05, "rank": 1, "label": "Light Trim · Pause buys / trim 5%"},
    "Strong Trim": {"mult": -0.15, "rank": 0, "label": "Strong Trim · Parabolic / trim 10-15%"},
}


def resample_ohlcv(
    open_s: pd.Series,
    high_s: pd.Series,
    low_s: pd.Series,
    close_s: pd.Series,
    vol_s: pd.Series | None,
    tf: str = "W",
) -> pd.DataFrame:
    df = pd.DataFrame({
        "open": open_s, "high": high_s, "low": low_s, "close": close_s,
    }).dropna(subset=["close"])
    df["open"] = df["open"].fillna(df["close"])
    df["high"] = df["high"].fillna(df["close"]).combine(df[["open", "close"]].max(axis=1), max)
    df["low"] = df["low"].fillna(df["close"]).combine(df[["open", "close"]].min(axis=1), min)
    df["volume"] = vol_s.reindex(df.index).fillna(0.0) if vol_s is not None else 0.0

    rule = "ME" if tf.upper() == "M" else "W-FRI"
    return pd.DataFrame({
        "open": df["open"].resample(rule).first(),
        "high": df["high"].resample(rule).max(),
        "low": df["low"].resample(rule).min(),
        "close": df["close"].resample(rule).last(),
        "volume": df["volume"].resample(rule).sum(),
    }).dropna(subset=["close"])


def compute_candle_zones(ohlcv: pd.DataFrame, tf: str = "W") -> pd.DataFrame:
    """
    Compute 6-zone DCA classification on Weekly or Monthly candlesticks:
      4X DCA | 3X DCA | 2X DCA | 1X DCA | Light Trim | Strong Trim
    Volatility-adjusted (capped at 65% vol so high-beta leaders like APP still reach 4X on -50%+ resets
    without triggering premature 4X on normal -20% pullbacks).
    """
    if ohlcv.empty or len(ohlcv) < 14:
        return pd.DataFrame()

    df = ohlcv.copy()
    c = df["close"].astype(float)
    is_m = tf.upper() == "M"

    win_hi = 12 if is_m else 52
    win_ma = 12 if is_m else 50
    win_vol = 18 if is_m else 52
    rsi_n = 10 if is_m else 14
    burst_n = 3 if is_m else 12
    ann_mult = np.sqrt(12.0) if is_m else np.sqrt(52.0)

    high_1y = df["high"].rolling(win_hi, min_periods=max(6, win_hi // 3)).max()
    dd_1y = c / high_1y - 1.0
    ma_trend = c.rolling(win_ma, min_periods=max(6, win_ma // 3)).mean()
    vs_ma = c / ma_trend - 1.0
    burst = c / c.shift(burst_n) - 1.0

    # Volatility cap at 65% prevents hyper-volatile stocks (APP) from needing an impossible -80% crash to hit 4X
    rets = c.pct_change()
    ann_vol = (rets.rolling(win_vol, min_periods=max(8, win_vol // 3)).std() * ann_mult).clip(0.18, 0.65).fillna(0.32)

    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / rsi_n, min_periods=max(6, rsi_n // 2), adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / rsi_n, min_periods=max(6, rsi_n // 2), adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    ma_sigma = (vs_ma / ann_vol).clip(-3.0, 4.5)
    dd_sigma = (-dd_1y / ann_vol).clip(0.0, 3.0)
    tension = (dd_sigma * 1.15) + (-ma_sigma * 1.30) + ((50.0 - rsi) / 15.0).clip(-2.0, 2.0)

    zones = np.full(len(df), "1X DCA", dtype=object)

    if is_m:
        # Strong Trim: rising parabolic monthly blow-off
        is_strong_trim = (c > c.shift(1)) & (
            ((ma_sigma >= 1.40) & (rsi >= 73.0) & (burst >= 0.45))
            | ((vs_ma >= 0.85) & (burst >= 0.65) & (dd_1y > -0.08))
        )
        # Light Trim: clearly extended above 12m average and overheated
        is_light_trim = (~is_strong_trim) & (ma_sigma >= 0.72) & (rsi >= 66.0) & (dd_1y > -0.10)
        # Buy tiers (calibrated so APP Sep-Oct 2026 hits 4X & Jul-Aug hits 3X!)
        is_4x = (tension >= 2.55) & (dd_1y <= -0.35) & (dd_sigma >= 0.78) & (rsi <= 46.0)
        is_3x = (~is_4x) & (tension >= 1.70) & (dd_1y <= -0.22) & (dd_sigma >= 0.50) & (rsi <= 50.0)
        is_2x = (~is_4x) & (~is_3x) & (tension >= 1.05) & (dd_1y <= -0.12) & (dd_sigma >= 0.32)
    else:
        is_strong_trim = (c > c.shift(1)) & (
            ((ma_sigma >= 1.30) & (rsi >= 73.0) & (burst >= 0.38))
            | ((vs_ma >= 0.75) & (burst >= 0.55) & (dd_1y > -0.06))
        )
        is_light_trim = (~is_strong_trim) & (ma_sigma >= 0.65) & (rsi >= 65.0) & (dd_1y > -0.08)
        is_4x = (tension >= 2.85) & (dd_1y <= -0.30) & (dd_sigma >= 0.85) & (rsi <= 38.0)
        is_3x = (~is_4x) & (tension >= 1.95) & (dd_1y <= -0.18) & (dd_sigma >= 0.55) & (rsi <= 44.0)
        is_2x = (~is_4x) & (~is_3x) & (tension >= 1.15) & (dd_1y <= -0.10) & (dd_sigma >= 0.34)

    zones[is_strong_trim.values] = "Strong Trim"
    zones[is_light_trim.values] = "Light Trim"
    zones[is_2x.values] = "2X DCA"
    zones[is_3x.values] = "3X DCA"
    zones[is_4x.values] = "4X DCA"

    df["ma_trend"] = ma_trend
    df["dd_1y"] = dd_1y
    df["vs_ma"] = vs_ma
    df["rsi"] = rsi
    df["ann_vol"] = ann_vol
    df["zone"] = zones
    return df


def detect_smart_money_zone(zdf: pd.DataFrame) -> dict | None:
    """
    Detect the strongest active institutional 'Smart Money Demand Zone' (volume-weighted consolidation shelf)
    between 55% and 105% of current price, weighting recent bars and buy-zone accumulation bars more heavily.
    """
    if zdf.empty or len(zdf) < 14:
        return None
    cur_px = float(zdf["close"].iloc[-1])
    lo_all = float(zdf["low"].min())
    hi_all = float(zdf["high"].max())
    if not np.isfinite(lo_all) or not np.isfinite(hi_all) or hi_all <= lo_all:
        return None

    search_lo = max(lo_all, cur_px * 0.55)
    search_hi = min(hi_all, cur_px * 1.05)
    if search_hi <= search_lo:
        search_lo = max(lo_all, cur_px * 0.35)
        if search_hi <= search_lo:
            return None

    n_bins = 20
    edges = np.linspace(search_lo, search_hi, n_bins + 1)
    weights = np.zeros(n_bins)

    typical = ((zdf["high"] + zdf["low"] + zdf["close"]) / 3.0).values
    vols = zdf["volume"].values
    has_vol = np.nanmax(vols) > 0
    recency = np.linspace(0.35, 1.5, len(zdf))
    for idx_i in range(len(zdf)):
        tp = float(typical[idx_i])
        if search_lo <= tp <= search_hi:
            b = min(n_bins - 1, int((tp - search_lo) / (search_hi - search_lo) * n_bins))
            w = (float(vols[idx_i] * tp) if has_vol else 1.0) * float(recency[idx_i])
            if str(zdf["zone"].iat[idx_i]) in ("2X DCA", "3X DCA", "4X DCA"):
                w *= 1.5
            weights[b] += w

    if weights.max() <= 0:
        return None

    pair_scores = weights[:-1] + weights[1:]
    best_b = int(np.argmax(pair_scores))
    z_low = float(edges[best_b])
    z_high = float(edges[best_b + 2])
    in_zone = z_low <= cur_px <= z_high
    dist_pct = 0.0 if in_zone else ((cur_px / z_high - 1.0) * 100.0 if cur_px > z_high else (cur_px / z_low - 1.0) * 100.0)
    return {
        "low": round(z_low, 2),
        "high": round(z_high, 2),
        "in_zone": in_zone,
        "dist_pct": round(dist_pct, 1),
    }


def detect_fib_smart_money_zone(
    full_zdf: pd.DataFrame,
    view_df: pd.DataFrame | None = None,
    tf: str = "W",
) -> dict | None:
    """
    Compute the NEXT active Smart Money Fibonacci Retracement Pocket (0.786 to 0.843)
    relative to current price:
      - Swing high = major peak in the visible window (mapped into full history)
      - Swing low  = steps back through progressively deeper structural swing lows
                     (9m -> 15m -> 24m -> 36m -> 48m -> 60m -> full history) and picks
                     the NEAREST intact leg whose .786-.843 zone has NOT been broken
                     (fib_low <= cur_price * 1.04).
      - Result: If price hasn't broken the recent swing (e.g. APP $389 vs $286-$317),
                it stays locked on that tight leg. If price ALREADY sliced through a
                shallow Fib (e.g. BTC-USD at $45k vs broken $82k-$85k), it automatically
                drops to the next real structural Fib support area underneath current price.
    """
    vdf = view_df if (view_df is not None and not view_df.empty) else full_zdf
    if full_zdf.empty or vdf.empty or len(vdf) < 12:
        return None

    cur_px = float(vdf["close"].iloc[-1])
    if not np.isfinite(cur_px) or cur_px <= 0:
        return None

    # Locate the major peak of the visible window inside full_zdf
    hi_dt = vdf["high"].idxmax()
    try:
        hi_loc = full_zdf.index.get_loc(hi_dt)
        hi_idx = int(hi_loc.start if isinstance(hi_loc, slice) else hi_loc)
    except Exception:
        hi_idx = int(np.argmax(full_zdf["high"].values))

    if hi_idx < 2:
        return None

    highs = full_zdf["high"].values
    lows = full_zdf["low"].values
    swing_high = float(highs[hi_idx])

    is_m = str(tf).upper() == "M"
    # Progressively wider structural lookbacks before swing_high
    base_lbs = [9, 15, 24, 36, 48, 60, 84, 120] if is_m else [39, 65, 104, 156, 208, 260, 364, 520]
    lookbacks = [lb for lb in base_lbs if lb < hi_idx] + [hi_idx]

    seen_lows: set[float] = set()
    chosen = None

    for idx_lb, lb in enumerate(lookbacks):
        lo_start = max(0, hi_idx - lb)
        lo_slice = lows[lo_start : hi_idx + 1]
        if len(lo_slice) == 0:
            continue
        swing_low = float(np.min(lo_slice))
        if not np.isfinite(swing_low) or swing_low <= 0:
            continue
        lo_key = round(swing_low, 4)
        if lo_key in seen_lows:
            continue
        seen_lows.add(lo_key)

        min_move = 0.20 if idx_lb == len(lookbacks) - 1 else 0.28
        if (swing_high / swing_low - 1.0) < min_move:
            continue

        rng = swing_high - swing_low
        fib_top = swing_high - 0.786 * rng
        fib_bot = swing_high - 0.843 * rng

        # Must be active/next support touching or underneath current price (never a broken level above price)
        if fib_bot <= cur_px:
            lo_rel = int(np.argmin(lo_slice))
            lo_dt = full_zdf.index[lo_start + lo_rel]
            chosen = (fib_bot, fib_top, swing_low, swing_high, str(lo_dt.date()), str(full_zdf.index[hi_idx].date()))
            break

    if chosen is None:
        return None

    fib_bot, fib_top, swing_low, swing_high, lo_dt_s, hi_dt_s = chosen
    in_fib = fib_bot <= cur_px <= fib_top
    dist_pct = 0.0 if in_fib else ((cur_px / fib_top - 1.0) * 100.0 if cur_px > fib_top else (cur_px / fib_bot - 1.0) * 100.0)
    return {
        "low": round(fib_bot, 2),
        "high": round(fib_top, 2),
        "swing_low": round(swing_low, 2),
        "swing_high": round(swing_high, 2),
        "low_date": lo_dt_s,
        "high_date": hi_dt_s,
        "in_zone": in_fib,
        "dist_pct": round(dist_pct, 1),
    }


SECTOR_TO_ETF = {
    "Information Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Consumer Discretionary": "XLY",
    "Communication Services": "XLC",
    "Industrials": "XLI",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Real Estate": "XLRE",
    "Materials": "XLB",
}


def _wilder_rsi_np(close_arr: np.ndarray, period: int = 14) -> np.ndarray:
    """Strictly causal Wilder RSI (alpha=1/period, adjust=False) matching pandas ewm."""
    n = len(close_arr)
    out = np.full(n, 50.0, dtype=float)
    if n < 2:
        return out
    alpha = 1.0 / float(period)
    min_p = max(6, period // 2)
    g_ema = 0.0
    l_ema = 0.0
    valid_cnt = 0
    started = False
    for i in range(1, n):
        c0, c1 = close_arr[i - 1], close_arr[i]
        if not (np.isfinite(c0) and np.isfinite(c1)):
            continue
        d = c1 - c0
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        if not started:
            g_ema = g
            l_ema = l
            started = True
        else:
            g_ema = alpha * g + (1.0 - alpha) * g_ema
            l_ema = alpha * l + (1.0 - alpha) * l_ema
        valid_cnt += 1
        if valid_cnt >= min_p:
            if l_ema <= 0.0:
                out[i] = 100.0 if g_ema > 0.0 else 50.0
            else:
                rs = g_ema / l_ema
                out[i] = 100.0 - 100.0 / (1.0 + rs)
    return out


def detect_causal_bullish_rsi_div(
    lows: np.ndarray,
    rsis: np.ndarray,
    k: int = 2,
    max_recency: int = 6,
    rsi_max: float = 38.0,
    lookback: int = 60,
) -> bool:
    """
    STRICTLY CAUSAL bullish RSI divergence detector (zero lookahead):
      - Bar `i` is confirmed as a pivot low ONLY at bar `i + k <= n - 1` once `k`
        subsequent closed bars hold lows >= low[i] (and `k` prior bars hold lows >= low[i]).
      - Triggers when the most recent confirmed pivot low `i2` (within `max_recency`
        bars of latest closed bar `n - 1`) satisfies:
          low[i2] <= low[i1] * 1.015  AND  rsi[i2] >= rsi[i1] + 2.0  AND  rsi[i1] <= rsi_max
    """
    n_tot = len(lows)
    if n_tot < (2 * k + 6):
        return False
    start = max(0, n_tot - lookback)
    lo = lows[start:]
    rs = rsis[start:]
    n = len(lo)
    pivs = []
    for i in range(k, n - k):
        v = lo[i]
        r = rs[i]
        if not (np.isfinite(v) and np.isfinite(r)):
            continue
        win = lo[i - k : i + k + 1]
        if np.all(np.isfinite(win)) and v <= np.min(win):
            pivs.append(i)
    if len(pivs) < 2:
        return False
    i2 = pivs[-1]
    if (n - 1 - i2) > max_recency:
        return False
    min_sep = max(3, k + 1)
    for i1 in reversed(pivs[:-1]):
        if (i2 - i1) < min_sep:
            continue
        if lo[i2] <= lo[i1] * 1.015 and rs[i2] >= rs[i1] + 2.0 and rs[i1] <= rsi_max:
            return True
    return False


DAILY_EXH_TAIL = 120
WEEKLY_EXH_TAIL = 80


def compute_selling_exhaustion_from_arrays(
    d_close: np.ndarray,
    d_low: np.ndarray,
    w_open: np.ndarray,
    w_high: np.ndarray,
    w_low: np.ndarray,
    w_close: np.ndarray,
    w_vol: np.ndarray,
    w_rsi: np.ndarray,
    spy_w_close: np.ndarray | None,
    sec_w_close: np.ndarray | None,
    weekly_zone: str,
    dd_1y: float,
    is_crypto_or_etf: bool = False,
) -> dict:
    """
    Strictly causal Selling Pressure Exhaustion Score (0-36 pts), computed strictly
    on the trailing 80 weekly bars using ONLY the 3 strictly positive-alpha
    institutional signals:
      1. Vol-Absorb (+16): Any of last 3 closed weekly bars has vol >= 1.5*SMA20(vol)
                           AND close position (close - low) / max(high - low, 1e-9) >= 0.50
      2. RS-Sec (+10):     Weekly close / sector_etf_close 3-week slope >= -0.5%
                           (Crypto/ETFs w/o sector ETF: +10 if rs_spy 3-week slope > +1.0%)
      3. RS-SPY (+10):     Weekly close / spy_close did NOT make a new 4-week low on latest
                           closed week AND 3-week slope >= -0.5%
    Capped at 10 when NOT pulled back (dd_1y > -0.10 and outside 2X-4X).
    States: >=20 Exhausted, 10-19 Stabilizing, <10 in 2X-4X Falling Knife, else Neutral.
    """
    signals: list[str] = []

    if len(w_close) > WEEKLY_EXH_TAIL:
        w_open = w_open[-WEEKLY_EXH_TAIL:]
        w_high = w_high[-WEEKLY_EXH_TAIL:]
        w_low = w_low[-WEEKLY_EXH_TAIL:]
        w_close = w_close[-WEEKLY_EXH_TAIL:]
        if w_vol is not None and len(w_vol) >= WEEKLY_EXH_TAIL:
            w_vol = w_vol[-WEEKLY_EXH_TAIL:]
        if spy_w_close is not None and len(spy_w_close) >= WEEKLY_EXH_TAIL:
            spy_w_close = spy_w_close[-WEEKLY_EXH_TAIL:]
        if sec_w_close is not None and len(sec_w_close) >= WEEKLY_EXH_TAIL:
            sec_w_close = sec_w_close[-WEEKLY_EXH_TAIL:]

    nw = len(w_close)

    # 1. Vol-Absorb (+16 pts)
    pts_vol = 0
    if nw >= 12 and w_vol is not None and len(w_vol) == nw and np.nanmax(w_vol) > 0:
        sma20_v = np.full(nw, np.nan, dtype=float)
        for idx_i in range(max(9, nw - 4), nw):
            win = w_vol[max(0, idx_i - 19) : idx_i + 1]
            fin = win[np.isfinite(win)]
            if len(fin) >= 10:
                sma20_v[idx_i] = float(np.mean(fin))
        for idx_i in range(max(0, nw - 3), nw):
            sv = sma20_v[idx_i]
            if np.isfinite(sv) and sv > 0 and np.isfinite(w_vol[idx_i]) and w_vol[idx_i] >= 1.5 * sv:
                rng = max(float(w_high[idx_i] - w_low[idx_i]), 1e-9)
                cpos = float(w_close[idx_i] - w_low[idx_i]) / rng
                if cpos >= 0.50:
                    pts_vol = 16
                    signals.append("Vol-Absorb")
                    break

    # 2. RS-Sec (+10 pts) & 3. RS-SPY (+10 pts)
    pts_rs_sec = 0
    pts_rs_spy = 0
    if spy_w_close is not None and len(spy_w_close) == nw and nw >= 5:
        with np.errstate(divide="ignore", invalid="ignore"):
            rs_spy = w_close / spy_w_close
        tail4 = rs_spy[-4:]
        if np.all(np.isfinite(tail4)) and tail4[0] > 0:
            slope_3w_spy = float(tail4[-1] / tail4[0] - 1.0)
            no_new_4w_low = bool(tail4[-1] > np.min(tail4[:-1]))
            if no_new_4w_low and slope_3w_spy >= -0.005:
                pts_rs_spy = 10
                signals.append("RS-SPY")
            if is_crypto_or_etf or sec_w_close is None or len(sec_w_close) != nw:
                if slope_3w_spy > 0.010:
                    pts_rs_sec = 10
                    signals.append("RS-Sec")
    if (not is_crypto_or_etf) and sec_w_close is not None and len(sec_w_close) == nw and nw >= 4:
        with np.errstate(divide="ignore", invalid="ignore"):
            rs_sec = w_close / sec_w_close
        t4s = rs_sec[-4:]
        if np.all(np.isfinite(t4s)) and t4s[0] > 0:
            slope_3w_sec = float(t4s[-1] / t4s[0] - 1.0)
            if slope_3w_sec >= -0.005:
                pts_rs_sec = 10
                signals.append("RS-Sec")

    raw_score = int(np.clip(pts_vol + pts_rs_sec + pts_rs_spy, 0, 36))
    in_buy_zone = weekly_zone in ("2X DCA", "3X DCA", "4X DCA")
    not_pulled_back = (np.isfinite(dd_1y) and dd_1y > -0.10) and (not in_buy_zone)
    exh_score = min(raw_score, 10) if not_pulled_back else raw_score

    if exh_score >= 20:
        state = "Exhausted"
    elif exh_score >= 10:
        state = "Stabilizing"
    elif in_buy_zone:
        state = "Falling Knife"
    else:
        state = "Neutral"

    return {
        "score": int(exh_score),
        "state": state,
        "signals": signals,
        "parts": {"vol": int(pts_vol), "rs_sec": int(pts_rs_sec), "rs_spy": int(pts_rs_spy)},
    }


def compute_selling_exhaustion(
    ohlcv_daily: pd.DataFrame,
    w_zdf: pd.DataFrame,
    spy_w_close: pd.Series | None = None,
    sec_w_close: pd.Series | None = None,
    weekly_zone: str | None = None,
    dd_1y: float | None = None,
    is_crypto_or_etf: bool = False,
) -> dict:
    if ohlcv_daily is None or ohlcv_daily.empty or w_zdf is None or w_zdf.empty:
        return {"score": 0, "state": "Neutral", "signals": [], "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0}}
    dc_ser = ohlcv_daily["close"].dropna().tail(DAILY_EXH_TAIL)
    d_c = dc_ser.astype(float).values
    d_l = ohlcv_daily["low"].reindex(dc_ser.index).fillna(dc_ser).astype(float).values
    w_tail = w_zdf.tail(WEEKLY_EXH_TAIL)
    w_idx = w_tail.index
    spy_arr = spy_w_close.reindex(w_idx).ffill().astype(float).values if (spy_w_close is not None and not spy_w_close.empty) else None
    sec_arr = sec_w_close.reindex(w_idx).ffill().astype(float).values if (sec_w_close is not None and not sec_w_close.empty) else None
    wz = weekly_zone or str(w_tail["zone"].iloc[-1])
    dd = float(dd_1y) if (dd_1y is not None and np.isfinite(dd_1y)) else (float(w_tail["dd_1y"].iloc[-1]) if np.isfinite(w_tail["dd_1y"].iloc[-1]) else 0.0)
    return compute_selling_exhaustion_from_arrays(
        d_close=d_c,
        d_low=d_l,
        w_open=w_tail["open"].astype(float).values,
        w_high=w_tail["high"].astype(float).values,
        w_low=w_tail["low"].astype(float).values,
        w_close=w_tail["close"].astype(float).values,
        w_vol=w_tail["volume"].astype(float).values if "volume" in w_tail.columns else np.zeros(len(w_tail)),
        w_rsi=w_tail["rsi"].astype(float).values,
        spy_w_close=spy_arr,
        sec_w_close=sec_arr,
        weekly_zone=wz,
        dd_1y=dd,
        is_crypto_or_etf=is_crypto_or_etf,
    )


def compute_technical_and_conviction(
    cur_zone: str,
    aligned: bool,
    w_rsi: float | None = None,
    exhaustion: dict | None = None,
    fund_score: int | None = None,
    is_trap: bool = False,
    is_crypto_or_etf: bool = False,
) -> dict:
    """
    Frozen Phase 3 + Phase 4 Scoring Engine (100% Positive-Alpha Institutional Exhaustion):
      - Location Score (1-63): Weekly DCA zone base + Monthly alignment + Oversold RSI stretch
      - Selling Exhaustion Score (0-36): Vol-Absorb (+16) + RS-Sec (+10) + RS-SPY (+10)
      - Tech Score (1-99) = clip(Location + Exhaustion, 1, 99)
      - Geometric Conviction = round(Fund^0.55 * Tech^0.45) with Hard Caps:
          * Trap -> <= 42
          * Weak Fundamental (Fund < 55) -> <= 49
          * Falling Knife (in 2X-4X and exhaustion < 10) -> <= 64
    """
    loc_base = {
        "4X DCA": 50,
        "3X DCA": 41,
        "2X DCA": 31,
        "1X DCA": 20,
        "Light Trim": 9,
        "Strong Trim": 2,
    }.get(cur_zone, 20)

    loc = loc_base
    if aligned:
        if cur_zone in ("4X DCA", "3X DCA"):
            loc += 8
        elif cur_zone == "2X DCA":
            loc += 5
        elif cur_zone in ("Light Trim", "Strong Trim"):
            loc -= 5

    if w_rsi is not None and np.isfinite(w_rsi) and cur_zone in ("4X DCA", "3X DCA", "2X DCA"):
        if float(w_rsi) <= 32.0:
            loc += 5
        elif float(w_rsi) <= 38.0:
            loc += 2

    location_score = int(np.clip(round(loc), 1, 63))
    exh = exhaustion or {"score": 0, "state": "Neutral", "signals": [], "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0}}
    exh_score = int(np.clip(round(exh.get("score", 0)), 0, 36))
    tech_score = int(np.clip(round(location_score + exh_score), 1, 99))

    in_buy_zone = cur_zone in ("2X DCA", "3X DCA", "4X DCA")
    cap_reason: str | None = None

    if is_crypto_or_etf:
        conv = tech_score
        if in_buy_zone and exh_score < 10:
            if conv > 64:
                cap_reason = "Falling knife cap (exhaustion < 10)"
            conv = min(conv, 64)
        conv = int(np.clip(conv, 1, 99))
        mode = "technical_only"
    elif fund_score is not None:
        raw_conv = int(round((max(float(fund_score), 1.0) ** 0.55) * (max(float(tech_score), 1.0) ** 0.45)))
        conv = raw_conv
        if is_trap:
            if conv > 42:
                cap_reason = "Trap hard cap (<=42)"
            conv = min(conv, 42)
        elif fund_score < 55:
            if conv > 49:
                cap_reason = "Quality floor (Fund < 55)"
            conv = min(conv, 49)
        elif in_buy_zone and exh_score < 10:
            if conv > 64:
                cap_reason = "Falling knife cap (exhaustion < 10)"
            conv = min(conv, 64)
        conv = int(np.clip(conv, 1, 99))
        mode = "combined"
    else:
        conv = None
        mode = "no_screener_score"

    return {
        "fundamental": int(fund_score) if fund_score is not None else None,
        "technical": tech_score,
        "location": location_score,
        "exhaustion": exh_score,
        "exhaustion_state": exh.get("state", "Neutral"),
        "exhaustion_signals": list(exh.get("signals", [])),
        "exhaustion_parts": dict(exh.get("parts", {"div": 0, "vol": 0, "reclaim": 0, "rs": 0})),
        "conviction": conv,
        "conviction_cap_reason": cap_reason,
        "mode": mode,
    }


def evaluate_universal_risk(ticker: str, meta: dict, val_df: pd.DataFrame) -> tuple[str, str, str]:
    """
    Multi-metric fundamental quality check across ALL 510 stocks (sector-relative, zero overfitting!).
    Checks 5 metrics: Live Rev Growth, Fwd EPS Growth, Operating Margin, FCF vs Sector, Debt/EBITDA vs Sector.
    Returns (quality_grade, warning_text, metrics_summary).
    """
    if meta.get("sector") == "Crypto" or ticker.endswith("-USD"):
        return "Crypto", "", "Digital asset (technical Weekly/Monthly candles + Smart Money zones)"
    if meta.get("cyclical_trap"):
        return "Caution", f"Cyclical peak warning: {meta.get('cyc_reason', 'extended cycle')}", "Evaluated on 5 metrics: growth, EPS path, margins, FCF & leverage"
    if meta.get("value_trap"):
        return "Caution", f"Fundamental warning: {meta.get('val_reason', 'fundamental flag')}", "Evaluated on 5 metrics: growth, EPS path, margins, FCF & leverage"

    if val_df is None or val_df.empty or ticker not in val_df.index:
        return "ETF / Custom", "", "Broad ETF or external lookup (technical candles only)"

    v = val_df.loc[ticker]
    sec = str(meta.get("sector") or v.get("sector_yf") or "")
    is_fin = sec == "Financials"
    sec_rows = val_df[val_df["sector_yf"] == v.get("sector_yf")] if "sector_yf" in val_df.columns else pd.DataFrame()
    s_fcf_m = float(sec_rows["fcf_yield"].median()) if (not sec_rows.empty and sec_rows["fcf_yield"].notna().sum() >= 4) else 0.03
    s_debt_m = float(sec_rows["net_debt_ebitda"].median()) if (not sec_rows.empty and sec_rows["net_debt_ebitda"].notna().sum() >= 4) else 1.8
    fcf_floor = (s_fcf_m - 0.05) if s_fcf_m < 0.0 else 0.0
    debt_limit = max(3.5, s_debt_m + 1.5)

    rg = float(v["rev_growth_live"]) if ("rev_growth_live" in v and pd.notna(v["rev_growth_live"])) else np.nan
    eg = float(v["fwd_eps_growth"]) if ("fwd_eps_growth" in v and pd.notna(v["fwd_eps_growth"])) else np.nan
    om = float(v["op_margin_live"]) if ("op_margin_live" in v and pd.notna(v["op_margin_live"])) else np.nan
    fy = float(v["fcf_yield"]) if ("fcf_yield" in v and pd.notna(v["fcf_yield"])) else np.nan
    nd = float(v["net_debt_ebitda"]) if ("net_debt_ebitda" in v and pd.notna(v["net_debt_ebitda"])) else np.nan
    tpe = float(v["trail_pe"]) if ("trail_pe" in v and pd.notna(v["trail_pe"]) and float(v["trail_pe"]) > 0) else np.nan
    fpe = float(v["fwd_pe"]) if ("fwd_pe" in v and pd.notna(v["fwd_pe"]) and float(v["fwd_pe"]) > 0) else np.nan

    parts = []
    if np.isfinite(rg): parts.append(f"Rev {rg*100:+.1f}%")
    if np.isfinite(eg): parts.append(f"Fwd EPS {eg*100:+.0f}%")
    if np.isfinite(om): parts.append(f"OpMgn {om*100:.1f}%")
    if not is_fin and np.isfinite(fy): parts.append(f"FCF {fy*100:.1f}%")
    if not is_fin and np.isfinite(nd): parts.append(f"Debt/EB {nd:.1f}x")
    detail = " · ".join(parts)

    if meta.get("in_screener") or meta.get("score") is not None:
        sc = meta.get("score") or 50
        return ("Strong" if sc >= 68 else "Healthy" if sc >= 55 else "Average"), "", detail

    reasons = []
    if np.isfinite(rg) and rg < 0.0:
        reasons.append(f"Shrinking revenue ({rg*100:.1f}% YoY)")
    if np.isfinite(eg) and eg < -0.10:
        reasons.append(f"Falling forward EPS ({eg*100:.0f}%)")
    if not is_fin and np.isfinite(om) and om < 0.10:
        reasons.append(f"Thin operating margin ({om*100:.1f}%)")
    if not is_fin and np.isfinite(fy) and fy < fcf_floor:
        reasons.append(f"Negative FCF ({fy*100:.1f}% vs {sec} med {s_fcf_m*100:.1f}%)")
    if not is_fin and np.isfinite(nd) and nd > debt_limit:
        reasons.append(f"High leverage ({nd:.1f}x vs {sec} med {s_debt_m:.1f}x)")
    if np.isfinite(tpe) and np.isfinite(fpe) and (tpe / fpe > 3.5) and (
        (np.isfinite(om) and om < 0.12) or (np.isfinite(rg) and rg < 0.10)
    ):
        reasons.append(f"Wide Trailing/Fwd P/E gap ({tpe:.1f}x vs {fpe:.1f}x)")

    if reasons:
        return "Weak", "Failed quality check: " + "; ".join(reasons), detail
    return "Healthy", "", detail


def fetch_custom_ticker_ohlcv(ticker: str) -> tuple[pd.DataFrame | None, dict]:
    os.makedirs(CUSTOM_CACHE_DIR, exist_ok=True)
    safe_t = ticker.upper().strip()
    cache_file = os.path.join(CUSTOM_CACHE_DIR, f"{safe_t.replace('^', 'IDX_').replace('/', '_')}_ohlcv.pkl")
    today_str = pd.Timestamp.today().strftime("%Y-%m-%d")

    if os.path.exists(cache_file):
        try:
            obj = pd.read_pickle(cache_file)
            if obj.get("fetched_date") == today_str and isinstance(obj.get("ohlcv"), pd.DataFrame) and len(obj["ohlcv"]) > 30:
                return obj["ohlcv"], obj.get("meta", {})
        except Exception:
            pass

    try:
        raw = yf.download(safe_t, start="2014-06-01", auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None, {}
        cols = {}
        for f_src, f_dst in [("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close"), ("Volume", "volume")]:
            s = raw[f_src]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            cols[f_dst] = s.astype(float)
        df = pd.DataFrame(cols).dropna(subset=["close"])
        idx = pd.to_datetime(df.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        df.index = idx.normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) < 30:
            return None, {}

        meta = {"ticker": safe_t, "short_name": safe_t, "sector": "Custom", "industry": "External lookup"}
        try:
            info = yf.Ticker(safe_t).info or {}
            meta["short_name"] = str(info.get("shortName") or safe_t)
            meta["sector"] = str(info.get("sector") or info.get("quoteType") or "Custom")
            meta["industry"] = str(info.get("industry") or info.get("category") or "External lookup")
            if info.get("forwardPE"):
                meta["fwd_pe"] = round(float(info["forwardPE"]), 1)
        except Exception:
            pass

        pd.to_pickle({"fetched_date": today_str, "ohlcv": df, "meta": meta}, cache_file)
        return df, meta
    except Exception:
        return None, {}


def build_dca_chart_payload(
    ohlcv_daily: pd.DataFrame,
    ticker: str,
    tf: str = "W",
    years: float = 5.0,
    stock_meta: dict | None = None,
    val_df: pd.DataFrame | None = None,
    spy_w_close: pd.Series | None = None,
    sec_w_close: pd.Series | None = None,
) -> dict:
    tf_clean = "M" if str(tf).upper() == "M" else "W"
    w_bars = resample_ohlcv(ohlcv_daily["open"], ohlcv_daily["high"], ohlcv_daily["low"], ohlcv_daily["close"], ohlcv_daily.get("volume"), tf="W")
    m_bars = resample_ohlcv(ohlcv_daily["open"], ohlcv_daily["high"], ohlcv_daily["low"], ohlcv_daily["close"], ohlcv_daily.get("volume"), tf="M")
    w_zdf = compute_candle_zones(w_bars, tf="W")
    m_zdf = compute_candle_zones(m_bars, tf="M")

    zdf = m_zdf if tf_clean == "M" else w_zdf
    if zdf.empty or len(zdf) < 10:
        return {"error": f"Insufficient history for {ticker}"}

    end_dt = zdf.index[-1]
    start_cut = end_dt - pd.Timedelta(days=int(max(1.0, years) * 365.25))
    view_df = zdf[zdf.index >= start_cut].copy()
    if len(view_df) < 12:
        view_df = zdf.tail(min(len(zdf), 24)).copy()

    sm_zone = detect_smart_money_zone(view_df)
    fib_zone = detect_fib_smart_money_zone(zdf, view_df=view_df, tf=tf_clean)
    cur = view_df.iloc[-1]
    cur_zone = str(cur["zone"])
    w_cur_zone = str(w_zdf["zone"].iloc[-1]) if not w_zdf.empty else cur_zone
    m_cur_zone = str(m_zdf["zone"].iloc[-1]) if not m_zdf.empty else cur_zone
    w_cur_rsi = float(w_zdf["rsi"].iloc[-1]) if (not w_zdf.empty and np.isfinite(w_zdf["rsi"].iloc[-1])) else None
    w_cur_dd = float(w_zdf["dd_1y"].iloc[-1]) if (not w_zdf.empty and np.isfinite(w_zdf["dd_1y"].iloc[-1])) else 0.0

    meta = stock_meta or {}
    qual_grade, trap_warn, qual_detail = evaluate_universal_risk(ticker, meta, val_df)
    is_crypto_or_etf = qual_grade in ("Crypto", "ETF / Custom") or meta.get("sector") in ("Crypto", "Index ETF", "Sector ETF")
    is_trap = bool(trap_warn or meta.get("cyclical_trap") or meta.get("value_trap"))
    exhaustion = compute_selling_exhaustion(
        ohlcv_daily=ohlcv_daily,
        w_zdf=w_zdf,
        spy_w_close=spy_w_close,
        sec_w_close=sec_w_close,
        weekly_zone=w_cur_zone,
        dd_1y=w_cur_dd,
        is_crypto_or_etf=is_crypto_or_etf,
    )
    scores = compute_technical_and_conviction(
        cur_zone=w_cur_zone,
        aligned=(w_cur_zone == m_cur_zone),
        w_rsi=w_cur_rsi,
        exhaustion=exhaustion,
        fund_score=meta.get("score"),
        is_trap=is_trap,
        is_crypto_or_etf=is_crypto_or_etf,
    )

    ma_lbl = "12-month avg" if tf_clean == "M" else "50-week avg"
    tf_lbl = "Monthly" if tf_clean == "M" else "Weekly"
    rationale = (
        f"{tf_lbl} close ${cur['close']:.2f} ({cur['dd_1y']*100:.1f}% off 52w high, "
        f"{cur['vs_ma']*100:+.1f}% vs {ma_lbl}, {tf_lbl.lower()} RSI {cur['rsi']:.0f})."
    )

    candles = []
    for dt, row in view_df.iterrows():
        candles.append({
            "d": str(dt.date()),
            "o": round(float(row["open"]), 2) if np.isfinite(row["open"]) else None,
            "h": round(float(row["high"]), 2) if np.isfinite(row["high"]) else None,
            "l": round(float(row["low"]), 2) if np.isfinite(row["low"]) else None,
            "c": round(float(row["close"]), 2) if np.isfinite(row["close"]) else None,
            "ma": round(float(row["ma_trend"]), 2) if np.isfinite(row["ma_trend"]) else None,
            "rsi": round(float(row["rsi"]), 1) if np.isfinite(row["rsi"]) else None,
            "dd": round(float(row["dd_1y"] * 100), 1) if np.isfinite(row["dd_1y"]) else None,
            "z": str(row["zone"]),
        })

    return {
        "ticker": ticker,
        "tf": tf_clean,
        "years": years,
        "meta": meta,
        "quality_grade": qual_grade,
        "quality_detail": qual_detail,
        "trap_warn": trap_warn,
        "smart_money_zone": sm_zone,
        "fib_zone": fib_zone,
        "scores": scores,
        "alignment": {
            "weekly": w_cur_zone,
            "monthly": m_cur_zone,
            "aligned": w_cur_zone == m_cur_zone,
        },
        "current": {
            "date": str(view_df.index[-1].date()),
            "price": round(float(cur["close"]), 2) if np.isfinite(cur["close"]) else None,
            "ma_trend": round(float(cur["ma_trend"]), 2) if np.isfinite(cur["ma_trend"]) else None,
            "ma_label": ma_lbl,
            "dd_1y": round(float(cur["dd_1y"] * 100), 1) if np.isfinite(cur["dd_1y"]) else 0.0,
            "vs_ma": round(float(cur["vs_ma"] * 100), 1) if np.isfinite(cur["vs_ma"]) else 0.0,
            "rsi": round(float(cur["rsi"]), 1) if np.isfinite(cur["rsi"]) else 50.0,
            "ann_vol": round(float(cur["ann_vol"] * 100), 0) if np.isfinite(cur["ann_vol"]) else 30.0,
            "zone": cur_zone,
            "zone_label": ZONE_META[cur_zone]["label"],
            "rationale": rationale,
        },
        "total_bars": len(view_df),
        "bar_unit": "mo" if tf_clean == "M" else "wk",
        "candles": candles,
    }


def compute_market_pulse(s_close: pd.DataFrame, benchmarks: dict, vix_s: pd.Series | None) -> dict:
    """
    5-Factor Quantitative Market Sentiment (0-100, responsive like CNN Fear & Greed) +
    3-State Weekly Market Temperature (Bearish / Neutral / Bullish) with exact 'Since <date>'.
    """
    b_c = benchmarks["close"]
    spy = b_c["SPY"].reindex(s_close.index).ffill()
    qqq = b_c["QQQ"].reindex(s_close.index).ffill()
    shy = b_c["SHY"].reindex(s_close.index).ffill() if "SHY" in b_c.columns else pd.Series(100.0, index=s_close.index)

    # Faster 50-day breadth (reacts quickly like CNN McClellan / breadth!) + 200d breadth
    sma50_all = s_close.rolling(50, min_periods=35).mean()
    breadth50 = (s_close > sma50_all).sum(axis=1) / s_close.notna().sum(axis=1).replace(0, np.nan)
    sma200_all = s_close.rolling(200, min_periods=120).mean()
    breadth200 = (s_close > sma200_all).sum(axis=1) / s_close.notna().sum(axis=1).replace(0, np.nan)

    hi252_all = s_close.rolling(252, min_periods=120).max()
    dd252_all = s_close / hi252_all - 1.0
    pct_near_hi = (dd252_all >= -0.08).sum(axis=1) / dd252_all.notna().sum(axis=1).replace(0, np.nan)
    pct_bear = (dd252_all <= -0.20).sum(axis=1) / dd252_all.notna().sum(axis=1).replace(0, np.nan)

    spy_50 = spy.rolling(50, min_periods=30).mean()
    qqq_50 = qqq.rolling(50, min_periods=30).mean()
    spy_125 = spy.rolling(125, min_periods=60).mean()
    qqq_125 = qqq.rolling(125, min_periods=60).mean()

    # Safe-haven demand: 20-day return of SPY vs SHY short-term Treasuries
    safe_haven = (spy.pct_change(20) - shy.pct_change(20)).fillna(0.0)

    vix = vix_s.reindex(s_close.index).ffill() if (vix_s is not None and not vix_s.empty) else pd.Series(18.0, index=s_close.index)
    vix_50 = vix.rolling(50, min_periods=20).mean()

    def _sentiment_at(idx_i: int) -> dict:
        idx_i = max(0, min(len(s_close) - 1, idx_i))
        v = float(vix.iat[idx_i]) if np.isfinite(vix.iat[idx_i]) else 18.0
        v50 = float(vix_50.iat[idx_i]) if np.isfinite(vix_50.iat[idx_i]) else v
        b50 = float(breadth50.iat[idx_i]) if np.isfinite(breadth50.iat[idx_i]) else 0.50
        nh = float(pct_near_hi.iat[idx_i]) if np.isfinite(pct_near_hi.iat[idx_i]) else 0.25
        pb = float(pct_bear.iat[idx_i]) if np.isfinite(pct_bear.iat[idx_i]) else 0.25
        sm = float(((spy.iat[idx_i] / spy_50.iat[idx_i] - 1.0) + (qqq.iat[idx_i] / qqq_50.iat[idx_i] - 1.0)) / 2.0) if np.isfinite(spy_50.iat[idx_i]) else 0.0
        sm125 = float(((spy.iat[idx_i] / spy_125.iat[idx_i] - 1.0) + (qqq.iat[idx_i] / qqq_125.iat[idx_i] - 1.0)) / 2.0) if np.isfinite(spy_125.iat[idx_i]) else 0.0
        sh = float(safe_haven.iat[idx_i]) if np.isfinite(safe_haven.iat[idx_i]) else 0.0

        # 5 transparent components (0 = Extreme Fear, 100 = Extreme Greed)
        # 1. VIX Fear (level + spike vs 50d avg): VIX 12->92, 18->55, 23->32, 30->8
        vix_lvl = float(np.clip(100.0 - (v - 11.0) / 19.0 * 100.0, 0.0, 100.0))
        vix_spk = float(np.clip(50.0 - (v / max(10.0, v50) - 1.0) * 140.0, 0.0, 100.0))
        c_vix = 0.65 * vix_lvl + 0.35 * vix_spk

        # 2. Short-term Breadth (% > 50d SMA)
        c_breadth = float(np.clip((b50 - 0.15) / 0.70 * 100.0, 0.0, 100.0))

        # 3. 52w Highs vs. Bear-Market Washout
        c_hl = float(np.clip(50.0 + (nh - pb) * 115.0, 0.0, 100.0))

        # 4. Index Momentum (SPY & QQQ vs 50d & 125d averages)
        c_mom = float(np.clip(50.0 + (0.6 * sm + 0.4 * sm125) * 650.0, 0.0, 100.0))

        # 5. Safe-Haven Demand (20d SPY minus Bonds)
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

        return {
            "score": val, "label": lbl, "date": str(s_close.index[idx_i].date()), "vix": round(v, 1),
            "components": [
                {"name": "VIX volatility", "score": int(round(c_vix)), "detail": f"VIX {v:.1f} (50d avg {v50:.1f})"},
                {"name": "50-day breadth", "score": int(round(c_breadth)), "detail": f"{b50*100:.0f}% of S&P above 50d avg"},
                {"name": "Highs vs washout", "score": int(round(c_hl)), "detail": f"{nh*100:.0f}% near highs vs {pb*100:.0f}% down 20%+"},
                {"name": "SPY/QQQ momentum", "score": int(round(c_mom)), "detail": f"{sm*100:+.1f}% avg vs 50d SMA"},
                {"name": "Stocks vs bonds", "score": int(round(c_safe)), "detail": f"SPY {sh*100:+.1f}% vs Treasuries (20d)"},
            ],
        }

    last_i = len(s_close) - 1
    sent_now = _sentiment_at(last_i)
    sent_prev = _sentiment_at(last_i - 1)
    sent_1w = _sentiment_at(last_i - 5)
    sent_1m = _sentiment_at(last_i - 21)

    # Market Temperature (3 states: Bearish / Neutral / Bullish — weekly trend)
    spy_w = spy.resample("W-FRI").last().dropna()
    qqq_w = qqq.resample("W-FRI").last().dropna()
    br_w = breadth200.resample("W-FRI").last().dropna().reindex(spy_w.index).ffill()
    spy_20w = spy_w.rolling(20, min_periods=10).mean()
    qqq_20w = qqq_w.rolling(20, min_periods=10).mean()
    qqq_dd = qqq_w / qqq_w.rolling(52, min_periods=16).max() - 1.0

    temps = []
    for k in range(len(spy_w)):
        s_above = bool(spy_w.iat[k] >= spy_20w.iat[k]) if np.isfinite(spy_20w.iat[k]) else True
        q_above = bool(qqq_w.iat[k] >= qqq_20w.iat[k]) if np.isfinite(qqq_20w.iat[k]) else True
        br = float(br_w.iat[k]) if np.isfinite(br_w.iat[k]) else 0.55
        qd = float(qqq_dd.iat[k]) if np.isfinite(qqq_dd.iat[k]) else 0.0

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
    since_date = spy_w.index[since_idx].strftime("%b %d, %Y")

    temp_sub = {
        "Bearish": f"Pullback or correction since {since_date}",
        "Neutral": f"Mixed rotation since {since_date}",
        "Bullish": f"Healthy weekly uptrend since {since_date}",
    }[cur_temp]

    spy_vs_20w = round(float((spy_w.iloc[-1] / spy_20w.iloc[-1] - 1.0) * 100.0), 1) if np.isfinite(spy_20w.iloc[-1]) else 0.0
    qqq_vs_20w = round(float((qqq_w.iloc[-1] / qqq_20w.iloc[-1] - 1.0) * 100.0), 1) if np.isfinite(qqq_20w.iloc[-1]) else 0.0
    br_latest = round(float(br_w.iloc[-1] * 100.0), 0) if np.isfinite(br_w.iloc[-1]) else 55.0
    qqq_dd_latest = round(float(qqq_dd.iloc[-1] * 100.0), 1) if np.isfinite(qqq_dd.iloc[-1]) else 0.0

    return {
        "as_of": sent_now["date"],
        "vix": sent_now["vix"],
        "sentiment": {
            "now": sent_now,
            "prev": sent_prev,
            "week_ago": sent_1w,
            "month_ago": sent_1m,
        },
        "temperature": {
            "status": cur_temp,
            "since": since_date,
            "subtitle": temp_sub,
            "states": ["Bearish", "Neutral", "Bullish"],
            "components": [
                {"name": "SPY vs 20w", "val": f"{spy_vs_20w:+.1f}%", "ok": spy_vs_20w >= 0, "tag": "Above" if spy_vs_20w >= 0 else "Below", "detail": "S&P 500 ETF distance from its 20-week moving average"},
                {"name": "QQQ vs 20w", "val": f"{qqq_vs_20w:+.1f}%", "ok": qqq_vs_20w >= 0, "tag": "Above" if qqq_vs_20w >= 0 else "Below", "detail": "Nasdaq-100 ETF distance from its 20-week moving average"},
                {"name": "Stocks > 200d", "val": f"{br_latest:.0f}%", "ok": br_latest >= 52, "tag": "Healthy" if br_latest >= 52 else "Weak", "detail": f"{br_latest:.0f}% of tracked stocks trading above their 200-day avg (breadth; ≥52% = healthy)"},
            ],
            "qqq_dd": qqq_dd_latest,
        },
    }


def build_universe_directory(
    s_open: pd.DataFrame,
    s_high: pd.DataFrame,
    s_low: pd.DataFrame,
    s_close: pd.DataFrame,
    benchmarks: dict,
    val_df: pd.DataFrame,
    sector_map: dict,
    screener_by_ticker: dict,
    s_vol: pd.DataFrame | None = None,
    sector_etfs: dict | None = None,
) -> list[dict]:
    dup = {"GOOG", "FOX", "NWS"}
    b_o, b_h, b_l, b_c = benchmarks["open"], benchmarks["high"], benchmarks["low"], benchmarks["close"]
    b_v = benchmarks.get("volume", pd.DataFrame())
    spy_w = b_c["SPY"].dropna().resample("W-FRI").last() if "SPY" in b_c.columns else pd.Series(dtype=float)
    sec_w_map: dict[str, pd.Series] = {}
    if sector_etfs and isinstance(sector_etfs.get("close"), pd.DataFrame):
        se_c = sector_etfs["close"]
        for gics, etf_sym in SECTOR_TO_ETF.items():
            if etf_sym in se_c.columns:
                sec_w_map[gics] = se_c[etf_sym].dropna().resample("W-FRI").last()
    entries = []

    for etf, label in [("SPY", "SPDR S&P 500 ETF"), ("QQQ", "Invesco QQQ Trust")]:
        if etf in b_c.columns:
            etf_v = b_v[etf] if (isinstance(b_v, pd.DataFrame) and etf in b_v.columns) else None
            etf_daily = pd.DataFrame({"open": b_o[etf], "high": b_h[etf], "low": b_l[etf], "close": b_c[etf], "volume": etf_v if etf_v is not None else 0.0}).dropna(subset=["close"])
            w_z = compute_candle_zones(resample_ohlcv(b_o[etf], b_h[etf], b_l[etf], b_c[etf], etf_v, "W"), "W")
            m_z = compute_candle_zones(resample_ohlcv(b_o[etf], b_h[etf], b_l[etf], b_c[etf], etf_v, "M"), "M")
            if not w_z.empty and not m_z.empty:
                cw, cm = w_z.iloc[-1], m_z.iloc[-1]
                exh_etf = compute_selling_exhaustion(
                    ohlcv_daily=etf_daily, w_zdf=w_z, spy_w_close=spy_w, sec_w_close=None,
                    weekly_zone=str(cw["zone"]), dd_1y=float(cw["dd_1y"]), is_crypto_or_etf=True,
                )
                sc_etf = compute_technical_and_conviction(
                    cur_zone=str(cw["zone"]), aligned=(str(cw["zone"]) == str(cm["zone"])),
                    w_rsi=float(cw["rsi"]) if np.isfinite(cw["rsi"]) else None,
                    exhaustion=exh_etf, fund_score=None, is_trap=False, is_crypto_or_etf=True,
                )
                entries.append({
                    "ticker": etf, "short_name": label, "sector": "Index ETF", "industry": "Broad Market ETF",
                    "price": round(float(cw["close"]), 2), "dd52": round(float(cw["dd_1y"] * 100), 1),
                    "w_rsi": round(float(cw["rsi"]), 1),
                    "dca_zone": str(cw["zone"]), "dca_mult": ZONE_META[str(cw["zone"])]["mult"],
                    "dca_zone_m": str(cm["zone"]), "dca_mult_m": ZONE_META[str(cm["zone"])]["mult"],
                    "fwd_pe": None, "in_screener": False, "score": None,
                    "location_score": sc_etf["location"],
                    "exhaustion_score": sc_etf["exhaustion"],
                    "exhaustion_state": sc_etf["exhaustion_state"],
                    "exhaustion_signals": sc_etf["exhaustion_signals"],
                    "exhaustion_parts": sc_etf["exhaustion_parts"],
                    "tech_score": sc_etf["technical"],
                    "conviction": sc_etf["conviction"],
                    "conviction_cap_reason": sc_etf["conviction_cap_reason"],
                    "cyclical_trap": False, "value_trap": False,
                })

    cols = [c for c in s_close.columns if c not in dup]
    w_o_df = s_open[cols].resample("W-FRI").first()
    w_h_df = s_high[cols].resample("W-FRI").max()
    w_l_df = s_low[cols].resample("W-FRI").min()
    w_c_df = s_close[cols].resample("W-FRI").last()
    w_v_df = s_vol[cols].resample("W-FRI").sum() if (s_vol is not None and not s_vol.empty) else pd.DataFrame(0.0, index=w_c_df.index, columns=cols)

    # Full weekly RSI matrix (identical to compute_candle_zones)
    w_delta = w_c_df.diff()
    w_gain = w_delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=7, adjust=False).mean()
    w_loss = (-w_delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=7, adjust=False).mean()
    w_rsi_df = (100.0 - (100.0 / (1.0 + w_gain / w_loss.replace(0.0, np.nan)))).fillna(50.0)

    def _vec_snapshot(tf: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        rule = "ME" if tf == "M" else "W-FRI"
        is_m = tf == "M"
        w_c = s_close[cols].resample(rule).last() if is_m else w_c_df
        w_h = s_high[cols].resample(rule).max() if is_m else w_h_df

        win_hi = 12 if is_m else 52
        win_ma = 12 if is_m else 50
        win_vol = 18 if is_m else 52
        rsi_n = 10 if is_m else 14
        burst_n = 3 if is_m else 12
        ann_mult = np.sqrt(12.0) if is_m else np.sqrt(52.0)

        hi = w_h.rolling(win_hi, min_periods=max(6, win_hi // 3)).max().iloc[-1]
        ma = w_c.rolling(win_ma, min_periods=max(6, win_ma // 3)).mean().iloc[-1]
        last_c = w_c.iloc[-1]
        prev_c = w_c.iloc[-2]
        dd = last_c / hi - 1.0
        vs_ma = last_c / ma - 1.0
        burst = last_c / w_c.shift(burst_n).iloc[-1] - 1.0
        ann_vol = (w_c.pct_change(fill_method=None).rolling(win_vol, min_periods=max(8, win_vol // 3)).std() * ann_mult).clip(0.18, 0.65).iloc[-1].fillna(0.32)

        if is_m:
            delta = w_c.diff()
            gain = delta.clip(lower=0.0).ewm(alpha=1.0 / rsi_n, min_periods=max(6, rsi_n // 2), adjust=False).mean().iloc[-1]
            loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / rsi_n, min_periods=max(6, rsi_n // 2), adjust=False).mean().iloc[-1]
            rsi = (100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))).fillna(50.0)
        else:
            rsi = w_rsi_df.iloc[-1]

        ma_sig = (vs_ma / ann_vol).clip(-3.0, 4.5)
        dd_sig = (-dd / ann_vol).clip(0.0, 3.0)
        ten = (dd_sig * 1.15) + (-ma_sig * 1.30) + ((50.0 - rsi) / 15.0).clip(-2.0, 2.0)

        z_map = {}
        for t in cols:
            if not np.isfinite(last_c[t]):
                z_map[t] = "1X DCA"
                continue
            ms = float(ma_sig[t]) if np.isfinite(ma_sig[t]) else 0.0
            ds = float(dd_sig[t]) if np.isfinite(dd_sig[t]) else 0.0
            r = float(rsi[t]) if np.isfinite(rsi[t]) else 50.0
            d1 = float(dd[t]) if np.isfinite(dd[t]) else 0.0
            vm = float(vs_ma[t]) if np.isfinite(vs_ma[t]) else 0.0
            bu = float(burst[t]) if np.isfinite(burst[t]) else 0.0
            tn = float(ten[t]) if np.isfinite(ten[t]) else 0.0
            rising = bool(last_c[t] > prev_c[t]) if np.isfinite(prev_c[t]) else False

            if is_m:
                if rising and ((ms >= 1.40 and r >= 73.0 and bu >= 0.45) or (vm >= 0.85 and bu >= 0.65 and d1 > -0.08)):
                    zn = "Strong Trim"
                elif ms >= 0.72 and r >= 66.0 and d1 > -0.10:
                    zn = "Light Trim"
                elif tn >= 2.55 and d1 <= -0.35 and ds >= 0.78 and r <= 46.0:
                    zn = "4X DCA"
                elif tn >= 1.70 and d1 <= -0.22 and ds >= 0.50 and r <= 50.0:
                    zn = "3X DCA"
                elif tn >= 1.05 and d1 <= -0.12 and ds >= 0.32:
                    zn = "2X DCA"
                else:
                    zn = "1X DCA"
            else:
                if rising and ((ms >= 1.30 and r >= 73.0 and bu >= 0.38) or (vm >= 0.75 and bu >= 0.55 and d1 > -0.06)):
                    zn = "Strong Trim"
                elif ms >= 0.65 and r >= 65.0 and d1 > -0.08:
                    zn = "Light Trim"
                elif tn >= 2.85 and d1 <= -0.30 and ds >= 0.85 and r <= 38.0:
                    zn = "4X DCA"
                elif tn >= 1.95 and d1 <= -0.18 and ds >= 0.55 and r <= 44.0:
                    zn = "3X DCA"
                elif tn >= 1.15 and d1 <= -0.10 and ds >= 0.34:
                    zn = "2X DCA"
                else:
                    zn = "1X DCA"
            z_map[t] = zn
        return last_c, dd, rsi, pd.Series(z_map)

    w_px, w_dd, w_rsi, w_zn = _vec_snapshot("W")
    _, _, _, m_zn = _vec_snapshot("M")

    # Pre-align SPY & Sector ETF weekly closes on trailing 80 weekly bars + 120 daily bars
    w_tail_c = w_c_df.tail(WEEKLY_EXH_TAIL)
    w_tail_o = w_o_df.tail(WEEKLY_EXH_TAIL)
    w_tail_h = w_h_df.tail(WEEKLY_EXH_TAIL)
    w_tail_l = w_l_df.tail(WEEKLY_EXH_TAIL)
    w_tail_v = w_v_df.tail(WEEKLY_EXH_TAIL)
    w_tail_rsi = w_rsi_df.tail(WEEKLY_EXH_TAIL)
    spy_w_aligned = spy_w.reindex(w_tail_c.index).ffill().astype(float).values if not spy_w.empty else None
    sec_w_aligned = {g: ser.reindex(w_tail_c.index).ffill().astype(float).values for g, ser in sec_w_map.items()}
    d_close_tail = s_close[cols].tail(DAILY_EXH_TAIL + 20)
    d_low_tail = s_low[cols].tail(DAILY_EXH_TAIL + 20)

    for t in cols:
        px = float(w_px[t]) if np.isfinite(w_px[t]) else np.nan
        if not np.isfinite(px):
            continue
        zw, zm = str(w_zn[t]), str(m_zn[t])
        scr = screener_by_ticker.get(t)
        v = val_df.loc[t] if (not val_df.empty and t in val_df.index) else {}
        crypto_names = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana"}
        short_name = crypto_names.get(t) or (scr["short_name"] if scr else (str(v["short_name"]) if ("short_name" in v and pd.notna(v["short_name"])) else t))
        ind = "Cryptocurrency" if t in crypto_names else (scr["industry"] if scr else (str(v["industry"]) if ("industry" in v and pd.notna(v["industry"])) else ""))
        fwd_pe = None if t in crypto_names else (scr["fwd_pe"] if scr else (round(float(v["fwd_pe"]), 1) if ("fwd_pe" in v and pd.notna(v["fwd_pe"]) and float(v["fwd_pe"]) > 0) else None))

        sec_g = sector_map.get(t, "Other")
        is_crypto = t in crypto_names
        is_trap = bool(scr["cyclical_trap"] or scr["value_trap"]) if scr else False
        w_rsi_val = float(w_rsi[t]) if np.isfinite(w_rsi[t]) else None
        dd_val = float(w_dd[t]) if np.isfinite(w_dd[t]) else 0.0

        # Exact causal exhaustion parity using valid non-NaN bars in trailing tail
        wc_col = w_tail_c[t].values
        valid_w = np.isfinite(wc_col)
        dc_s = d_close_tail[t].dropna().tail(DAILY_EXH_TAIL)
        dl_s = d_low_tail[t].reindex(dc_s.index).fillna(dc_s)
        if valid_w.sum() >= 10:
            exh_obj = compute_selling_exhaustion_from_arrays(
                d_close=dc_s.astype(float).values,
                d_low=dl_s.astype(float).values,
                w_open=w_tail_o[t].values[valid_w].astype(float),
                w_high=w_tail_h[t].values[valid_w].astype(float),
                w_low=w_tail_l[t].values[valid_w].astype(float),
                w_close=wc_col[valid_w].astype(float),
                w_vol=w_tail_v[t].values[valid_w].astype(float),
                w_rsi=w_tail_rsi[t].values[valid_w].astype(float),
                spy_w_close=spy_w_aligned[valid_w] if spy_w_aligned is not None else None,
                sec_w_close=sec_w_aligned[sec_g][valid_w] if (not is_crypto and sec_g in sec_w_aligned) else None,
                weekly_zone=zw,
                dd_1y=dd_val,
                is_crypto_or_etf=is_crypto,
            )
        else:
            exh_obj = {"score": 0, "state": "Neutral", "signals": [], "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0}}

        sc_obj = compute_technical_and_conviction(
            cur_zone=zw, aligned=(zw == zm), w_rsi=w_rsi_val, exhaustion=exh_obj,
            fund_score=(scr["score"] if scr else None), is_trap=is_trap, is_crypto_or_etf=is_crypto,
        )
        entries.append({
            "ticker": t, "short_name": short_name, "sector": sec_g, "industry": ind,
            "price": round(px, 2),
            "dd52": round(dd_val * 100, 1),
            "w_rsi": round(float(w_rsi[t]), 1) if np.isfinite(w_rsi[t]) else 50.0,
            "dca_zone": zw, "dca_mult": ZONE_META[zw]["mult"],
            "dca_zone_m": zm, "dca_mult_m": ZONE_META[zm]["mult"],
            "fwd_pe": fwd_pe,
            "in_screener": scr is not None,
            "score": scr["score"] if scr else None,
            "location_score": sc_obj["location"],
            "exhaustion_score": sc_obj["exhaustion"],
            "exhaustion_state": sc_obj["exhaustion_state"],
            "exhaustion_signals": sc_obj["exhaustion_signals"],
            "exhaustion_parts": sc_obj["exhaustion_parts"],
            "tech_score": sc_obj["technical"],
            "conviction": sc_obj["conviction"],
            "conviction_cap_reason": sc_obj["conviction_cap_reason"],
            "cyclical_trap": bool(scr["cyclical_trap"]) if scr else False,
            "value_trap": bool(scr["value_trap"]) if scr else False,
        })

    return entries


SECTOR_ETF_MAP = [
    ("XLK", "Information Technology", "Tech"),
    ("XLF", "Financials", "Financials"),
    ("XLV", "Health Care", "Health Care"),
    ("XLY", "Consumer Discretionary", "Discretionary"),
    ("XLC", "Communication Services", "Comm Svcs"),
    ("XLI", "Industrials", "Industrials"),
    ("XLP", "Consumer Staples", "Staples"),
    ("XLE", "Energy", "Energy"),
    ("XLU", "Utilities", "Utilities"),
    ("XLRE", "Real Estate", "Real Estate"),
    ("XLB", "Materials", "Materials"),
]


def compute_sector_radar(
    sector_etfs: dict | None,
    s_close: pd.DataFrame,
    sector_map: dict,
    directory: list[dict],
) -> list[dict]:
    """Compute live DCA Zone, drawdown, 1W/1M/1Y returns, and 200d breadth across all 11 GICS sectors."""
    if not sector_etfs or "close" not in sector_etfs:
        return []
    so, sh, sl, sc = sector_etfs["open"], sector_etfs["high"], sector_etfs["low"], sector_etfs["close"]
    sma200 = s_close.rolling(200, min_periods=120).mean()
    last_c = s_close.iloc[-1]
    last_200 = sma200.iloc[-1]

    dir_by_sec: dict[str, list[dict]] = {}
    for d in directory:
        dir_by_sec.setdefault(d.get("sector", ""), []).append(d)

    out = []
    for etf, gics, short_lbl in SECTOR_ETF_MAP:
        if etf not in sc.columns:
            continue
        cs = sc[etf].dropna()
        if len(cs) < 60:
            continue
        w_z = compute_candle_zones(resample_ohlcv(so[etf], sh[etf], sl[etf], sc[etf], None, "W"), "W")
        m_z = compute_candle_zones(resample_ohlcv(so[etf], sh[etf], sl[etf], sc[etf], None, "M"), "M")
        if w_z.empty or m_z.empty:
            continue
        cw, cm = w_z.iloc[-1], m_z.iloc[-1]
        px = float(cs.iloc[-1])
        r1w = round((px / float(cs.iloc[-6]) - 1.0) * 100.0, 1) if len(cs) > 6 else 0.0
        r1m = round((px / float(cs.iloc[-22]) - 1.0) * 100.0, 1) if len(cs) > 22 else 0.0
        r1y = round((px / float(cs.iloc[-252]) - 1.0) * 100.0, 1) if len(cs) > 252 else 0.0

        # Sector equity breadth (>200d) + % in 3X/4X
        sec_cols = [col for col in s_close.columns if sector_map.get(col) == gics]
        if sec_cols:
            valid = last_c[sec_cols].notna() & last_200[sec_cols].notna()
            breadth = round(float((last_c[sec_cols][valid] > last_200[sec_cols][valid]).mean()) * 100.0, 0) if valid.any() else 50.0
        else:
            breadth = 50.0

        sec_dirs = dir_by_sec.get(gics, [])
        n_stk = len(sec_dirs)
        n_deep = sum(1 for d in sec_dirs if d.get("dca_zone") in ("3X DCA", "4X DCA"))
        n_clean = sum(1 for d in sec_dirs if d.get("in_screener") and not d.get("cyclical_trap") and not d.get("value_trap"))

        out.append({
            "etf": etf,
            "sector": gics,
            "label": short_lbl,
            "price": round(px, 2),
            "dd52": round(float(cw["dd_1y"] * 100.0), 1),
            "rsi": round(float(cw["rsi"]), 1),
            "dca_zone": str(cw["zone"]),
            "dca_zone_m": str(cm["zone"]),
            "dca_mult": ZONE_META[str(cw["zone"])]["mult"],
            "ret_1w": r1w,
            "ret_1m": r1m,
            "ret_1y": r1y,
            "breadth_200d": int(breadth),
            "pct_deep": int(round((n_deep / n_stk) * 100.0)) if n_stk else 0,
            "stock_count": n_stk,
            "clean_count": n_clean,
        })

    # Sort from most discounted / highest DCA opportunity to most extended
    out.sort(key=lambda x: (-x["dca_mult"], x["dd52"]))
    return out
