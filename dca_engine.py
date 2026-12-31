r"""
DCA Optimizer Engine — Weekly & Monthly OHLC Candlestick Zones (4X / 3X / 2X / 1X / Light Trim / Strong Trim),
Smart Money Institutional Demand Zones, Universal Fundamental Risk Check across all 510 stocks,
and 5-Factor Market Pulse (Sentiment Gauge + Market Temperature Thermometer).
"""

import bisect
import math
import os
import weakref
from typing import Any
import numpy as np
import pandas as pd
from data_store import FUNDAMENTALS_PATH, HISTORY_METRICS_PATH, read_table, extra_tickers
from market_calendar import is_trading_day
import yfinance as yf


def _fclip(x: float, lo: float, hi: float) -> float:
    return hi if x > hi else (lo if x < lo else x)


# Per-object memo for derived arrays. Keyed by id() but verified through a weak reference, so a new
# Series/DataFrame that happens to reuse a freed object's id() (common in the long-running server)
# can never be served another object's cached data. Entries vanish when their object is freed.
_IDENTITY_CACHE: dict[tuple[str, int], tuple["weakref.ref[Any]", int, object]] = {}


def _identity_cache_get(tag: str, obj: Any) -> object | None:
    hit = _IDENTITY_CACHE.get((tag, id(obj)))
    if hit is not None and hit[0]() is obj and hit[1] == len(obj):
        return hit[2]
    return None


def _identity_cache_put(tag: str, obj: Any, value: object) -> None:
    key = (tag, id(obj))

    def _drop(ref: "weakref.ref[Any]", key: tuple[str, int] = key) -> None:
        cur = _IDENTITY_CACHE.get(key)
        if cur is not None and cur[0] is ref:
            _IDENTITY_CACHE.pop(key, None)

    try:
        ref = weakref.ref(obj, _drop)
    except TypeError:
        return
    _IDENTITY_CACHE[key] = (ref, len(obj), value)


def _align_series_ns(ser: pd.Series | None, target_ns: np.ndarray) -> np.ndarray | None:
    if ser is None or ser.empty:
        return None
    cached = _identity_cache_get("ser_ns", ser)
    if cached is not None:
        s_ns, s_vals = cached
    else:
        sc = ser.dropna()
        if sc.empty:
            return None
        s_ns = sc.index.values.astype("datetime64[ns]")
        s_vals = sc.astype(float).values
        _identity_cache_put("ser_ns", ser, (s_ns, s_vals))
    pos = np.searchsorted(s_ns, target_ns, side="right") - 1
    out = np.where(pos >= 0, s_vals[np.maximum(pos, 0)], np.nan)
    return out

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CUSTOM_CACHE_DIR = os.path.join(DATA_DIR, "custom_tickers")

# 6-tier zone labels. Labels describe price location only: the 2015-2026 backtest (review 9)
# found no zone predicts excess returns, so never phrase them as buy/sell instructions.
ZONE_META = {
    "4X DCA":      {"mult": 4.0,   "rank": 5, "label": "4X DCA · Deepest pullback vs own history"},
    "3X DCA":      {"mult": 3.0,   "rank": 4, "label": "3X DCA · Deep pullback"},
    "2X DCA":      {"mult": 2.0,   "rank": 3, "label": "2X DCA · Moderate pullback"},
    "1X DCA":      {"mult": 1.0,   "rank": 2, "label": "1X DCA · Normal range"},
    "Light Trim":  {"mult": -0.05, "rank": 1, "label": "Light Trim · Extended above trend"},
    "Strong Trim": {"mult": -0.15, "rank": 0, "label": "Strong Trim · Parabolic extension"},
}

# Shared sector overrides for key non-S&P growth leaders (single source of truth across web_app & screener)
EXTRA_SECTOR_OVERRIDES = {
    "SHOP": "Information Technology",
    "MELI": "Consumer Discretionary",
    "SPOT": "Communication Services",
    "ASML": "Information Technology",
    "ARM": "Information Technology",
    "NET": "Information Technology",
    "SNOW": "Information Technology",
    "ZS": "Information Technology",
    "TEAM": "Information Technology",
    "DUOL": "Consumer Discretionary",
}

# Single source of truth for Weekly ("W") and Monthly ("M") candle-zone windows & thresholds
ZONE_NAMES = np.array(["Strong Trim", "Light Trim", "1X DCA", "2X DCA", "3X DCA", "4X DCA"], dtype=object)
ZONE_PARAMS = {
    "W": {
        "win_hi": 52, "win_ma": 50, "win_vol": 52, "rsi_n": 14, "burst_n": 12,
        "ann_mult": math.sqrt(52.0),
        "st_ms": 1.30, "st_rsi": 73.0, "st_bu": 0.38,
        "st_vm": 0.75, "st_bu2": 0.55, "st_dd": -0.06,
        "lt_ms": 0.65, "lt_rsi": 65.0, "lt_dd": -0.08,
        "z4_ten": 2.85, "z4_dd": -0.30, "z4_ds": 0.85, "z4_rsi": 38.0,
        "z3_ten": 1.95, "z3_dd": -0.18, "z3_ds": 0.55, "z3_rsi": 44.0,
        "z2_ten": 1.15, "z2_dd": -0.10, "z2_ds": 0.34,
    },
    "M": {
        "win_hi": 12, "win_ma": 12, "win_vol": 18, "rsi_n": 10, "burst_n": 3,
        "ann_mult": math.sqrt(12.0),
        "st_ms": 1.40, "st_rsi": 73.0, "st_bu": 0.45,
        "st_vm": 0.85, "st_bu2": 0.65, "st_dd": -0.08,
        "lt_ms": 0.72, "lt_rsi": 66.0, "lt_dd": -0.10,
        "z4_ten": 2.55, "z4_dd": -0.35, "z4_ds": 0.78, "z4_rsi": 46.0,
        "z3_ten": 1.70, "z3_dd": -0.22, "z3_ds": 0.50, "z3_rsi": 50.0,
        "z2_ten": 1.05, "z2_dd": -0.12, "z2_ds": 0.32,
    },
}


def classify_zone_codes_np(
    ma_sig: np.ndarray,
    dd_sig: np.ndarray,
    rsi: np.ndarray,
    dd_1y: np.ndarray,
    vs_ma: np.ndarray,
    burst: np.ndarray,
    tension: np.ndarray,
    rising: np.ndarray,
    is_m: bool,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Shared vectorized NumPy zone classifier (1D or 2D arrays) using ZONE_PARAMS.
    Codes: 0=Strong Trim, 1=Light Trim, 2=1X DCA, 3=2X DCA, 4=3X DCA, 5=4X DCA.
    """
    p = ZONE_PARAMS["M" if is_m else "W"]
    fin = np.ones(np.shape(tension), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    zc = np.full(np.shape(tension), 2, dtype=np.int8)

    with np.errstate(invalid="ignore"):
        is_st = fin & rising & (
            ((ma_sig >= p["st_ms"]) & (rsi >= p["st_rsi"]) & (burst >= p["st_bu"]))
            | ((vs_ma >= p["st_vm"]) & (burst >= p["st_bu2"]) & (dd_1y > p["st_dd"]))
        )
        is_lt = fin & (~is_st) & (ma_sig >= p["lt_ms"]) & (rsi >= p["lt_rsi"]) & (dd_1y > p["lt_dd"])
        is_4x = fin & (tension >= p["z4_ten"]) & (dd_1y <= p["z4_dd"]) & (dd_sig >= p["z4_ds"]) & (rsi <= p["z4_rsi"])
        is_3x = fin & (~is_4x) & (tension >= p["z3_ten"]) & (dd_1y <= p["z3_dd"]) & (dd_sig >= p["z3_ds"]) & (rsi <= p["z3_rsi"])
        is_2x = fin & (~is_4x) & (~is_3x) & (tension >= p["z2_ten"]) & (dd_1y <= p["z2_dd"]) & (dd_sig >= p["z2_ds"])

    zc[is_st] = 0
    zc[is_lt] = 1
    zc[is_2x] = 3
    zc[is_3x] = 4
    zc[is_4x] = 5
    return zc


def entry_price(ohlcv: pd.DataFrame) -> float | None:
    """The price to wait for: the highest price that is Deep discount this week (the "entry zone" on the stock page).
    Found by moving the last weekly close down and asking `_eval_zone_bar_incremental`, which matches
    `compute_candle_zones` without recalculating the finished weeks at every step.
    None when it isn't there within 60% below today's price, or there are under 17 weeks."""
    d = ohlcv.dropna(subset=["close"])
    if d.empty:
        return None
    w = resample_ohlcv(d["open"], d["high"], d["low"], d["close"], d["volume"], "W")
    # The 1-year high needs win_hi // 3 weeks before compute_candle_zones gives a zone; the incremental one doesn't check.
    if len(w) < ZONE_PARAMS["W"]["win_hi"] // 3:
        return None
    c, h = w["close"].to_numpy(float), w["high"].to_numpy(float)
    rets = np.r_[np.nan, c[1:] / c[:-1] - 1.0]
    gains, losses, counts = _precompute_ewm_rsi_state(c, ZONE_PARAMS["W"]["rsi_n"])
    end = len(c) - 1
    last = float(d["close"].iloc[-1])

    def deep(price: float) -> bool:
        return _eval_zone_bar_incremental(c, h, rets, gains, losses, counts, end, price, h[end], is_m=False)[0] == "4X DCA"

    price = last
    above = None
    while not deep(price):  # 4% steps down, then halve the last step to within 0.1%
        above, price = price, price * 0.96
        if price < 0.4 * last:
            return None
    while above and above / price > 1.001:
        mid = (above + price) / 2
        price, above = (mid, above) if deep(mid) else (price, mid)
    return price


def classify_zone_scalar(
    ms: float,
    ds: float,
    rsi: float,
    dd_1y: float,
    vm: float,
    bu: float,
    tn: float,
    rising: bool,
    is_m: bool,
) -> str:
    """Shared O(1) scalar zone classifier using the exact same ZONE_PARAMS thresholds."""
    p = ZONE_PARAMS["M" if is_m else "W"]
    if rising and ((ms >= p["st_ms"] and rsi >= p["st_rsi"] and bu >= p["st_bu"]) or (vm >= p["st_vm"] and bu >= p["st_bu2"] and dd_1y > p["st_dd"])):
        return "Strong Trim"
    if ms >= p["lt_ms"] and rsi >= p["lt_rsi"] and dd_1y > p["lt_dd"]:
        return "Light Trim"
    if tn >= p["z4_ten"] and dd_1y <= p["z4_dd"] and ds >= p["z4_ds"] and rsi <= p["z4_rsi"]:
        return "4X DCA"
    if tn >= p["z3_ten"] and dd_1y <= p["z3_dd"] and ds >= p["z3_ds"] and rsi <= p["z3_rsi"]:
        return "3X DCA"
    if tn >= p["z2_ten"] and dd_1y <= p["z2_dd"] and ds >= p["z2_ds"]:
        return "2X DCA"
    return "1X DCA"


HIGH_52W_WINDOW_BARS = 252       # trading days in a year (stocks, ETFs, indices)
# Fewer daily closes than this and there is no "usual" price to compare with: the page shows "Too new to judge".
# The zone itself is still computed, so no score moves.
MIN_ZONE_HISTORY_BARS = 250
HIGH_52W_WINDOW_BARS_24_7 = 365  # crypto trades every day
HIGH_52W_MIN_BARS = 150


def closing_high_drawdown_pct(
    closes: pd.Series | np.ndarray | list,
    window: int = HIGH_52W_WINDOW_BARS,
    min_bars: int = HIGH_52W_MIN_BARS,
) -> float | None:
    """The site's single definition of "% off 52-week high", in percent (e.g. -12.3).

    Last close vs the highest *close* of the last `window` bars, on the same
    split/dividend-adjusted closes the screener uses (`smart_money_sniper`: close /
    rolling(252, min_periods=150).max() - 1). Display only: the DCA zone engine keeps its
    own intraday-high `dd_1y`, which feeds scoring and must not change with this.
    Returns None when there are fewer than `min_bars` valid closes in the window.
    """
    arr = np.asarray(closes, dtype=float)
    if arr.size == 0:
        return None
    arr = arr[-int(window):]
    valid = arr[np.isfinite(arr)]
    last = arr[-1]
    if valid.size < min(int(min_bars), int(window)) or not np.isfinite(last):
        return None
    hi = float(valid.max())
    if hi <= 0.0:
        return None
    return round((float(last) / hi - 1.0) * 100.0, 1)


def _dd52_or(dd52_pct: float | None, fallback_frac: Any, default: float | None = 0.0) -> float | None:
    """Closing-high drawdown, or the zone engine's dd_1y (a fraction) when history is too short."""
    if dd52_pct is not None:
        return dd52_pct
    try:
        f = float(fallback_frac)
    except (TypeError, ValueError):
        return default
    return round(f * 100.0, 1) if np.isfinite(f) else default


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
    p = ZONE_PARAMS["M" if is_m else "W"]

    win_hi = p["win_hi"]
    win_ma = p["win_ma"]
    win_vol = p["win_vol"]
    rsi_n = p["rsi_n"]
    burst_n = p["burst_n"]
    ann_mult = p["ann_mult"]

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
    rsi = rsi_from_wilder_avgs(gain, loss)

    ma_sigma = (vs_ma / ann_vol).clip(-3.0, 4.5)
    dd_sigma = (-dd_1y / ann_vol).clip(0.0, 3.0)
    tension = (dd_sigma * 1.15) + (-ma_sigma * 1.30) + ((50.0 - rsi) / 15.0).clip(-2.0, 2.0)

    zc = classify_zone_codes_np(
        ma_sig=ma_sigma.values,
        dd_sig=dd_sigma.values,
        rsi=rsi.values,
        dd_1y=dd_1y.values,
        vs_ma=vs_ma.values,
        burst=burst.values,
        tension=tension.values,
        rising=(c > c.shift(1)).values,
        is_m=is_m,
    )
    zones = ZONE_NAMES[zc]

    df["ma_trend"] = ma_trend
    df["dd_1y"] = dd_1y
    df["vs_ma"] = vs_ma
    df["rsi"] = rsi
    df["ann_vol"] = ann_vol
    df["tension"] = tension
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
    v_highs = vdf["high"].dropna()
    if v_highs.empty:
        return None
    hi_dt = v_highs.idxmax()
    try:
        hi_loc = full_zdf.index.get_loc(hi_dt)
        hi_idx = int(hi_loc.start if isinstance(hi_loc, slice) else hi_loc)
    except Exception:
        hi_idx = int(np.nanargmax(full_zdf["high"].values))

    if hi_idx < 2:
        return None

    highs = full_zdf["high"].values.astype(float)
    lows = full_zdf["low"].values.astype(float)
    swing_high = float(highs[hi_idx])
    if not np.isfinite(swing_high) or swing_high <= 0:
        return None

    is_m = str(tf).upper() == "M"
    # Progressively wider structural lookbacks strictly before swing_high
    base_lbs = [9, 15, 24, 36, 48, 60, 84, 120] if is_m else [39, 65, 104, 156, 208, 260, 364, 520]
    lookbacks = [lb for lb in base_lbs if lb < hi_idx] + [hi_idx]

    seen_lows: set[float] = set()
    chosen = None

    for idx_lb, lb in enumerate(lookbacks):
        lo_start = max(0, hi_idx - lb)
        if hi_idx <= lo_start:
            continue
        lo_slice = lows[lo_start : hi_idx]
        if len(lo_slice) == 0 or not np.any(np.isfinite(lo_slice)):
            continue
        lo_rel = int(np.nanargmin(lo_slice))
        swing_low = float(lo_slice[lo_rel])
        if not np.isfinite(swing_low) or swing_low <= 0 or swing_low >= swing_high:
            continue
        min_move = 0.20 if idx_lb == len(lookbacks) - 1 else 0.28
        if (swing_high / swing_low - 1.0) < min_move:
            continue
        # Dedupe only lows that were actually evaluated: a low rejected by the stricter 28% rule on a
        # shorter lookback must still get the relaxed 20% rule on the full-history lookback.
        lo_key = round(swing_low, 4)
        if lo_key in seen_lows:
            continue
        seen_lows.add(lo_key)

        rng = swing_high - swing_low
        fib_top = swing_high - 0.786 * rng
        fib_bot = swing_high - 0.843 * rng

        # Must be active/next support touching or underneath current price (never a broken level above price)
        if fib_bot <= cur_px:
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


def rsi_from_wilder_avgs(gain, loss):
    """
    RSI from Wilder average gain/loss (pandas Series or DataFrame from `ewm(alpha=1/n, adjust=False)`).
    Same rule as the incremental bar path (`_eval_zone_bar_incremental`): no losses -> 100 when there
    were gains (50 when the series is flat); warm-up bars (NaN averages) -> neutral 50.
    """
    has_loss = loss > 0.0
    rsi = 100.0 - (100.0 / (1.0 + gain / loss.where(has_loss)))
    rsi = rsi.where(has_loss, np.where(gain > 0.0, 100.0, 50.0))
    return rsi.where(gain.notna() & loss.notna(), 50.0)


DAILY_EXH_TAIL = 120
WEEKLY_EXH_TAIL = 80
_DEFAULT_DATA_CACHE: dict[str, tuple[float, object]] = {}


def _load_cached_pickle(filename: str):
    """Load and cache a data/*.pkl file by mtime so repeated chart calls avoid disk I/O."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        mtime = os.path.getmtime(path)
        cached = _DEFAULT_DATA_CACHE.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        obj = pd.read_pickle(path)
        _DEFAULT_DATA_CACHE[path] = (mtime, obj)
        return obj
    except Exception:
        return None


def _load_cached_table(path: str):
    """Load and cache a tracked Parquet table (data_store) by mtime."""
    if not os.path.exists(path):
        return None
    try:
        mtime = os.path.getmtime(path)
        cached = _DEFAULT_DATA_CACHE.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        obj = read_table(path)
        _DEFAULT_DATA_CACHE[path] = (mtime, obj)
        return obj
    except Exception:
        return None


def _get_grouped_fundamentals(fund_df: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """Return {ticker: sorted filings DataFrame}, memoized per DataFrame object (see _IDENTITY_CACHE)."""
    if fund_df is None:
        fund_df = _load_cached_table(FUNDAMENTALS_PATH)
    if fund_df is None or not isinstance(fund_df, pd.DataFrame) or fund_df.empty:
        return {}
    cached = _identity_cache_get("grouped_fund", fund_df)
    if cached is not None:
        return cached  # type: ignore[return-value]
    grouped: dict[str, pd.DataFrame] = {}
    for tk, g in fund_df.groupby("ticker"):
        grouped[str(tk)] = g.drop_duplicates(subset=["fye"], keep="last").sort_values("available_date").reset_index(drop=True)
    _identity_cache_put("grouped_fund", fund_df, grouped)
    return grouped


def compute_smooth_location(
    w_tension: float | None,
    m_tension: float | None = None,
    w_rsi: float | None = None,
    cur_zone: str = "1X DCA",
    aligned: bool = False,
) -> int:
    """
    Smooth continuous Location Score (1-63) from weekly tension, monthly tension alignment,
    and smooth weekly RSI stretch (42 -> 28). Matches [1..63] across Strong Trim -> 4X DCA
    without step jumps at discrete zone or alignment thresholds.
    """
    if w_tension is not None and math.isfinite(w_tension):
        wt = float(w_tension)
        mt = float(m_tension) if (m_tension is not None and math.isfinite(m_tension)) else 0.0
        wr = float(w_rsi) if (w_rsi is not None and math.isfinite(w_rsi)) else 50.0
        base = _fclip(22.5 + 6.4 * wt, 1.0, 50.0)
        w_pull = _fclip(wt / 2.5, 0.0, 1.0)
        m_pull = _fclip(mt / 2.2, 0.0, 1.0)
        w_heat = _fclip((-wt - 1.0) / 2.0, 0.0, 1.0)
        m_heat = _fclip((-mt - 1.0) / 2.0, 0.0, 1.0)
        align_adj = 8.0 * w_pull * m_pull - 5.0 * w_heat * m_heat
        rsi_adj = 5.0 * _fclip((42.0 - wr) / 14.0, 0.0, 1.0)
        return int(_fclip(round(base + align_adj + rsi_adj), 1, 63))

    loc = {
        "4X DCA": 50,
        "3X DCA": 41,
        "2X DCA": 31,
        "1X DCA": 20,
        "Light Trim": 9,
        "Strong Trim": 2,
    }.get(cur_zone, 20)
    if aligned:
        if cur_zone in ("4X DCA", "3X DCA"):
            loc += 8
        elif cur_zone == "2X DCA":
            loc += 5
        elif cur_zone in ("Light Trim", "Strong Trim"):
            loc -= 5
    if w_rsi is not None and np.isfinite(w_rsi):
        loc += 5.0 * float(np.clip((42.0 - float(w_rsi)) / 14.0, 0.0, 1.0))
    return int(np.clip(round(loc), 1, 63))


def build_causal_weekly_sequence(
    d_ns: np.ndarray,
    d_dow: np.ndarray,
    d_open: np.ndarray,
    d_high: np.ndarray,
    d_low: np.ndarray,
    d_close: np.ndarray,
    d_vol: np.ndarray,
    w_ns: np.ndarray,
    w_open: np.ndarray,
    w_high: np.ndarray,
    w_low: np.ndarray,
    w_close: np.ndarray,
    w_vol: np.ndarray,
    target_pos: int,
    win: int,
    spy_w_vals: np.ndarray | None = None,
    sec_w_vals: np.ndarray | None = None,
    spy_d_vals: np.ndarray | None = None,
    sec_d_vals: np.ndarray | None = None,
    tail_len: int = WEEKLY_EXH_TAIL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Shared Partial-Week Parity Helper (used by build_universe_directory, build_dca_chart_payload,
    and daily_score_series). For any target daily bar `target_pos` whose current W-FRI week has
    elapsed_bars < win (win = 7 if 7d/wk bars else 5, also covering 4-day holiday equity weeks),
    builds a rolling `win`-bar synthetic candle (sum vol, max high, min low, close at d,
    prev_close from win + 1 bars ago) and appends it onto completed W-FRI history strictly
    prior to that partial week.
    Returns (w_high, w_low, w_close, w_vol, w_prev_close, spy_seq, sec_seq).
    """
    d_val_ns = d_ns[target_pos]
    dow = int(d_dow[target_pos])
    days_to_fri = (4 - dow) % 7
    week_end_ns = d_val_ns + np.timedelta64(days_to_fri, "D")
    prev_fri_ns = week_end_ns - np.timedelta64(7, "D")

    hist_end = int(np.searchsorted(w_ns, prev_fri_ns, side="right"))
    wk_start_pos = int(np.searchsorted(d_ns[: target_pos + 1], prev_fri_ns, side="right"))
    elapsed_bars = (target_pos + 1) - wk_start_pos

    if elapsed_bars < win:
        keep_hist = max(0, tail_len - 1)
        h_start = max(0, hist_end - keep_hist)
        wh_hist = w_high[h_start:hist_end]
        wl_hist = w_low[h_start:hist_end]
        wc_hist = w_close[h_start:hist_end]
        wv_hist = w_vol[h_start:hist_end]

        n_h = len(wc_hist)
        if n_h > 0:
            prev_hist = np.empty(n_h, dtype=float)
            prev_hist[0] = float(w_close[h_start - 1]) if h_start > 0 else float(w_open[0])
            if n_h > 1:
                prev_hist[1:] = wc_hist[:-1]
        else:
            prev_hist = np.empty(0, dtype=float)

        s_start = max(0, target_pos + 1 - win)
        syn_o = float(d_open[s_start])
        syn_h = float(np.nanmax(d_high[s_start : target_pos + 1]))
        syn_l = float(np.nanmin(d_low[s_start : target_pos + 1]))
        syn_c = float(d_close[target_pos])
        syn_v = float(np.nansum(d_vol[s_start : target_pos + 1]))
        if s_start >= 1 and np.isfinite(d_close[s_start - 1]):
            syn_prev = float(d_close[s_start - 1])
        elif n_h > 0 and np.isfinite(wc_hist[-1]):
            syn_prev = float(wc_hist[-1])
        else:
            syn_prev = syn_o

        out_h = np.append(wh_hist, syn_h)
        out_l = np.append(wl_hist, syn_l)
        out_c = np.append(wc_hist, syn_c)
        out_v = np.append(wv_hist, syn_v)
        out_prev = np.append(prev_hist, syn_prev)

        out_spy = None
        if spy_w_vals is not None or spy_d_vals is not None:
            spy_hist = spy_w_vals[h_start:hist_end] if spy_w_vals is not None else np.full(n_h, np.nan, dtype=float)
            if spy_d_vals is not None and np.isfinite(spy_d_vals[target_pos]):
                spy_cur = float(spy_d_vals[target_pos])
            elif spy_w_vals is not None and hist_end < len(spy_w_vals):
                spy_cur = float(spy_w_vals[hist_end])
            else:
                spy_cur = float(spy_hist[-1]) if n_h > 0 else np.nan
            out_spy = np.append(spy_hist, spy_cur)

        out_sec = None
        if sec_w_vals is not None or sec_d_vals is not None:
            sec_hist = sec_w_vals[h_start:hist_end] if sec_w_vals is not None else np.full(n_h, np.nan, dtype=float)
            if sec_d_vals is not None and np.isfinite(sec_d_vals[target_pos]):
                sec_cur = float(sec_d_vals[target_pos])
            elif sec_w_vals is not None and hist_end < len(sec_w_vals):
                sec_cur = float(sec_w_vals[hist_end])
            else:
                sec_cur = float(sec_hist[-1]) if n_h > 0 else np.nan
            out_sec = np.append(sec_hist, sec_cur)

        return out_h, out_l, out_c, out_v, out_prev, out_spy, out_sec

    # Closed W-FRI week (elapsed_bars >= win)
    full_end = int(np.searchsorted(w_ns, week_end_ns, side="right"))
    f_start = max(0, full_end - tail_len)
    out_h = w_high[f_start:full_end]
    out_l = w_low[f_start:full_end]
    out_c = w_close[f_start:full_end]
    out_v = w_vol[f_start:full_end]
    n_f = len(out_c)
    if n_f > 0:
        out_prev = np.empty(n_f, dtype=float)
        out_prev[0] = float(w_close[f_start - 1]) if f_start > 0 else float(w_open[0])
        if n_f > 1:
            out_prev[1:] = out_c[:-1]
    else:
        out_prev = np.empty(0, dtype=float)
    out_spy = spy_w_vals[f_start:full_end] if spy_w_vals is not None else None
    out_sec = sec_w_vals[f_start:full_end] if sec_w_vals is not None else None
    return out_h, out_l, out_c, out_v, out_prev, out_spy, out_sec


def compute_falling_knife_cap(exh_score: int, in_buy_zone: bool) -> int:
    """
    Shared Falling Knife Conviction Cap (strictly prevents Exh < 10 Falling Knives from printing A+ 70+):
      - exh <= 0:      cap = 64
      - 0 < exh < 10:  cap = round(64 + (exh / 9.0) * 4)  (64 -> 68, strictly < 70)
      - 10 <= exh < 16: cap = round(70 + ((exh - 10) / 6.0) * 29)  (70 -> 99)
      - exh >= 16:     uncapped (99)
    """
    if not in_buy_zone or exh_score >= 16:
        return 99
    if exh_score <= 0:
        return 64
    if exh_score < 10:
        return int(round(64.0 + (float(exh_score) / 9.0) * 4.0))
    return int(round(70.0 + ((float(exh_score) - 10.0) / 6.0) * 29.0))


EXH_WEIGHTS: tuple[int, int, int] = (12, 12, 12)  # (Vol-Absorb, RS-Sec, RS-SPY), sum = 36


def _apportion_gated_parts(
    vol_f: float,
    rs_sec_f: float,
    rs_spy_f: float,
    dip_gate: float,
    target_total: int,
) -> dict[str, int]:
    """Scale raw sub-scores by dip_gate via largest-remainder apportionment so sum(parts) == target_total."""
    caps = EXH_WEIGHTS
    g = _fclip(float(dip_gate), 0.0, 1.0)
    scaled = (
        _fclip(float(vol_f) * g, 0.0, float(caps[0])),
        _fclip(float(rs_sec_f) * g, 0.0, float(caps[1])),
        _fclip(float(rs_spy_f) * g, 0.0, float(caps[2])),
    )
    floors = [int(math.floor(x)) for x in scaled]
    fracs = [scaled[i] - floors[i] for i in range(3)]
    rem = int(target_total) - sum(floors)
    if rem > 0:
        for idx in sorted(range(3), key=lambda i: (-fracs[i], -scaled[i], i)):
            if rem <= 0:
                break
            if floors[idx] < caps[idx]:
                floors[idx] += 1
                rem -= 1
    elif rem < 0:
        for idx in sorted(range(3), key=lambda i: (fracs[i], scaled[i], -i)):
            if rem >= 0:
                break
            if floors[idx] > 0:
                floors[idx] -= 1
                rem += 1
    return {"vol": floors[0], "rs_sec": floors[1], "rs_spy": floors[2]}


def compute_continuous_exhaustion_from_arrays(
    w_high: np.ndarray,
    w_low: np.ndarray,
    w_close: np.ndarray,
    w_vol: np.ndarray,
    w_prev_close: np.ndarray | None,
    spy_w_close: np.ndarray | None,
    sec_w_close: np.ndarray | None,
    weekly_zone: str,
    dd_1y: float,
    is_crypto_or_etf: bool = False,
    dip_gate: float = 1.0,
) -> dict:
    """
    Continuous 3-Signal Selling Pressure Exhaustion Score (0-36 pts, weights EXH_WEIGHTS = 12 / 12 / 12):
      1. Vol-Absorb (0-12): True Range close position (0.45 -> 0.78) * vol ratio (1.15x -> 1.60x SMA20),
                            with 3-week decay (1.0x / 0.75x / 0.50x) and floor-break invalidation
                            (prior bar zeroed if current_close < bar.low).
      2. RS-Sec (0-12):     Linear ramp on 3w RS-vs-Sector slope: 12 * clip((slope + 0.02) / 0.03, 0, 1)
                            (Crypto/ETFs without sector ETF: 12 * clip((slope_spy + 0.005) / 0.025, 0, 1)).
      3. RS-SPY (0-12):     12 * clip((slope_3w_spy + 0.02) / 0.03, 0, 1) * low_weight, where
                            low_weight = 0.5 + 0.5 * clip((rs_now / max(rs_4w_low, 1e-9) - 1) / 0.02, 0, 1).
    Returns both `raw_parts` and `gated_parts` (scaled by `dip_gate` so sum(gated_parts) == score).
    States: >=20 Exhausted, 10-19 Stabilizing, <10 in 2X-4X Falling Knife, else Neutral.
    """
    if len(w_close) > WEEKLY_EXH_TAIL:
        w_high = w_high[-WEEKLY_EXH_TAIL:]
        w_low = w_low[-WEEKLY_EXH_TAIL:]
        w_close = w_close[-WEEKLY_EXH_TAIL:]
        if w_vol is not None and len(w_vol) >= WEEKLY_EXH_TAIL:
            w_vol = w_vol[-WEEKLY_EXH_TAIL:]
        if w_prev_close is not None and len(w_prev_close) >= WEEKLY_EXH_TAIL:
            w_prev_close = w_prev_close[-WEEKLY_EXH_TAIL:]
        if spy_w_close is not None and len(spy_w_close) >= WEEKLY_EXH_TAIL:
            spy_w_close = spy_w_close[-WEEKLY_EXH_TAIL:]
        if sec_w_close is not None and len(sec_w_close) >= WEEKLY_EXH_TAIL:
            sec_w_close = sec_w_close[-WEEKLY_EXH_TAIL:]

    w_vol_max, w_sec_max, w_spy_max = float(EXH_WEIGHTS[0]), float(EXH_WEIGHTS[1]), float(EXH_WEIGHTS[2])
    nw = len(w_close)
    pts_vol_f = 0.0
    best_absorb_low: float | None = None
    if nw >= 12 and w_vol is not None and len(w_vol) == nw:
        cur_c = float(w_close[-1])
        cur_c_fin = math.isfinite(cur_c)
        for lag, decay in ((0, 1.0), (1, 0.75), (2, 0.50)):
            idx_i = (nw - 1) - lag
            if idx_i < 9:
                continue
            wv_i = float(w_vol[idx_i])
            if not math.isfinite(wv_i) or wv_i <= 0.0:
                continue
            lo_i = float(w_low[idx_i])
            if lag > 0 and cur_c_fin and math.isfinite(lo_i) and cur_c < lo_i:
                continue
            win_v = w_vol[max(0, idx_i - 19) : idx_i + 1]
            v_sum = 0.0
            v_cnt = 0
            for x in win_v:
                fx = float(x)
                if math.isfinite(fx):
                    v_sum += fx
                    v_cnt += 1
            if v_cnt < 10 or v_sum <= 0.0:
                continue
            sv = v_sum / v_cnt
            vol_ratio = wv_i / sv
            vol_f = _fclip((vol_ratio - 1.15) / 0.45, 0.0, 1.0)
            if vol_f <= 0.0:
                continue
            if w_prev_close is not None and math.isfinite(float(w_prev_close[idx_i])):
                prev_c = float(w_prev_close[idx_i])
            elif idx_i >= 1 and math.isfinite(float(w_close[idx_i - 1])):
                prev_c = float(w_close[idx_i - 1])
            else:
                prev_c = lo_i
            hi_i = float(w_high[idx_i])
            cl_i = float(w_close[idx_i])
            if not (math.isfinite(hi_i) and math.isfinite(lo_i) and math.isfinite(cl_i) and math.isfinite(prev_c)):
                continue
            tr_high = hi_i if hi_i > prev_c else prev_c
            tr_low = lo_i if lo_i < prev_c else prev_c
            tr_rng = tr_high - tr_low
            if tr_rng < 1e-9:
                tr_rng = 1e-9
            tr_cpos = (cl_i - tr_low) / tr_rng
            cpos_f = _fclip((tr_cpos - 0.45) / 0.33, 0.0, 1.0)
            bar_sc = w_vol_max * vol_f * cpos_f * decay
            if bar_sc > pts_vol_f:
                pts_vol_f = bar_sc
                if lo_i > 0.0:
                    best_absorb_low = lo_i

    pts_rs_sec_f = 0.0
    pts_rs_spy_f = 0.0
    if spy_w_close is not None and len(spy_w_close) == nw and nw >= 4:
        c0, c1, c2, c3 = float(w_close[-4]), float(w_close[-3]), float(w_close[-2]), float(w_close[-1])
        s0, s1, s2, s3 = float(spy_w_close[-4]), float(spy_w_close[-3]), float(spy_w_close[-2]), float(spy_w_close[-1])
        if (math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2) and math.isfinite(c3)
                and math.isfinite(s0) and math.isfinite(s1) and math.isfinite(s2) and math.isfinite(s3)
                and s0 > 0.0 and s1 > 0.0 and s2 > 0.0 and s3 > 0.0 and c0 > 0.0):
            r0, r1, r2, r3 = c0 / s0, c1 / s1, c2 / s2, c3 / s3
            slope_3w_spy = r3 / r0 - 1.0
            rs_4w_low = min(r0, r1, r2, r3)
            if rs_4w_low < 1e-9:
                rs_4w_low = 1e-9
            slope_f = _fclip((slope_3w_spy + 0.02) / 0.03, 0.0, 1.0)
            low_weight = 0.5 + 0.5 * _fclip((r3 / rs_4w_low - 1.0) / 0.02, 0.0, 1.0)
            pts_rs_spy_f = w_spy_max * slope_f * low_weight
            if is_crypto_or_etf or sec_w_close is None or len(sec_w_close) != nw:
                pts_rs_sec_f = w_sec_max * _fclip((slope_3w_spy + 0.005) / 0.025, 0.0, 1.0)

    if (not is_crypto_or_etf) and sec_w_close is not None and len(sec_w_close) == nw and nw >= 4:
        c0, c1, c2, c3 = float(w_close[-4]), float(w_close[-3]), float(w_close[-2]), float(w_close[-1])
        e0, e1, e2, e3 = float(sec_w_close[-4]), float(sec_w_close[-3]), float(sec_w_close[-2]), float(sec_w_close[-1])
        if (math.isfinite(c0) and math.isfinite(c1) and math.isfinite(c2) and math.isfinite(c3)
                and math.isfinite(e0) and math.isfinite(e1) and math.isfinite(e2) and math.isfinite(e3)
                and e0 > 0.0 and e1 > 0.0 and e2 > 0.0 and e3 > 0.0 and c0 > 0.0):
            slope_3w_sec = (c3 / e3) / (c0 / e0) - 1.0
            pts_rs_sec_f = w_sec_max * _fclip((slope_3w_sec + 0.02) / 0.03, 0.0, 1.0)

    pts_vol_i = int(round(pts_vol_f))
    pts_rs_sec_i = int(round(pts_rs_sec_f))
    pts_rs_spy_i = int(round(pts_rs_spy_f))

    raw_float = float(_fclip(pts_vol_f + pts_rs_sec_f + pts_rs_spy_f, 0.0, 36.0))
    raw_score = int(_fclip(round(raw_float), 0, 36))
    eff_gate = _fclip(float(dip_gate), 0.0, 1.0)
    gated_score = int(_fclip(round(raw_float * eff_gate), 0, 36))
    raw_parts = {"vol": pts_vol_i, "rs_sec": pts_rs_sec_i, "rs_spy": pts_rs_spy_i}
    raw_parts_f = {"vol": pts_vol_f, "rs_sec": pts_rs_sec_f, "rs_spy": pts_rs_spy_f}
    gated_parts = _apportion_gated_parts(pts_vol_f, pts_rs_sec_f, pts_rs_spy_f, eff_gate, gated_score)

    signals: list[str] = []
    if gated_parts["vol"] > 0:
        signals.append("Vol-Absorb")
    if gated_parts["rs_sec"] > 0:
        signals.append("RS-Sec")
    if gated_parts["rs_spy"] > 0:
        signals.append("RS-SPY")

    in_buy_zone = weekly_zone in ("2X DCA", "3X DCA", "4X DCA")
    if gated_score >= 20:
        state = "Exhausted"
    elif gated_score >= 10:
        state = "Stabilizing"
    elif in_buy_zone:
        state = "Falling Knife"
    else:
        state = "Neutral"

    return {
        "score": int(gated_score),
        "raw_score": raw_float,
        "state": state,
        "signals": signals,
        "parts": gated_parts,
        "raw_parts": raw_parts,
        "gated_parts": gated_parts,
        "raw_parts_f": raw_parts_f,
        "exh_weights": list(EXH_WEIGHTS),
        "exhaustion_capped": bool(eff_gate < 1.0 and raw_score > gated_score),
        "absorb_low": best_absorb_low,
    }


def compute_selling_exhaustion(
    ohlcv_daily: pd.DataFrame,
    w_zdf: pd.DataFrame,
    spy_w_close: pd.Series | None = None,
    sec_w_close: pd.Series | None = None,
    weekly_zone: str | None = None,
    dd_1y: float | None = None,
    is_crypto_or_etf: bool = False,
    spy_d_close: pd.Series | None = None,
    sec_d_close: pd.Series | None = None,
    target_pos: int | None = None,
) -> dict:
    """Compute causal continuous exhaustion using the shared partial-week parity helper."""
    if ohlcv_daily is None or ohlcv_daily.empty or w_zdf is None or w_zdf.empty:
        return {
            "score": 0, "state": "Neutral", "signals": [],
            "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0},
            "exhaustion_capped": False,
        }

    d_df = ohlcv_daily.dropna(subset=["close"])
    if d_df.empty:
        return {
            "score": 0, "state": "Neutral", "signals": [],
            "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0},
            "exhaustion_capped": False,
        }
    d_idx = d_df.index
    d_ns = d_idx.values.astype("datetime64[ns]")
    d_dow = d_idx.day_of_week.values
    win = 7 if bool((d_dow >= 5).any()) else 5
    pos = (len(d_df) - 1) if target_pos is None else int(target_pos)

    w_idx = w_zdf.index
    w_ns = w_idx.values.astype("datetime64[ns]")
    spy_w_vals = spy_w_close.reindex(w_idx).ffill().astype(float).values if (spy_w_close is not None and not spy_w_close.empty) else None
    sec_w_vals = sec_w_close.reindex(w_idx).ffill().astype(float).values if (sec_w_close is not None and not sec_w_close.empty) else None

    def _align_daily(ser: pd.Series | None) -> np.ndarray | None:
        if ser is None or ser.empty:
            return None
        s_clean = ser.dropna()
        if s_clean.empty:
            return None
        return s_clean.reindex(s_clean.index.union(d_idx)).ffill().reindex(d_idx).astype(float).values

    spy_d_vals = _align_daily(spy_d_close)
    sec_d_vals = _align_daily(sec_d_close)

    wh, wl, wc, wv, wp, spy_seq, sec_seq = build_causal_weekly_sequence(
        d_ns=d_ns,
        d_dow=d_dow,
        d_open=d_df["open"].fillna(d_df["close"]).astype(float).values,
        d_high=d_df["high"].fillna(d_df["close"]).astype(float).values,
        d_low=d_df["low"].fillna(d_df["close"]).astype(float).values,
        d_close=d_df["close"].astype(float).values,
        d_vol=d_df["volume"].fillna(0.0).astype(float).values if "volume" in d_df.columns else np.zeros(len(d_df), dtype=float),
        w_ns=w_ns,
        w_open=w_zdf["open"].astype(float).values,
        w_high=w_zdf["high"].astype(float).values,
        w_low=w_zdf["low"].astype(float).values,
        w_close=w_zdf["close"].astype(float).values,
        w_vol=w_zdf["volume"].astype(float).values if "volume" in w_zdf.columns else np.zeros(len(w_zdf), dtype=float),
        target_pos=pos,
        win=win,
        spy_w_vals=spy_w_vals,
        sec_w_vals=sec_w_vals,
        spy_d_vals=spy_d_vals,
        sec_d_vals=sec_d_vals,
        tail_len=WEEKLY_EXH_TAIL,
    )

    wz = weekly_zone or str(w_zdf["zone"].iloc[-1])
    dd = float(dd_1y) if (dd_1y is not None and np.isfinite(dd_1y)) else (float(w_zdf["dd_1y"].iloc[-1]) if np.isfinite(w_zdf["dd_1y"].iloc[-1]) else 0.0)
    return compute_continuous_exhaustion_from_arrays(
        w_high=wh,
        w_low=wl,
        w_close=wc,
        w_vol=wv,
        w_prev_close=wp,
        spy_w_close=spy_seq,
        sec_w_close=sec_seq,
        weekly_zone=wz,
        dd_1y=dd,
        is_crypto_or_etf=is_crypto_or_etf,
    )


def compute_technical_and_conviction(
    cur_zone: str,
    aligned: bool,
    w_rsi: float | None = None,
    exhaustion: dict | None = None,
    fund_score: int | float | None = None,
    is_trap: bool = False,
    is_crypto_or_etf: bool = False,
    w_tension: float | None = None,
    m_tension: float | None = None,
) -> dict:
    """
    Smooth Continuous Scoring Engine:
      - Location Score (1-63): Smoothly from weekly tension, monthly tension alignment, and weekly RSI (42 -> 28)
      - Selling Exhaustion Score (0-36): Vol-Absorb (0-12) + RS-Sec (0-12) + RS-SPY (0-12) per EXH_WEIGHTS,
        dip-gated by `dip_gate = clip((loc - 20) / 20, 0, 1)` so non-dips (Loc <= 20) get 0%
        and deep dips (Loc >= 40) keep 100%.
      - Tech Score (1-99) = clip(Location + Exhaustion, 1, 99)
      - Geometric Conviction = round(Fund^0.55 * Tech^0.45) with Smooth Guardrail Caps:
          * Trap -> <= 42
          * Quality Floor -> linear ramp 49 (at Fund=45) -> 99 (at Fund=55)
          * Falling Knife (in 2X-4X) -> Exh <= 0: 64; 0 < Exh < 10: 64..68 (<70);
            10 <= Exh < 16: 70..99; Exh >= 16: uncapped (99)
    """
    location_score = compute_smooth_location(
        w_tension=w_tension,
        m_tension=m_tension,
        w_rsi=w_rsi,
        cur_zone=cur_zone,
        aligned=aligned,
    )
    exh = exhaustion or {
        "score": 0, "raw_score": 0.0, "state": "Neutral", "signals": [],
        "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0},
        "raw_parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0},
        "gated_parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0},
        "exhaustion_capped": False,
    }
    raw_exh = float(exh["raw_score"]) if ("raw_score" in exh and exh["raw_score"] is not None) else float(exh.get("score", 0.0))
    dip_gate = _fclip((float(location_score) - 20.0) / 20.0, 0.0, 1.0)
    exh_score = int(_fclip(round(raw_exh * dip_gate), 0, 36))
    exh_capped = bool(dip_gate < 1.0 and round(raw_exh) > exh_score)
    tech_score = int(_fclip(location_score + exh_score, 1, 99))

    in_buy_zone = cur_zone in ("2X DCA", "3X DCA", "4X DCA")
    if exh_score >= 20:
        exh_state = "Exhausted"
    elif exh_score >= 10:
        exh_state = "Stabilizing"
    elif in_buy_zone:
        exh_state = "Falling Knife"
    else:
        exh_state = "Neutral"

    cap_reason: str | None = None
    fk_cap_val = compute_falling_knife_cap(exh_score, in_buy_zone)
    fk_reason = (
        f"Falling knife cap (Exh {exh_score} < 10, cap {fk_cap_val})"
        if exh_score < 10
        else f"Stabilizing ramp cap (Exh {exh_score} < 16, cap {fk_cap_val})"
    )

    if is_crypto_or_etf:
        conv = tech_score
        if in_buy_zone and exh_score < 16 and conv > fk_cap_val:
            cap_reason = fk_reason
            conv = fk_cap_val
        conv = int(_fclip(conv, 1, 99))
        mode = "technical_only"
    elif fund_score is not None:
        raw_conv = int(round((max(float(fund_score), 1.0) ** 0.55) * (max(float(tech_score), 1.0) ** 0.45)))
        conv = raw_conv
        if is_trap:
            if conv > 42:
                cap_reason = "Trap hard cap (<=42)"
            conv = min(conv, 42)
        else:
            qf_cap_val = int(round(49.0 + 50.0 * _fclip((float(fund_score) - 45.0) / 10.0, 0.0, 1.0))) if float(fund_score) < 55.0 else 99
            eff_cap = min(qf_cap_val, fk_cap_val)
            if conv > eff_cap:
                if qf_cap_val <= fk_cap_val and float(fund_score) < 55.0:
                    cap_reason = f"Quality floor (Fund {int(round(float(fund_score)))} < 55, cap {qf_cap_val})"
                else:
                    cap_reason = fk_reason
                conv = eff_cap
        conv = int(_fclip(conv, 1, 99))
        mode = "combined"
    else:
        conv = None
        mode = "no_screener_score"

    raw_parts_src = exh.get("raw_parts") or exh.get("parts") or {}
    raw_parts_clean = {
        "vol": int(round(raw_parts_src.get("vol", 0))),
        "rs_sec": int(round(raw_parts_src.get("rs_sec", 0))),
        "rs_spy": int(round(raw_parts_src.get("rs_spy", 0))),
    }
    rpf = exh.get("raw_parts_f")
    if isinstance(rpf, dict):
        gated_parts = _apportion_gated_parts(
            float(rpf.get("vol", 0.0)),
            float(rpf.get("rs_sec", 0.0)),
            float(rpf.get("rs_spy", 0.0)),
            dip_gate,
            exh_score,
        )
    else:
        gated_parts = _apportion_gated_parts(
            float(raw_parts_clean["vol"]),
            float(raw_parts_clean["rs_sec"]),
            float(raw_parts_clean["rs_spy"]),
            dip_gate,
            exh_score,
        )

    gated_signals: list[str] = []
    if gated_parts["vol"] > 0:
        gated_signals.append("Vol-Absorb")
    if gated_parts["rs_sec"] > 0:
        gated_signals.append("RS-Sec")
    if gated_parts["rs_spy"] > 0:
        gated_signals.append("RS-SPY")

    return {
        "fundamental": int(round(float(fund_score))) if fund_score is not None else None,
        "technical": tech_score,
        "location": location_score,
        "exhaustion": exh_score,
        "exhaustion_state": exh_state,
        "exhaustion_signals": gated_signals,
        "exhaustion_parts": gated_parts,
        "exhaustion_parts_raw": raw_parts_clean,
        "gated_parts": gated_parts,
        "raw_parts": raw_parts_clean,
        "exh_weights": list(EXH_WEIGHTS),
        "exhaustion_capped": exh_capped,
        "conviction": conv,
        "conviction_cap_reason": cap_reason,
        "mode": mode,
    }


PIT_CYCLICAL_PENALTY = 25.0
PIT_VALUE_TRAP_PENALTY = 18.0


def pit_trap_flags(
    rev_g: float,
    rev_g_prev: float,
    op_margin: float,
    ni: float,
    fcf: float,
    vs_3y_px: float,
    vs_self: float,
    is_fin: bool,
) -> tuple[bool, bool]:
    """
    Point-in-time analogs of the live trap guards in `smart_money_sniper.run_screener`, using only
    annual filings (available_date <= t) and prices up to t. Returns (cyclical_trap, value_trap).

    Cyclical (live: -25): extended price (> +125% vs 3Y median) with an expanded multiple
    (> +15% vs own history), or a > +150% revenue spike.
    Value (live: -18): distressed negative FCF (FCF < 0 with thin margin, losses or slow growth),
    sharp revenue deceleration (annual growth fell >= 12 pts to < 5%), or a slow-growth downtrend
    (revenue growth < 8% and price > 15% below its 3Y median).
    Live-only guards (leverage, forward EPS, estimate revisions, P/E gap) have no point-in-time data
    and are not reproduced, so history can still miss some live traps.
    """
    rg_ok = bool(np.isfinite(rev_g))
    cyc = bool(
        (np.isfinite(vs_3y_px) and vs_3y_px > 1.25 and np.isfinite(vs_self) and vs_self > 0.15)
        or (rg_ok and rev_g > 1.50)
    )
    val = False
    if (not is_fin) and np.isfinite(fcf) and fcf < 0.0:
        if (not np.isfinite(op_margin) or op_margin < 0.15) or (not np.isfinite(ni) or ni <= 0.0) or (not rg_ok or rev_g < 0.05):
            val = True
    if rg_ok and np.isfinite(rev_g_prev) and (rev_g_prev - rev_g >= 0.12) and rev_g < 0.05:
        val = True
    if rg_ok and rev_g < 0.08 and np.isfinite(vs_3y_px) and vs_3y_px < -0.15:
        val = True
    return cyc, val


def pit_quality_cap(score: float, op_margin: float, fcf_margin: float, health_pts: float, is_fin: bool) -> float:
    """Live thin-margin / weak-health cap (<= 60 for non-Financials) applied to a point-in-time score."""
    if is_fin:
        return score
    thin = bool(np.isfinite(op_margin) and op_margin < 0.12 and (not np.isfinite(fcf_margin) or fcf_margin < 0.08))
    weak = bool(int(round(health_pts)) < 6)
    return min(score, 60.0) if (thin or weak) else score


def compute_pit_fund_for_dates(
    ticker: str,
    target_dates: pd.DatetimeIndex,
    w_dates: pd.DatetimeIndex,
    w_close: np.ndarray,
    sector: str,
    fund_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal Point-in-Time (available_date <= t) Fundamental Score (1-99) and trap flag
    across `target_dates`. Returns (fund_arr, trap_arr) where fund_arr[i] is NaN if no filing
    exists with available_date <= target_dates[i]. Zero live-data leakage.
    """
    n_tgt = len(target_dates)
    out_fund = np.full(n_tgt, np.nan, dtype=float)
    out_trap = np.zeros(n_tgt, dtype=np.bool_)
    grouped = _get_grouped_fundamentals(fund_df)
    g = grouped.get(ticker)
    if g is None or g.empty or len(w_dates) == 0:
        return out_fund, out_trap

    avail = pd.to_datetime(g["available_date"]).values.astype("datetime64[ns]")
    rev = pd.to_numeric(g["revenue"], errors="coerce").values.astype(float)
    ni = pd.to_numeric(g["net_income"], errors="coerce").values.astype(float)
    fcf = pd.to_numeric(g["fcf"], errors="coerce").values.astype(float)
    opm = pd.to_numeric(g["op_margin"], errors="coerce").values.astype(float)
    fcfm = pd.to_numeric(g["fcf_margin"], errors="coerce").values.astype(float)
    rev_g = pd.to_numeric(g["rev_growth_yoy"], errors="coerce").values.astype(float)

    ni_g = np.full(len(g), np.nan, dtype=float)
    for k_i in range(1, len(g)):
        if np.isfinite(ni[k_i]) and np.isfinite(ni[k_i - 1]) and ni[k_i - 1] > 0:
            ni_g[k_i] = float(np.clip(ni[k_i] / ni[k_i - 1] - 1.0, -0.60, 1.20))

    is_fin = sector == "Financials"
    w_ns = w_dates.values.astype("datetime64[ns]")
    nw = len(w_ns)
    wf_idx = np.searchsorted(avail, w_ns, side="right") - 1
    # PIT constant-share approximation: data/fundamentals.parquet lacks historical share counts, so
    # price / (NI | Rev | FCF) assumes constant shares; buybacks, dilution, dividends
    # (auto_adjust=True), and ADR FX shifts are an inherent approximation of these PIT multiples.
    pe_proxy = np.full(nw, np.nan, dtype=float)
    ps_proxy = np.full(nw, np.nan, dtype=float)
    pf_proxy = np.full(nw, np.nan, dtype=float)
    valid_wf = (wf_idx >= 0) & np.isfinite(w_close) & (w_close > 0)
    for wi in np.where(valid_wf)[0]:
        fi = wf_idx[wi]
        if np.isfinite(ni[fi]) and ni[fi] > 0:
            pe_proxy[wi] = w_close[wi] / ni[fi]
        if np.isfinite(rev[fi]) and rev[fi] > 0:
            ps_proxy[wi] = w_close[wi] / rev[fi]
        if np.isfinite(fcf[fi]) and fcf[fi] > 0:
            pf_proxy[wi] = w_close[wi] / fcf[fi]

    # Precompute filing-level Pillars A, C, D and trap boolean (invariant between filings)
    # Aligned 1-to-1 with Live smart_money_sniper.py pillar scales while strictly causal (available_date <= t)
    n_fil = len(g)
    fil_g = np.zeros(n_fil, dtype=float)
    fil_h = np.zeros(n_fil, dtype=float)
    fil_d = np.zeros(n_fil, dtype=float)
    fil_rg = np.zeros(n_fil, dtype=float)

    for fi in range(n_fil):
        rg = rev_g[fi]
        ng = ni_g[fi]
        om = opm[fi]
        fm = fcfm[fi]
        ni_v = ni[fi]
        fcf_v = fcf[fi]

        rg_c = rg if np.isfinite(rg) else 0.0
        fil_rg[fi] = rg_c
        # Pillar A (exact Live formula)
        growth_sc = float(np.clip(rg_c * 14.0, 0.0, 4.2))
        eps_sc = float(np.clip((ng if np.isfinite(ng) else 0.0) * 3.5, -1.0, 1.4))
        fil_g[fi] = float(np.clip((growth_sc + max(0.0, eps_sc)) / 5.6 * 30.0, 0.0, 30.0))

        # Pillar C (exact Live qual_sc coefficients & margin/conversion nudges, calibrated denominator)
        fcf_to_ni = float(np.clip(fcf_v / ni_v, -0.5, 2.0)) if (not is_fin and np.isfinite(fcf_v) and np.isfinite(ni_v) and ni_v > 0) else np.nan
        om_hist = opm[: fi + 1]
        om_hist = om_hist[np.isfinite(om_hist)]
        om_tr = float(np.clip(om_hist[-1] - om_hist[0], -0.40, 0.40)) if len(om_hist) >= 2 else np.nan
        mgn_nudge = float(np.clip(om_tr * 5.0, -0.45, 0.35)) if np.isfinite(om_tr) else 0.0

        if is_fin:
            om_s = float(np.clip((om if np.isfinite(om) else 0.15) / 0.30, 0.0, 1.0)) * 2.6
            fil_h[fi] = float(np.clip((om_s + mgn_nudge) / 3.80 * 25.0, 0.0, 25.0))
        else:
            om_c = float(np.clip(om if np.isfinite(om) else 0.0, 0.0, 0.42))
            fm_c = float(np.clip(fm if np.isfinite(fm) else 0.0, 0.0, 0.35))
            qual_sc = om_c * 2.15 + fm_c * 1.60
            fcf_proxy = float(np.clip(fm_c * 3.2, 0.0, 1.15))
            conv_nudge = (0.30 if fcf_to_ni >= 0.90 else (0.0 if fcf_to_ni >= 0.65 else -0.45)) if np.isfinite(fcf_to_ni) else 0.0
            conv_den = 0.30 if np.isfinite(fcf_to_ni) else 0.0
            fil_h[fi] = float(np.clip((fcf_proxy + qual_sc + mgn_nudge + conv_nudge) / (3.35 + conv_den) * 25.0, 0.0, 25.0))

        # Pillar D (orthogonal to Pillar A: neutral Revision 4.5 + rev accel nudge + Margin Direction 0-3 + neutral Beats 1.5; full 0-15 scale)
        rg_hist = rev_g[: fi + 1]
        rg_hist = rg_hist[np.isfinite(rg_hist)]
        acc = 0.0
        if len(rg_hist) >= 2:
            acc = 1.5 if rg_hist[-1] >= rg_hist[-2] - 0.02 else (-1.5 if rg_hist[-1] < rg_hist[-2] - 0.10 else 0.0)
        mgn_dir = (3.0 if om_tr >= 0.03 else (1.5 if om_tr >= 0.0 else 0.0)) if np.isfinite(om_tr) else 1.5
        fil_d[fi] = float(np.clip(4.5 + acc + mgn_dir + 1.5, 0.0, 15.0))


    t_ns = target_dates.values.astype("datetime64[ns]")
    t_fidx = np.searchsorted(avail, t_ns, side="right") - 1
    t_widx = np.clip(np.searchsorted(w_ns, t_ns, side="right") - 1, 0, max(0, nw - 1))

    for i in range(n_tgt):
        fi = int(t_fidx[i])
        if fi < 0:
            continue
        wi = int(t_widx[i])
        lo_w = max(0, wi - 208)
        growth_gate = float(np.clip(0.70 + 0.30 * (fil_rg[fi] / 0.10), 0.50, 1.00))
        sv_parts = []
        for wt, arr_v in ((0.45, pe_proxy), (0.35, pf_proxy), (0.20, ps_proxy)):
            cur_v = arr_v[wi]
            if np.isfinite(cur_v) and cur_v > 0:
                hist_v = arr_v[lo_w : wi + 1]
                hist_v = hist_v[np.isfinite(hist_v) & (hist_v > 0)]
                if len(hist_v) >= 26:
                    med_v = float(np.median(hist_v))
                    if med_v > 0:
                        sv_parts.append((wt, float(np.clip(cur_v / med_v - 1.0, -0.75, 1.0))))
        vs_self = (sum(w * v for w, v in sv_parts) / sum(w for w, _ in sv_parts)) if sv_parts else 0.0
        px_3y = w_close[max(0, wi - 156) : wi + 1]
        px_3y = px_3y[np.isfinite(px_3y) & (px_3y > 0)]
        vs_3y_px = (float(w_close[wi]) / float(np.median(px_3y)) - 1.0) if (len(px_3y) >= 26 and np.isfinite(w_close[wi])) else 0.0
        self_sc = float(np.clip(-vs_self * 3.8, -1.8, 2.2)) * growth_gate
        stretch_pen = float(np.clip((vs_3y_px - 0.35) * 2.2, 0.0, 2.2)) if vs_self > -0.15 else 0.0
        cheap_base = 1.65 - stretch_pen
        pts_v = float(np.clip((cheap_base + self_sc * 1.45) / 7.2 * 30.0, 0.0, 30.0))
        cyc_tr, val_tr = pit_trap_flags(
            rev_g[fi], rev_g[fi - 1] if fi >= 1 else np.nan, opm[fi], ni[fi], fcf[fi],
            vs_3y_px if len(px_3y) >= 26 else np.nan, vs_self if sv_parts else np.nan, is_fin,
        )
        pen = -(PIT_CYCLICAL_PENALTY if cyc_tr else 0.0) - (PIT_VALUE_TRAP_PENALTY if val_tr else 0.0)
        out_trap[i] = bool(cyc_tr or val_tr)
        raw_sc = float(np.clip(round(fil_g[fi] + pts_v + fil_h[fi] + fil_d[fi] + pen), 1, 99))
        out_fund[i] = pit_quality_cap(raw_sc, opm[fi], fcfm[fi], fil_h[fi], is_fin)

    return out_fund, out_trap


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
    base = val_df.drop(index=list(extra_tickers()), errors="ignore")  # sector middles: original group only
    sec_rows = base[base["sector_yf"] == v.get("sector_yf")] if "sector_yf" in val_df.columns else pd.DataFrame()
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


def _precompute_ewm_rsi_state(closes: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute causal Wilder EWM gain/loss arrays so 1-step partial-bar RSI updates are exact."""
    n = len(closes)
    g_arr = np.zeros(n, dtype=float)
    l_arr = np.zeros(n, dtype=float)
    cnt_arr = np.zeros(n, dtype=np.int32)
    if n < 2:
        return g_arr, l_arr, cnt_arr
    alpha = 1.0 / float(period)
    g_ema = 0.0
    l_ema = 0.0
    cnt = 0
    started = False
    for i in range(1, n):
        d = closes[i] - closes[i - 1]
        if not np.isfinite(d):
            g_arr[i] = g_ema
            l_arr[i] = l_ema
            cnt_arr[i] = cnt
            continue
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        if not started:
            g_ema = g
            l_ema = l
            started = True
        else:
            g_ema = alpha * g + (1.0 - alpha) * g_ema
            l_ema = alpha * l + (1.0 - alpha) * l_ema
        cnt += 1
        g_arr[i] = g_ema
        l_arr[i] = l_ema
        cnt_arr[i] = cnt
    return g_arr, l_arr, cnt_arr


def _eval_zone_bar_incremental(
    hist_closes: np.ndarray,
    hist_highs: np.ndarray,
    hist_rets: np.ndarray,
    g_arr: np.ndarray,
    l_arr: np.ndarray,
    cnt_arr: np.ndarray,
    hist_end: int,
    cur_c: float,
    cur_h: float,
    is_m: bool,
) -> tuple[str, float, float, float]:
    """
    Exact O(1) incremental evaluation of `compute_candle_zones` for a partial/current bar
    appended onto completed bars `[:hist_end]`. Returns (zone, dd_1y, rsi, tension).
    """
    if (hist_end + 1) < 14 or not math.isfinite(cur_c) or cur_c <= 0.0:
        return "1X DCA", 0.0, 50.0, 0.0

    p = ZONE_PARAMS["M" if is_m else "W"]
    win_hi = p["win_hi"]
    win_ma = p["win_ma"]
    win_vol = p["win_vol"]
    rsi_n = p["rsi_n"]
    burst_n = p["burst_n"]
    ann_mult = p["ann_mult"]

    prev_c = float(hist_closes[hist_end - 1]) if hist_end > 0 else math.nan

    # high_1y: max of last (win_hi - 1) completed highs + cur_h
    hi_1y = cur_h if math.isfinite(cur_h) else 0.0
    for x in hist_highs[max(0, hist_end - (win_hi - 1)) : hist_end]:
        fx = float(x)
        if math.isfinite(fx) and fx > hi_1y:
            hi_1y = fx
    dd_1y = (cur_c / hi_1y - 1.0) if hi_1y > 0.0 else 0.0

    # ma_trend: mean of last (win_ma - 1) completed closes + cur_c
    ma_sum = cur_c
    n_ma = 1
    for x in hist_closes[max(0, hist_end - (win_ma - 1)) : hist_end]:
        fx = float(x)
        if math.isfinite(fx):
            ma_sum += fx
            n_ma += 1
    if n_ma >= max(6, win_ma // 3):
        ma_trend = ma_sum / float(n_ma)
        vs_ma = cur_c / ma_trend - 1.0
    else:
        vs_ma = math.nan

    burst = (cur_c / float(hist_closes[hist_end - burst_n]) - 1.0) if (hist_end >= burst_n and hist_closes[hist_end - burst_n] > 0.0) else math.nan

    # ann_vol: std of last (win_vol - 1) completed returns + current return
    r_sum = 0.0
    r_sum2 = 0.0
    r_n = 0
    for x in hist_rets[max(0, hist_end - (win_vol - 1)) : hist_end]:
        fx = float(x)
        if math.isfinite(fx):
            r_sum += fx
            r_sum2 += fx * fx
            r_n += 1
    if math.isfinite(prev_c) and prev_c > 0.0:
        cur_ret = cur_c / prev_c - 1.0
        r_sum += cur_ret
        r_sum2 += cur_ret * cur_ret
        r_n += 1
    if r_n >= max(8, win_vol // 3) and r_n >= 2:
        var = (r_sum2 - (r_sum * r_sum) / r_n) / (r_n - 1)
        if var < 0.0:
            var = 0.0
        ann_vol = _fclip(math.sqrt(var) * ann_mult, 0.18, 0.65)
    else:
        ann_vol = 0.32

    # Wilder RSI 1-step update
    min_p_rsi = max(6, rsi_n // 2)
    alpha = 1.0 / float(rsi_n)
    if hist_end > 0 and math.isfinite(prev_c):
        d = cur_c - prev_c
        g = d if d > 0.0 else 0.0
        l = -d if d < 0.0 else 0.0
        if cnt_arr[hist_end - 1] == 0:
            g_cur, l_cur, cnt_cur = g, l, 1
        else:
            g_cur = alpha * g + (1.0 - alpha) * float(g_arr[hist_end - 1])
            l_cur = alpha * l + (1.0 - alpha) * float(l_arr[hist_end - 1])
            cnt_cur = int(cnt_arr[hist_end - 1]) + 1
        if cnt_cur >= min_p_rsi:
            if l_cur <= 0.0:
                rsi = 100.0 if g_cur > 0.0 else 50.0
            else:
                rsi = 100.0 - 100.0 / (1.0 + g_cur / l_cur)
        else:
            rsi = 50.0
    else:
        rsi = 50.0

    if math.isfinite(vs_ma) and math.isfinite(dd_1y):
        ma_sigma = _fclip(vs_ma / ann_vol, -3.0, 4.5)
        dd_sigma = _fclip(-dd_1y / ann_vol, 0.0, 3.0)
        tension = (dd_sigma * 1.15) + (-ma_sigma * 1.30) + _fclip((50.0 - rsi) / 15.0, -2.0, 2.0)
        ms = ma_sigma
        ds = dd_sigma
        tn = tension
        ten_out = tension
    else:
        ms = 0.0
        ds = _fclip(-dd_1y / ann_vol, 0.0, 3.0) if math.isfinite(dd_1y) else 0.0
        tn = 0.0
        ten_out = 0.0

    rising = math.isfinite(prev_c) and cur_c > prev_c
    vm = vs_ma if math.isfinite(vs_ma) else 0.0
    bu = burst if math.isfinite(burst) else 0.0
    zn = classify_zone_scalar(ms, ds, rsi, dd_1y, vm, bu, tn, rising, is_m)

    return zn, float(dd_1y), float(rsi), float(ten_out)


def _fmt_usd_compact(x: float) -> str:
    ax = abs(float(x))
    if ax >= 1e9:
        return f"${ax / 1e9:.1f}B"
    if ax >= 1e6:
        return f"${ax / 1e6:.0f}M"
    return f"${ax:,.0f}"


def compute_balance_sheet_health(
    val_row: Any = None,
    fund_row: Any = None,
    is_fin: bool = False,
    is_crypto_or_etf: bool = False,
) -> dict:
    """
    Compute plain-English Balance Sheet Health strictly from cached valuations_full.parquet
    and fundamentals.parquet fields (respecting ADR fx_to_usd scaling).
    Returns {"status": "Net Cash" | "Healthy" | "High Debt" | "N/A", "detail": str}.
    """
    if is_crypto_or_etf:
        return {"status": "N/A", "detail": "Non-equity asset"}
    if is_fin:
        return {"status": "N/A", "detail": "Financial institution (graded on ROE)"}

    def _get(obj: Any, key: str) -> float:
        if obj is None:
            return float("nan")
        try:
            if isinstance(obj, dict):
                v = obj.get(key)
            elif hasattr(obj, "index") and key in obj.index:
                v = obj[key]
            else:
                return float("nan")
            if v is None or pd.isna(v):
                return float("nan")
            fv = float(v)
            return fv if math.isfinite(fv) else float("nan")
        except Exception:
            return float("nan")

    fx = _get(val_row, "fx_to_usd")
    if not math.isfinite(fx) or fx <= 0:
        fx = 1.0

    cash_raw = _get(val_row, "total_cash")
    debt_raw = _get(val_row, "total_debt")
    mcap = _get(val_row, "mcap")
    dte = _get(val_row, "debt_to_equity")  # yfinance reports in % (e.g. 84.3 = 0.84x)
    nd_eb = _get(val_row, "net_debt_ebitda")

    cash = cash_raw * fx if math.isfinite(cash_raw) else float("nan")
    debt = debt_raw * fx if math.isfinite(debt_raw) else float("nan")
    # Prefer GAAP Cashflow Statement FCF (converted to USD via fx_to_usd) over Yahoo info['freeCashflow']
    # levered-FCF distortions (e.g. MELI). Fallback val_row['fcf_live'] is already in USD (never re-multiply by fx).
    fcf_gaap = _get(fund_row, "fcf")
    if math.isfinite(fcf_gaap):
        fcf = fcf_gaap * fx
    else:
        fcf = _get(val_row, "fcf_live")

    # 1. Net Cash check (cash > debt or negative Net Debt / EBITDA)
    if math.isfinite(cash) and math.isfinite(debt) and cash > debt:
        return {"status": "Net Cash", "detail": f"{_fmt_usd_compact(cash - debt)} net cash"}
    if math.isfinite(nd_eb) and nd_eb < 0.0:
        return {"status": "Net Cash", "detail": f"Net Cash ({nd_eb:.1f}x EBITDA)"}

    # 2. Primary solvency gate for non-Financials: Net Debt / EBITDA
    if math.isfinite(nd_eb):
        if nd_eb <= 3.0:
            return {"status": "Healthy", "detail": f"Net Debt {nd_eb:.1f}x EBITDA"}
        if nd_eb > 3.5:
            return {"status": "High Debt", "detail": f"Net Debt {nd_eb:.1f}x EBITDA"}
        # Tie-breaker for 3.0 < nd_eb <= 3.5: nd_fcf <= 4.0 or dte < 80
        nd_fcf = (
            (debt - cash) / fcf
            if (math.isfinite(cash) and math.isfinite(debt) and math.isfinite(fcf) and fcf > 0.0)
            else float("nan")
        )
        if (math.isfinite(nd_fcf) and nd_fcf <= 4.0) or (math.isfinite(dte) and dte < 80.0):
            return {"status": "Healthy", "detail": f"Net Debt {nd_eb:.1f}x EBITDA"}
        return {"status": "High Debt", "detail": f"Net Debt {nd_eb:.1f}x EBITDA"}

    # 3. Fallback when Net Debt / EBITDA is unavailable: Net Debt / FCF, then D/E
    if math.isfinite(cash) and math.isfinite(debt):
        net_debt = debt - cash
        if math.isfinite(fcf) and fcf > 0.0:
            nd_fcf = net_debt / fcf
            if nd_fcf <= 3.0:
                return {"status": "Healthy", "detail": f"Net Debt {nd_fcf:.1f}x FCF"}
            if nd_fcf > 4.0:
                return {"status": "High Debt", "detail": f"Net Debt {nd_fcf:.1f}x FCF"}
            if math.isfinite(dte) and dte < 80.0:
                return {"status": "Healthy", "detail": f"Net Debt {nd_fcf:.1f}x FCF"}
            return {"status": "High Debt", "detail": f"Net Debt {nd_fcf:.1f}x FCF"}
        if math.isfinite(fcf) and fcf <= 0.0 and net_debt > 0.0:
            material = (
                (math.isfinite(mcap) and mcap > 0.0 and (net_debt / mcap) > 0.05)
                or net_debt > 5e7
                or (math.isfinite(dte) and dte > 80.0)
            )
            if material:
                return {"status": "High Debt", "detail": f"{_fmt_usd_compact(net_debt)} net debt · Neg FCF"}
            return {"status": "Healthy", "detail": f"{_fmt_usd_compact(net_debt)} net debt (low)"}
    if math.isfinite(dte):
        st = "Healthy" if dte <= 80.0 else "High Debt"
        return {"status": st, "detail": f"Debt/Equity {dte:.0f}%"}
    return {"status": "N/A", "detail": "Balance sheet data unavailable"}


def _finite_or_none(v: Any) -> float | None:
    """A float rounded to 1 decimal, or None when missing / NaN / infinite."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, 1) if math.isfinite(x) else None


def loss_years_4y(rows: list[dict] | None) -> int:
    """How many of the (up to 4) annual periods in `extract_financials_4y` rows had negative net income."""
    n = 0
    for r in (rows or [])[-4:]:
        ni = r.get("ni") if isinstance(r, dict) else None
        if isinstance(ni, (int, float)) and math.isfinite(ni) and ni < 0:
            n += 1
    return n


def fcf_negative_last(rows: list[dict] | None, is_fin: bool = False, ttm: dict | None = None) -> bool:
    """True when free cash flow was negative over the last 12 months (`ttm`, from `extract_financials_ttm`),
    or, when that number is missing, in the latest reported year of `extract_financials_4y` rows.
    Banks and insurers (`is_fin`) are skipped: their cash flow is not comparable. Missing data gives False.
    The stock page repeats this rule in JS (`fcfNegLast` in web_ui.html); tests/test_adds_ui.py keeps them equal."""
    if is_fin:
        return False
    fcf = (ttm or {}).get("fcf")
    if not (isinstance(fcf, (int, float)) and math.isfinite(fcf)):
        last = rows[-1] if rows else None
        fcf = last.get("fcf") if isinstance(last, dict) else None
    return isinstance(fcf, (int, float)) and math.isfinite(fcf) and fcf < 0


STRONG_SETUP_DROP = 0.20        # close must be at least 20% under the earlier low
STRONG_SETUP_CONV_GAIN = 5      # Conviction must be at least 5 points above where it was at that low
STRONG_SETUP_LOOKBACK = (4, 26)  # weeks t-26 .. t-4 hold the earlier low


def strong_setup_flag(weekly_close, weekly_conv, zone) -> bool:
    """"Strong setup": Deep discount now, price well under its earlier low, and Conviction rising since that low.

    All three must hold on the last weekly bar t: (a) zone is '4X DCA'; (b) close[t] is at least 20% below the
    lowest close of weeks t-26..t-4; (c) Conviction[t] is at least 5 points above Conviction in that lowest week.
    Needs 27 bars and a Conviction number on both weeks, else False. Display tag only: it never changes a score."""
    if zone != "4X DCA":
        return False
    n = len(weekly_close)
    lo_back, hi_back = STRONG_SETUP_LOOKBACK[0], STRONG_SETUP_LOOKBACK[1]
    if n < hi_back + 1 or len(weekly_conv) != n:
        return False
    t = n - 1
    best_i, best_c = -1, None
    for i in range(t - hi_back, t - lo_back + 1):
        c = weekly_close[i]
        if isinstance(c, (int, float)) and math.isfinite(c) and c > 0 and (best_c is None or c < best_c):
            best_i, best_c = i, c
    cur = weekly_close[t]
    if best_c is None or not (isinstance(cur, (int, float)) and math.isfinite(cur)):
        return False
    if cur > best_c * (1.0 - STRONG_SETUP_DROP):
        return False
    c_now, c_then = weekly_conv[t], weekly_conv[best_i]
    if c_now is None or c_then is None:
        return False
    return (c_now - c_then) >= STRONG_SETUP_CONV_GAIN


def annualised_vol(closes, window: int = 252) -> float | None:
    """Annualised standard deviation of daily returns over the last `window` returns (needs at least 120)."""
    vals = [float(c) for c in closes if c is not None and math.isfinite(float(c)) and float(c) > 0]
    vals = vals[-(window + 1):]
    if len(vals) < 121:
        return None
    rets = np.diff(np.log(vals))
    return float(np.std(rets, ddof=1) * math.sqrt(252))


def volatility_thirds(vols: dict, extra: frozenset = frozenset()) -> dict:
    """Split {ticker: annualised vol} into thirds by rank: lowest third 's' (steady), middle 'n', top 'v' (volatile).
    Tickers in `extra` don't move the cuts: each gets the third it would fall in among the others."""
    items = sorted(((v, t) for t, v in vols.items() if v is not None and math.isfinite(v)))
    base = [x for x in items if x[1] not in extra] or items
    n = len(base)
    third = lambda i: ("s", "n", "v")[min(2, i * 3 // n)]
    out = {t: third(i) for i, (_, t) in enumerate(base)}
    out.update({t: third(bisect.bisect_left(base, (v, t))) for v, t in items if t not in out})
    return out


def _fx_to_usd(ticker: str, val_df: pd.DataFrame | None) -> float:
    """Reporting-currency to USD rate from the valuations table (1.0 when unknown)."""
    if val_df is not None and not val_df.empty and ticker in val_df.index and "fx_to_usd" in val_df.columns:
        try:
            fx = float(val_df.loc[ticker, "fx_to_usd"])
            if math.isfinite(fx) and fx > 0:
                return fx
        except Exception:
            pass
    return 1.0


def extract_financials_4y(
    ticker: str,
    fund_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
) -> list[dict]:
    """
    Extract up to the last 4 annual financial periods (year, rev, ni, fcf, margin_pct)
    strictly from cached data/fundamentals.parquet, applying the same ADR fx_to_usd scaling
    used by compute_balance_sheet_health.
    """
    grouped = _get_grouped_fundamentals(fund_df)
    g = grouped.get(ticker)
    if g is None or g.empty:
        return []

    fx = _fx_to_usd(ticker, val_df)

    g_clean = g.drop_duplicates(subset=["fye"], keep="last").sort_values("fye")
    rows: list[dict] = []
    for _, r in g_clean.iterrows():
        rev = pd.to_numeric(r.get("revenue"), errors="coerce")
        ni = pd.to_numeric(r.get("net_income"), errors="coerce")
        fcf = pd.to_numeric(r.get("fcf"), errors="coerce")
        opm = pd.to_numeric(r.get("op_margin"), errors="coerce")
        if not (pd.notna(rev) or pd.notna(ni)):
            continue
        fye_ts = pd.to_datetime(r.get("fye"), errors="coerce")
        if pd.isna(fye_ts):
            continue
        rows.append({
            "year": int(fye_ts.year),
            "rev": round(float(rev) * fx) if pd.notna(rev) and math.isfinite(float(rev)) else None,
            "ni": round(float(ni) * fx) if pd.notna(ni) and math.isfinite(float(ni)) else None,
            "fcf": round(float(fcf) * fx) if pd.notna(fcf) and math.isfinite(float(fcf)) else None,
            "margin_pct": round(float(opm) * 100.0, 1) if pd.notna(opm) and math.isfinite(float(opm)) else None,
        })
    return rows[-4:]


def extract_financials_ttm(
    ticker: str,
    fund_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
    ttm_map: dict | None = None,
) -> dict | None:
    """Last-12-months numbers in USD, only when they run past the latest fiscal year. Used by the business
    bar and the cash and loss warnings. Never appended to `extract_financials_4y`."""
    t = (_get_history_ttm() if ttm_map is None else ttm_map).get(ticker)
    g = _get_grouped_fundamentals(fund_df).get(ticker)
    if not t or g is None or g.empty:
        return None
    has = pd.to_numeric(g.get("revenue"), errors="coerce").notna() | pd.to_numeric(g.get("net_income"), errors="coerce").notna()
    last_fye = pd.to_datetime(g.loc[has, "fye"], errors="coerce").max()
    end = pd.to_datetime(t.get("end"), errors="coerce")
    # Within 45 days of the year end, the fiscal year already is the last 12 months.
    if pd.isna(last_fye) or pd.isna(end) or (end - last_fye).days <= 45:
        return None
    fx = _fx_to_usd(ticker, val_df)
    out = {k: round(float(t[k]) * fx) if pd.notna(t.get(k)) else None for k in ("rev", "ni", "fcf")}
    if all(v is None for v in out.values()):
        return None
    # Up to two quarters past the year end, most of the 12 months is still that year: see `business_basis`.
    early = {"early": True} if (end - last_fye).days <= 200 else {}
    return {"end": end.strftime("%Y-%m-%d"), **out, **early}


def compute_dilution_warning(share_cagr_val: float | None, is_pct: bool = True, sh_yoy: float | None = None) -> bool:
    """True when the 3-year share growth is above +3.0%/yr OR the last 12 months (`sh_yoy`) is above +3.0%.

    Both numbers must be in the same unit (`is_pct`: percent, else fractions)."""
    limit = 3.0 if is_pct else 0.03
    for raw in (share_cagr_val, sh_yoy):
        if raw is None:
            continue
        try:
            v = float(raw)
        except Exception:
            continue
        if math.isfinite(v) and v > limit:
            return True
    return False


def daily_rsi_matrix(close_df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Daily Wilder RSI for every column, computed the same way as the chart path
    (`compute_daily_rsi_and_bull_div`): missing days are dropped before differencing, so a gap
    in one ticker's history gives the same RSI in the Universe list and on the chart.
    Cells with no close (or fewer than 7 price changes) are NaN.
    """
    vals = close_df.to_numpy(dtype=float, na_value=np.nan)
    out = np.full(vals.shape, np.nan, dtype=float)
    min_p = max(6, period // 2)
    for j in range(vals.shape[1]):
        col = vals[:, j]
        fin = np.isfinite(col)
        if int(fin.sum()) < 2:
            continue
        g_arr, l_arr, cnt_arr = _precompute_ewm_rsi_state(col[fin], period)
        safe_l = np.where(l_arr > 0.0, l_arr, 1.0)
        r = np.where(l_arr > 0.0, 100.0 - 100.0 / (1.0 + g_arr / safe_l), np.where(g_arr > 0.0, 100.0, 50.0))
        out[fin, j] = np.where(cnt_arr >= min_p, r, np.nan)
    return pd.DataFrame(out, index=close_df.index, columns=close_df.columns)


def compute_daily_rsi_and_bull_div(
    d_close: np.ndarray,
    d_low: np.ndarray | None = None,
    rsi_series: np.ndarray | None = None,
) -> tuple[float | None, bool]:
    """
    Compute Wilder 14-day Daily RSI and strictly causal Bullish RSI Divergence:
      - Within the last 30 trading days, price makes a lower swing low (or within 1%)
        while Daily RSI makes a higher swing low (+2.5 RSI pts higher), with >= 5 trading
        days separation and current daily_rsi <= 45.
      - Both lows must be confirmed swing lows (a later bar printed a higher low), so the
        signal never fires on the still-falling latest bar.
    """
    c = np.asarray(d_close, dtype=float)
    fin_c = np.isfinite(c)
    if int(fin_c.sum()) < 15:
        return None, False

    if rsi_series is None:
        c_v = c[fin_c]
        l_v = np.asarray(d_low, dtype=float)[fin_c] if d_low is not None else c_v
        l_v = np.where(np.isfinite(l_v), l_v, c_v)
        n = len(c_v)
        g_arr, l_arr, cnt_arr = _precompute_ewm_rsi_state(c_v, 14)
        rsi_v = np.full(n, np.nan, dtype=float)
        for i in range(n):
            if cnt_arr[i] >= 7:
                if l_arr[i] <= 0.0:
                    rsi_v[i] = 100.0 if g_arr[i] > 0.0 else 50.0
                else:
                    rsi_v[i] = 100.0 - 100.0 / (1.0 + g_arr[i] / l_arr[i])
    else:
        c_v = c[fin_c]
        l_v = np.asarray(d_low, dtype=float)[fin_c] if d_low is not None else c_v
        l_v = np.where(np.isfinite(l_v), l_v, c_v)
        rsi_v = np.asarray(rsi_series, dtype=float)[fin_c]
        n = len(c_v)

    cur_rsi = float(rsi_v[-1]) if (n > 0 and math.isfinite(rsi_v[-1])) else float("nan")
    if not math.isfinite(cur_rsi):
        return None, False
    daily_rsi = round(cur_rsi, 1)

    if daily_rsi > 45.0 or n < 15:
        return daily_rsi, False

    win_n = min(30, n)
    seg_l = l_v[-win_n:]
    seg_r = rsi_v[-win_n:]
    if int(np.isfinite(seg_r).sum()) < 10:
        return daily_rsi, False

    # Strictly causal local swing lows within the 30-day window
    pivots: list[int] = []
    for i in range(1, win_n - 1):
        if not (math.isfinite(seg_l[i]) and math.isfinite(seg_r[i])):
            continue
        lo_nb = seg_l[max(0, i - 2) : min(win_n, i + 3)]
        if seg_l[i] <= seg_l[i - 1] and seg_l[i] <= seg_l[i + 1] and seg_l[i] <= float(np.nanmin(lo_nb)) + 1e-12:
            pivots.append(i)
    # The latest bar is never a pivot: a low is only confirmed once a later bar closes with a higher
    # low. Counting today's bar made Bull Div fire on any falling stock whose RSI had eased off.

    bull_div = False
    for idx_b in range(len(pivots) - 1, 0, -1):
        p2 = pivots[idx_b]
        if p2 < win_n - 8:
            break  # only active recent second lows
        for idx_a in range(idx_b - 1, -1, -1):
            p1 = pivots[idx_a]
            if (p2 - p1) < 5:
                continue
            # Ensure p2 is a genuine swing/double low (not a higher low after a deeper washout,
            # and not already invalidated by a >1% breakdown after p2)
            span_min = float(np.nanmin(seg_l[p1:]))
            if (
                seg_l[p2] <= seg_l[p1] * 1.01
                and seg_l[p2] <= span_min * 1.01
                and seg_r[p2] >= seg_r[p1] + 2.5
            ):
                bull_div = True
                break
        if bull_div:
            break

    return daily_rsi, bull_div


# --- One A+ rule -----------------------------------------------------------------------------
# A+ = qualified setup, no trap, Conviction >= 70, Exhaustion >= 10. Every Python copy goes through
# `is_full_aplus`. The history ("PIT") version of "qualified" below skips the live-only forward P/E cap,
# so a past dot can include a setup the screener's valuation cap would have rejected. The thresholds
# mirror smart_money_sniper (tests/test_scoring_audit_fixes.py pins them equal).
APLUS_MIN_CONVICTION = 70
APLUS_MIN_EXHAUSTION = 10
QUAL_MIN_PRICE = 5.0
QUAL_MIN_DOLLAR_VOL = 10_000_000.0
QUAL_MIN_DRAWDOWN = -0.15
QUAL_MIN_REV_GROWTH = 0.00
QUAL_MIN_OP_MARGIN = 0.15
QUAL_MIN_FCF_MARGIN = 0.10


def is_full_aplus(qualified: bool, is_trap: bool, conviction, exhaustion) -> bool:
    """The single Python A+ rule (the JS copy is `isFullAplus` in web_ui.html)."""
    if conviction is None or exhaustion is None:
        return False
    return bool(qualified) and (not is_trap) and int(conviction) >= APLUS_MIN_CONVICTION and int(exhaustion) >= APLUS_MIN_EXHAUSTION


def pit_fund_ok_for_dates(
    target_dates: pd.DatetimeIndex,
    ticker: str,
    sector: str,
    fund_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """
    Point-in-time analog of the screener's `fund_ok` (latest filing with available_date <= t):
    revenue growth >= 0, net income > 0, and operating margin >= 15% or FCF margin >= 10%.
    Financials need ROE in the live check, which history lacks, so they use operating margin only.
    A missing growth number counts as not OK (live falls back to a live growth estimate).
    """
    out = np.zeros(len(target_dates), dtype=np.bool_)
    g = _get_grouped_fundamentals(fund_df).get(ticker)
    if g is None or g.empty or len(target_dates) == 0:
        return out
    avail = pd.to_datetime(g["available_date"]).values.astype("datetime64[ns]")
    order = np.argsort(avail, kind="stable")
    avail = avail[order]
    rev_g = pd.to_numeric(g["rev_growth_yoy"], errors="coerce").values.astype(float)[order]
    opm = pd.to_numeric(g["op_margin"], errors="coerce").values.astype(float)[order]
    fcfm = pd.to_numeric(g["fcf_margin"], errors="coerce").values.astype(float)[order]
    ni = pd.to_numeric(g["net_income"], errors="coerce").values.astype(float)[order]
    fi = np.searchsorted(avail, target_dates.values.astype("datetime64[ns]"), side="right") - 1
    ok_f = np.zeros(len(avail), dtype=np.bool_)
    is_fin = sector == "Financials"
    for k in range(len(avail)):
        margin_ok = (np.isfinite(opm[k]) and opm[k] >= QUAL_MIN_OP_MARGIN) or (
            (not is_fin) and np.isfinite(fcfm[k]) and fcfm[k] >= QUAL_MIN_FCF_MARGIN
        )
        ok_f[k] = bool(np.isfinite(rev_g[k]) and rev_g[k] >= QUAL_MIN_REV_GROWTH and np.isfinite(ni[k]) and ni[k] > 0 and margin_ok)
    valid = fi >= 0
    out[valid] = ok_f[fi[valid]]
    return out


def pit_qualified_daily(
    d_index: pd.DatetimeIndex,
    d_close: np.ndarray,
    d_vol: np.ndarray,
    ticker: str,
    sector: str,
    fund_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """
    Per-daily-bar "qualified setup" for history, mirroring `smart_money_sniper.run_screener`:
    price > $5, 20-day median dollar volume > $10M, at least 15% below the 252-day high, and PIT
    `fund_ok`. It does NOT apply the live forward P/E valuation cap (no historical estimates).
    """
    close = pd.Series(np.asarray(d_close, dtype=float), index=d_index)
    vol = pd.Series(np.asarray(d_vol, dtype=float), index=d_index)
    med_dv = (close * vol).rolling(20, min_periods=10).median()
    high_252 = close.rolling(252, min_periods=150).max()
    dd = close / high_252 - 1.0
    elig = (close > QUAL_MIN_PRICE) & (med_dv > QUAL_MIN_DOLLAR_VOL)
    pullback = elig & (dd <= QUAL_MIN_DRAWDOWN)
    fund_ok = pit_fund_ok_for_dates(d_index, ticker, sector, fund_df)
    return (pullback.values & fund_ok).astype(np.bool_)


def detect_new_trigger_5d(
    d_ns: np.ndarray,
    d_dow: np.ndarray,
    d_open: np.ndarray,
    d_high: np.ndarray,
    d_low: np.ndarray,
    d_close: np.ndarray,
    d_vol: np.ndarray,
    w_ns: np.ndarray,
    w_open: np.ndarray,
    w_high: np.ndarray,
    w_low: np.ndarray,
    w_close: np.ndarray,
    w_vol: np.ndarray,
    m_ns: np.ndarray,
    m_high: np.ndarray,
    m_close: np.ndarray,
    cur_zone: str,
    cur_exh: int,
    cur_conv: int | None,
    fund_score: float | None,
    is_trap: bool,
    is_crypto_or_etf: bool,
    win: int,
    spy_w_vals: np.ndarray | None = None,
    sec_w_vals: np.ndarray | None = None,
    spy_d_vals: np.ndarray | None = None,
    sec_d_vals: np.ndarray | None = None,
    w_rets: np.ndarray | None = None,
    wg_arr: np.ndarray | None = None,
    wl_arr: np.ndarray | None = None,
    wcnt_arr: np.ndarray | None = None,
    m_rets: np.ndarray | None = None,
    mg_arr: np.ndarray | None = None,
    ml_arr: np.ndarray | None = None,
    mcnt_arr: np.ndarray | None = None,
    qualified: bool = False,
    qual_hist: np.ndarray | None = None,
) -> tuple[bool, str | None]:
    """
    Strictly causal 5-trading-day crossing detector:
    Returns (True, reason) if the asset newly crossed into:
      - "New A+"        (full A+ rule: qualified setup, non-trap, Conviction >= 70 and
                         Exhaustion >= 10 now; Conviction < 70 or Exhaustion < 10 earlier in the window)
      - "New 4X"/"New 3X" (Weekly zone not in 3X/4X -> 3X/4X DCA). If the last completed week
                         before the window already closed in 3X/4X, a mid-week wobble out and back
                         does not count: the zone must have been out of 3X/4X at a weekly close.
      - "New Exhausted" (Selling Exhaustion <20 -> >=20)
    within the last 5 trading days. Holds `fund_score` constant across the 5d window so
    PIT->Live discontinuities never fabricate false triggers. `qualified` is the screener's
    qualified_setup flag (ETFs, crypto and non-screener tickers pass False and never get New A+).
    `qual_hist` (optional bool per daily bar, see `pit_qualified_daily`) lets a stock that already
    scored 70+ become "New A+" the day it becomes qualified: an earlier day only counts as A+ if it
    was qualified too. It is used only when it also says qualified on the last bar, so a gap between
    the history rule and the live screener (live-only checks) can never fake a trigger.
    """
    now_aplus = is_full_aplus(qualified, is_trap, cur_conv, cur_exh)
    now_deep = cur_zone in ("3X DCA", "4X DCA")
    now_exh = int(cur_exh) >= 20
    if not (now_aplus or now_deep or now_exh):
        return False, None

    n_d = len(d_close)
    if n_d < 6 or len(w_close) < 10:
        return False, None

    if w_rets is None:
        w_rets = np.empty(len(w_close), dtype=float)
        w_rets[0] = np.nan
        if len(w_close) > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                w_rets[1:] = w_close[1:] / w_close[:-1] - 1.0
    if wg_arr is None or wl_arr is None or wcnt_arr is None:
        wg_arr, wl_arr, wcnt_arr = _precompute_ewm_rsi_state(w_close, 14)

    if len(m_close) > 0:
        if m_rets is None:
            m_rets = np.empty(len(m_close), dtype=float)
            m_rets[0] = np.nan
            if len(m_close) > 1:
                with np.errstate(divide="ignore", invalid="ignore"):
                    m_rets[1:] = m_close[1:] / m_close[:-1] - 1.0
        if mg_arr is None or ml_arr is None or mcnt_arr is None:
            mg_arr, ml_arr, mcnt_arr = _precompute_ewm_rsi_state(m_close, 10)
    else:
        m_rets = np.empty(0, dtype=float)
        mg_arr = ml_arr = np.empty(0, dtype=float)
        mcnt_arr = np.empty(0, dtype=np.int32)

    last_pos = n_d - 1
    lookback_start = max(0, last_pos - 5)
    use_qual_hist = bool(
        qual_hist is not None and len(qual_hist) == n_d and bool(qual_hist[last_pos])
    )

    saw_below_aplus = False
    saw_not_deep = False
    saw_not_deep_at_close = False
    saw_below_exh = False

    def _week_end_ns(p_i: int) -> np.datetime64:
        return d_ns[p_i] + np.timedelta64((4 - int(d_dow[p_i])) % 7, "D")

    # Zone of the last completed weekly bar before the window (the anchor for "New 3X/4X").
    anchor_deep = False
    if now_deep:
        k_anchor = int(np.searchsorted(w_ns, _week_end_ns(lookback_start) - np.timedelta64(7, "D"), side="right")) - 1
        if 1 <= k_anchor < len(w_close) and math.isfinite(float(w_close[k_anchor])):
            az, _, _, _ = _eval_zone_bar_incremental(
                w_close, w_high, w_rets, wg_arr, wl_arr, wcnt_arr,
                k_anchor, float(w_close[k_anchor]), float(w_high[k_anchor]), is_m=False,
            )
            anchor_deep = az in ("3X DCA", "4X DCA")

    for pos in range(lookback_start, last_pos):
        dt_ns = d_ns[pos]
        dow = int(d_dow[pos])
        days_to_fri = (4 - dow) % 7
        prev_fri_ns = dt_ns + np.timedelta64(days_to_fri - 7, "D")
        hist_w_end = int(np.searchsorted(w_ns, prev_fri_ns, side="right"))
        wk_start_pos = int(np.searchsorted(d_ns[: pos + 1], prev_fri_ns, side="right"))
        cur_w_h = float(np.nanmax(d_high[wk_start_pos : pos + 1]))
        cur_w_c = float(d_close[pos])
        if not math.isfinite(cur_w_c):
            continue

        wz_i, wd_i, wr_i, wt_i = _eval_zone_bar_incremental(
            w_close, w_high, w_rets, wg_arr, wl_arr, wcnt_arr,
            hist_w_end, cur_w_c, cur_w_h, is_m=False,
        )
        if now_deep and wz_i not in ("3X DCA", "4X DCA"):
            saw_not_deep = True
            if _week_end_ns(pos + 1) != _week_end_ns(pos):  # last trading day of its week = a weekly close
                saw_not_deep_at_close = True

        if now_aplus or now_exh:
            dt_ts = pd.Timestamp(dt_ns)
            prev_me_ns = np.datetime64((dt_ts.to_period("M") - 1).asfreq("D", "end").to_timestamp(), "ns")
            hist_m_end = int(np.searchsorted(m_ns, prev_me_ns, side="right")) if len(m_ns) else 0
            mo_start_pos = int(np.searchsorted(d_ns[: pos + 1], prev_me_ns, side="right"))
            cur_m_h = float(np.nanmax(d_high[mo_start_pos : pos + 1]))
            mz_i, _, _, mt_i = _eval_zone_bar_incremental(
                m_close, m_high, m_rets, mg_arr, ml_arr, mcnt_arr,
                hist_m_end, cur_w_c, cur_m_h, is_m=True,
            )

            wh_s, wl_s, wc_s, wv_s, wp_s, spy_s, sec_s = build_causal_weekly_sequence(
                d_ns=d_ns, d_dow=d_dow, d_open=d_open, d_high=d_high, d_low=d_low, d_close=d_close, d_vol=d_vol,
                w_ns=w_ns, w_open=w_open, w_high=w_high, w_low=w_low, w_close=w_close, w_vol=w_vol,
                target_pos=pos, win=win, spy_w_vals=spy_w_vals, sec_w_vals=sec_w_vals,
                spy_d_vals=spy_d_vals, sec_d_vals=sec_d_vals, tail_len=WEEKLY_EXH_TAIL,
            )
            exh_i = compute_continuous_exhaustion_from_arrays(
                w_high=wh_s, w_low=wl_s, w_close=wc_s, w_vol=wv_s, w_prev_close=wp_s,
                spy_w_close=spy_s, sec_w_close=sec_s, weekly_zone=wz_i, dd_1y=wd_i,
                is_crypto_or_etf=is_crypto_or_etf,
            )
            sc_i = compute_technical_and_conviction(
                cur_zone=wz_i, aligned=(wz_i == mz_i), w_rsi=wr_i, exhaustion=exh_i,
                fund_score=fund_score, is_trap=is_trap, is_crypto_or_etf=is_crypto_or_etf,
                w_tension=wt_i, m_tension=mt_i,
            )
            if now_exh and int(sc_i["exhaustion"]) < 20:
                saw_below_exh = True
            if now_aplus:
                was_qualified = bool(qual_hist[pos]) if use_qual_hist else True
                if not is_full_aplus(was_qualified, is_trap, sc_i["conviction"], sc_i["exhaustion"]):
                    saw_below_aplus = True

    if now_aplus and saw_below_aplus:
        return True, "New A+"
    if now_deep and (saw_not_deep_at_close if anchor_deep else saw_not_deep):
        return True, ("New 4X" if cur_zone == "4X DCA" else "New 3X")
    if now_exh and saw_below_exh:
        return True, "New Exhausted"
    return False, None


def weekly_bar_complete(last_daily, week_label) -> bool:
    """True when no trading day falls after the last daily bar up to the weekly bar's label (its Friday),
    i.e. the week is finished. A Monday-to-Thursday build leaves the current week unfinished."""
    d = last_daily + pd.Timedelta(days=1)
    while d <= week_label:
        if is_trading_day(d):
            return False
        d += pd.Timedelta(days=1)
    return True


BUY_GAP_LINE = 75


def buy_gap_series(conv: list, close: list) -> list:
    """Port of `buyGapSeries` in web_ui.html; keep them equal (tests/test_cross_filter.py).
    Per weekly bar: how far Conviction's rank in its past year is ahead of price's rank, 0-100."""
    fin = lambda v: v is not None and math.isfinite(v)
    out = [None] * len(conv)
    for t in range(len(conv)):
        if not (fin(conv[t]) and fin(close[t])):
            continue
        past_c = [v for v in conv[max(0, t - 51):t] if fin(v)]
        past_p = [v for v in close[max(0, t - 51):t] if fin(v)]
        if len(past_c) < 26 or len(past_p) < 26:
            continue
        rank_c = sum(v < conv[t] for v in past_c) / len(past_c)
        rank_p = sum(v < close[t] for v in past_p) / len(past_p)
        out[t] = math.floor(50 + 50 * (rank_c - rank_p) + 0.5)  # JavaScript Math.round
    return out


def buy_gap_signals(gap: list, zones: list) -> list:
    """Port of `buyGapSignals` in web_ui.html; keep them equal (tests/test_cross_filter.py).
    A week gets the signal when the gap crosses up through 75 in Deep discount, or when it is the first Deep
    discount week in the 4 after a cross, with the gap 75+ all the way there."""
    out = [False] * len(gap)
    for t in range(1, len(gap)):
        if not (gap[t - 1] is not None and gap[t] is not None and gap[t - 1] < BUY_GAP_LINE <= gap[t]):
            continue
        for i in range(t, min(t + 5, len(gap))):
            if gap[i] is None or gap[i] < BUY_GAP_LINE:
                break
            if zones[i] == "4X DCA":
                out[i] = True
                break
    return out


def weeks_since_gap_cross(score_series: list, candles: list, window: int = 4) -> int | None:
    """Weeks (0 to window-1) since the last signal (`buy_gap_signals`), counted back from the newest week with a
    gap value; None if no signal in the window. Same inputs as the stock page's dot (`gapConvs`, candle zone)."""
    last_i = len(score_series) - 1
    conv = [p.get("conv_hist") if i == last_i and p.get("fund_mode") == "live" else p.get("conv")
            for i, p in enumerate(score_series)]
    bar = {c["d"]: c for c in candles}
    gap = buy_gap_series(conv, [bar.get(p["d"], {}).get("c") for p in score_series])
    signals = buy_gap_signals(gap, [bar.get(p["d"], {}).get("z") for p in score_series])
    newest = next((i for i in range(last_i, -1, -1) if gap[i] is not None), 0)
    for i in range(newest, max(newest - window, 0), -1):
        if signals[i]:
            return newest - i
    return None


def _candle_rows(view_df: pd.DataFrame) -> list[dict]:
    vol = view_df["volume"].values if "volume" in view_df.columns else np.zeros(len(view_df), dtype=float)
    return [
        {
            "d": d_s,
            "o": round(float(vo), 2) if math.isfinite(vo) else None,
            "h": round(float(vh), 2) if math.isfinite(vh) else None,
            "l": round(float(vl), 2) if math.isfinite(vl) else None,
            "c": round(float(vc), 2) if math.isfinite(vc) else None,
            "v": int(round(float(vv))) if math.isfinite(vv) else 0,
            "ma": round(float(vma), 2) if math.isfinite(vma) else None,
            "rsi": round(float(vr), 1) if math.isfinite(vr) else None,
            "dd": round(float(vd * 100.0), 1) if math.isfinite(vd) else None,
            "z": str(vz),
        }
        for d_s, vo, vh, vl, vc, vv, vma, vr, vd, vz in zip(
            view_df.index.strftime("%Y-%m-%d").tolist(),
            view_df["open"].values,
            view_df["high"].values,
            view_df["low"].values,
            view_df["close"].values,
            vol,
            view_df["ma_trend"].values,
            view_df["rsi"].values,
            view_df["dd_1y"].values,
            view_df["zone"].astype(str).values,
        )
    ]


def build_dca_chart_payload(
    ohlcv_daily: pd.DataFrame,
    ticker: str,
    tf: str = "W",
    years: float = 5.0,
    stock_meta: dict | None = None,
    val_df: pd.DataFrame | None = None,
    spy_w_close: pd.Series | None = None,
    sec_w_close: pd.Series | None = None,
    fund_df: pd.DataFrame | None = None,
    spy_d_close: pd.Series | None = None,
    sec_d_close: pd.Series | None = None,
    candles_only: bool = False,
) -> dict:
    """`candles_only` stops before any scoring: the page reads nothing else from the monthly half of a stock file."""
    tf_clean = "M" if str(tf).upper() == "M" else "W"
    d_df = pd.DataFrame({
        "open": ohlcv_daily["open"],
        "high": ohlcv_daily["high"],
        "low": ohlcv_daily["low"],
        "close": ohlcv_daily["close"],
    }).dropna(subset=["close"])
    if d_df.empty:
        return {"error": f"Insufficient history for {ticker}"}
    d_df["open"] = d_df["open"].fillna(d_df["close"])
    d_df["high"] = d_df["high"].fillna(d_df["close"]).combine(d_df[["open", "close"]].max(axis=1), max)
    d_df["low"] = d_df["low"].fillna(d_df["close"]).combine(d_df[["open", "close"]].min(axis=1), min)
    d_df["volume"] = ohlcv_daily["volume"].reindex(d_df.index).fillna(0.0) if "volume" in ohlcv_daily.columns else 0.0
    d_df = d_df.sort_index()

    w_bars = resample_ohlcv(d_df["open"], d_df["high"], d_df["low"], d_df["close"], d_df["volume"], tf="W")
    m_bars = resample_ohlcv(d_df["open"], d_df["high"], d_df["low"], d_df["close"], d_df["volume"], tf="M")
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
    if candles_only:
        return {"candles": _candle_rows(view_df)}

    sm_zone = detect_smart_money_zone(view_df)
    fib_zone = detect_fib_smart_money_zone(zdf, view_df=view_df, tf=tf_clean)
    cur = view_df.iloc[-1]
    cur_zone = str(cur["zone"])
    w_cur_zone = str(w_zdf["zone"].iloc[-1]) if not w_zdf.empty else cur_zone
    m_cur_zone = str(m_zdf["zone"].iloc[-1]) if not m_zdf.empty else cur_zone
    w_cur_rsi = float(w_zdf["rsi"].iloc[-1]) if (not w_zdf.empty and np.isfinite(w_zdf["rsi"].iloc[-1])) else None
    w_cur_dd = float(w_zdf["dd_1y"].iloc[-1]) if (not w_zdf.empty and np.isfinite(w_zdf["dd_1y"].iloc[-1])) else 0.0
    w_cur_ten = float(w_zdf["tension"].iloc[-1]) if (not w_zdf.empty and np.isfinite(w_zdf["tension"].iloc[-1])) else None
    m_cur_ten = float(m_zdf["tension"].iloc[-1]) if (not m_zdf.empty and np.isfinite(m_zdf["tension"].iloc[-1])) else None

    meta = dict(stock_meta or {})
    qual_grade, trap_warn, qual_detail = evaluate_universal_risk(ticker, meta, val_df)
    is_crypto_or_etf = qual_grade in ("Crypto", "ETF / Custom") or meta.get("sector") in ("Crypto", "Index ETF", "Sector ETF")
    is_crypto = (qual_grade == "Crypto") or (meta.get("sector") == "Crypto") or ticker.endswith("-USD")
    is_trap = bool(trap_warn or meta.get("cyclical_trap") or meta.get("value_trap"))

    # Resolve daily/weekly SPY and Sector ETF series safely from cached data if omitted
    if spy_d_close is None:
        b_pkl = _load_cached_pickle("benchmarks.pkl")
        if isinstance(b_pkl, dict) and isinstance(b_pkl.get("close"), pd.DataFrame) and "SPY" in b_pkl["close"].columns:
            spy_d_close = b_pkl["close"]["SPY"].dropna()
    if spy_w_close is None and spy_d_close is not None and not spy_d_close.empty:
        spy_w_close = spy_d_close.dropna().resample("W-FRI").last()

    sec_name = str(meta.get("sector") or "")
    sec_etf_sym = SECTOR_TO_ETF.get(sec_name)
    if (not is_crypto_or_etf) and sec_d_close is None and sec_etf_sym:
        se_pkl = _load_cached_pickle("sector_etfs.pkl")
        if isinstance(se_pkl, dict) and isinstance(se_pkl.get("close"), pd.DataFrame) and sec_etf_sym in se_pkl["close"].columns:
            sec_d_close = se_pkl["close"][sec_etf_sym].dropna()
    if (not is_crypto_or_etf) and sec_w_close is None and sec_d_close is not None and not sec_d_close.empty:
        sec_w_close = sec_d_close.dropna().resample("W-FRI").last()

    exhaustion = compute_selling_exhaustion(
        ohlcv_daily=d_df,
        w_zdf=w_zdf,
        spy_w_close=spy_w_close,
        sec_w_close=sec_w_close,
        weekly_zone=w_cur_zone,
        dd_1y=w_cur_dd,
        is_crypto_or_etf=is_crypto_or_etf,
        spy_d_close=spy_d_close,
        sec_d_close=sec_d_close,
        target_pos=len(d_df) - 1,
    )
    scores = compute_technical_and_conviction(
        cur_zone=w_cur_zone,
        aligned=(w_cur_zone == m_cur_zone),
        w_rsi=w_cur_rsi,
        exhaustion=exhaustion,
        fund_score=meta.get("score"),
        is_trap=is_trap,
        is_crypto_or_etf=is_crypto_or_etf,
        w_tension=w_cur_ten,
        m_tension=m_cur_ten,
    )

    # Precompute arrays for shared causal weekly/monthly score_series & daily_score_series
    d_idx = d_df.index
    d_ns = d_idx.values.astype("datetime64[ns]")
    d_dow = d_idx.day_of_week.values
    win = 7 if bool((d_dow >= 5).any()) else 5
    d_o_arr = d_df["open"].astype(float).values
    d_h_arr = d_df["high"].astype(float).values
    d_l_arr = d_df["low"].astype(float).values
    d_c_arr = d_df["close"].astype(float).values
    d_v_arr = d_df["volume"].astype(float).values

    w_idx = w_zdf.index
    w_ns = w_idx.values.astype("datetime64[ns]")
    w_o_arr = w_zdf["open"].astype(float).values
    w_h_arr = w_zdf["high"].astype(float).values
    w_l_arr = w_zdf["low"].astype(float).values
    w_c_arr = w_zdf["close"].astype(float).values
    w_v_arr = w_zdf["volume"].astype(float).values
    w_rsi_arr = w_zdf["rsi"].astype(float).values
    w_dd_arr = w_zdf["dd_1y"].astype(float).values
    w_ten_arr = w_zdf["tension"].astype(float).values
    w_zn_arr = w_zdf["zone"].astype(str).values

    m_idx = m_zdf.index if not m_zdf.empty else pd.DatetimeIndex([])
    m_ns = m_idx.values.astype("datetime64[ns]") if len(m_idx) else np.empty(0, dtype="datetime64[ns]")
    m_h_arr = m_zdf["high"].astype(float).values if not m_zdf.empty else np.empty(0, dtype=float)
    m_c_arr = m_zdf["close"].astype(float).values if not m_zdf.empty else np.empty(0, dtype=float)
    m_ten_arr = m_zdf["tension"].astype(float).values if not m_zdf.empty else np.empty(0, dtype=float)
    m_zn_arr = m_zdf["zone"].astype(str).values if not m_zdf.empty else np.empty(0, dtype=object)

    spy_w_vals = spy_w_close.reindex(w_idx).ffill().astype(float).values if (spy_w_close is not None and not spy_w_close.empty) else None
    sec_w_vals = sec_w_close.reindex(w_idx).ffill().astype(float).values if (sec_w_close is not None and not sec_w_close.empty) else None

    spy_d_vals = _align_series_ns(spy_d_close, d_ns)
    sec_d_vals = _align_series_ns(sec_d_close, d_ns)

    # "Qualified setup" for every daily bar (history version: no forward P/E cap). ETFs/crypto never qualify.
    if is_crypto_or_etf:
        qual_daily = np.zeros(len(d_df), dtype=np.bool_)
    else:
        qual_daily = pit_qualified_daily(d_idx, d_c_arr, d_v_arr, ticker, sec_name, fund_df)
    live_qualified = (not is_crypto_or_etf) and bool(meta.get("qualified_setup", False))

    # 1. score_series aligned 1-to-1 with candles (`view_df`, W or M)
    if not is_crypto_or_etf:
        pit_f_view, pit_tr_view = compute_pit_fund_for_dates(
            ticker=ticker, target_dates=view_df.index, w_dates=w_idx, w_close=w_c_arr,
            sector=sec_name, fund_df=fund_df,
        )
    else:
        pit_f_view = np.full(len(view_df), np.nan, dtype=float)
        pit_tr_view = np.zeros(len(view_df), dtype=np.bool_)

    score_series: list[dict] = []
    n_view = len(view_df)
    view_ns = view_df.index.values.astype("datetime64[ns]")
    view_dates_str = view_df.index.strftime("%Y-%m-%d").tolist()
    view_zn_arr = view_df["zone"].astype(str).values
    view_ten_arr = view_df["tension"].astype(float).values
    view_c_arr = view_df["close"].astype(float).values

    # Strictly causal RS vs SPY normalized to 100.0 at first valid bar of view_df (None for SPY or missing)
    rs_spy_list: list[float | None] = [None] * n_view
    if ticker.upper() != "SPY" and spy_d_close is not None and not spy_d_close.empty:
        spy_view_vals = _align_series_ns(spy_d_close, view_ns)
        if spy_view_vals is not None and len(spy_view_vals) == n_view:
            base_rs: float | None = None
            for i in range(n_view):
                vc_i = float(view_c_arr[i])
                sp_i = float(spy_view_vals[i])
                if math.isfinite(vc_i) and math.isfinite(sp_i) and vc_i > 0.0 and sp_i > 0.0:
                    r_i = vc_i / sp_i
                    if base_rs is None:
                        base_rs = r_i
                    if base_rs > 0.0:
                        rs_spy_list[i] = round(float((r_i / base_rs) * 100.0), 1)

    def _live_score_point(d_str: str, rs_spy) -> dict:
        return {
            "d": d_str,
            "loc": int(scores["location"]),
            "exh": int(scores["exhaustion"]),
            "tech": int(scores["technical"]),
            "fund": int(scores["fundamental"]) if scores["fundamental"] is not None else None,
            "conv": int(scores["conviction"]) if scores["conviction"] is not None else None,
            "rs_spy": rs_spy,
            "fund_mode": "tech_only" if is_crypto_or_etf else "live",
            "aplus": is_full_aplus(live_qualified, is_trap, scores["conviction"], scores["exhaustion"]),
        }

    last_week_done = (tf_clean == "W" and not is_crypto and n_view > 0
                      and weekly_bar_complete(d_idx[-1].date(), view_df.index[-1].date()))
    for i in range(n_view):
        d_str = view_dates_str[i]
        if i == n_view - 1 and not last_week_done:
            score_series.append(_live_score_point(d_str, rs_spy_list[i]))
            continue

        dt_ns = view_ns[i]
        t_pos = int(np.searchsorted(d_ns, dt_ns, side="right")) - 1
        if tf_clean == "W":
            wi = int(np.searchsorted(w_ns, dt_ns, side="left"))
            if wi >= len(w_idx):
                wi = len(w_idx) - 1
            wz_i = str(w_zn_arr[wi])
            wd_i = float(w_dd_arr[wi]) if math.isfinite(w_dd_arr[wi]) else 0.0
            wr_i = float(w_rsi_arr[wi]) if math.isfinite(w_rsi_arr[wi]) else 50.0
            wt_i = float(w_ten_arr[wi]) if math.isfinite(w_ten_arr[wi]) else None
            mp = int(np.searchsorted(m_ns, dt_ns, side="right")) - 1
            mz_i = str(m_zn_arr[mp]) if mp >= 0 else "1X DCA"
            mt_i = float(m_ten_arr[mp]) if (mp >= 0 and math.isfinite(m_ten_arr[mp])) else None
        else:
            wp = int(np.searchsorted(w_ns, dt_ns, side="right")) - 1
            if wp >= 0:
                wz_i = str(w_zn_arr[wp])
                wd_i = float(w_dd_arr[wp]) if math.isfinite(w_dd_arr[wp]) else 0.0
                wr_i = float(w_rsi_arr[wp]) if math.isfinite(w_rsi_arr[wp]) else 50.0
                wt_i = float(w_ten_arr[wp]) if math.isfinite(w_ten_arr[wp]) else None
            else:
                wz_i, wd_i, wr_i, wt_i = "1X DCA", 0.0, 50.0, None
            mz_i = str(view_zn_arr[i])
            mt_i = float(view_ten_arr[i]) if math.isfinite(view_ten_arr[i]) else None

        if t_pos >= 0:
            wh_s, wl_s, wc_s, wv_s, wp_s, spy_s, sec_s = build_causal_weekly_sequence(
                d_ns=d_ns, d_dow=d_dow, d_open=d_o_arr, d_high=d_h_arr, d_low=d_l_arr, d_close=d_c_arr, d_vol=d_v_arr,
                w_ns=w_ns, w_open=w_o_arr, w_high=w_h_arr, w_low=w_l_arr, w_close=w_c_arr, w_vol=w_v_arr,
                target_pos=t_pos, win=win, spy_w_vals=spy_w_vals, sec_w_vals=sec_w_vals,
                spy_d_vals=spy_d_vals, sec_d_vals=sec_d_vals, tail_len=WEEKLY_EXH_TAIL,
            )
            exh_i = compute_continuous_exhaustion_from_arrays(
                w_high=wh_s, w_low=wl_s, w_close=wc_s, w_vol=wv_s, w_prev_close=wp_s,
                spy_w_close=spy_s, sec_w_close=sec_s, weekly_zone=wz_i, dd_1y=wd_i,
                is_crypto_or_etf=is_crypto_or_etf,
            )
        else:
            exh_i = {"score": 0, "state": "Neutral", "signals": [], "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0}, "exhaustion_capped": False}

        if is_crypto_or_etf:
            f_mode = "tech_only"
            f_val = None
            tr_val = False
        else:
            f_mode = "pit"
            f_val = float(pit_f_view[i]) if np.isfinite(pit_f_view[i]) else None
            tr_val = bool(pit_tr_view[i])

        sc_i = compute_technical_and_conviction(
            cur_zone=wz_i, aligned=(wz_i == mz_i), w_rsi=wr_i, exhaustion=exh_i,
            fund_score=f_val, is_trap=tr_val, is_crypto_or_etf=is_crypto_or_etf,
            w_tension=wt_i, m_tension=mt_i,
        )
        if i == n_view - 1:
            # Finished week: keep the live point, but also carry the history-mode Conviction so the Buy gap
            # (built from history scores) can use this week on Friday night instead of waiting a week.
            pt = _live_score_point(d_str, rs_spy_list[i])
            pt["conv_hist"] = int(sc_i["conviction"]) if sc_i["conviction"] is not None else None
            score_series.append(pt)
            continue
        score_series.append({
            "d": d_str,
            "loc": int(sc_i["location"]),
            "exh": int(sc_i["exhaustion"]),
            "tech": int(sc_i["technical"]),
            "fund": int(sc_i["fundamental"]) if sc_i["fundamental"] is not None else None,
            "conv": int(sc_i["conviction"]) if sc_i["conviction"] is not None else None,
            "rs_spy": rs_spy_list[i],
            "fund_mode": f_mode,
            "aplus": is_full_aplus(bool(qual_daily[t_pos]) if t_pos >= 0 else False, tr_val, sc_i["conviction"], sc_i["exhaustion"]),
        })

    # 2. daily_score_series: last min(365 if is_crypto else 252, available_bars) strictly causal daily bars
    max_daily = 365 if is_crypto else 252
    n_daily = min(max_daily, len(d_df))
    start_pos = len(d_df) - n_daily
    daily_idx = d_idx[start_pos:]
    if not is_crypto_or_etf:
        pit_f_day, pit_tr_day = compute_pit_fund_for_dates(
            ticker=ticker, target_dates=daily_idx, w_dates=w_idx, w_close=w_c_arr,
            sector=sec_name, fund_df=fund_df,
        )
    else:
        pit_f_day = np.full(n_daily, np.nan, dtype=float)
        pit_tr_day = np.zeros(n_daily, dtype=np.bool_)

    # Precompute EWM & return arrays once for fast exact O(1) daily candle-zone updates
    w_rets = np.empty(len(w_c_arr), dtype=float)
    w_rets[0] = np.nan
    if len(w_c_arr) > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            w_rets[1:] = w_c_arr[1:] / w_c_arr[:-1] - 1.0
    wg_arr, wl_arr, wcnt_arr = _precompute_ewm_rsi_state(w_c_arr, 14)

    m_rets = np.empty(len(m_c_arr), dtype=float) if len(m_c_arr) else np.empty(0, dtype=float)
    if len(m_c_arr):
        m_rets[0] = np.nan
        if len(m_c_arr) > 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                m_rets[1:] = m_c_arr[1:] / m_c_arr[:-1] - 1.0
        mg_arr, ml_arr, mcnt_arr = _precompute_ewm_rsi_state(m_c_arr, 10)
    else:
        mg_arr = ml_arr = np.empty(0, dtype=float)
        mcnt_arr = np.empty(0, dtype=np.int32)

    daily_score_series: list[dict] = []
    prev_tech: int | None = None
    prev_conv: int | None = None
    last_pos = len(d_df) - 1
    daily_dates_str = daily_idx.strftime("%Y-%m-%d").tolist()
    prev_me_ns_arr = (daily_idx.to_period("M") - 1).asfreq("D", "end").to_timestamp().values.astype("datetime64[ns]")

    def _hist_bar_scores(offset: int, pos: int):
        """History-version scores for one daily bar (same path for every past bar and the last one)."""
        dt_ns = d_ns[pos]
        dow = int(d_dow[pos])
        days_to_fri = (4 - dow) % 7
        prev_fri_ns = dt_ns + np.timedelta64(days_to_fri - 7, "D")
        hist_w_end = int(np.searchsorted(w_ns, prev_fri_ns, side="right"))
        wk_start_pos = int(np.searchsorted(d_ns[: pos + 1], prev_fri_ns, side="right"))
        cur_w_h = float(np.nanmax(d_h_arr[wk_start_pos : pos + 1]))
        cur_w_c = float(d_c_arr[pos])
        wz_i, wd_i, wr_i, wt_i = _eval_zone_bar_incremental(
            w_c_arr, w_h_arr, w_rets, wg_arr, wl_arr, wcnt_arr,
            hist_w_end, cur_w_c, cur_w_h, is_m=False,
        )

        # Monthly bar strictly up to dt_d
        prev_me_ns = prev_me_ns_arr[offset]
        hist_m_end = int(np.searchsorted(m_ns, prev_me_ns, side="right")) if len(m_ns) else 0
        mo_start_pos = int(np.searchsorted(d_ns[: pos + 1], prev_me_ns, side="right"))
        cur_m_h = float(np.nanmax(d_h_arr[mo_start_pos : pos + 1]))
        mz_i, _, _, mt_i = _eval_zone_bar_incremental(
            m_c_arr, m_h_arr, m_rets, mg_arr, ml_arr, mcnt_arr,
            hist_m_end, cur_w_c, cur_m_h, is_m=True,
        )

        wh_s, wl_s, wc_s, wv_s, wp_s, spy_s, sec_s = build_causal_weekly_sequence(
            d_ns=d_ns, d_dow=d_dow, d_open=d_o_arr, d_high=d_h_arr, d_low=d_l_arr, d_close=d_c_arr, d_vol=d_v_arr,
            w_ns=w_ns, w_open=w_o_arr, w_high=w_h_arr, w_low=w_l_arr, w_close=w_c_arr, w_vol=w_v_arr,
            target_pos=pos, win=win, spy_w_vals=spy_w_vals, sec_w_vals=sec_w_vals,
            spy_d_vals=spy_d_vals, sec_d_vals=sec_d_vals, tail_len=WEEKLY_EXH_TAIL,
        )
        exh_i = compute_continuous_exhaustion_from_arrays(
            w_high=wh_s, w_low=wl_s, w_close=wc_s, w_vol=wv_s, w_prev_close=wp_s,
            spy_w_close=spy_s, sec_w_close=sec_s, weekly_zone=wz_i, dd_1y=wd_i,
            is_crypto_or_etf=is_crypto_or_etf,
        )
        if is_crypto_or_etf:
            f_mode = "tech_only"
            f_val = None
            tr_val = False
        else:
            f_mode = "pit"
            f_val = float(pit_f_day[offset]) if np.isfinite(pit_f_day[offset]) else None
            tr_val = bool(pit_tr_day[offset])

        sc_i = compute_technical_and_conviction(
            cur_zone=wz_i, aligned=(wz_i == mz_i), w_rsi=wr_i, exhaustion=exh_i,
            fund_score=f_val, is_trap=tr_val, is_crypto_or_etf=is_crypto_or_etf,
            w_tension=wt_i, m_tension=mt_i,
        )
        loc_i = int(sc_i["location"])
        exh_s = int(sc_i["exhaustion"])
        tech_i = int(sc_i["technical"])
        fund_i = int(sc_i["fundamental"]) if sc_i["fundamental"] is not None else None
        conv_i = int(sc_i["conviction"]) if sc_i["conviction"] is not None else None
        return loc_i, exh_s, tech_i, fund_i, conv_i, f_mode

    for offset in range(n_daily):
        pos = start_pos + offset
        d_str = daily_dates_str[offset]
        c_val = round(float(d_c_arr[pos]), 2) if math.isfinite(d_c_arr[pos]) else None

        if pos == last_pos:
            f_mode = "tech_only" if is_crypto_or_etf else "live"
            loc_i = int(scores["location"])
            exh_s = int(scores["exhaustion"])
            tech_i = int(scores["technical"])
            fund_i = int(scores["fundamental"]) if scores["fundamental"] is not None else None
            conv_i = int(scores["conviction"]) if scores["conviction"] is not None else None
            if not is_crypto_or_etf:
                # History-version Quality/Conviction for today, so score averages compare like with like.
                _, _, _, fund_hist_i, conv_hist_i, _ = _hist_bar_scores(offset, pos)
        else:
            loc_i, exh_s, tech_i, fund_i, conv_i, f_mode = _hist_bar_scores(offset, pos)
        d_tech = (tech_i - prev_tech) if prev_tech is not None else 0
        if conv_i is not None:
            d_conv = (conv_i - prev_conv) if prev_conv is not None else 0
        else:
            d_conv = None
        prev_tech = tech_i
        prev_conv = conv_i

        point = {
            "d": d_str,
            "c": c_val,
            "loc": loc_i,
            "exh": exh_s,
            "tech": tech_i,
            "fund": fund_i,
            "conv": conv_i,
            "d_conv": d_conv,
            "d_tech": d_tech,
            "fund_mode": f_mode,
        }
        if pos == last_pos and not is_crypto_or_etf:
            point["fund_hist"] = fund_hist_i
            point["conv_hist"] = conv_hist_i
        daily_score_series.append(point)

    # 3. Daily RSI (14) + Causal Bullish Divergence + 5d New Triggers + Balance Sheet & Dilution
    daily_rsi, rsi_bull_div = compute_daily_rsi_and_bull_div(d_c_arr, d_l_arr)
    new_trigger, trigger_reason = detect_new_trigger_5d(
        d_ns=d_ns, d_dow=d_dow, d_open=d_o_arr, d_high=d_h_arr, d_low=d_l_arr, d_close=d_c_arr, d_vol=d_v_arr,
        w_ns=w_ns, w_open=w_o_arr, w_high=w_h_arr, w_low=w_l_arr, w_close=w_c_arr, w_vol=w_v_arr,
        m_ns=m_ns, m_high=m_h_arr, m_close=m_c_arr,
        cur_zone=w_cur_zone, cur_exh=int(scores["exhaustion"]), cur_conv=scores["conviction"],
        fund_score=meta.get("score"), is_trap=is_trap, is_crypto_or_etf=is_crypto_or_etf,
        win=win, spy_w_vals=spy_w_vals, sec_w_vals=sec_w_vals, spy_d_vals=spy_d_vals, sec_d_vals=sec_d_vals,
        w_rets=w_rets, wg_arr=wg_arr, wl_arr=wl_arr, wcnt_arr=wcnt_arr,
        m_rets=m_rets, mg_arr=mg_arr, ml_arr=ml_arr, mcnt_arr=mcnt_arr,
        qualified=live_qualified,
        qual_hist=qual_daily,
    )
    scores["new_trigger"] = new_trigger
    scores["trigger_reason"] = trigger_reason

    if "balance_sheet" not in meta or meta["balance_sheet"] is None:
        v_row = val_df.loc[ticker] if (val_df is not None and not val_df.empty and ticker in val_df.index) else None
        f_row = None
        if not is_crypto_or_etf:
            g_f = _get_grouped_fundamentals(fund_df).get(ticker)
            if g_f is not None and not g_f.empty:
                f_row = g_f.iloc[-1]
        meta["balance_sheet"] = compute_balance_sheet_health(
            val_row=v_row, fund_row=f_row, is_fin=(sec_name == "Financials"), is_crypto_or_etf=is_crypto_or_etf,
        )
    if "dilution_warning" not in meta:
        meta["dilution_warning"] = compute_dilution_warning(meta.get("share_cagr_3y"), is_pct=True, sh_yoy=meta.get("sh_yoy"))
    if not is_crypto_or_etf:
        meta["financials_4y"] = extract_financials_4y(ticker, fund_df=fund_df, val_df=val_df)
        ttm = extract_financials_ttm(ticker, fund_df=fund_df, val_df=val_df)
        if ttm is not None:
            meta["financials_ttm"] = ttm
    else:
        meta["financials_4y"] = []
    meta["fundamentals_as_of"] = _resolve_fundamentals_as_of(
        ticker=ticker, val_df=val_df, fund_df=fund_df, is_crypto_or_etf=is_crypto_or_etf,
    )
    tf_ma_cur = float(cur["ma_trend"]) if ("ma_trend" in cur and math.isfinite(float(cur["ma_trend"]))) else None
    meta["swing_levels"] = _compute_swing_levels(
        w_zdf,
        absorb_low=exhaustion.get("absorb_low"),
        tf_ma=tf_ma_cur,
        daily_rsi=daily_rsi,
        zone=cur_zone,
    )

    ma_lbl = "12-month avg" if tf_clean == "M" else "50-week avg"
    tf_lbl = "Monthly" if tf_clean == "M" else "Weekly"
    rationale = (
        f"{tf_lbl} close ${cur['close']:.2f} ({cur['dd_1y']*100:.1f}% off 52w high, "
        f"{cur['vs_ma']*100:+.1f}% vs {ma_lbl}, {tf_lbl.lower()} RSI {cur['rsi']:.0f})."
    )

    candles = _candle_rows(view_df)

    return {
        "ticker": ticker,
        "tf": tf_clean,
        "years": years,
        "meta": {**meta, "young": 1} if len(d_df) < MIN_ZONE_HISTORY_BARS else meta,
        "quality_grade": qual_grade,
        "quality_detail": qual_detail,
        "trap_warn": trap_warn,
        "smart_money_zone": sm_zone,
        "fib_zone": fib_zone,
        "scores": scores,
        "daily_rsi": daily_rsi,
        "rsi_bull_div": rsi_bull_div,
        "new_trigger": new_trigger,
        "trigger_reason": trigger_reason,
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
            "daily_rsi": daily_rsi,
            "rsi_bull_div": rsi_bull_div,
            "ann_vol": round(float(cur["ann_vol"] * 100), 0) if np.isfinite(cur["ann_vol"]) else 30.0,
            "zone": cur_zone,
            "zone_label": ZONE_META[cur_zone]["label"],
            "rationale": rationale,
        },
        "total_bars": len(view_df),
        "bar_unit": "mo" if tf_clean == "M" else "wk",
        "candles": candles,
        "score_series": score_series,
        "daily_score_series": daily_score_series,
    }


def _get_history_fetched_dates() -> dict[str, str]:
    """Return {ticker: 'YYYY-MM-DD'} from cached data/history_metrics.parquet (cached by mtime)."""
    path = HISTORY_METRICS_PATH
    if not os.path.exists(path):
        return {}
    try:
        mtime = os.path.getmtime(path)
        cache_key = f"_hist_fdate_{path}"
        cached = _DEFAULT_DATA_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        hm = read_table(path)
        out: dict[str, str] = {}
        if isinstance(hm, pd.DataFrame) and not hm.empty and "fetched_date" in hm.columns:
            t_col = hm["ticker"] if "ticker" in hm.columns else hm.index
            for tk, fd in zip(t_col, hm["fetched_date"]):
                if pd.notna(fd):
                    ts = pd.to_datetime(fd, errors="coerce")
                    if pd.notna(ts):
                        out[str(tk)] = ts.strftime("%Y-%m-%d")
        _DEFAULT_DATA_CACHE[cache_key] = (mtime, out)
        return out
    except Exception:
        return {}


def _get_history_ttm() -> dict[str, dict]:
    """{ticker: {end, rev, ni, fcf}} from data/history_metrics.parquet (cached by mtime)."""
    path = HISTORY_METRICS_PATH
    if not os.path.exists(path):
        return {}
    try:
        mtime = os.path.getmtime(path)
        cache_key = f"_hist_ttm_{path}"
        cached = _DEFAULT_DATA_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        hm = read_table(path)
        out: dict[str, dict] = {}
        if isinstance(hm, pd.DataFrame) and not hm.empty and "ttm_end" in hm.columns:
            if "ticker" not in hm.columns:
                hm = hm.reset_index()
            for r in hm.to_dict("records"):
                if pd.notna(r["ttm_end"]):
                    out[str(r["ticker"])] = {"end": r["ttm_end"], "rev": r.get("ttm_rev"),
                                             "ni": r.get("ttm_ni"), "fcf": r.get("ttm_fcf")}
        _DEFAULT_DATA_CACHE[cache_key] = (mtime, out)
        return out
    except Exception:
        return {}


def _resolve_fundamentals_as_of(
    ticker: str,
    val_df: pd.DataFrame | None,
    fund_df: pd.DataFrame | None,
    is_crypto_or_etf: bool = False,
) -> str | None:
    """Oldest fetched_date of valuations_full / history_metrics, falling back to latest fye in fundamentals.

    Uses the *older* of the two dates so the label never claims P/E, EPS or market cap are fresher
    than they are (a recent analyst-revision fetch alone must not make the page look fresh).
    """
    if is_crypto_or_etf:
        return None
    dates: list[str] = []
    if val_df is not None and not val_df.empty and ticker in val_df.index and "fetched_date" in val_df.columns:
        v_fd = val_df.loc[ticker, "fetched_date"]
        if pd.notna(v_fd):
            ts = pd.to_datetime(v_fd, errors="coerce")
            if pd.notna(ts):
                dates.append(ts.strftime("%Y-%m-%d"))
    h_fd = _get_history_fetched_dates().get(ticker)
    if h_fd:
        dates.append(h_fd)
    if dates:
        return min(dates)
    g_f = _get_grouped_fundamentals(fund_df).get(ticker)
    if g_f is not None and not g_f.empty and "fye" in g_f.columns:
        fye_s = pd.to_datetime(g_f["fye"], errors="coerce").dropna()
        if not fye_s.empty:
            return fye_s.max().strftime("%Y-%m-%d")
    return None


def _compute_swing_levels(
    w_zdf: pd.DataFrame,
    absorb_low: float | None = None,
    tf_ma: float | None = None,
    daily_rsi: float | None = None,
    zone: str | None = None,
) -> dict | None:
    """Strictly causal structural swing reference levels with volatility-aware stop floor & exit status."""
    if w_zdf is None or w_zdf.empty:
        return None
    close = float(w_zdf["close"].iloc[-1])
    if not math.isfinite(close) or close <= 0.0:
        return None
    w_lows = w_zdf["low"].iloc[-4:].astype(float).values
    w_highs = w_zdf["high"].iloc[-12:].astype(float).values
    if not np.any(np.isfinite(w_lows)) or not np.any(np.isfinite(w_highs)):
        return None

    low_4w = float(np.nanmin(w_lows))
    if absorb_low is not None and math.isfinite(absorb_low) and 0.0 < float(absorb_low) < close:
        inv_px = float(absorb_low)
    else:
        inv_px = low_4w

    sma50w_w = float(w_zdf["ma_trend"].iloc[-1]) if "ma_trend" in w_zdf.columns else math.nan
    hi_12w = float(np.nanmax(w_highs))
    res_px = sma50w_w if (math.isfinite(sma50w_w) and sma50w_w > close) else hi_12w

    ann_vol = (
        float(w_zdf["ann_vol"].iloc[-1])
        if ("ann_vol" in w_zdf.columns and math.isfinite(float(w_zdf["ann_vol"].iloc[-1])))
        else 0.32
    )
    raw_stop = (close - inv_px) / close
    eff_stop = max(raw_stop, 0.5 * ann_vol / math.sqrt(52.0), 0.03)
    at_stop = bool(raw_stop < 0.015)
    upside = (res_px - close) / close
    rr_ratio = None if (at_stop or upside <= 0.0) else round(min(upside / eff_stop, 25.0), 1)

    sma_ref = float(tf_ma) if (tf_ma is not None and math.isfinite(tf_ma) and tf_ma > 0.0) else sma50w_w
    dist_to_sma50w_pct = (
        round((sma_ref - close) / close * 100.0, 1)
        if (math.isfinite(sma_ref) and sma_ref > 0.0)
        else None
    )
    z_eff = zone if zone is not None else (str(w_zdf["zone"].iloc[-1]) if "zone" in w_zdf.columns else "1X DCA")
    if (daily_rsi is not None and math.isfinite(daily_rsi) and daily_rsi >= 72.0) or z_eff in ("Light Trim", "Strong Trim"):
        exit_status = "Extended — Above Trend"
    elif dist_to_sma50w_pct is not None and 0.0 < dist_to_sma50w_pct <= 5.0:
        exit_status = "Approaching 50W Resistance"
    elif z_eff in ("3X DCA", "4X DCA"):
        exit_status = "Deep Discount Zone"
    else:
        exit_status = "Neutral Structure"

    return {
        "invalidation_price": round(inv_px, 2),
        "stop_distance_pct": round(raw_stop * 100.0, 1),
        "at_stop": at_stop,
        "resistance_price": round(res_px, 2),
        "upside_to_res_pct": round(upside * 100.0, 1),
        "rr_ratio": rr_ratio,
        "sma50w": round(sma_ref, 2) if (math.isfinite(sma_ref) and sma_ref > 0.0) else None,
        "dist_to_sma50w_pct": dist_to_sma50w_pct,
        "exit_status": exit_status,
    }


def _normalize_single_ohlcv(df: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize an OHLCV DataFrame (Title or lowercase columns) to lowercase open/high/low/close/volume."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    cmap = {str(c).strip().lower(): c for c in df.columns}
    if "close" not in cmap:
        return pd.DataFrame()
    c = pd.to_numeric(df[cmap["close"]], errors="coerce").astype(float)
    out = pd.DataFrame({
        "open": pd.to_numeric(df[cmap["open"]], errors="coerce").astype(float) if "open" in cmap else c,
        "high": pd.to_numeric(df[cmap["high"]], errors="coerce").astype(float) if "high" in cmap else c,
        "low": pd.to_numeric(df[cmap["low"]], errors="coerce").astype(float) if "low" in cmap else c,
        "close": c,
        "volume": pd.to_numeric(df[cmap["volume"]], errors="coerce").astype(float) if "volume" in cmap else 0.0,
    }).dropna(subset=["close"])
    if out.empty:
        return out
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out["open"] = out["open"].fillna(out["close"])
    out["high"] = out["high"].fillna(out["close"]).combine(out[["open", "close"]].max(axis=1), max)
    out["low"] = out["low"].fillna(out["close"]).combine(out[["open", "close"]].min(axis=1), min)
    out["volume"] = out["volume"].fillna(0.0)
    return out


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
    crypto_ohlcv: dict | None = None,
) -> list[dict]:
    dup = {"GOOG", "FOX", "NWS"}
    b_o, b_h, b_l, b_c = benchmarks["open"], benchmarks["high"], benchmarks["low"], benchmarks["close"]
    b_v = benchmarks.get("volume", pd.DataFrame())
    spy_d = b_c["SPY"].dropna() if "SPY" in b_c.columns else pd.Series(dtype=float)
    spy_w = spy_d.resample("W-FRI").last() if not spy_d.empty else pd.Series(dtype=float)
    sec_d_map: dict[str, pd.Series] = {}
    sec_w_map: dict[str, pd.Series] = {}
    if sector_etfs and isinstance(sector_etfs.get("close"), pd.DataFrame):
        se_c = sector_etfs["close"]
        for gics, etf_sym in SECTOR_TO_ETF.items():
            if etf_sym in se_c.columns:
                sd = se_c[etf_sym].dropna()
                sec_d_map[gics] = sd
                sec_w_map[gics] = sd.resample("W-FRI").last()
    entries = []

    for etf, label in [
        ("SPY", "SPDR S&P 500 ETF"),
        ("QQQ", "Invesco QQQ Trust"),
        ("IWM", "iShares Russell 2000 ETF"),
        ("DIA", "SPDR Dow Jones Industrial Average ETF"),
    ]:
        if etf in b_c.columns:
            etf_v = b_v[etf] if (isinstance(b_v, pd.DataFrame) and etf in b_v.columns) else None
            etf_daily = pd.DataFrame({
                "open": b_o[etf], "high": b_h[etf], "low": b_l[etf], "close": b_c[etf],
                "volume": etf_v if etf_v is not None else 0.0,
            }).dropna(subset=["close"])
            w_z = compute_candle_zones(resample_ohlcv(b_o[etf], b_h[etf], b_l[etf], b_c[etf], etf_v, "W"), "W")
            m_z = compute_candle_zones(resample_ohlcv(b_o[etf], b_h[etf], b_l[etf], b_c[etf], etf_v, "M"), "M")
            if not w_z.empty and not m_z.empty:
                cw, cm = w_z.iloc[-1], m_z.iloc[-1]
                exh_etf = compute_selling_exhaustion(
                    ohlcv_daily=etf_daily, w_zdf=w_z, spy_w_close=spy_w, sec_w_close=None,
                    weekly_zone=str(cw["zone"]), dd_1y=float(cw["dd_1y"]), is_crypto_or_etf=True,
                    spy_d_close=spy_d,
                )
                sc_etf = compute_technical_and_conviction(
                    cur_zone=str(cw["zone"]), aligned=(str(cw["zone"]) == str(cm["zone"])),
                    w_rsi=float(cw["rsi"]) if np.isfinite(cw["rsi"]) else None,
                    exhaustion=exh_etf, fund_score=None, is_trap=False, is_crypto_or_etf=True,
                    w_tension=float(cw["tension"]) if np.isfinite(cw["tension"]) else None,
                    m_tension=float(cm["tension"]) if np.isfinite(cm["tension"]) else None,
                )
                d_rsi_etf, rsi_div_etf = compute_daily_rsi_and_bull_div(
                    etf_daily["close"].astype(float).values,
                    etf_daily["low"].astype(float).values,
                )
                etf_d_idx = etf_daily.index
                etf_spy_w = spy_w.reindex(w_z.index).ffill().astype(float).values if not spy_w.empty else None
                etf_spy_d = spy_d.reindex(spy_d.index.union(etf_d_idx)).ffill().reindex(etf_d_idx).astype(float).values if not spy_d.empty else None
                nt_etf, tr_etf = detect_new_trigger_5d(
                    d_ns=etf_d_idx.values.astype("datetime64[ns]"),
                    d_dow=etf_d_idx.day_of_week.values,
                    d_open=etf_daily["open"].astype(float).values,
                    d_high=etf_daily["high"].astype(float).values,
                    d_low=etf_daily["low"].astype(float).values,
                    d_close=etf_daily["close"].astype(float).values,
                    d_vol=etf_daily["volume"].astype(float).values,
                    w_ns=w_z.index.values.astype("datetime64[ns]"),
                    w_open=w_z["open"].astype(float).values,
                    w_high=w_z["high"].astype(float).values,
                    w_low=w_z["low"].astype(float).values,
                    w_close=w_z["close"].astype(float).values,
                    w_vol=w_z["volume"].astype(float).values,
                    m_ns=m_z.index.values.astype("datetime64[ns]"),
                    m_high=m_z["high"].astype(float).values,
                    m_close=m_z["close"].astype(float).values,
                    cur_zone=str(cw["zone"]),
                    cur_exh=int(sc_etf["exhaustion"]),
                    cur_conv=sc_etf["conviction"],
                    fund_score=None,
                    is_trap=False,
                    is_crypto_or_etf=True,
                    win=5,
                    spy_w_vals=etf_spy_w,
                    spy_d_vals=etf_spy_d,
                )
                entries.append({
                    "ticker": etf, "short_name": label, "sector": "Index ETF", "industry": "Broad Market ETF",
                    "price": round(float(cw["close"]), 2),
                    "dd52": _dd52_or(closing_high_drawdown_pct(etf_daily["close"].values), cw["dd_1y"]),
                    "w_rsi": round(float(cw["rsi"]), 1),
                    "daily_rsi": d_rsi_etf,
                    "rsi_bull_div": rsi_div_etf,
                    "dca_zone": str(cw["zone"]), "dca_mult": ZONE_META[str(cw["zone"])]["mult"],
                    "dca_zone_m": str(cm["zone"]), "dca_mult_m": ZONE_META[str(cm["zone"])]["mult"],
                    "fwd_pe": None, "in_screener": False, "score": None,
                    "location_score": sc_etf["location"],
                    "exhaustion_score": sc_etf["exhaustion"],
                    "exhaustion_state": sc_etf["exhaustion_state"],
                    "exhaustion_signals": sc_etf["exhaustion_signals"],
                    "exhaustion_parts": sc_etf["exhaustion_parts"],
                    "exhaustion_capped": sc_etf["exhaustion_capped"],
                    "tech_score": sc_etf["technical"],
                    "conviction": sc_etf["conviction"],
                    "conviction_cap_reason": sc_etf["conviction_cap_reason"],
                    "new_trigger": nt_etf,
                    "trigger_reason": tr_etf,
                    "cyclical_trap": False, "value_trap": False,
                    "qualified_setup": False, "setup_note": "Index ETF",
                })

    # Full 7-day Crypto assets from separate data/crypto_ohlcv.pkl (preserves weekend wicks/volume & win=7)
    crypto_names = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana"}
    if crypto_ohlcv is None:
        loaded_cr = _load_cached_pickle("crypto_ohlcv.pkl")
        crypto_ohlcv = loaded_cr if isinstance(loaded_cr, dict) else {}
    handled_cryptos: set[str] = set()
    if isinstance(crypto_ohlcv, dict):
        for cr_sym, raw_cr in crypto_ohlcv.items():
            cr_df = _normalize_single_ohlcv(raw_cr)
            if cr_df.empty or len(cr_df) < 30:
                continue
            w_z = compute_candle_zones(resample_ohlcv(cr_df["open"], cr_df["high"], cr_df["low"], cr_df["close"], cr_df["volume"], "W"), "W")
            m_z = compute_candle_zones(resample_ohlcv(cr_df["open"], cr_df["high"], cr_df["low"], cr_df["close"], cr_df["volume"], "M"), "M")
            if w_z.empty or m_z.empty:
                continue
            cw, cm = w_z.iloc[-1], m_z.iloc[-1]
            exh_cr = compute_selling_exhaustion(
                ohlcv_daily=cr_df, w_zdf=w_z, spy_w_close=spy_w, sec_w_close=None,
                weekly_zone=str(cw["zone"]), dd_1y=float(cw["dd_1y"]), is_crypto_or_etf=True,
                spy_d_close=spy_d,
            )
            sc_cr = compute_technical_and_conviction(
                cur_zone=str(cw["zone"]), aligned=(str(cw["zone"]) == str(cm["zone"])),
                w_rsi=float(cw["rsi"]) if np.isfinite(cw["rsi"]) else None,
                exhaustion=exh_cr, fund_score=None, is_trap=False, is_crypto_or_etf=True,
                w_tension=float(cw["tension"]) if np.isfinite(cw["tension"]) else None,
                m_tension=float(cm["tension"]) if np.isfinite(cm["tension"]) else None,
            )
            d_rsi_cr, rsi_div_cr = compute_daily_rsi_and_bull_div(
                cr_df["close"].astype(float).values,
                cr_df["low"].astype(float).values,
            )
            cr_d_idx = cr_df.index
            cr_d_dow = cr_d_idx.day_of_week.values
            win_cr = 7 if bool((cr_d_dow >= 5).any()) else 5
            cr_spy_w = spy_w.reindex(w_z.index).ffill().astype(float).values if not spy_w.empty else None
            cr_spy_d = spy_d.reindex(spy_d.index.union(cr_d_idx)).ffill().reindex(cr_d_idx).astype(float).values if not spy_d.empty else None
            nt_cr, tr_cr = detect_new_trigger_5d(
                d_ns=cr_d_idx.values.astype("datetime64[ns]"),
                d_dow=cr_d_dow,
                d_open=cr_df["open"].astype(float).values,
                d_high=cr_df["high"].astype(float).values,
                d_low=cr_df["low"].astype(float).values,
                d_close=cr_df["close"].astype(float).values,
                d_vol=cr_df["volume"].astype(float).values,
                w_ns=w_z.index.values.astype("datetime64[ns]"),
                w_open=w_z["open"].astype(float).values,
                w_high=w_z["high"].astype(float).values,
                w_low=w_z["low"].astype(float).values,
                w_close=w_z["close"].astype(float).values,
                w_vol=w_z["volume"].astype(float).values,
                m_ns=m_z.index.values.astype("datetime64[ns]"),
                m_high=m_z["high"].astype(float).values,
                m_close=m_z["close"].astype(float).values,
                cur_zone=str(cw["zone"]),
                cur_exh=int(sc_cr["exhaustion"]),
                cur_conv=sc_cr["conviction"],
                fund_score=None,
                is_trap=False,
                is_crypto_or_etf=True,
                win=win_cr,
                spy_w_vals=cr_spy_w,
                spy_d_vals=cr_spy_d,
            )
            entries.append({
                "ticker": cr_sym,
                "short_name": crypto_names.get(cr_sym, cr_sym),
                "sector": "Crypto",
                "industry": "Cryptocurrency",
                "price": round(float(cw["close"]), 2),
                "dd52": _dd52_or(closing_high_drawdown_pct(cr_df["close"].values, window=HIGH_52W_WINDOW_BARS_24_7), cw["dd_1y"]),
                "w_rsi": round(float(cw["rsi"]), 1),
                "daily_rsi": d_rsi_cr,
                "rsi_bull_div": rsi_div_cr,
                "dca_zone": str(cw["zone"]), "dca_mult": ZONE_META[str(cw["zone"])]["mult"],
                "dca_zone_m": str(cm["zone"]), "dca_mult_m": ZONE_META[str(cm["zone"])]["mult"],
                "fwd_pe": None, "in_screener": False, "score": None,
                "location_score": sc_cr["location"],
                "exhaustion_score": sc_cr["exhaustion"],
                "exhaustion_state": sc_cr["exhaustion_state"],
                "exhaustion_signals": sc_cr["exhaustion_signals"],
                "exhaustion_parts": sc_cr["exhaustion_parts"],
                "exhaustion_capped": sc_cr["exhaustion_capped"],
                "tech_score": sc_cr["technical"],
                "conviction": sc_cr["conviction"],
                "conviction_cap_reason": sc_cr["conviction_cap_reason"],
                "new_trigger": nt_cr,
                "trigger_reason": tr_cr,
                "dilution_warning": False,
                "cyclical_trap": False, "value_trap": False,
                "qualified_setup": False, "setup_note": "Crypto",
            })
            handled_cryptos.add(cr_sym)

    cols = [c for c in s_close.columns if c not in dup and c not in handled_cryptos]
    w_o_df = s_open[cols].resample("W-FRI").first()
    w_h_df = s_high[cols].resample("W-FRI").max()
    w_l_df = s_low[cols].resample("W-FRI").min()
    w_c_df = s_close[cols].resample("W-FRI").last()
    w_v_df = s_vol[cols].resample("W-FRI").sum() if (s_vol is not None and not s_vol.empty) else pd.DataFrame(0.0, index=w_c_df.index, columns=cols)

    # Full weekly RSI matrix (identical to compute_candle_zones) + Monthly OHLC + Daily 14d RSI matrix
    m_c_df = s_close[cols].resample("ME").last()
    m_h_df = s_high[cols].resample("ME").max()
    w_delta = w_c_df.diff()
    w_gain = w_delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, min_periods=7, adjust=False).mean()
    w_loss = (-w_delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, min_periods=7, adjust=False).mean()
    w_rsi_df = rsi_from_wilder_avgs(w_gain, w_loss)

    d_rsi_tail_c = s_close[cols].iloc[-140:]
    d_rsi_df = daily_rsi_matrix(d_rsi_tail_c)
    d_low_tail60 = s_low[cols].iloc[-60:]
    d_close_tail60 = s_close[cols].iloc[-60:]
    d_rsi_tail60 = d_rsi_df.iloc[-60:]

    def _vec_snapshot(tf: str) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
        rule = "ME" if tf == "M" else "W-FRI"
        is_m = tf == "M"
        p = ZONE_PARAMS["M" if is_m else "W"]
        w_c = s_close[cols].resample(rule).last() if is_m else w_c_df
        w_h = s_high[cols].resample(rule).max() if is_m else w_h_df

        win_hi = p["win_hi"]
        win_ma = p["win_ma"]
        win_vol = p["win_vol"]
        rsi_n = p["rsi_n"]
        burst_n = p["burst_n"]
        ann_mult = p["ann_mult"]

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
            rsi = rsi_from_wilder_avgs(gain, loss)
        else:
            rsi = w_rsi_df.iloc[-1]

        ma_sig = (vs_ma / ann_vol).clip(-3.0, 4.5)
        dd_sig = (-dd / ann_vol).clip(0.0, 3.0)
        ten = (dd_sig * 1.15) + (-ma_sig * 1.30) + ((50.0 - rsi) / 15.0).clip(-2.0, 2.0)
        valid_cnt = w_c.notna().sum()

        valid_mask = np.isfinite(last_c.values) & (valid_cnt.values >= 14)
        ms_a = np.where(np.isfinite(ma_sig.values), ma_sig.values, 0.0)
        ds_a = np.where(np.isfinite(dd_sig.values), dd_sig.values, 0.0)
        r_a = np.where(np.isfinite(rsi.values), rsi.values, 50.0)
        d1_a = np.where(np.isfinite(dd.values), dd.values, 0.0)
        vm_a = np.where(np.isfinite(vs_ma.values), vs_ma.values, 0.0)
        bu_a = np.where(np.isfinite(burst.values), burst.values, 0.0)
        tn_a = np.where(np.isfinite(ten.values), ten.values, 0.0)
        rising_a = np.isfinite(prev_c.values) & (last_c.values > prev_c.values)

        zc = classify_zone_codes_np(
            ma_sig=ms_a, dd_sig=ds_a, rsi=r_a, dd_1y=d1_a, vs_ma=vm_a,
            burst=bu_a, tension=tn_a, rising=rising_a, is_m=is_m, valid_mask=valid_mask,
        )
        ten_out = ten.where(valid_mask, np.nan)
        z_ser = pd.Series(ZONE_NAMES[zc], index=cols)
        return last_c, dd, rsi, ten_out, z_ser

    w_px, w_dd, w_rsi, w_ten, w_zn = _vec_snapshot("W")
    _, _, _, m_ten, m_zn = _vec_snapshot("M")

    # Pre-align SPY & Sector ETF weekly & daily closes for shared partial-week parity helper + 5d trigger check
    w_dir_tail = max(WEEKLY_EXH_TAIL, 90)
    w_tail_c = w_c_df.tail(w_dir_tail)
    w_tail_o = w_o_df.tail(w_dir_tail)
    w_tail_h = w_h_df.tail(w_dir_tail)
    w_tail_l = w_l_df.tail(w_dir_tail)
    w_tail_v = w_v_df.tail(w_dir_tail)
    w_tail_ns = w_tail_c.index.values.astype("datetime64[ns]")
    m_tail_c = m_c_df.tail(36)
    m_tail_h = m_h_df.tail(36)
    m_tail_ns = m_tail_c.index.values.astype("datetime64[ns]")
    spy_w_aligned = spy_w.reindex(w_tail_c.index).ffill().astype(float).values if not spy_w.empty else None
    sec_w_aligned = {g: ser.reindex(w_tail_c.index).ffill().astype(float).values for g, ser in sec_w_map.items()}

    d_tail_idx = s_close.index[-30:]
    d_tail_ns = d_tail_idx.values.astype("datetime64[ns]")
    d_tail_dow = d_tail_idx.day_of_week.values
    win_univ = 7 if bool((d_tail_dow >= 5).any()) else 5
    d_o_tail = s_open[cols].iloc[-30:]
    d_h_tail = s_high[cols].iloc[-30:]
    d_l_tail = s_low[cols].iloc[-30:]
    d_c_tail = s_close[cols].iloc[-30:]
    d_v_tail = s_vol[cols].iloc[-30:] if (s_vol is not None and not s_vol.empty) else pd.DataFrame(0.0, index=d_tail_idx, columns=cols)
    spy_d_tail = spy_d.reindex(spy_d.index.union(d_tail_idx)).ffill().reindex(d_tail_idx).astype(float).values if not spy_d.empty else None
    sec_d_tail = {
        g: ser.reindex(ser.index.union(d_tail_idx)).ffill().reindex(d_tail_idx).astype(float).values
        for g, ser in sec_d_map.items() if not ser.empty
    }

    valid_close_count = s_close[cols].notna().sum()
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
        w_ten_val = float(w_ten[t]) if np.isfinite(w_ten[t]) else None
        m_ten_val = float(m_ten[t]) if np.isfinite(m_ten[t]) else None

        wc_col = w_tail_c[t].values
        valid_w = np.isfinite(wc_col)
        dc_col = d_c_tail[t].values.astype(float)
        valid_d = np.isfinite(dc_col)
        if valid_w.sum() >= 10 and valid_d.sum() >= 1:
            d_c_v = dc_col[valid_d]
            d_o_v = np.where(np.isfinite(d_o_tail[t].values[valid_d]), d_o_tail[t].values[valid_d], d_c_v).astype(float)
            d_h_v = np.where(np.isfinite(d_h_tail[t].values[valid_d]), d_h_tail[t].values[valid_d], d_c_v).astype(float)
            d_l_v = np.where(np.isfinite(d_l_tail[t].values[valid_d]), d_l_tail[t].values[valid_d], d_c_v).astype(float)
            d_v_v = np.where(np.isfinite(d_v_tail[t].values[valid_d]), d_v_tail[t].values[valid_d], 0.0).astype(float)
            win_t = 7 if bool((d_tail_dow[valid_d] >= 5).any()) else 5

            wh_s, wl_s, wc_s, wv_s, wp_s, spy_s, sec_s = build_causal_weekly_sequence(
                d_ns=d_tail_ns[valid_d],
                d_dow=d_tail_dow[valid_d],
                d_open=d_o_v,
                d_high=d_h_v,
                d_low=d_l_v,
                d_close=d_c_v,
                d_vol=d_v_v,
                w_ns=w_tail_ns[valid_w],
                w_open=w_tail_o[t].values[valid_w].astype(float),
                w_high=w_tail_h[t].values[valid_w].astype(float),
                w_low=w_tail_l[t].values[valid_w].astype(float),
                w_close=wc_col[valid_w].astype(float),
                w_vol=w_tail_v[t].values[valid_w].astype(float),
                target_pos=len(d_c_v) - 1,
                win=win_t,
                spy_w_vals=spy_w_aligned[valid_w] if spy_w_aligned is not None else None,
                sec_w_vals=sec_w_aligned[sec_g][valid_w] if (not is_crypto and sec_g in sec_w_aligned) else None,
                spy_d_vals=spy_d_tail[valid_d] if spy_d_tail is not None else None,
                sec_d_vals=sec_d_tail[sec_g][valid_d] if (not is_crypto and sec_g in sec_d_tail) else None,
                tail_len=WEEKLY_EXH_TAIL,
            )
            exh_obj = compute_continuous_exhaustion_from_arrays(
                w_high=wh_s, w_low=wl_s, w_close=wc_s, w_vol=wv_s, w_prev_close=wp_s,
                spy_w_close=spy_s, sec_w_close=sec_s, weekly_zone=zw, dd_1y=dd_val,
                is_crypto_or_etf=is_crypto,
            )
        else:
            exh_obj = {
                "score": 0, "state": "Neutral", "signals": [],
                "parts": {"vol": 0, "rs_sec": 0, "rs_spy": 0}, "exhaustion_capped": False,
            }

        sc_obj = compute_technical_and_conviction(
            cur_zone=zw, aligned=(zw == zm), w_rsi=w_rsi_val, exhaustion=exh_obj,
            fund_score=(scr["score"] if scr else None), is_trap=is_trap, is_crypto_or_etf=is_crypto,
            w_tension=w_ten_val, m_tension=m_ten_val,
        )

        # Daily RSI (14) + Causal Bullish Divergence
        d_rsi_val, rsi_div_val = compute_daily_rsi_and_bull_div(
            d_close_tail60[t].values.astype(float),
            d_low_tail60[t].values.astype(float),
            rsi_series=d_rsi_tail60[t].values.astype(float),
        )

        # Causal 5-trading-day New Trigger check (fast-path skips assets not currently in A+/3X-4X/Exh>=20)
        new_trig, trig_reason = False, None
        if valid_w.sum() >= 10 and valid_d.sum() >= 6:
            mc_col = m_tail_c[t].values.astype(float)
            valid_m = np.isfinite(mc_col)
            new_trig, trig_reason = detect_new_trigger_5d(
                d_ns=d_tail_ns[valid_d],
                d_dow=d_tail_dow[valid_d],
                d_open=d_o_v,
                d_high=d_h_v,
                d_low=d_l_v,
                d_close=d_c_v,
                d_vol=d_v_v,
                w_ns=w_tail_ns[valid_w],
                w_open=w_tail_o[t].values[valid_w].astype(float),
                w_high=w_tail_h[t].values[valid_w].astype(float),
                w_low=w_tail_l[t].values[valid_w].astype(float),
                w_close=wc_col[valid_w].astype(float),
                w_vol=w_tail_v[t].values[valid_w].astype(float),
                m_ns=m_tail_ns[valid_m],
                m_high=m_tail_h[t].values[valid_m].astype(float),
                m_close=mc_col[valid_m],
                cur_zone=zw,
                cur_exh=int(sc_obj["exhaustion"]),
                cur_conv=sc_obj["conviction"],
                fund_score=(scr["score"] if scr else None),
                is_trap=is_trap,
                is_crypto_or_etf=is_crypto,
                win=win_t,
                spy_w_vals=spy_w_aligned[valid_w] if spy_w_aligned is not None else None,
                sec_w_vals=sec_w_aligned[sec_g][valid_w] if (not is_crypto and sec_g in sec_w_aligned) else None,
                spy_d_vals=spy_d_tail[valid_d] if spy_d_tail is not None else None,
                sec_d_vals=sec_d_tail[sec_g][valid_d] if (not is_crypto and sec_g in sec_d_tail) else None,
                qualified=(not is_crypto) and bool(scr and scr.get("qualified_setup", True)),
            )

        qual_setup = (bool(scr["qualified_setup"]) if "qualified_setup" in scr else True) if scr else False
        setup_note = str(scr.get("setup_note") or "") if scr else ("Crypto" if is_crypto else "Not in screener")
        dil_warn = bool(scr.get("dilution_warning")) if (scr and "dilution_warning" in scr) else compute_dilution_warning(scr.get("share_cagr_3y") if scr else None, is_pct=True, sh_yoy=scr.get("sh_yoy") if scr else None)
        entries.append({
            "ticker": t, "short_name": short_name, "sector": sec_g, "industry": ind,
            "price": round(px, 2),
            "dd52": _dd52_or(closing_high_drawdown_pct(s_close[t].values, window=(HIGH_52W_WINDOW_BARS_24_7 if is_crypto else HIGH_52W_WINDOW_BARS)), dd_val),
            "w_rsi": round(float(w_rsi[t]), 1) if np.isfinite(w_rsi[t]) else 50.0,
            "daily_rsi": d_rsi_val,
            "rsi_bull_div": rsi_div_val,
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
            "exhaustion_capped": sc_obj["exhaustion_capped"],
            "tech_score": sc_obj["technical"],
            "conviction": sc_obj["conviction"],
            "conviction_cap_reason": sc_obj["conviction_cap_reason"],
            "new_trigger": new_trig,
            "trigger_reason": trig_reason,
            "dilution_warning": dil_warn,
            "cyclical_trap": bool(scr["cyclical_trap"]) if scr else False,
            "value_trap": bool(scr["value_trap"]) if scr else False,
            "qualified_setup": qual_setup,
            "setup_note": setup_note,
            "vs_self_val": _finite_or_none(scr.get("vs_self_val")) if scr else None,
            **({"young": 1} if int(valid_close_count[t]) < MIN_ZONE_HISTORY_BARS else {}),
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
            "dd52": _dd52_or(closing_high_drawdown_pct(cs.values), cw["dd_1y"]),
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
