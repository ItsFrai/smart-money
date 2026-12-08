"""Implementations of 10 S&P 500 strategies (including 3 Dislocation variants)."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from backtest_engine import (
    Position,
    compute_ema,
    compute_macd_hist,
    compute_rsi,
    compute_sma,
    run_swing_backtest,
    run_weight_backtest,
)


def precompute_features(
    close_df: pd.DataFrame,
    benchmarks: dict,
    eligible_df: pd.DataFrame,
) -> dict:
    """Precompute shared technical indicators and factor panels (zero lookahead)."""
    daily_ret = close_df.pct_change(fill_method=None)

    sma5 = compute_sma(close_df, 5)
    sma20 = compute_sma(close_df, 20)
    sma50 = compute_sma(close_df, 50)
    sma200 = compute_sma(close_df, 200)
    ema10 = compute_ema(close_df, 10)

    rsi14 = compute_rsi(close_df, 14)
    rsi2 = compute_rsi(close_df, 2)
    macd_hist = compute_macd_hist(close_df, 12, 26, 9)

    high_252 = close_df.rolling(252, min_periods=180).max()
    low_252 = close_df.rolling(252, min_periods=180).min()
    dd252 = close_df / high_252 - 1.0

    std50 = close_df.rolling(50, min_periods=40).std()
    z50 = (close_df - sma50) / std50.replace(0.0, np.nan)

    ret5 = close_df / close_df.shift(5) - 1.0
    ret10 = close_df / close_df.shift(10) - 1.0
    ret63 = close_df / close_df.shift(63) - 1.0
    ret126 = close_df / close_df.shift(126) - 1.0
    ret252 = close_df / close_df.shift(252) - 1.0
    ret504 = close_df / close_df.shift(504) - 1.0
    ret_12_1 = close_df.shift(21) / close_df.shift(252) - 1.0

    vol63 = daily_ret.rolling(63, min_periods=45).std() * np.sqrt(252.0)
    vol126 = daily_ret.rolling(126, min_periods=90).std() * np.sqrt(252.0)
    vol252 = daily_ret.rolling(252, min_periods=180).std() * np.sqrt(252.0)

    sharpe_252 = ret252 / vol252.clip(lower=0.05)
    prior_sharpe_252 = sharpe_252.shift(21)

    spy_close = benchmarks["close"]["SPY"].reindex(close_df.index)
    spy_sma200 = spy_close.rolling(200, min_periods=200).mean()
    spy_ret10 = spy_close / spy_close.shift(10) - 1.0
    spy_ret63 = spy_close / spy_close.shift(63) - 1.0

    return {
        "eligible": eligible_df,
        "daily_ret": daily_ret,
        "sma5": sma5,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "ema10": ema10,
        "rsi14": rsi14,
        "rsi14_min10": rsi14.rolling(10, min_periods=5).min(),
        "rsi14_prev": rsi14.shift(1),
        "rsi2": rsi2,
        "macd_hist": macd_hist,
        "macd_hist_prev": macd_hist.shift(1),
        "high_252": high_252,
        "low_252": low_252,
        "dd252": dd252,
        "z50": z50,
        "ret5": ret5,
        "ret10": ret10,
        "ret63": ret63,
        "ret126": ret126,
        "ret252": ret252,
        "ret504": ret504,
        "ret_12_1": ret_12_1,
        "vol63": vol63,
        "vol126": vol126,
        "vol252": vol252,
        "prior_sharpe_252": prior_sharpe_252,
        "trend_2y_prior": close_df.shift(63) > close_df.shift(315),
        "trend_2y_mag": close_df.shift(63) / close_df.shift(315) - 1.0,
        "sma200_rising_60": (sma200.shift(60) > sma200.shift(120)).fillna(False),
        "spy_close": spy_close,
        "spy_sma200": spy_sma200,
        "spy_ret10": spy_ret10,
        "spy_ret63": spy_ret63,
    }


def _is_month_end_rebalance(dates: pd.DatetimeIndex, i: int, start_idx: int) -> bool:
    if i == start_idx:
        return True
    if i + 1 < len(dates):
        return dates[i].month != dates[i + 1].month
    return False


def run_all_strategies(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    benchmarks: dict,
    eligible_df: pd.DataFrame,
    rf_daily: pd.Series,
    rf_annual: pd.Series,
    start_date: str = "2016-01-04",
) -> Dict[str, dict]:
    """Run all 10 strategies and return dict of backtest result objects."""
    f = precompute_features(close_df, benchmarks, eligible_df)
    dates = close_df.index
    cols = close_df.columns
    col_map = {c: idx for idx, c in enumerate(cols)}
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))

    close_arr = close_df.to_numpy(dtype=np.float64)
    elig_arr = f["eligible"].to_numpy(dtype=bool)
    sma5_arr = f["sma5"].to_numpy(dtype=np.float64)
    sma20_arr = f["sma20"].to_numpy(dtype=np.float64)
    sma50_arr = f["sma50"].to_numpy(dtype=np.float64)
    sma200_arr = f["sma200"].to_numpy(dtype=np.float64)
    ema10_arr = f["ema10"].to_numpy(dtype=np.float64)
    rsi14_arr = f["rsi14"].to_numpy(dtype=np.float64)
    rsi14_min10_arr = f["rsi14_min10"].to_numpy(dtype=np.float64)
    rsi14_prev_arr = f["rsi14_prev"].to_numpy(dtype=np.float64)
    rsi2_arr = f["rsi2"].to_numpy(dtype=np.float64)
    macd_h_arr = f["macd_hist"].to_numpy(dtype=np.float64)
    macd_h_prev_arr = f["macd_hist_prev"].to_numpy(dtype=np.float64)
    high_252_arr = f["high_252"].to_numpy(dtype=np.float64)
    low_252_arr = f["low_252"].to_numpy(dtype=np.float64)
    dd252_arr = f["dd252"].to_numpy(dtype=np.float64)
    z50_arr = f["z50"].to_numpy(dtype=np.float64)
    ret5_arr = f["ret5"].to_numpy(dtype=np.float64)
    ret10_arr = f["ret10"].to_numpy(dtype=np.float64)
    ret63_arr = f["ret63"].to_numpy(dtype=np.float64)
    ret126_arr = f["ret126"].to_numpy(dtype=np.float64)
    ret252_arr = f["ret252"].to_numpy(dtype=np.float64)
    ret504_arr = f["ret504"].to_numpy(dtype=np.float64)
    ret_12_1_arr = f["ret_12_1"].to_numpy(dtype=np.float64)
    vol63_arr = f["vol63"].to_numpy(dtype=np.float64)
    vol126_arr = f["vol126"].to_numpy(dtype=np.float64)
    vol252_arr = f["vol252"].to_numpy(dtype=np.float64)
    prior_sharpe_arr = f["prior_sharpe_252"].to_numpy(dtype=np.float64)
    trend_2y_arr = f["trend_2y_prior"].to_numpy(dtype=bool)
    trend_2y_mag_arr = f["trend_2y_mag"].to_numpy(dtype=np.float64)
    sma200_rising_arr = f["sma200_rising_60"].to_numpy(dtype=bool)
    daily_ret_arr = f["daily_ret"].to_numpy(dtype=np.float64)

    spy_c = f["spy_close"].to_numpy(dtype=np.float64)
    spy_s200 = f["spy_sma200"].to_numpy(dtype=np.float64)
    spy_r10 = f["spy_ret10"].to_numpy(dtype=np.float64)
    spy_r63 = f["spy_ret63"].to_numpy(dtype=np.float64)

    results: Dict[str, dict] = {}

    # ------------------------------------------------------------------
    # S1: Dislocation V1 — Leader Pullback + Tech Reversal (1x, max 8 pos)
    # ------------------------------------------------------------------
    def s1_exit(i: int, pos: Position) -> Optional[str]:
        c_idx = col_map[pos.ticker]
        px = close_arr[i, c_idx]
        if pos.days_held >= 63:
            return "max_hold_63d"
        if np.isfinite(px) and px > 0:
            if px / pos.entry_price - 1.0 >= 0.30:
                return "take_profit_30pct"
            if px / pos.peak_close - 1.0 <= -0.12:
                return "trailing_stop_12pct"
        return None

    def s1_select(i: int, rem_pos: Dict[str, Position], eq: float, rem_exp: float) -> List[Tuple[str, float]]:
        slots = 8 - len(rem_pos)
        if slots <= 0:
            return []
        mask = (
            elig_arr[i]
            & (dd252_arr[i] <= -0.15)
            & (dd252_arr[i] >= -0.35)
            & (high_252_arr[i] > 1.05 * low_252_arr[i])
            & ((np.nan_to_num(ret504_arr[i], nan=-1.0) > 0.15) | sma200_rising_arr[i])
            & (rsi14_min10_arr[i] < 38.0)
            & (rsi14_arr[i] > 40.0)
            & (rsi14_arr[i] > rsi14_prev_arr[i])
            & (close_arr[i] > ema10_arr[i])
            & (ret5_arr[i] > 0.0)
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        candidates = []
        for j in idxs:
            t = cols[j]
            if t in rem_pos:
                continue
            score = prior_sharpe_arr[i, j]
            if not np.isfinite(score):
                score = ret5_arr[i, j]
            candidates.append((score, t))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [(t, 1.0 / 8.0) for _, t in candidates[:slots]]

    results["S1: Dislocation V1 (Leader Pullback, 1x)"] = run_swing_backtest(
        "S1: Dislocation V1 (Leader Pullback, 1x)",
        open_df, close_df, rf_daily, rf_annual, start_date, s1_exit, s1_select, max_leverage=1.0
    )

    # ------------------------------------------------------------------
    # S2: Dislocation V2 — Concentrated Oversold Reversal (1x, max 4 pos)
    # ------------------------------------------------------------------
    def s2_exit(i: int, pos: Position) -> Optional[str]:
        c_idx = col_map[pos.ticker]
        px = close_arr[i, c_idx]
        if pos.days_held >= 60:
            return "max_hold_60d"
        if np.isfinite(px) and px > 0:
            if px / pos.entry_price - 1.0 >= 0.35:
                return "take_profit_35pct"
            if px / pos.peak_close - 1.0 <= -0.15:
                return "trailing_stop_15pct"
        return None

    def s2_select(i: int, rem_pos: Dict[str, Position], eq: float, rem_exp: float) -> List[Tuple[str, float]]:
        slots = 4 - len(rem_pos)
        if slots <= 0:
            return []
        deep_dd = (dd252_arr[i] <= -0.18) & (dd252_arr[i] >= -0.40) & (rsi14_arr[i] < 35.0)
        mask = (
            elig_arr[i]
            & ((z50_arr[i] < -1.8) | deep_dd)
            & (rsi14_arr[i] > rsi14_prev_arr[i])
            & trend_2y_arr[i]
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        candidates = []
        for j in idxs:
            t = cols[j]
            if t in rem_pos:
                continue
            score = trend_2y_mag_arr[i, j]
            if not np.isfinite(score):
                score = -dd252_arr[i, j]
            candidates.append((score, t))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [(t, 0.25) for _, t in candidates[:slots]]

    results["S2: Dislocation V2 (Conc. Oversold, 1x)"] = run_swing_backtest(
        "S2: Dislocation V2 (Conc. Oversold, 1x)",
        open_df, close_df, rf_daily, rf_annual, start_date, s2_exit, s2_select, max_leverage=1.0
    )

    # ------------------------------------------------------------------
    # S3: Dislocation V3 — RS Dislocation + Trend Leverage (1.5x Bull)
    # ------------------------------------------------------------------
    def s3_exit(i: int, pos: Position) -> Optional[str]:
        c_idx = col_map[pos.ticker]
        px = close_arr[i, c_idx]
        if pos.days_held >= 63:
            return "max_hold_63d"
        if np.isfinite(px) and px > 0:
            if px / pos.entry_price - 1.0 >= 0.35:
                return "take_profit_35pct"
            if px / pos.peak_close - 1.0 <= -0.12:
                return "trailing_stop_12pct"
            if pos.days_held >= 20 and np.isfinite(sma50_arr[i, c_idx]) and px < sma50_arr[i, c_idx]:
                return "below_sma50_after_20d"
        return None

    def s3_select(i: int, rem_pos: Dict[str, Position], eq: float, rem_exp: float) -> List[Tuple[str, float]]:
        bull = np.isfinite(spy_s200[i]) and (spy_c[i] > spy_s200[i])
        max_exp = 1.50 if bull else 0.50
        max_pos = 6 if bull else 2
        slots = min(max_pos - len(rem_pos), int(np.floor((max_exp - rem_exp + 1e-9) / 0.25)))
        if slots <= 0:
            return []
        mask = (
            elig_arr[i]
            & (dd252_arr[i] <= -0.12)
            & (dd252_arr[i] >= -0.30)
            & (ret10_arr[i] > spy_r10[i] + 0.02)
            & (close_arr[i] > sma20_arr[i])
            & (macd_h_arr[i] > 0.0)
            & (macd_h_arr[i] > macd_h_prev_arr[i])
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        candidates = []
        for j in idxs:
            t = cols[j]
            if t in rem_pos:
                continue
            candidates.append((ret10_arr[i, j] - spy_r10[i], t))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [(t, 0.25) for _, t in candidates[:slots]]

    results["S3: Dislocation V3 (RS + 1.5x Bull)"] = run_swing_backtest(
        "S3: Dislocation V3 (RS + 1.5x Bull)",
        open_df, close_df, rf_daily, rf_annual, start_date, s3_exit, s3_select, max_leverage=1.5
    )

    # ------------------------------------------------------------------
    # S4: Dual Momentum Leaders (1x, Top 10, Monthly)
    # ------------------------------------------------------------------
    def s4_weights(i: int, curr_w: Dict[str, float], eq: float) -> Optional[Dict[str, float]]:
        if not _is_month_end_rebalance(dates, i, start_idx):
            return None
        if not (np.isfinite(spy_s200[i]) and spy_c[i] > spy_s200[i]):
            return {}
        mask = elig_arr[i] & (close_arr[i] > sma200_arr[i]) & np.isfinite(ret_12_1_arr[i])
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return {}
        ranked = sorted(idxs, key=lambda j: ret_12_1_arr[i, j], reverse=True)[:10]
        w = 1.0 / len(ranked)
        return {cols[j]: w for j in ranked}

    results["S4: Dual Momentum Top 10 (1x)"] = run_weight_backtest(
        "S4: Dual Momentum Top 10 (1x)", open_df, close_df, rf_daily, rf_annual, start_date, s4_weights
    )

    # ------------------------------------------------------------------
    # S5: Quality-Momentum / Smooth Compounders (1x, Top 15, Monthly)
    # ------------------------------------------------------------------
    def _top_risk_adj_mom(i: int, n: int) -> List[int]:
        mask = (
            elig_arr[i]
            & (close_arr[i] > sma200_arr[i])
            & np.isfinite(ret126_arr[i])
            & np.isfinite(vol126_arr[i])
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        scores = {j: ret126_arr[i, j] / max(vol126_arr[i, j], 0.05) for j in idxs}
        return sorted(idxs, key=lambda j: scores[j], reverse=True)[:n]

    def s5_weights(i: int, curr_w: Dict[str, float], eq: float) -> Optional[Dict[str, float]]:
        if not _is_month_end_rebalance(dates, i, start_idx):
            return None
        bear = np.isfinite(spy_s200[i]) and (spy_c[i] < spy_s200[i]) and (spy_r63[i] < 0.0)
        if bear:
            return {}
        ranked = _top_risk_adj_mom(i, 15)
        if not ranked:
            return {}
        w = 1.0 / len(ranked)
        return {cols[j]: w for j in ranked}

    results["S5: Quality-Mom Top 15 (1x)"] = run_weight_backtest(
        "S5: Quality-Mom Top 15 (1x)", open_df, close_df, rf_daily, rf_annual, start_date, s5_weights
    )

    # ------------------------------------------------------------------
    # S6: Concentrated Momentum Leaders (1x, Top 5, Biweekly + 15% Stop)
    # ------------------------------------------------------------------
    def s6_weights(i: int, curr_w: Dict[str, float], eq: float) -> Optional[Dict[str, float]]:
        if (i - start_idx) % 10 != 0:
            return None
        mask = (
            elig_arr[i]
            & (close_arr[i] > sma50_arr[i])
            & (close_arr[i] > sma200_arr[i])
            & np.isfinite(ret63_arr[i])
            & np.isfinite(ret126_arr[i])
            & np.isfinite(ret252_arr[i])
            & np.isfinite(vol63_arr[i])
            & np.isfinite(vol126_arr[i])
            & np.isfinite(vol252_arr[i])
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return {}
        scores = {
            j: (
                0.4 * (ret63_arr[i, j] / max(vol63_arr[i, j], 0.05))
                + 0.4 * (ret126_arr[i, j] / max(vol126_arr[i, j], 0.05))
                + 0.2 * (ret252_arr[i, j] / max(vol252_arr[i, j], 0.05))
            )
            for j in idxs
        }
        ranked = sorted(idxs, key=lambda j: scores[j], reverse=True)[:5]
        w = 1.0 / len(ranked)
        return {cols[j]: w for j in ranked}

    results["S6: Conc. Mom Top 5 + 15% Stop (1x)"] = run_weight_backtest(
        "S6: Conc. Mom Top 5 + 15% Stop (1x)",
        open_df, close_df, rf_daily, rf_annual, start_date, s6_weights, stop_loss_pct=0.15
    )

    # ------------------------------------------------------------------
    # S7: Low-Volatility + Momentum Blend (1x, Top 20, Monthly)
    # ------------------------------------------------------------------
    def s7_weights(i: int, curr_w: Dict[str, float], eq: float) -> Optional[Dict[str, float]]:
        if not _is_month_end_rebalance(dates, i, start_idx):
            return None
        mask = elig_arr[i] & np.isfinite(vol63_arr[i]) & np.isfinite(ret126_arr[i])
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return {}
        vols = vol63_arr[i, idxs]
        thresh = np.nanpercentile(vols, 40.0)
        low_vol_idxs = [j for j in idxs if vol63_arr[i, j] <= thresh]
        ranked = sorted(low_vol_idxs, key=lambda j: ret126_arr[i, j], reverse=True)[:20]
        if not ranked:
            return {}
        w = 1.0 / len(ranked)
        return {cols[j]: w for j in ranked}

    results["S7: Low-Vol + Mom Top 20 (1x)"] = run_weight_backtest(
        "S7: Low-Vol + Mom Top 20 (1x)", open_df, close_df, rf_daily, rf_annual, start_date, s7_weights
    )

    # ------------------------------------------------------------------
    # S8: Vol-Targeted Risk-Adj Momentum (Up to 1.8x in Calm Bulls)
    # ------------------------------------------------------------------
    s8_base_idxs: List[int] = []

    def s8_weights(i: int, curr_w: Dict[str, float], eq: float) -> Optional[Dict[str, float]]:
        nonlocal s8_base_idxs
        is_m_end = _is_month_end_rebalance(dates, i, start_idx)
        is_weekly = ((i - start_idx) % 5 == 0)
        if not is_m_end and not is_weekly:
            return None
        if is_m_end or not s8_base_idxs:
            ranked = _top_risk_adj_mom(i, 15)
            if not ranked:
                # Fallback to top 15 by ret126/vol126 regardless of sma200
                mask = elig_arr[i] & np.isfinite(ret126_arr[i]) & np.isfinite(vol126_arr[i])
                idxs = np.where(mask)[0]
                ranked = sorted(
                    idxs, key=lambda j: ret126_arr[i, j] / max(vol126_arr[i, j], 0.05), reverse=True
                )[:15]
            s8_base_idxs = ranked
        if not s8_base_idxs:
            return {}
        # Trailing 20d realized vol of the current base basket
        basket_rets = np.nanmean(daily_ret_arr[max(0, i - 19) : i + 1, s8_base_idxs], axis=1)
        realized_vol = float(np.nanstd(basket_rets, ddof=1) * np.sqrt(252.0)) if len(basket_rets) >= 5 else 0.18
        bull = np.isfinite(spy_s200[i]) and (spy_c[i] > spy_s200[i])
        cap = 1.80 if bull else 0.50
        lev = min(cap, 0.18 / max(realized_vol, 0.06))
        w = lev / len(s8_base_idxs)
        return {cols[j]: w for j in s8_base_idxs}

    results["S8: Vol-Targeted Mom (Up to 1.8x)"] = run_weight_backtest(
        "S8: Vol-Targeted Mom (Up to 1.8x)", open_df, close_df, rf_daily, rf_annual, start_date, s8_weights
    )

    # ------------------------------------------------------------------
    # S9: Long/Short Momentum + Bear Regime Hedge
    # ------------------------------------------------------------------
    def s9_weights(i: int, curr_w: Dict[str, float], eq: float) -> Optional[Dict[str, float]]:
        if not _is_month_end_rebalance(dates, i, start_idx):
            return None
        long_idxs = _top_risk_adj_mom(i, 15)
        if len(long_idxs) < 15:
            mask_l = elig_arr[i] & np.isfinite(ret126_arr[i]) & np.isfinite(vol126_arr[i])
            idxs_l = np.where(mask_l)[0]
            long_idxs = sorted(
                idxs_l, key=lambda j: ret126_arr[i, j] / max(vol126_arr[i, j], 0.05), reverse=True
            )[:15]
        long_set = set(long_idxs)

        bull = np.isfinite(spy_s200[i]) and (spy_c[i] > spy_s200[i])
        short_gross = 0.30 if bull else 0.80
        n_short = 10 if bull else 15

        mask_s = elig_arr[i] & (close_arr[i] < sma200_arr[i]) & np.isfinite(ret126_arr[i])
        idxs_s = [j for j in np.where(mask_s)[0] if j not in long_set]
        if len(idxs_s) < n_short:
            mask_s2 = elig_arr[i] & np.isfinite(ret126_arr[i])
            idxs_s = [j for j in np.where(mask_s2)[0] if j not in long_set]
        short_idxs = sorted(idxs_s, key=lambda j: ret126_arr[i, j])[:n_short]

        target: Dict[str, float] = {}
        if long_idxs:
            wl = 1.0 / len(long_idxs)
            for j in long_idxs:
                target[cols[j]] = wl
        if short_idxs:
            ws = -short_gross / len(short_idxs)
            for j in short_idxs:
                target[cols[j]] = ws
        return target

    results["S9: Long/Short Mom + Bear Hedge"] = run_weight_backtest(
        "S9: Long/Short Mom + Bear Hedge", open_df, close_df, rf_daily, rf_annual, start_date, s9_weights
    )

    # ------------------------------------------------------------------
    # S10: Connors-Style RSI(2) Mean Reversion in Uptrends (1x, max 8 pos)
    # ------------------------------------------------------------------
    def s10_exit(i: int, pos: Position) -> Optional[str]:
        c_idx = col_map[pos.ticker]
        px = close_arr[i, c_idx]
        s5 = sma5_arr[i, c_idx]
        if pos.days_held >= 10:
            return "max_hold_10d"
        if np.isfinite(px) and np.isfinite(s5) and px > s5:
            return "above_sma5"
        return None

    def s10_select(i: int, rem_pos: Dict[str, Position], eq: float, rem_exp: float) -> List[Tuple[str, float]]:
        slots = 8 - len(rem_pos)
        if slots <= 0:
            return []
        mask = elig_arr[i] & (close_arr[i] > sma200_arr[i]) & (rsi2_arr[i] < 15.0)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        candidates = []
        for j in idxs:
            t = cols[j]
            if t in rem_pos:
                continue
            candidates.append((rsi2_arr[i, j], t))
        candidates.sort(key=lambda x: x[0])  # lowest RSI(2) first
        return [(t, 1.0 / 8.0) for _, t in candidates[:slots]]

    results["S10: RSI(2) Uptrend Dip (1x)"] = run_swing_backtest(
        "S10: RSI(2) Uptrend Dip (1x)",
        open_df, close_df, rf_daily, rf_annual, start_date, s10_exit, s10_select, max_leverage=1.0
    )

    return results
