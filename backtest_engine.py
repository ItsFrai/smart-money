"""Leak-free daily backtest engine for S&P 500 swing and rebalance strategies."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

ONE_WAY_COST = 0.0007  # 7 bps slippage + commission per side


@dataclass
class Position:
    ticker: str
    shares: float
    entry_date: pd.Timestamp
    entry_price: float
    peak_close: float
    days_held: int = 0


def compute_rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Wilder's RSI computed vectorized across all columns."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Where avg_loss == 0 and avg_gain > 0, RSI is 100
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def compute_ema(df: pd.DataFrame, span: int) -> pd.DataFrame:
    return df.ewm(span=span, adjust=False, min_periods=span).mean()


def compute_sma(df: pd.DataFrame, window: int) -> pd.DataFrame:
    return df.rolling(window=window, min_periods=window).mean()


def compute_macd_hist(
    close: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    macd_line = compute_ema(close, fast) - compute_ema(close, slow)
    signal_line = compute_ema(macd_line, signal)
    return macd_line - signal_line


def build_eligibility_mask(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> pd.DataFrame:
    """Boolean mask [date x ticker] for tradable S&P 500 stocks on each date."""
    dates = close_df.index
    cols = close_df.columns

    # Date added mask
    date_map: Dict[str, Optional[pd.Timestamp]] = {}
    if meta_df is not None and not meta_df.empty:
        for _, row in meta_df.iterrows():
            sym = str(row["Symbol"]).strip()
            dt = pd.to_datetime(row.get("Date added", ""), errors="coerce")
            date_map[sym] = None if pd.isna(dt) else dt.normalize()

    date_mask = np.ones((len(dates), len(cols)), dtype=bool)
    for j, col in enumerate(cols):
        dt = date_map.get(col)
        if dt is not None:
            date_mask[:, j] = dates >= dt

    date_mask_df = pd.DataFrame(date_mask, index=dates, columns=cols)
    dollar_vol = close_df * vol_df
    med_dv20 = dollar_vol.rolling(20, min_periods=10).median()

    eligible = (
        close_df.notna()
        & (close_df > 5.0)
        & (med_dv20 > 10_000_000.0)
        & date_mask_df
    )
    return eligible


def get_risk_free_series(benchmarks: dict) -> Tuple[pd.Series, pd.Series]:
    """Return (rf_daily_return, rf_annual_rate) aligned to benchmark index."""
    b_close = benchmarks["close"]
    shy_ret = b_close["SHY"].pct_change().fillna(0.0)
    if "^IRX" in b_close.columns:
        irx = b_close["^IRX"].ffill().bfill().clip(lower=0.0) / 100.0
    else:
        irx = (shy_ret * 252.0).rolling(20).mean().bfill().clip(lower=0.0)
    return shy_ret, irx


def run_swing_backtest(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    rf_annual: pd.Series,
    start_date: str,
    check_exit_fn: Callable[[int, Position], Optional[str]],
    select_entries_fn: Callable[[int, Dict[str, Position], float, float], List[Tuple[str, float]]],
    max_leverage: float = 1.0,
) -> dict:
    """
    Event-driven daily swing simulator with T+1 open execution.
    Signals computed at close[i] execute at open[i+1].
    """
    dates = close_df.index
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    col_map = {c: idx for idx, c in enumerate(close_df.columns)}

    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    # Forward-filled close strictly for valuing already-held positions if a single-day NaN occurs
    mtm_close_arr = close_df.ffill().to_numpy(dtype=np.float64)
    rf_d_arr = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    rf_a_arr = rf_annual.reindex(dates).fillna(0.02).to_numpy(dtype=np.float64)

    cash = 1.0
    positions: Dict[str, Position] = {}
    pending_exits: List[Tuple[str, str]] = []
    pending_entries: List[Tuple[str, float]] = []

    equity_vals = np.full(len(dates) - start_idx, np.nan)
    gross_exp_vals = np.zeros(len(dates) - start_idx)
    turnover_vals = np.zeros(len(dates) - start_idx)
    trades: List[dict] = []

    prev_equity = 1.0

    for i in range(start_idx, len(dates)):
        dt = dates[i]
        out_idx = i - start_idx
        day_traded_notional = 0.0

        # 1. Execute pending exits at open[i]
        for ticker, reason in pending_exits:
            pos = positions.get(ticker)
            if pos is None:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = mtm_close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = pos.peak_close
            gross_proceeds = pos.shares * px
            cost = gross_proceeds * ONE_WAY_COST
            cash += gross_proceeds - cost
            day_traded_notional += gross_proceeds
            net_ret = (px * (1.0 - ONE_WAY_COST)) / (pos.entry_price * (1.0 + ONE_WAY_COST)) - 1.0
            trades.append({
                "strategy": name,
                "ticker": ticker,
                "entry_date": pos.entry_date,
                "exit_date": dt,
                "entry_price": pos.entry_price,
                "exit_price": px,
                "net_return": net_ret,
                "hold_days": pos.days_held,
                "exit_reason": reason,
            })
            del positions[ticker]

        # 2. Execute pending entries at open[i]
        current_long_open = 0.0
        for t, pos in positions.items():
            c_idx = col_map[t]
            px_t = open_arr[i, c_idx]
            if not np.isfinite(px_t) or px_t <= 0:
                px_t = mtm_close_arr[i, c_idx]
            current_long_open += pos.shares * px_t

        for ticker, target_frac in pending_entries:
            if ticker in positions:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                continue

            desired_notional = target_frac * prev_equity
            if max_leverage <= 1.0 + 1e-9:
                max_buy = max(0.0, cash / (1.0 + ONE_WAY_COST))
            else:
                # Cap total gross long exposure at max_leverage * prev_equity
                room = max(0.0, max_leverage * prev_equity - current_long_open)
                max_buy = room
            alloc = min(desired_notional, max_buy)
            if alloc <= 1e-6:
                continue
            shares = alloc / px
            cash -= alloc * (1.0 + ONE_WAY_COST)
            current_long_open += alloc
            day_traded_notional += alloc
            positions[ticker] = Position(
                ticker=ticker,
                shares=shares,
                entry_date=dt,
                entry_price=px,
                peak_close=px,
                days_held=0,
            )

        pending_exits = []
        pending_entries = []

        # 3. Cash yield or margin interest for day i
        if cash > 0.0:
            cash *= (1.0 + rf_d_arr[i])
        elif cash < 0.0:
            margin_rate_d = (rf_a_arr[i] + 0.015) / 252.0
            cash -= (-cash) * margin_rate_d

        # 4. Mark-to-market at close[i]
        long_val = 0.0
        for t, pos in positions.items():
            c_idx = col_map[t]
            px_c = close_arr[i, c_idx]
            if not np.isfinite(px_c) or px_c <= 0:
                px_c = mtm_close_arr[i, c_idx]
            pos.days_held += 1
            if px_c > pos.peak_close:
                pos.peak_close = px_c
            long_val += pos.shares * px_c

        equity = cash + long_val
        equity_vals[out_idx] = equity
        gross_exp_vals[out_idx] = long_val / equity if equity > 0 else 0.0
        turnover_vals[out_idx] = day_traded_notional / prev_equity if prev_equity > 0 else 0.0
        prev_equity = equity

        # 5. Evaluate signals at close[i] for execution on i+1
        if i + 1 < len(dates):
            remaining_positions: Dict[str, Position] = {}
            remaining_val = 0.0
            for t, pos in positions.items():
                reason = check_exit_fn(i, pos)
                if reason is not None:
                    pending_exits.append((t, reason))
                else:
                    remaining_positions[t] = pos
                    c_idx = col_map[t]
                    px_c = mtm_close_arr[i, c_idx]
                    remaining_val += pos.shares * px_c

            remaining_exp = remaining_val / equity if equity > 0 else 0.0
            pending_entries = select_entries_fn(i, remaining_positions, equity, remaining_exp)

    eq_series = pd.Series(equity_vals, index=dates[start_idx:], name=name)
    exp_series = pd.Series(gross_exp_vals, index=dates[start_idx:])
    to_series = pd.Series(turnover_vals, index=dates[start_idx:])
    trades_df = pd.DataFrame(trades)
    return {
        "name": name,
        "equity": eq_series,
        "gross_exposure": exp_series,
        "turnover": to_series,
        "trades": trades_df,
    }


def run_weight_backtest(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    rf_annual: pd.Series,
    start_date: str,
    target_weights_fn: Callable[[int, Dict[str, float], float], Optional[Dict[str, float]]],
    stop_loss_pct: Optional[float] = None,
) -> dict:
    """
    Weight-based simulator with T+1 open execution and exact drift.
    Supports long/short weights, leverage, cash yield (SHY), and optional per-position trailing stop.
    If target_weights_fn returns None on day i, existing drifted weights are kept.
    """
    dates = close_df.index
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    col_map = {c: idx for idx, c in enumerate(close_df.columns)}

    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    mtm_close_arr = close_df.ffill().to_numpy(dtype=np.float64)
    rf_d_arr = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    rf_a_arr = rf_annual.reindex(dates).fillna(0.02).to_numpy(dtype=np.float64)

    equity = 1.0
    weights: Dict[str, float] = {}  # weights at close[i-1]
    peak_prices: Dict[str, float] = {}
    pending_target: Optional[Dict[str, float]] = None

    equity_vals = np.full(len(dates) - start_idx, np.nan)
    gross_exp_vals = np.zeros(len(dates) - start_idx)
    turnover_vals = np.zeros(len(dates) - start_idx)

    for i in range(start_idx, len(dates)):
        out_idx = i - start_idx

        # 1. Overnight return from close[i-1] to open[i] on existing weights
        w_at_open: Dict[str, float] = {}
        overnight_ret = 0.0
        for t, w in weights.items():
            c_idx = col_map[t]
            c_prev = mtm_close_arr[i - 1, c_idx]
            o_curr = open_arr[i, c_idx]
            if np.isfinite(c_prev) and c_prev > 0 and np.isfinite(o_curr) and o_curr > 0:
                r_on = o_curr / c_prev - 1.0
            else:
                r_on = 0.0
            overnight_ret += w * r_on
            w_at_open[t] = w * (1.0 + r_on)

        # Normalize drifted open weights relative to post-overnight equity
        if abs(1.0 + overnight_ret) > 1e-9:
            scale_on = 1.0 + overnight_ret
            w_at_open = {t: val / scale_on for t, val in w_at_open.items()}
        equity *= max(1e-6, 1.0 + overnight_ret)

        # 2. Rebalance at open[i] if pending_target is set
        day_turnover = 0.0
        if pending_target is not None:
            all_tickers = set(w_at_open.keys()) | set(pending_target.keys())
            day_turnover = sum(
                abs(pending_target.get(t, 0.0) - w_at_open.get(t, 0.0))
                for t in all_tickers
            )
            equity *= max(0.0, 1.0 - day_turnover * ONE_WAY_COST)
            active_w = {t: w for t, w in pending_target.items() if abs(w) > 1e-9}
            # Initialize/retain peak prices for trailing stop tracking
            new_peaks = {}
            for t in active_w:
                c_idx = col_map[t]
                px_o = open_arr[i, c_idx]
                if not np.isfinite(px_o) or px_o <= 0:
                    px_o = mtm_close_arr[i, c_idx]
                if t in peak_prices and t in weights:
                    new_peaks[t] = max(peak_prices[t], px_o)
                else:
                    new_peaks[t] = px_o
            peak_prices = new_peaks
            pending_target = None
        else:
            active_w = w_at_open

        # 3. Intraday return from open[i] to close[i] + financing
        long_exp = sum(w for w in active_w.values() if w > 0)
        short_exp = sum(-w for w in active_w.values() if w < 0)

        intraday_ret = 0.0
        w_close_num: Dict[str, float] = {}
        for t, w in active_w.items():
            c_idx = col_map[t]
            o_curr = open_arr[i, c_idx]
            c_curr = close_arr[i, c_idx]
            if not np.isfinite(c_curr) or c_curr <= 0:
                c_curr = mtm_close_arr[i, c_idx]
            if np.isfinite(o_curr) and o_curr > 0 and np.isfinite(c_curr) and c_curr > 0:
                r_id = c_curr / o_curr - 1.0
            else:
                r_id = 0.0
            intraday_ret += w * r_id
            w_close_num[t] = w * (1.0 + r_id)
            if t in peak_prices and c_curr > peak_prices[t]:
                peak_prices[t] = c_curr

        # Financing cost / cash yield for day i
        fin_ret = 0.0
        if long_exp < 1.0:
            fin_ret += (1.0 - long_exp) * rf_d_arr[i]
        elif long_exp > 1.0:
            fin_ret -= (long_exp - 1.0) * (rf_a_arr[i] + 0.015) / 252.0
        if short_exp > 0.0:
            fin_ret -= short_exp * (0.01 / 252.0)

        total_day_after_open = intraday_ret + fin_ret
        equity *= max(1e-6, 1.0 + total_day_after_open)

        denom = max(1e-6, 1.0 + total_day_after_open)
        weights = {t: val / denom for t, val in w_close_num.items()}

        equity_vals[out_idx] = equity
        gross_exp_vals[out_idx] = long_exp + short_exp
        turnover_vals[out_idx] = day_turnover

        # 4. At close[i], check scheduled rebalance OR per-position stop loss
        if i + 1 < len(dates):
            new_w = target_weights_fn(i, weights, equity)
            if new_w is not None:
                pending_target = new_w
            elif stop_loss_pct is not None and weights:
                stopped = []
                for t, w in weights.items():
                    if w <= 0:
                        continue
                    c_idx = col_map[t]
                    c_curr = mtm_close_arr[i, c_idx]
                    pk = peak_prices.get(t, c_curr)
                    if pk > 0 and (c_curr / pk - 1.0) <= -stop_loss_pct:
                        stopped.append(t)
                if stopped:
                    pending_target = {t: w for t, w in weights.items() if t not in stopped}

    eq_series = pd.Series(equity_vals, index=dates[start_idx:], name=name)
    exp_series = pd.Series(gross_exp_vals, index=dates[start_idx:])
    to_series = pd.Series(turnover_vals, index=dates[start_idx:])
    return {
        "name": name,
        "equity": eq_series,
        "gross_exposure": exp_series,
        "turnover": to_series,
        "trades": pd.DataFrame(),
    }


def compute_metrics(
    result: dict,
    rf_daily: pd.Series,
) -> Tuple[dict, pd.Series]:
    """Compute risk-adjusted performance metrics and calendar-year returns."""
    eq = result["equity"].dropna()
    rets = eq.pct_change().fillna(0.0)
    rf = rf_daily.reindex(eq.index).fillna(0.0)

    n_days = len(eq)
    years = n_days / 252.0
    total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0

    ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0))
    excess = rets - rf
    ann_excess = float(excess.mean() * 252.0)
    sharpe = ann_excess / ann_vol if ann_vol > 1e-9 else 0.0

    downside = excess.clip(upper=0.0)
    down_dev = float(np.sqrt((downside ** 2).mean()) * np.sqrt(252.0))
    sortino = ann_excess / down_dev if down_dev > 1e-9 else 0.0

    running_max = eq.cummax()
    dd = eq / running_max - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    exp = result.get("gross_exposure")
    avg_exp = float(exp.mean()) if exp is not None else 1.0
    pct_invested = float((exp > 0.01).mean()) if exp is not None else 1.0

    to = result.get("turnover")
    ann_turnover = float(to.sum() / years) if to is not None and years > 0 else 0.0

    trades_df = result.get("trades")
    n_trades = len(trades_df) if trades_df is not None and not trades_df.empty else 0
    win_rate = float((trades_df["net_return"] > 0).mean()) if n_trades > 0 else np.nan
    avg_trade_ret = float(trades_df["net_return"].mean()) if n_trades > 0 else np.nan
    avg_hold = float(trades_df["hold_days"].mean()) if n_trades > 0 else np.nan

    # Year-by-year returns
    yearly = eq.groupby(eq.index.year).apply(
        lambda s: s.iloc[-1] / (eq.loc[:s.index[0]].iloc[-2] if len(eq.loc[:s.index[0]]) >= 2 else s.iloc[0]) - 1.0
    )

    metrics = {
        "Strategy": result["name"],
        "Total Return": total_ret,
        "CAGR": cagr,
        "Ann Vol": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
        "Calmar": calmar,
        "Avg Exposure": avg_exp,
        "Pct Time Invested": pct_invested,
        "Ann Turnover": ann_turnover,
        "Trades": n_trades,
        "Win Rate": win_rate,
        "Avg Trade Ret": avg_trade_ret,
        "Avg Hold Days": avg_hold,
    }
    return metrics, yearly
