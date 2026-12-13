"""Fundamental + Technical Cash-Patient Sniper Backtester (Zero Lookahead)."""

import os
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from data_store import FUNDAMENTALS_PATH, read_table

from backtest_engine import (
    ONE_WAY_COST,
    Position,
    compute_ema,
    compute_macd_hist,
    compute_metrics,
    compute_rsi,
    compute_sma,
    get_risk_free_series,
    run_swing_backtest,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
INIT_CAPITAL = 100_000.0


def build_point_in_time_fundamentals(
    fund_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    cols: pd.Index,
) -> Dict[str, pd.DataFrame]:
    """Build [dates x tickers] panels strictly respecting available_date <= t."""
    fields = ["rev_growth_yoy", "op_margin", "gross_margin", "fcf_margin", "net_income_pos", "fcf_pos"]
    panels = {
        k: pd.DataFrame(np.nan if "pos" not in k else False, index=dates, columns=cols)
        for k in fields
    }
    if fund_df.empty:
        return panels

    dates_df = pd.DataFrame({"date": pd.to_datetime(dates).astype("datetime64[ns]")})
    for t, grp in fund_df.groupby("ticker"):
        if t not in cols:
            continue
        g = grp.sort_values("available_date").dropna(subset=["available_date"]).copy()
        if g.empty:
            continue
        g["available_date"] = pd.to_datetime(g["available_date"]).astype("datetime64[ns]")
        merged = pd.merge_asof(
            dates_df,
            g[["available_date"] + fields],
            left_on="date",
            right_on="available_date",
            direction="backward",
        )
        for k in fields:
            vals = merged[k].to_numpy()
            if "pos" in k:
                vals = np.where(pd.isna(vals), False, vals.astype(bool))
            panels[k][t] = vals
    return panels


def evaluate_all_signals(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    signal_mask: np.ndarray,
    check_exit_fn: Callable[[int, Position], Optional[str]],
    start_date: str,
    cooldown_days: int = 15,
) -> pd.DataFrame:
    """
    Evaluate EVERY independent signal across all stocks (no slot cap),
    with T+1 open execution, 7 bps one-way slippage, and per-ticker cooldown.
    """
    dates = close_df.index
    cols = close_df.columns
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    mtm_close_arr = close_df.ffill().to_numpy(dtype=np.float64)

    trades: List[dict] = []
    for j, ticker in enumerate(cols):
        active_pos: Optional[Position] = None
        last_exit_idx = -999
        pending_entry = False
        pending_exit_reason: Optional[str] = None

        for i in range(start_idx, len(dates)):
            dt = dates[i]
            if pending_exit_reason is not None and active_pos is not None:
                px = open_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = mtm_close_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = active_pos.peak_close
                net_ret = (px * (1.0 - ONE_WAY_COST)) / (active_pos.entry_price * (1.0 + ONE_WAY_COST)) - 1.0
                trades.append({
                    "strategy": name,
                    "ticker": ticker,
                    "entry_date": active_pos.entry_date,
                    "exit_date": dt,
                    "entry_price": active_pos.entry_price,
                    "exit_price": px,
                    "net_return": net_ret,
                    "hold_days": active_pos.days_held,
                    "exit_reason": pending_exit_reason,
                })
                active_pos = None
                last_exit_idx = i
                pending_exit_reason = None

            if pending_entry and active_pos is None:
                px = open_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = close_arr[i, j]
                if np.isfinite(px) and px > 0:
                    active_pos = Position(
                        ticker=ticker,
                        shares=1.0,
                        entry_date=dt,
                        entry_price=px,
                        peak_close=px,
                        days_held=0,
                    )
                pending_entry = False

            if active_pos is not None:
                px_c = close_arr[i, j]
                if not np.isfinite(px_c) or px_c <= 0:
                    px_c = mtm_close_arr[i, j]
                active_pos.days_held += 1
                if px_c > active_pos.peak_close:
                    active_pos.peak_close = px_c
                if i + 1 < len(dates):
                    reason = check_exit_fn(i, active_pos)
                    if reason is not None:
                        pending_exit_reason = reason
            else:
                if i + 1 < len(dates) and (i - last_exit_idx) >= cooldown_days and signal_mask[i, j]:
                    pending_entry = True

    return pd.DataFrame(trades)


def compute_trade_stats(trades_df: pd.DataFrame) -> dict:
    if trades_df is None or trades_df.empty:
        return {
            "Trades": 0,
            "Win Rate": np.nan,
            "Avg Return/Trade": np.nan,
            "Median Return/Trade": np.nan,
            "Avg Win": np.nan,
            "Avg Loss": np.nan,
            "Profit Factor": np.nan,
            "Avg Hold Days": np.nan,
        }
    rets = trades_df["net_return"]
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    gross_win = float(wins.sum()) if not wins.empty else 0.0
    gross_loss = float(abs(losses.sum())) if not losses.empty else 0.0
    pf = gross_win / gross_loss if gross_loss > 1e-9 else (np.inf if gross_win > 0 else np.nan)
    return {
        "Trades": len(trades_df),
        "Win Rate": float((rets > 0).mean()),
        "Avg Return/Trade": float(rets.mean()),
        "Median Return/Trade": float(rets.median()),
        "Avg Win": float(wins.mean()) if not wins.empty else np.nan,
        "Avg Loss": float(losses.mean()) if not losses.empty else np.nan,
        "Profit Factor": pf,
        "Avg Hold Days": float(trades_df["hold_days"].mean()),
    }


def make_benchmark_result(name: str, close_series: pd.Series, start_date: str) -> dict:
    s = close_series.loc[start_date:].dropna()
    eq = (s / s.iloc[0]).rename(name)
    return {
        "name": name,
        "equity": eq,
        "gross_exposure": pd.Series(1.0, index=eq.index),
        "turnover": pd.Series(0.0, index=eq.index),
        "trades": pd.DataFrame(),
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    open_df = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    close_df = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    vol_df = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    fund_df = read_table(FUNDAMENTALS_PATH)

    dates = close_df.index
    cols = close_df.columns
    col_map = {c: idx for idx, c in enumerate(cols)}
    rf_daily, rf_annual = get_risk_free_series(benchmarks)

    # Point-in-time fundamental panels
    pit = build_point_in_time_fundamentals(fund_df, dates, cols)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    gross_m = pit["gross_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)
    fcf_pos = pit["fcf_pos"].to_numpy(dtype=bool)

    # Find earliest date where >= 80 tickers have YoY rev growth available
    fund_cov = pit["rev_growth_yoy"].notna().sum(axis=1)
    valid_fund_dates = fund_cov[fund_cov >= 80].index
    fund_start = str(max(pd.Timestamp("2022-04-01"), valid_fund_dates.min()).date()) if len(valid_fund_dates) else "2022-04-01"
    print(f"Point-in-time fundamental window start: {fund_start} -> {dates[-1].date()} (coverage on start: {int(fund_cov.loc[fund_start])} tickers)")

    # Eligibility (no S&P 500 Date added cap; pure liquidity + price > $5)
    med_dv20 = (close_df * vol_df).rolling(20, min_periods=10).median()
    elig_arr = (close_df.notna() & (close_df > 5.0) & (med_dv20 > 10_000_000.0)).to_numpy(dtype=bool)

    # Technical features
    close_arr = close_df.to_numpy(dtype=np.float64)
    daily_ret = close_df.pct_change(fill_method=None)
    high_252 = close_df.rolling(252, min_periods=150).max()
    dd252_arr = (close_df / high_252 - 1.0).to_numpy(dtype=np.float64)

    rsi14 = compute_rsi(close_df, 14)
    rsi14_arr = rsi14.to_numpy(dtype=np.float64)
    rsi14_prev_arr = rsi14.shift(1).to_numpy(dtype=np.float64)
    rsi14_min15_arr = rsi14.rolling(15, min_periods=5).min().to_numpy(dtype=np.float64)

    ema10_arr = compute_ema(close_df, 10).to_numpy(dtype=np.float64)
    sma20_arr = compute_sma(close_df, 20).to_numpy(dtype=np.float64)
    sma50 = compute_sma(close_df, 50)
    z50_arr = ((close_df - sma50) / close_df.rolling(50, min_periods=40).std().replace(0.0, np.nan)).to_numpy(dtype=np.float64)

    macd_h = compute_macd_hist(close_df, 12, 26, 9)
    macd_h_arr = macd_h.to_numpy(dtype=np.float64)
    macd_h_prev_arr = macd_h.shift(1).to_numpy(dtype=np.float64)

    ret5_arr = (close_df / close_df.shift(5) - 1.0).to_numpy(dtype=np.float64)
    ret10_arr = (close_df / close_df.shift(10) - 1.0).to_numpy(dtype=np.float64)
    ret252 = close_df / close_df.shift(252) - 1.0
    vol252 = daily_ret.rolling(252, min_periods=180).std() * np.sqrt(252.0)
    prior_sharpe_arr = (ret252 / vol252.clip(lower=0.05)).shift(21).to_numpy(dtype=np.float64)
    ret504_arr = (close_df / close_df.shift(504) - 1.0).to_numpy(dtype=np.float64)

    spy_close = benchmarks["close"]["SPY"].reindex(dates)
    spy_r10 = (spy_close / spy_close.shift(10) - 1.0).to_numpy(dtype=np.float64)

    # Signal Masks
    # Sniper A: Fundamental Growth + Dislocation + Reversal
    mask_a = (
        elig_arr
        & (np.nan_to_num(rev_g, nan=-9.0) >= 0.10)
        & ((np.nan_to_num(op_m, nan=-9.0) >= 0.15) | (np.nan_to_num(fcf_m, nan=-9.0) >= 0.10))
        & ni_pos
        & (dd252_arr <= -0.15)
        & (dd252_arr >= -0.55)
        & (rsi14_min15_arr < 38.0)
        & (rsi14_arr > 38.0)
        & (rsi14_arr > rsi14_prev_arr)
        & (close_arr > ema10_arr)
        & (ret5_arr > 0.0)
    )

    # Sniper B: High-Conviction A+ Compounder Sniper
    mask_b = (
        elig_arr
        & (np.nan_to_num(rev_g, nan=-9.0) >= 0.15)
        & (
            (np.nan_to_num(op_m, nan=-9.0) >= 0.20)
            | ((np.nan_to_num(gross_m, nan=-9.0) >= 0.55) & fcf_pos)
        )
        & ni_pos
        & (dd252_arr <= -0.18)
        & (dd252_arr >= -0.60)
        & ((rsi14_min15_arr < 35.0) | (z50_arr < -1.8))
        & (close_arr > ema10_arr)
        & (macd_h_arr > macd_h_prev_arr)
        & (ret5_arr > 0.0)
    )

    # Sniper C: Fundamental Quality + Confirmed Reversal
    mask_c = (
        elig_arr
        & (np.nan_to_num(rev_g, nan=-9.0) >= 0.10)
        & (np.nan_to_num(op_m, nan=-9.0) >= 0.15)
        & ni_pos
        & fcf_pos
        & (dd252_arr <= -0.15)
        & (dd252_arr >= -0.60)
        & (close_arr > sma20_arr)
        & (ret10_arr > spy_r10[:, None] + 0.02)
        & (macd_h_arr > 0.0)
        & (macd_h_arr > macd_h_prev_arr)
    )

    # Sniper D: 11-Year Cash-Patient Compounder Sniper (2016-2026)
    mask_d = (
        elig_arr
        & (np.nan_to_num(ret504_arr, nan=-9.0) > 0.40)
        & (np.nan_to_num(prior_sharpe_arr, nan=-9.0) > 0.80)
        & (dd252_arr <= -0.18)
        & (dd252_arr >= -0.60)
        & ((rsi14_min15_arr < 35.0) | (z50_arr < -1.8))
        & (close_arr > ema10_arr)
        & (macd_h_arr > macd_h_prev_arr)
        & (ret5_arr > 0.0)
    )

    def make_exit(max_hold: int, tp: float, trail: float) -> Callable[[int, Position], Optional[str]]:
        def _exit(i: int, pos: Position) -> Optional[str]:
            c_idx = col_map[pos.ticker]
            px = close_arr[i, c_idx]
            if pos.days_held >= max_hold:
                return f"max_hold_{max_hold}d"
            if np.isfinite(px) and px > 0:
                if px / pos.entry_price - 1.0 >= tp:
                    return f"take_profit_{int(tp*100)}pct"
                if px / pos.peak_close - 1.0 <= -trail:
                    return f"trailing_stop_{int(trail*100)}pct"
            return None
        return _exit

    def make_selector(sig_mask: np.ndarray, max_pos: int, score_fn: Callable[[int, int], float]) -> Callable:
        wt = 1.0 / max_pos
        def _select(i: int, rem_pos: Dict[str, Position], eq: float, rem_exp: float) -> List[Tuple[str, float]]:
            slots = max_pos - len(rem_pos)
            if slots <= 0:
                return []
            idxs = np.where(sig_mask[i])[0]
            if len(idxs) == 0:
                return []
            cands = []
            for j in idxs:
                t = cols[j]
                if t in rem_pos:
                    continue
                sc = score_fn(i, j)
                if not np.isfinite(sc):
                    sc = 0.0
                cands.append((sc, t))
            cands.sort(key=lambda x: x[0], reverse=True)
            return [(t, wt) for _, t in cands[:slots]]
        return _select

    specs = [
        ("Sniper A: Fund Growth + Reversal (5x20%)", mask_a, 5, 63, 0.35, 0.15, fund_start, lambda i, j: float(rev_g[i, j]) + float(op_m[i, j])),
        ("Sniper B: A+ Compounder Sniper (4x25%)", mask_b, 4, 65, 0.40, 0.15, fund_start, lambda i, j: float(rev_g[i, j]) + float(op_m[i, j])),
        ("Sniper C: Fund Quality + Conf Reversal (4x25%)", mask_c, 4, 65, 0.40, 0.15, fund_start, lambda i, j: float(ret10_arr[i, j] - spy_r10[i])),
        ("Sniper D: 11Y Compounder Proxy Sniper (4x25%)", mask_d, 4, 65, 0.40, 0.15, "2016-01-04", lambda i, j: float(prior_sharpe_arr[i, j])),
    ]

    summary_rows = []
    all_port_trades = []
    all_sig_trades = []

    for name, msk, max_p, mh, tp, trl, s_dt, sc_fn in specs:
        ex_fn = make_exit(mh, tp, trl)
        sel_fn = make_selector(msk, max_p, sc_fn)
        res = run_swing_backtest(name, open_df, close_df, rf_daily, rf_annual, s_dt, ex_fn, sel_fn, max_leverage=1.0)
        m, _ = compute_metrics(res, rf_daily)
        p_trades = res["trades"]
        s_trades = evaluate_all_signals(name, open_df, close_df, msk, ex_fn, s_dt, cooldown_days=15)

        p_stats = compute_trade_stats(p_trades)
        s_stats = compute_trade_stats(s_trades)
        end_val = INIT_CAPITAL * (1.0 + m["Total Return"])
        profit_usd = end_val - INIT_CAPITAL
        avg_cash_pct = 1.0 - m["Avg Exposure"]

        summary_rows.append({
            "Strategy": name,
            "Window": f"{s_dt}..{dates[-1].date()}",
            "End Value ($100k)": end_val,
            "Profit ($)": profit_usd,
            "Total Return": m["Total Return"],
            "CAGR": m["CAGR"],
            "Sharpe": m["Sharpe"],
            "Max Drawdown": m["Max Drawdown"],
            "Avg Cash %": avg_cash_pct,
            "Port Trades": p_stats["Trades"],
            "Port Win Rate": p_stats["Win Rate"],
            "Port Avg Ret/Trade": p_stats["Avg Return/Trade"],
            "Port Avg Win": p_stats["Avg Win"],
            "Port Avg Loss": p_stats["Avg Loss"],
            "Port Profit Factor": p_stats["Profit Factor"],
            "Port Avg Hold": p_stats["Avg Hold Days"],
            "AllSig Trades": s_stats["Trades"],
            "AllSig Win Rate": s_stats["Win Rate"],
            "AllSig Avg Ret/Trade": s_stats["Avg Return/Trade"],
            "AllSig Med Ret/Trade": s_stats["Median Return/Trade"],
            "AllSig Avg Win": s_stats["Avg Win"],
            "AllSig Avg Loss": s_stats["Avg Loss"],
            "AllSig Profit Factor": s_stats["Profit Factor"],
        })

        if not p_trades.empty:
            p_trades = p_trades.copy()
            p_trades["mode"] = "portfolio"
            all_port_trades.append(p_trades)
        if not s_trades.empty:
            s_trades = s_trades.copy()
            s_trades["mode"] = "all_signals"
            all_sig_trades.append(s_trades)

    # Benchmarks for both windows
    for b_name, ticker in [("SPY", "SPY"), ("QQQ", "QQQ")]:
        for s_dt, label in [(fund_start, f"{b_name} ({fund_start[:4]}..2026)"), ("2016-01-04", f"{b_name} (2016..2026)")]:
            bres = make_benchmark_result(label, benchmarks["close"][ticker], s_dt)
            bm, _ = compute_metrics(bres, rf_daily)
            end_val = INIT_CAPITAL * (1.0 + bm["Total Return"])
            summary_rows.append({
                "Strategy": label,
                "Window": f"{s_dt}..{dates[-1].date()}",
                "End Value ($100k)": end_val,
                "Profit ($)": end_val - INIT_CAPITAL,
                "Total Return": bm["Total Return"],
                "CAGR": bm["CAGR"],
                "Sharpe": bm["Sharpe"],
                "Max Drawdown": bm["Max Drawdown"],
                "Avg Cash %": 0.0,
                "Port Trades": 0,
                "Port Win Rate": np.nan,
                "Port Avg Ret/Trade": np.nan,
                "Port Avg Win": np.nan,
                "Port Avg Loss": np.nan,
                "Port Profit Factor": np.nan,
                "Port Avg Hold": np.nan,
                "AllSig Trades": 0,
                "AllSig Win Rate": np.nan,
                "AllSig Avg Ret/Trade": np.nan,
                "AllSig Med Ret/Trade": np.nan,
                "AllSig Avg Win": np.nan,
                "AllSig Avg Loss": np.nan,
                "AllSig Profit Factor": np.nan,
            })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(os.path.join(RESULTS_DIR, "sniper_summary.csv"), index=False)

    trades_combined = pd.concat(all_port_trades + all_sig_trades, ignore_index=True) if (all_port_trades or all_sig_trades) else pd.DataFrame()
    trades_combined.to_csv(os.path.join(RESULTS_DIR, "sniper_trades.csv"), index=False)

    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)

    print("\n=== SNIPER PORTFOLIO SUMMARY ($100k Initial) ===")
    p_cols = ["Strategy", "Window", "End Value ($100k)", "Profit ($)", "Total Return", "CAGR", "Sharpe", "Max Drawdown", "Avg Cash %", "Port Trades", "Port Win Rate", "Port Avg Ret/Trade", "Port Profit Factor"]
    p_disp = sum_df[p_cols].copy()
    for c in ["End Value ($100k)", "Profit ($)"]:
        p_disp[c] = p_disp[c].apply(lambda v: f"${v:,.0f}")
    for c in ["Total Return", "CAGR", "Max Drawdown", "Avg Cash %", "Port Win Rate", "Port Avg Ret/Trade"]:
        p_disp[c] = p_disp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["Sharpe", "Port Profit Factor"]:
        p_disp[c] = p_disp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print(p_disp.to_string(index=False))

    print("\n=== TRADE-LEVEL EXPECTANCY (ALL INDEPENDENT SIGNALS vs PORTFOLIO) ===")
    t_cols = ["Strategy", "Port Trades", "Port Win Rate", "Port Avg Ret/Trade", "Port Avg Win", "Port Avg Loss", "Port Profit Factor", "Port Avg Hold", "AllSig Trades", "AllSig Win Rate", "AllSig Avg Ret/Trade", "AllSig Med Ret/Trade", "AllSig Avg Win", "AllSig Avg Loss", "AllSig Profit Factor"]
    t_disp = sum_df[sum_df["Port Trades"] > 0][t_cols].copy()
    for c in ["Port Win Rate", "Port Avg Ret/Trade", "Port Avg Win", "Port Avg Loss", "AllSig Win Rate", "AllSig Avg Ret/Trade", "AllSig Med Ret/Trade", "AllSig Avg Win", "AllSig Avg Loss"]:
        t_disp[c] = t_disp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["Port Profit Factor", "AllSig Profit Factor", "Port Avg Hold"]:
        t_disp[c] = t_disp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print(t_disp.to_string(index=False))

    if not trades_combined.empty:
        print("\n=== TRADES IN MSFT, META, APP (ALL MODES) ===")
        focus = trades_combined[trades_combined["ticker"].isin(["MSFT", "META", "APP"])].sort_values(["strategy", "mode", "entry_date"])
        if focus.empty:
            print("No trades triggered in MSFT, META, or APP.")
        else:
            f_disp = focus[["strategy", "mode", "ticker", "entry_date", "exit_date", "entry_price", "exit_price", "net_return", "hold_days", "exit_reason"]].copy()
            f_disp["net_return"] = f_disp["net_return"].apply(lambda v: f"{v*100:.2f}%")
            f_disp["entry_price"] = f_disp["entry_price"].apply(lambda v: f"{v:.2f}")
            f_disp["exit_price"] = f_disp["exit_price"].apply(lambda v: f"{v:.2f}")
            print(f_disp.to_string(index=False))

        print("\n=== TOP 10 PORTFOLIO WINNERS & TOP 5 LOSERS (SNIPERS A/B/C) ===")
        abc_port = trades_combined[(trades_combined["mode"] == "portfolio") & (trades_combined["strategy"].str.contains("Sniper [ABC]"))].copy()
        if not abc_port.empty:
            abc_port["net_pct"] = abc_port["net_return"].apply(lambda v: f"{v*100:.2f}%")
            print("Top 10 Winners:")
            print(abc_port.sort_values("net_return", ascending=False).head(10)[["strategy", "ticker", "entry_date", "exit_date", "net_pct", "hold_days", "exit_reason"]].to_string(index=False))
            print("\nTop 5 Losers:")
            print(abc_port.sort_values("net_return", ascending=True).head(5)[["strategy", "ticker", "entry_date", "exit_date", "net_pct", "hold_days", "exit_reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
