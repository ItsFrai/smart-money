"""Test unified 513-stock Right-Side Confirmation entries (not bottom-catching) + exit refinements (anti-overfitting)."""

import os
import numpy as np
import pandas as pd

from backtest_engine import (
    compute_ema,
    compute_macd_hist,
    compute_metrics,
    compute_rsi,
    compute_sma,
    get_risk_free_series,
)
from optimize_v4 import bootstrap_trades, eval_all_signals_v4
from smart_money_sniper import DATA_DIR, RESULTS_DIR, compute_indicators, run_backtest
from sniper_backtest import build_point_in_time_fundamentals, compute_trade_stats


def eval_config(
    label: str,
    o_d: pd.DataFrame,
    c_d: pd.DataFrame,
    rf_daily: pd.Series,
    vol20: np.ndarray,
    msk: np.ndarray,
    sc: np.ndarray,
    start_dt: str,
    end_dt,
    stop_pct: float = 0.20,
    tp1: float = 0.20,
    tp2: float = 0.45,
    mh1: int = 63,
    mh2: int = 75,
) -> tuple:
    """Run both portfolio and AllSig with custom fixed stop & scale-out targets."""
    import smart_money_sniper as sms
    old_vals = (sms.FIXED_STOP_PCT, sms.SCALE_TP1, sms.SCALE_TP2, sms.MAX_HOLD_UNSCALED, sms.MAX_HOLD_RUNNER)
    sms.FIXED_STOP_PCT, sms.SCALE_TP1, sms.SCALE_TP2, sms.MAX_HOLD_UNSCALED, sms.MAX_HOLD_RUNNER = stop_pct, tp1, tp2, mh1, mh2
    try:
        res = run_backtest(label, o_d, c_d, rf_daily, vol20, msk, sc, start_dt, end_dt, exit_mode="scale_out")
    finally:
        sms.FIXED_STOP_PCT, sms.SCALE_TP1, sms.SCALE_TP2, sms.MAX_HOLD_UNSCALED, sms.MAX_HOLD_RUNNER = old_vals

    als = eval_all_signals_v4(
        o_d, c_d, msk, start_dt, end_dt,
        max_hold=mh1, stop_pct=stop_pct, scale_out=True, scale_tp1=tp1, scale_tp2=tp2, scale_max_hold=mh2
    )
    m, yr = compute_metrics(res, rf_daily)
    ps = compute_trade_stats(res["trades"])
    as_ = compute_trade_stats(als)
    row = {
        "Variant": label,
        "End $100k": f"${100000*(1+m['Total Return']):,.0f}",
        "Profit $": f"${100000*m['Total Return']:,.0f}",
        "CAGR": f"{m['CAGR']*100:.1f}%",
        "Sharpe": f"{m['Sharpe']:.2f}",
        "MaxDD": f"{m['Max Drawdown']*100:.1f}%",
        "Cash%": f"{(1-m['Avg Exposure'])*100:.1f}%",
        "Trades": ps["Trades"],
        "Win%": f"{ps['Win Rate']*100:.1f}%",
        "AvgRet": f"{ps['Avg Return/Trade']*100:.2f}%",
        "MedRet": f"{ps['Median Return/Trade']*100:.2f}%",
        "AvgWin": f"{ps['Avg Win']*100:.1f}%",
        "AvgLoss": f"{ps['Avg Loss']*100:.1f}%",
        "PF": f"{ps['Profit Factor']:.2f}",
        "Green": f"{int((yr>0).sum())}/{len(yr)}",
        "AllS N": as_["Trades"],
        "AllS Win%": f"{as_['Win Rate']*100:.1f}%",
        "AllS Avg": f"{as_['Avg Return/Trade']*100:.2f}%",
        "AllS PF": f"{as_['Profit Factor']:.2f}",
    }
    return row, res, als


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    rf_daily, _ = get_risk_free_series(benchmarks)
    spy_c = benchmarks["close"]["SPY"]

    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))

    # Unified 513-stock universe (all 503 S&P 500 + 10 extra growth leaders)
    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)

    ind = compute_indicators(s_close, s_vol)
    c_arr = s_close.to_numpy(dtype=np.float64)
    elig = ind["elig"].to_numpy(dtype=bool)
    dd252 = ind["dd252"].to_numpy(dtype=np.float64)
    rsi14 = ind["rsi14"].to_numpy(dtype=np.float64)
    rsi14_prev = ind["rsi14_prev"].to_numpy(dtype=np.float64)
    rsi14_min15 = ind["rsi14_min15"].to_numpy(dtype=np.float64)
    rsi14_min30 = ind["rsi14"].rolling(30, min_periods=10).min().to_numpy(dtype=np.float64)
    ema10 = ind["ema10"].to_numpy(dtype=np.float64)
    ema20 = compute_ema(s_close, 20).to_numpy(dtype=np.float64)
    sma20 = compute_sma(s_close, 20).to_numpy(dtype=np.float64)
    sma50 = compute_sma(s_close, 50).to_numpy(dtype=np.float64)
    macd_h = compute_macd_hist(s_close, 12, 26, 9).to_numpy(dtype=np.float64)
    macd_h_prev = np.roll(macd_h, 1, axis=0)
    macd_h_prev[0, :] = np.nan
    ret5 = ind["ret5"].to_numpy(dtype=np.float64)
    ret10 = (s_close / s_close.shift(10) - 1.0).to_numpy(dtype=np.float64)
    spy_r10 = (spy_c.reindex(s_close.index) / spy_c.reindex(s_close.index).shift(10) - 1.0).to_numpy(dtype=np.float64)
    low20 = s_close.rolling(20, min_periods=10).min().to_numpy(dtype=np.float64)
    bounce_off_low20 = c_arr / np.where(low20 > 0, low20, np.nan) - 1.0
    below_sma50_recent = (s_close < compute_sma(s_close, 50)).rolling(10, min_periods=5).max().fillna(0).to_numpy(dtype=bool)

    up_1or2y = ind["prior_uptrend_1or2y"].to_numpy(dtype=bool)
    vol20 = ind["vol20"].to_numpy(dtype=np.float64)
    liq = ind["liq_score"].to_numpy(dtype=np.float64)

    # Unified Fortress Quality Fundamental Filter (includes MSFT, META, NVDA, APP, AVGO, PLTR, GOOGL, ASML AND MCD, KO, PG, V, MA, JNJ)
    q_fortress = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.0)
        & (np.nan_to_num(op_m, nan=-9.0) >= 0.20)
        & (np.nan_to_num(fcf_m, nan=-9.0) >= 0.12)
        & ni_pos
    )
    sc_fund = (
        np.clip(np.nan_to_num(rev_g, nan=0.0), 0.0, 0.35)
        + np.clip(np.nan_to_num(op_m, nan=0.0), 0.0, 0.45)
        + 0.5 * np.clip(np.nan_to_num(fcf_m, nan=0.0), 0.0, 0.35)
        + 0.5 * liq
    )

    # 8-Year OOS Proxy (2016-2024) on same 513 universe
    q_oos = (
        (np.nan_to_num(ind["ret504"].to_numpy(dtype=np.float64), nan=-9.0) > 0.20)
        & (np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=-9.0) > 0.45)
    )
    sc_oos = np.clip(np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 3.0) + 0.5 * liq

    # 5 Distinct Technical Entry Designs (C0 = current near-bottom, C1-C4 = Right-Side Confirmation!)
    entries = [
        (
            "C0: Baseline (MinRSI15<38, >EMA10)",
            elig & up_1or2y & (dd252 <= -0.15) & (dd252 >= -0.55)
            & (rsi14_min15 < 38.0) & (rsi14 > 38.0) & (rsi14 > rsi14_prev)
            & (c_arr > ema10) & (ret5 > 0.0),
        ),
        (
            "C1: Reclaim SMA20 + MACD>0 (Right-Side)",
            elig & up_1or2y & (dd252 <= -0.12) & (dd252 >= -0.55)
            & (rsi14_min30 < 40.0) & (c_arr > sma20) & (macd_h > 0.0) & (macd_h > macd_h_prev) & (rsi14 < 65.0),
        ),
        (
            "C2: EMA10>EMA20 + RSI 45-65 (Right-Side)",
            elig & up_1or2y & (dd252 <= -0.12) & (dd252 >= -0.55)
            & (rsi14_min30 < 40.0) & (c_arr > sma20) & (ema10 > ema20) & (rsi14 >= 45.0) & (rsi14 <= 65.0) & (rsi14 > rsi14_prev),
        ),
        (
            "C3: +5% Off 20d Low + >SMA20 + RS>SPY",
            elig & up_1or2y & (dd252 <= -0.12) & (dd252 >= -0.55)
            & (rsi14_min30 < 42.0) & (bounce_off_low20 >= 0.05) & (bounce_off_low20 <= 0.18)
            & (c_arr > sma20) & (ret10 > spy_r10[:, None]) & (rsi14 < 68.0),
        ),
        (
            "C4: Reclaim SMA50 Breakout + RSI>50",
            elig & up_1or2y & (dd252 <= -0.10) & (dd252 >= -0.55)
            & below_sma50_recent & (c_arr > sma50) & (rsi14 > 50.0) & (rsi14 < 68.0) & (ret5 > 0.0),
        ),
    ]

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 230)

    print("=== PART 1: RIGHT-SIDE ENTRY COMPARISON (UNIFIED 513 STOCKS, 2024-26 REAL FUNDAMENTALS) ===")
    r1_rows = []
    r1_objs = {}
    for lbl, tech in entries:
        row, res, als = eval_config(lbl, s_open, s_close, rf_daily, vol20, q_fortress & tech, sc_fund, "2024-03-05", None)
        r1_rows.append(row)
        r1_objs[lbl] = (res, als)
    print(pd.DataFrame(r1_rows).to_string(index=False))

    print("\n=== PART 2: SAME RIGHT-SIDE ENTRIES OUT-OF-SAMPLE (UNIFIED 513 STOCKS, 2016-2024 OOS) ===")
    r2_rows = []
    r2_objs = {}
    for lbl, tech in entries:
        row, res, als = eval_config(lbl, s_open, s_close, rf_daily, vol20, q_oos & tech, sc_oos, "2016-01-04", "2024-03-04")
        r2_rows.append(row)
        r2_objs[lbl] = (res, als)
    print(pd.DataFrame(r2_rows).to_string(index=False))

    # PART 3: Test tighter fixed stop (-15%) & faster first scale-out (+15% -> BE / +35%) on C1, C2, C3, C4
    print("\n=== PART 3: EXIT REFINEMENT ON RIGHT-SIDE ENTRIES (2024-26 FUND & 2016-24 OOS) ===")
    exit_rows = []
    for lbl, tech in entries[1:]:
        short = lbl[:2]
        for ex_lbl, sp, tp1, tp2 in [
            (f"{short} | Stop-20%, Scale +20/+45", 0.20, 0.20, 0.45),
            (f"{short} | Stop-15%, Scale +20/+45", 0.15, 0.20, 0.45),
            (f"{short} | Stop-15%, Scale +15/+35", 0.15, 0.15, 0.35),
            (f"{short} | Stop-20%, Scale +15/+35", 0.20, 0.15, 0.35),
        ]:
            row1, _, _ = eval_config(ex_lbl, s_open, s_close, rf_daily, vol20, q_fortress & tech, sc_fund, "2024-03-05", None, stop_pct=sp, tp1=tp1, tp2=tp2)
            row2, _, _ = eval_config(ex_lbl, s_open, s_close, rf_daily, vol20, q_oos & tech, sc_oos, "2016-01-04", "2024-03-04", stop_pct=sp, tp1=tp1, tp2=tp2)
            exit_rows.append({
                "Config": ex_lbl,
                "R1 End": row1["End $100k"], "R1 DD": row1["MaxDD"], "R1 Sh": row1["Sharpe"],
                "R1 Win%": row1["Win%"], "R1 Avg": row1["AvgRet"], "R1 PF": row1["PF"], "R1 AllW": row1["AllS Win%"], "R1 AllPF": row1["AllS PF"],
                "R2 End": row2["End $100k"], "R2 DD": row2["MaxDD"], "R2 Sh": row2["Sharpe"],
                "R2 Win%": row2["Win%"], "R2 Avg": row2["AvgRet"], "R2 PF": row2["PF"], "R2 AllW": row2["AllS Win%"], "R2 AllPF": row2["AllS PF"],
            })
    print(pd.DataFrame(exit_rows).to_string(index=False))

    # Show MSFT, META, APP, NVDA, MCD signals on C1, C2, C3, C4
    print("\n=== EXAMPLE TRADES (MSFT, META, APP, NVDA, MCD) ON RIGHT-SIDE ENTRIES (2024-26 ALL SIGNALS) ===")
    watch = ["MSFT", "META", "APP", "NVDA", "MCD"]
    for lbl, _ in entries[1:]:
        als = r1_objs[lbl][1]
        sub = als[als["ticker"].isin(watch)].sort_values(["ticker", "entry_date"])
        print(f"\n-- {lbl} (n={len(sub)} closed trades in watch list):")
        if not sub.empty:
            sd = sub[["ticker", "entry_date", "exit_date", "net_return", "hold_days", "exit_reason"]].copy()
            sd["net_return"] = sd["net_return"].apply(lambda v: f"{v*100:+.2f}%")
            print(sd.to_string(index=False))


if __name__ == "__main__":
    main()
