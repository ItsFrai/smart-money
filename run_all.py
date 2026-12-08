"""Run all 10 S&P 500 strategies + SPY/QQQ benchmarks and export results."""

import os
import time
import numpy as np
import pandas as pd

from backtest_engine import (
    build_eligibility_mask,
    compute_metrics,
    get_risk_free_series,
)
from strategies import run_all_strategies

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
START_DATE = "2016-01-04"


def make_benchmark_result(name: str, close_series: pd.Series, start_date: str) -> dict:
    s = close_series.loc[start_date:].dropna()
    eq = (s / s.iloc[0]).rename(name)
    exp = pd.Series(1.0, index=eq.index)
    to = pd.Series(0.0, index=eq.index)
    return {
        "name": name,
        "equity": eq,
        "gross_exposure": exp,
        "turnover": to,
        "trades": pd.DataFrame(),
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()

    print("Loading data...")
    open_df = pd.read_pickle(os.path.join(DATA_DIR, "open.pkl"))
    close_df = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
    vol_df = pd.read_pickle(os.path.join(DATA_DIR, "volume.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    meta_df = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))

    eligible_df = build_eligibility_mask(close_df, vol_df, meta_df)
    rf_daily, rf_annual = get_risk_free_series(benchmarks)

    print(f"Eligibility average active stocks per day (2016+): {eligible_df.loc[START_DATE:].sum(axis=1).mean():.1f}")
    print("Running 10 strategies...")
    results = run_all_strategies(
        open_df=open_df,
        close_df=close_df,
        benchmarks=benchmarks,
        eligible_df=eligible_df,
        rf_daily=rf_daily,
        rf_annual=rf_annual,
        start_date=START_DATE,
    )

    # Add benchmarks
    results["BENCH: SPY"] = make_benchmark_result("SPY (Benchmark)", benchmarks["close"]["SPY"], START_DATE)
    results["BENCH: QQQ"] = make_benchmark_result("QQQ (Benchmark)", benchmarks["close"]["QQQ"], START_DATE)

    metrics_rows = []
    yearly_cols = {}
    equity_dict = {}
    dislocation_trades = []

    for key, res in results.items():
        eq = res["equity"]
        assert not eq.isna().any(), f"NaN in equity curve for {key}"
        assert np.isfinite(eq).all(), f"Non-finite value in equity curve for {key}"
        m, yr = compute_metrics(res, rf_daily)
        metrics_rows.append(m)
        yearly_cols[m["Strategy"]] = yr
        equity_dict[m["Strategy"]] = eq
        if key.startswith("S1:") or key.startswith("S2:") or key.startswith("S3:"):
            tr = res["trades"]
            if not tr.empty:
                dislocation_trades.append(tr)

    summary_df = pd.DataFrame(metrics_rows).sort_values("Sharpe", ascending=False).reset_index(drop=True)
    yearly_df = pd.DataFrame(yearly_cols).T
    yearly_df.columns = [str(c) for c in yearly_df.columns]

    spy_row = summary_df[summary_df["Strategy"] == "SPY (Benchmark)"].iloc[0]
    qqq_row = summary_df[summary_df["Strategy"] == "QQQ (Benchmark)"].iloc[0]

    summary_df["Beats SPY (CAGR & Sharpe)"] = (
        (summary_df["CAGR"] > spy_row["CAGR"]) & (summary_df["Sharpe"] > spy_row["Sharpe"])
    )
    summary_df["Beats QQQ (CAGR & Sharpe)"] = (
        (summary_df["CAGR"] > qqq_row["CAGR"]) & (summary_df["Sharpe"] > qqq_row["Sharpe"])
    )

    summary_df.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    yearly_df.to_csv(os.path.join(RESULTS_DIR, "yearly_returns.csv"))
    pd.to_pickle(equity_dict, os.path.join(RESULTS_DIR, "equity_curves.pkl"))

    if dislocation_trades:
        dis_df = pd.concat(dislocation_trades, ignore_index=True)
        dis_df.to_csv(os.path.join(RESULTS_DIR, "dislocation_trades.csv"), index=False)
    else:
        dis_df = pd.DataFrame()

    # Print formatted tables
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print(f"\nCompleted in {time.time() - t0:.2f}s | Window: {START_DATE} -> {close_df.index[-1].date()}\n")

    disp = summary_df.copy()
    for col in ["Total Return", "CAGR", "Ann Vol", "Max Drawdown", "Avg Exposure", "Pct Time Invested", "Win Rate", "Avg Trade Ret"]:
        disp[col] = disp[col].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for col in ["Sharpe", "Sortino", "Calmar", "Ann Turnover"]:
        disp[col] = disp[col].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    disp["Avg Hold Days"] = disp["Avg Hold Days"].apply(lambda v: f"{v:.1f}" if pd.notna(v) else "-")
    print("=== SUMMARY TABLE (Sorted by Sharpe) ===")
    print(disp.to_string(index=False))

    print("\n=== YEARLY RETURNS ===")
    yr_disp = yearly_df.map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "-")
    print(yr_disp.to_string())

    # Diagnostic for MSFT, META, APP in S1, S2, S3
    print("\n=== DISLOCATION STRATEGIES DIAGNOSTIC (MSFT, META, APP) ===")
    if not dis_df.empty:
        for strat_name, grp in dis_df.groupby("strategy"):
            print(f"\n{strat_name}: {len(grp)} trades | Win rate: {(grp['net_return'] > 0).mean()*100:.1f}% | Exit reasons: {grp['exit_reason'].value_counts().to_dict()}")
        focus_trades = dis_df[dis_df["ticker"].isin(["MSFT", "META", "APP"])].sort_values(["ticker", "entry_date"])
        if focus_trades.empty:
            print("\nNo trades in MSFT, META, or APP triggered under S1/S2/S3.")
        else:
            ft_disp = focus_trades.copy()
            ft_disp["net_return"] = ft_disp["net_return"].apply(lambda v: f"{v*100:.2f}%")
            ft_disp["entry_price"] = ft_disp["entry_price"].apply(lambda v: f"{v:.2f}")
            ft_disp["exit_price"] = ft_disp["exit_price"].apply(lambda v: f"{v:.2f}")
            print("\nTrades in MSFT, META, APP:")
            print(ft_disp.to_string(index=False))
    else:
        print("No dislocation trades recorded!")


if __name__ == "__main__":
    main()
