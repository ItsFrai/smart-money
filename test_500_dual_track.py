"""Test fixing 503/513-stock ranking + adding Blue-Chip Cash-Cow track (e.g., MCD, PG, KO, COST)."""

import os
import numpy as np
import pandas as pd

from backtest_engine import compute_metrics, get_risk_free_series
from optimize_v4 import eval_all_signals_v4
from smart_money_sniper import (
    DATA_DIR,
    build_signal_mask,
    compute_indicators,
    run_backtest,
)
from sniper_backtest import build_point_in_time_fundamentals, compute_trade_stats


def main() -> None:
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    rf_daily, _ = get_risk_free_series(benchmarks)
    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))
    sp_meta = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))

    sp500_cols = [c for c in sp_meta["Symbol"].tolist() if c in s_close.columns]
    o_d = s_open[sp500_cols]
    c_d = s_close[sp500_cols]
    v_d = s_vol[sp500_cols]

    pit = build_point_in_time_fundamentals(fund_df, c_d.index, c_d.columns)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)

    ind = compute_indicators(c_d, v_d, meta_df=sp_meta)
    med_dv20 = (c_d * v_d).rolling(20, min_periods=10).median().to_numpy(dtype=np.float64)
    log_dv = np.log10(np.clip(np.nan_to_num(med_dv20, nan=1e7), 1e7, 1e12))
    # Normalize log_dv roughly to [0, 1] across [1e7 .. 1e10]
    liq_score = np.clip((log_dv - 7.0) / 3.0, 0.0, 1.2)

    # Track 1: Growth Compounders (same as before)
    q_growth = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.10)
        & ((np.nan_to_num(op_m, nan=-9.0) >= 0.15) | (np.nan_to_num(fcf_m, nan=-9.0) >= 0.10))
        & ni_pos
    )
    # Track 2: Blue-Chip Cash Cows (positive growth, fortress margins & FCF — e.g. MCD, KO, PG, JNJ, V, MA)
    q_cashcow = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.0)
        & (np.nan_to_num(op_m, nan=-9.0) >= 0.20)
        & (np.nan_to_num(fcf_m, nan=-9.0) >= 0.12)
        & ni_pos
    )
    q_dual = q_growth | q_cashcow

    # Ranking scores:
    # Old uncapped score (prone to TPL/EXE anomalies)
    sc_uncapped = np.nan_to_num(rev_g, nan=0.0) + np.nan_to_num(op_m, nan=0.0)
    # Clean capped quality + institutional liquidity score (zero M&A/royalty hijacking)
    rg_cap = np.clip(np.nan_to_num(rev_g, nan=0.0), 0.0, 0.35)
    om_cap = np.clip(np.nan_to_num(op_m, nan=0.0), 0.0, 0.45)
    fm_cap = np.clip(np.nan_to_num(fcf_m, nan=0.0), 0.0, 0.35)
    sc_capped_liq = (rg_cap + om_cap + 0.5 * fm_cap) + 0.5 * liq_score
    # Pure institutional liquidity + prior Sharpe (for mega-cap preference)
    ps_cap = np.clip(np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=0.0), -1.0, 3.0)
    sc_liq_sharpe = liq_score + 0.3 * ps_cap + 0.5 * (rg_cap + om_cap)

    # Also test looser prior-uptrend for mature blue chips? First test exact V4 rules!
    close_gt_ema = c_d.to_numpy(dtype=np.float64) > ind["ema10"].to_numpy(dtype=np.float64)

    configs = [
        ("1. Old 503 Growth + Uncapped Rank", q_growth, sc_uncapped),
        ("2. 503 Growth + Capped Quality+Liq Rank", q_growth, sc_capped_liq),
        ("3. 503 Dual (Growth+CashCow) + Capped Quality+Liq", q_dual, sc_capped_liq),
        ("4. 503 Dual (Growth+CashCow) + Liq+Sharpe+Qual", q_dual, sc_liq_sharpe),
        ("5. 503 CashCow ONLY + Capped Quality+Liq", q_cashcow, sc_capped_liq),
    ]

    rows = []
    best_res = None
    best_als = None
    for lbl, q_msk, sc_arr in configs:
        msk = build_signal_mask(ind, q_msk) & close_gt_ema
        for ex_mode in ["scale_out", "simple"]:
            res = run_backtest(lbl, o_d, c_d, rf_daily, ind["vol20"].to_numpy(dtype=np.float64), msk, sc_arr, "2024-03-05", None, exit_mode=ex_mode)
            als = eval_all_signals_v4(o_d, c_d, msk, "2024-03-05", None, scale_out=(ex_mode == "scale_out"))
            m, yr = compute_metrics(res, rf_daily)
            ps = compute_trade_stats(res["trades"])
            as_ = compute_trade_stats(als)
            rows.append({
                "Config (503 S&P 500, 2024-26)": lbl,
                "Exit": ex_mode,
                "End $100k": f"${100000*(1+m['Total Return']):,.0f}",
                "Profit $": f"${100000*m['Total Return']:,.0f}",
                "Sharpe": f"{m['Sharpe']:.2f}",
                "MaxDD": f"{m['Max Drawdown']*100:.1f}%",
                "Trades": ps["Trades"],
                "Win%": f"{ps['Win Rate']*100:.1f}%",
                "AvgRet": f"{ps['Avg Return/Trade']*100:.2f}%",
                "MedRet": f"{ps['Median Return/Trade']*100:.2f}%",
                "PF": f"{ps['Profit Factor']:.2f}",
                "Green": f"{int((yr>0).sum())}/{len(yr)}",
                "AllSig N": as_["Trades"],
                "AllSig Win%": f"{as_['Win Rate']*100:.1f}%",
                "AllSig Avg": f"{as_['Avg Return/Trade']*100:.2f}%",
                "AllSig PF": f"{as_['Profit Factor']:.2f}",
            })
            if lbl.startswith("4.") and ex_mode == "scale_out":
                best_res = res
                best_als = als

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 230)
    print("=== 503 S&P 500 DUAL-TRACK & RANKING FIX COMPARISON (2024-03-05 to 2026-12-07) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # Check MCD, PG, KO, COST, WMT, MSFT, META, APP in Dual-Track AllSig & Portfolio
    if best_als is not None and not best_als.empty:
        watch = ["MCD", "COST", "WMT", "PG", "KO", "PEP", "HD", "MSFT", "META", "APP", "NVDA"]
        print("\n=== CONFIG 4 (DUAL-TRACK 503 S&P 500) TRADES IN BLUE CHIPS & LEADERS (ALL SIGNALS) ===")
        sub = best_als[best_als["ticker"].isin(watch)].sort_values(["ticker", "entry_date"])
        if not sub.empty:
            sdisp = sub.copy()
            sdisp["net_return"] = sdisp["net_return"].apply(lambda v: f"{v*100:+.2f}%")
            print(sdisp.to_string(index=False))
        else:
            print("No matches.")

    # Also inspect MCD specifically around 2026-10-07 to see why/if MCD triggered!
    print("\n=== MCD TECHNICAL STATE AROUND OCT-NOV 2026 ===")
    mcd_i = sp500_cols.index("MCD")
    sub_dates = c_d.loc["2026-10-01":"2026-11-15"].index
    for d in sub_dates:
        idx = c_d.index.get_loc(d)
        px = c_d.iat[idx, mcd_i]
        dd = ind["dd252"].iat[idx, mcd_i]
        r14 = ind["rsi14"].iat[idx, mcd_i]
        rm15 = ind["rsi14_min15"].iat[idx, mcd_i]
        e10 = ind["ema10"].iat[idx, mcd_i]
        r5 = ind["ret5"].iat[idx, mcd_i]
        up = ind["prior_uptrend"].iat[idx, mcd_i]
        qc = q_cashcow[idx, mcd_i]
        if (px > e10) and (r14 > 38) and (r5 > 0) and (rm15 < 38):
            print(f"  {d.date()}: px=${px:.2f}, dd={dd*100:.1f}%, rsi14={r14:.1f}, min15={rm15:.1f}, ema10=${e10:.2f}, r5={r5*100:+.1f}%, prior_up={up}, cashcow={qc}")


if __name__ == "__main__":
    main()
