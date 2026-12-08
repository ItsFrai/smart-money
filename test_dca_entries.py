"""Test 2-Tranche Staged Entry (DCA) models vs V4 Early and V5 Right-Side across all 513 stocks (2024-26 & 2016-24 OOS)."""

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from backtest_engine import (
    ONE_WAY_COST,
    compute_metrics,
    compute_sma,
    get_risk_free_series,
)
from optimize_v4 import bootstrap_trades
from smart_money_sniper import (
    DATA_DIR,
    RESULTS_DIR,
    build_entry_mask,
    compute_indicators,
)
from sniper_backtest import build_point_in_time_fundamentals, compute_trade_stats


@dataclass
class DCAPos:
    ticker: str
    shares: float
    init_cost: float        # total cash deployed across tranche 1 (+ tranche 2 if added)
    avg_entry: float
    tranches: int           # 1 or 2
    t1_price: float
    entry_date: pd.Timestamp
    days_held: int = 0
    scaled_out: bool = False
    realized_cash: float = 0.0
    max_target_notional: float = 0.0  # full slot dollar size decided at T1


def run_dca_sim(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    t1_mask: np.ndarray,
    confirm_mask: np.ndarray,
    rebound_mask: np.ndarray,
    score_arr: np.ndarray,
    start_date: str,
    end_date: Optional[str] = None,
    dca_mode: str = "single",   # "single", "dip_dca", "pyramid_dca", "hybrid_dca"
    dip_thresh: float = -0.08,
    pyr_thresh: float = 0.03,
    max_pos: int = 5,
    stop_pct: float = 0.20,
    tp1: float = 0.20,
    tp2: float = 0.45,
    mh1: int = 63,
    mh2: int = 75,
) -> dict:
    """Leak-free T+1 open portfolio simulator supporting 2-tranche DCA entries & 2-tranche scale-out exits."""
    dates = close_df.index
    cols = close_df.columns
    col_map = {c: idx for idx, c in enumerate(cols)}
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    end_idx = len(dates) if end_date is None else int(dates.searchsorted(pd.Timestamp(end_date), side="right"))

    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    mtm_close_arr = close_df.ffill().to_numpy(dtype=np.float64)
    rf_d_arr = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)

    cash = 1.0
    positions: Dict[str, DCAPos] = {}
    pending_exits: List[Tuple[str, str, float]] = []
    pending_t2: List[str] = []
    pending_t1: List[Tuple[str, float]] = []

    n_out = end_idx - start_idx
    equity_vals = np.full(n_out, np.nan)
    gross_exp_vals = np.zeros(n_out)
    trades: List[dict] = []

    prev_equity = 1.0
    full_wt = 1.0 / max_pos
    t1_frac = 1.0 if dca_mode == "single" else 0.5

    for i in range(start_idx, end_idx):
        dt = dates[i]
        out_idx = i - start_idx

        # 1. Exits & partial scale-outs at open[i]
        for ticker, reason, frac in pending_exits:
            pos = positions.get(ticker)
            if pos is None:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = mtm_close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = pos.avg_entry

            if frac < 0.999 and not pos.scaled_out:
                sell_sh = pos.shares * frac
                net_proc = sell_sh * px * (1.0 - ONE_WAY_COST)
                cash += net_proc
                pos.shares -= sell_sh
                pos.scaled_out = True
                pos.realized_cash += net_proc
            else:
                net_proc = pos.shares * px * (1.0 - ONE_WAY_COST)
                cash += net_proc
                total_out = pos.realized_cash + net_proc
                # True return on deployed capital for this position
                net_ret = total_out / pos.init_cost - 1.0
                # Slot-normalized PnL impact (relative to full slot target)
                slot_pnl = (total_out - pos.init_cost) / pos.max_target_notional
                trades.append({
                    "strategy": name,
                    "ticker": ticker,
                    "entry_date": pos.entry_date,
                    "exit_date": dt,
                    "avg_entry": pos.avg_entry,
                    "exit_price": px,
                    "tranches": pos.tranches,
                    "net_return": net_ret,
                    "slot_pnl": slot_pnl,
                    "hold_days": pos.days_held,
                    "exit_reason": reason,
                })
                del positions[ticker]

        # 2. Tranche 2 DCA adds at open[i]
        for ticker in pending_t2:
            pos = positions.get(ticker)
            if pos is None or pos.tranches >= 2 or pos.scaled_out:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                continue
            add_desired = 0.5 * pos.max_target_notional
            alloc = min(add_desired, max(0.0, cash / (1.0 + ONE_WAY_COST)))
            if alloc <= 1e-6:
                continue
            cost = alloc * (1.0 + ONE_WAY_COST)
            cash -= cost
            add_sh = alloc / px
            pos.shares += add_sh
            pos.init_cost += cost
            pos.avg_entry = (pos.init_cost / (1.0 + ONE_WAY_COST)) / pos.shares
            pos.tranches = 2

        # 3. Tranche 1 new entries at open[i]
        for ticker, target_full_frac in pending_t1:
            if ticker in positions:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                continue
            full_notional = target_full_frac * prev_equity
            desired = full_notional * t1_frac
            alloc = min(desired, max(0.0, cash / (1.0 + ONE_WAY_COST)))
            if alloc <= 1e-6:
                continue
            cost = alloc * (1.0 + ONE_WAY_COST)
            cash -= cost
            sh = alloc / px
            positions[ticker] = DCAPos(
                ticker=ticker,
                shares=sh,
                init_cost=cost,
                avg_entry=px,
                tranches=1,
                t1_price=px,
                entry_date=dt,
                max_target_notional=full_notional,
            )

        pending_exits = []
        pending_t2 = []
        pending_t1 = []

        if cash > 0.0:
            cash *= (1.0 + rf_d_arr[i])

        long_val = 0.0
        for t, pos in positions.items():
            c_idx = col_map[t]
            px_c = close_arr[i, c_idx]
            if not np.isfinite(px_c) or px_c <= 0:
                px_c = mtm_close_arr[i, c_idx]
            pos.days_held += 1
            long_val += pos.shares * px_c

        equity = cash + long_val
        equity_vals[out_idx] = equity
        gross_exp_vals[out_idx] = long_val / equity if equity > 0 else 0.0
        prev_equity = equity

        if i + 1 < end_idx:
            rem_pos: Dict[str, DCAPos] = {}
            for t, pos in positions.items():
                c_idx = col_map[t]
                px = close_arr[i, c_idx]
                action = None
                mh_eff = mh2 if pos.scaled_out else mh1
                if pos.days_held >= mh_eff:
                    action = (t, f"max_hold_{mh_eff}d", 1.0)
                elif np.isfinite(px) and px > 0:
                    ret_avg = px / pos.avg_entry - 1.0
                    if not pos.scaled_out:
                        if ret_avg >= tp1:
                            action = (t, "scale_half", 0.5)
                        elif ret_avg <= -stop_pct:
                            action = (t, "fixed_stop", 1.0)
                    else:
                        if ret_avg >= tp2:
                            action = (t, "runner_tp", 1.0)
                        elif ret_avg <= 0.0:
                            action = (t, "runner_be", 1.0)

                if action is not None:
                    pending_exits.append(action)
                    if action[2] < 0.999:
                        rem_pos[t] = pos
                else:
                    rem_pos[t] = pos
                    # Check Tranche 2 DCA add for open 1-tranche positions (only within first 35 trading days)
                    if dca_mode != "single" and pos.tranches == 1 and not pos.scaled_out and 3 <= pos.days_held <= 35:
                        ret_t1 = px / pos.t1_price - 1.0 if (np.isfinite(px) and px > 0) else 0.0
                        dip_ok = (ret_t1 <= dip_thresh) and rebound_mask[i, c_idx]
                        pyr_ok = (ret_t1 >= pyr_thresh) and confirm_mask[i, c_idx]
                        if dca_mode == "dip_dca" and dip_ok:
                            pending_t2.append(t)
                        elif dca_mode == "pyramid_dca" and pyr_ok:
                            pending_t2.append(t)
                        elif dca_mode == "hybrid_dca" and (dip_ok or pyr_ok):
                            pending_t2.append(t)

            slots = max_pos - len(rem_pos)
            if slots > 0:
                idxs = np.where(t1_mask[i])[0]
                if len(idxs) > 0:
                    cands = []
                    for j in idxs:
                        t = cols[j]
                        if t in rem_pos:
                            continue
                        sc = score_arr[i, j]
                        cands.append((sc if np.isfinite(sc) else 0.0, t))
                    cands.sort(key=lambda x: x[0], reverse=True)
                    pending_t1 = [(t, full_wt) for _, t in cands[:slots]]

    return {
        "name": name,
        "equity": pd.Series(equity_vals, index=dates[start_idx:end_idx], name=name),
        "gross_exposure": pd.Series(gross_exp_vals, index=dates[start_idx:end_idx]),
        "turnover": pd.Series(0.0, index=dates[start_idx:end_idx]),
        "trades": pd.DataFrame(trades),
    }


def main() -> None:
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    rf_daily, _ = get_risk_free_series(benchmarks)
    spy_c = benchmarks["close"]["SPY"]

    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))

    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)

    ind = compute_indicators(s_close, s_vol, spy_c)
    c_arr = s_close.to_numpy(dtype=np.float64)
    liq = ind["liq_score"].to_numpy(dtype=np.float64)

    q_fund = (np.nan_to_num(rev_g, nan=-9.0) >= 0.0) & (np.nan_to_num(op_m, nan=-9.0) >= 0.20) & (np.nan_to_num(fcf_m, nan=-9.0) >= 0.12) & ni_pos
    sc_fund = np.clip(np.nan_to_num(rev_g, nan=0.0), 0.0, 0.35) + np.clip(np.nan_to_num(op_m, nan=0.0), 0.0, 0.45) + 0.5 * np.clip(np.nan_to_num(fcf_m, nan=0.0), 0.0, 0.35) + 0.5 * liq

    q_oos = (np.nan_to_num(ind["ret504"].to_numpy(dtype=np.float64), nan=-9.0) > 0.20) & (np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=-9.0) > 0.45)
    sc_oos = np.clip(np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 3.0) + 0.5 * liq

    # Entry & Tranche-2 masks
    m_early_r1 = build_entry_mask(s_close, ind, q_fund, entry_mode="early")
    m_rs_r1 = build_entry_mask(s_close, ind, q_fund, entry_mode="right_side")
    m_early_r2 = build_entry_mask(s_close, ind, q_oos, entry_mode="early")
    m_rs_r2 = build_entry_mask(s_close, ind, q_oos, entry_mode="right_side")

    # Tranche-2 confirm mask (price reclaimed SMA20 and RS > SPY) and dip-rebound mask (RSI uptick or green close)
    confirm_msk = (c_arr > ind["sma20"].to_numpy(dtype=np.float64)) & (ind["rs10_vs_spy"].to_numpy(dtype=np.float64) > 0.0)
    rebound_msk = (ind["rsi14"].to_numpy(dtype=np.float64) > ind["rsi14_prev"].to_numpy(dtype=np.float64)) & (c_arr > ind["ema10"].to_numpy(dtype=np.float64))
    rebound_loose = ind["rsi14"].to_numpy(dtype=np.float64) > ind["rsi14_prev"].to_numpy(dtype=np.float64)

    specs = [
        ("V4 Single (Early >EMA10, +20/+45)", "early", "single", rebound_msk, 0.20, 0.45),
        ("V5 Single (Right-Side, +15/+35)", "right_side", "single", rebound_msk, 0.15, 0.35),
        ("DCA-A1: Dip-Average (-8% & >EMA10, +20/+45)", "early", "dip_dca", rebound_msk, 0.20, 0.45),
        ("DCA-A2: Dip-Average (-8% & RSI up, +20/+45)", "early", "dip_dca", rebound_loose, 0.20, 0.45),
        ("DCA-B: Pyramid (+3% & >SMA20+RS>SPY, +20/+45)", "early", "pyramid_dca", rebound_msk, 0.20, 0.45),
        ("DCA-C1: Hybrid (Dip-8% OR Confirm, +20/+45)", "early", "hybrid_dca", rebound_loose, 0.20, 0.45),
        ("DCA-C2: Hybrid (Dip-8% OR Confirm, +15/+35)", "early", "hybrid_dca", rebound_loose, 0.15, 0.35),
    ]

    for reg_lbl, is_r1, s_dt, e_dt in [
        ("R1: 2024-26 REAL FUNDAMENTALS (513 STOCKS)", True, "2024-03-05", None),
        ("R2: 2016-24 8-YEAR OUT-OF-SAMPLE (513 STOCKS)", False, "2016-01-04", "2024-03-04"),
    ]:
        rows = []
        for lbl, emode, dmode, reb_m, tp1, tp2 in specs:
            msk = (m_early_r1 if emode == "early" else m_rs_r1) if is_r1 else (m_early_r2 if emode == "early" else m_rs_r2)
            sc = sc_fund if is_r1 else sc_oos
            res = run_dca_sim(lbl, s_open, s_close, rf_daily, msk, confirm_msk, reb_m, sc, s_dt, e_dt, dca_mode=dmode, tp1=tp1, tp2=tp2)
            m, yr = compute_metrics(res, rf_daily)
            tr = res["trades"]
            ts = compute_trade_stats(tr)
            pct_2t = float((tr["tranches"] == 2).mean()) if not tr.empty else 0.0
            worst = float(tr["net_return"].min()) if not tr.empty else np.nan
            rows.append({
                "Model": lbl,
                "End $100k": f"${100000*(1+m['Total Return']):,.0f}",
                "CAGR": f"{m['CAGR']*100:.1f}%",
                "Sharpe": f"{m['Sharpe']:.2f}",
                "MaxDD": f"{m['Max Drawdown']*100:.1f}%",
                "Cash%": f"{(1-m['Avg Exposure'])*100:.1f}%",
                "Trades": ts["Trades"],
                "%2-Tr": f"{pct_2t*100:.0f}%",
                "Win%": f"{ts['Win Rate']*100:.1f}%",
                "AvgRet": f"{ts['Avg Return/Trade']*100:.2f}%",
                "MedRet": f"{ts['Median Return/Trade']*100:.2f}%",
                "AvgWin": f"{ts['Avg Win']*100:.1f}%",
                "AvgLoss": f"{ts['Avg Loss']*100:.1f}%",
                "PF": f"{ts['Profit Factor']:.2f}",
                "Worst": f"{worst*100:.1f}%",
                "Green": f"{int((yr>0).sum())}/{len(yr)}",
            })
        pd.set_option("display.max_columns", 20); pd.set_option("display.width", 230)
        print(f"\n=== {reg_lbl} ===")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
