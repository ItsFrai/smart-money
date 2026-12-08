"""Test 4 clean, non-overfit CAGR & MaxDD upgrades on V4+ Single (Unified 513 stocks) across 2024-26 & 2016-24 OOS."""

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from backtest_engine import ONE_WAY_COST, compute_metrics, get_risk_free_series
from optimize_v4 import bootstrap_trades
from smart_money_sniper import (
    DATA_DIR,
    DUPLICATE_SHARE_CLASSES,
    build_entry_mask,
    compute_indicators,
)
from sniper_backtest import build_point_in_time_fundamentals, compute_trade_stats


@dataclass
class Pos:
    ticker: str
    shares: float
    init_cost: float
    entry_price: float
    peak_close: float
    entry_date: pd.Timestamp
    days_held: int = 0
    scaled_out: bool = False
    realized_cash: float = 0.0


def run_sim(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    signal_mask: np.ndarray,
    score_arr: np.ndarray,
    start_date: str,
    end_date: Optional[str] = None,
    max_pos: int = 5,
    recycle_runner_slots: bool = False,
    runner_trail_pct: Optional[float] = None,  # If set, uncapped runner trailed from peak (floored at breakeven)
    tp1: float = 0.20,
    tp2: float = 0.45,
    stop_pct: float = 0.20,
    mh1: int = 63,
    mh2: int = 75,
) -> dict:
    dates = close_df.index
    cols = close_df.columns
    col_map = {c: idx for idx, c in enumerate(cols)}
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    end_idx = len(dates) if end_date is None else int(dates.searchsorted(pd.Timestamp(end_date), side="right"))

    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    mtm_arr = close_df.ffill().to_numpy(dtype=np.float64)
    rf_arr = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)

    slot_wt = 1.0 / max_pos
    cash = 1.0
    positions: Dict[str, Pos] = {}
    pend_exits: List[Tuple[str, str, float]] = []
    pend_entries: List[str] = []

    n_out = end_idx - start_idx
    eq_vals = np.full(n_out, np.nan)
    exp_vals = np.zeros(n_out)
    trades: List[dict] = []
    prev_eq = 1.0

    for i in range(start_idx, end_idx):
        dt = dates[i]
        out_i = i - start_idx

        for ticker, reason, frac in pend_exits:
            pos = positions.get(ticker)
            if pos is None:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = mtm_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = pos.entry_price

            if frac < 0.999 and not pos.scaled_out:
                sh = pos.shares * frac
                net_p = sh * px * (1.0 - ONE_WAY_COST)
                cash += net_p
                pos.shares -= sh
                pos.scaled_out = True
                pos.realized_cash += net_p
            else:
                net_p = pos.shares * px * (1.0 - ONE_WAY_COST)
                cash += net_p
                tot = pos.realized_cash + net_p
                trades.append({
                    "ticker": ticker,
                    "entry_date": pos.entry_date,
                    "exit_date": dt,
                    "net_return": tot / pos.init_cost - 1.0,
                    "hold_days": pos.days_held,
                    "exit_reason": reason,
                })
                del positions[ticker]

        for ticker in pend_entries:
            if ticker in positions:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                continue
            desired = slot_wt * prev_eq
            max_buy = max(0.0, cash / (1.0 + ONE_WAY_COST))
            # Don't open tiny dust positions (< 50% of normal slot size)
            if max_buy < 0.5 * desired:
                continue
            alloc = min(desired, max_buy)
            cost = alloc * (1.0 + ONE_WAY_COST)
            cash -= cost
            positions[ticker] = Pos(
                ticker=ticker, shares=alloc / px, init_cost=cost,
                entry_price=px, peak_close=px, entry_date=dt
            )

        pend_exits = []
        pend_entries = []

        if cash > 0.0:
            cash *= (1.0 + rf_arr[i])

        lval = 0.0
        for t, pos in positions.items():
            px_c = close_arr[i, col_map[t]]
            if not np.isfinite(px_c) or px_c <= 0:
                px_c = mtm_arr[i, col_map[t]]
            pos.days_held += 1
            if px_c > pos.peak_close:
                pos.peak_close = px_c
            lval += pos.shares * px_c

        eq = cash + lval
        eq_vals[out_i] = eq
        exp_vals[out_i] = lval / eq if eq > 0 else 0.0
        prev_eq = eq

        if i + 1 < end_idx:
            rem: Dict[str, Pos] = {}
            for t, pos in positions.items():
                c_idx = col_map[t]
                px = close_arr[i, c_idx]
                act = None
                mh = mh2 if pos.scaled_out else mh1
                if pos.days_held >= mh:
                    act = (t, f"max_hold_{mh}d", 1.0)
                elif np.isfinite(px) and px > 0:
                    ret_now = px / pos.entry_price - 1.0
                    if not pos.scaled_out:
                        if ret_now >= tp1:
                            act = (t, "scale_half", 0.5)
                        elif ret_now <= -stop_pct:
                            act = (t, "fixed_stop", 1.0)
                    else:
                        if runner_trail_pct is not None:
                            # Uncapped runner: exit if drops runner_trail_pct from peak OR back to breakeven
                            if (px / pos.peak_close - 1.0 <= -runner_trail_pct) or (ret_now <= 0.0):
                                act = (t, "runner_trail", 1.0)
                        else:
                            if ret_now >= tp2:
                                act = (t, "runner_tp", 1.0)
                            elif ret_now <= 0.0:
                                act = (t, "runner_be", 1.0)
                if act is not None:
                    pend_exits.append(act)
                    if act[2] < 0.999:
                        rem[t] = pos
                else:
                    rem[t] = pos

            if recycle_runner_slots:
                # Scaled-out risk-free runners count as 0.5 slot, freeing idle cash for new A+ entries
                used_slots = sum(0.5 if p.scaled_out else 1.0 for p in rem.values())
                slots = int(np.floor(max_pos - used_slots + 1e-9))
            else:
                slots = max_pos - len(rem)

            if slots > 0:
                idxs = np.where(signal_mask[i])[0]
                if len(idxs) > 0:
                    cands = [
                        (score_arr[i, j] if np.isfinite(score_arr[i, j]) else 0.0, cols[j])
                        for j in idxs
                        if cols[j] not in rem and cols[j] not in DUPLICATE_SHARE_CLASSES
                    ]
                    cands.sort(key=lambda x: x[0], reverse=True)
                    pend_entries = [t for _, t in cands[:slots]]

    return {
        "name": name,
        "equity": pd.Series(eq_vals, index=dates[start_idx:end_idx]),
        "gross_exposure": pd.Series(exp_vals, index=dates[start_idx:end_idx]),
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
    liq = ind["liq_score"].to_numpy(dtype=np.float64)
    dd = ind["dd252"].to_numpy(dtype=np.float64)

    q_fund = (np.nan_to_num(rev_g, nan=-9.0) >= 0.0) & (np.nan_to_num(op_m, nan=-9.0) >= 0.20) & (np.nan_to_num(fcf_m, nan=-9.0) >= 0.12) & ni_pos
    sc_base_r1 = np.clip(np.nan_to_num(rev_g, nan=0.0), 0.0, 0.35) + np.clip(np.nan_to_num(op_m, nan=0.0), 0.0, 0.45) + 0.5 * np.clip(np.nan_to_num(fcf_m, nan=0.0), 0.0, 0.35) + 0.5 * liq
    sc_deep_r1 = sc_base_r1 + np.clip(-dd, 0.0, 0.50)  # Prefer deeper dislocations among fortress stocks
    sc_grow_r1 = 1.5 * np.clip(np.nan_to_num(rev_g, nan=0.0), 0.0, 0.50) + np.clip(np.nan_to_num(op_m, nan=0.0), 0.0, 0.45) + 0.5 * liq

    q_oos = (np.nan_to_num(ind["ret504"].to_numpy(dtype=np.float64), nan=-9.0) > 0.20) & (np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=-9.0) > 0.45)
    sc_base_r2 = np.clip(np.nan_to_num(ind["prior_sharpe"].to_numpy(dtype=np.float64), nan=0.0), 0.0, 3.0) + 0.5 * liq
    sc_deep_r2 = sc_base_r2 + 2.0 * np.clip(-dd, 0.0, 0.50)

    m1 = build_entry_mask(s_close, ind, q_fund, "early")
    m2 = build_entry_mask(s_close, ind, q_oos, "early")

    tests = [
        ("0. V4+ Baseline (5x20%, +20/+45, 63/75d)", sc_base_r1, sc_base_r2, {}),
        ("M1: Recycle Free-Runner Slots (5 pos)", sc_base_r1, sc_base_r2, {"recycle_runner_slots": True}),
        ("M2a: Concentrated 4 Slots (4x25%)", sc_base_r1, sc_base_r2, {"max_pos": 4}),
        ("M2b: Concentrated 4 Slots + Recycle", sc_base_r1, sc_base_r2, {"max_pos": 4, "recycle_runner_slots": True}),
        ("M2c: Diversified 6 Slots (6x16.7%)", sc_base_r1, sc_base_r2, {"max_pos": 6}),
        ("M3a: Uncapped Runner (-15% Trail, 90d)", sc_base_r1, sc_base_r2, {"runner_trail_pct": 0.15, "mh2": 90}),
        ("M3b: Uncapped Runner (-12% Trail, 90d)", sc_base_r1, sc_base_r2, {"runner_trail_pct": 0.12, "mh2": 90}),
        ("M3c: Higher Runner Target (+55%, 90d)", sc_base_r1, sc_base_r2, {"tp2": 0.55, "mh2": 90}),
        ("M4a: Rank Deeper Dislocations Higher", sc_deep_r1, sc_deep_r2, {}),
        ("M4b: Rank Growth Tilt Higher (R1 only)", sc_grow_r1, sc_base_r2, {}),
    ]

    rows = []
    for lbl, sc1, sc2, kw in tests:
        r1 = run_sim(lbl, s_open, s_close, rf_daily, m1, sc1, "2024-03-05", None, **kw)
        r2 = run_sim(lbl, s_open, s_close, rf_daily, m2, sc2, "2016-01-04", "2024-03-04", **kw)
        m_1, y_1 = compute_metrics(r1, rf_daily); t_1 = compute_trade_stats(r1["trades"])
        m_2, y_2 = compute_metrics(r2, rf_daily); t_2 = compute_trade_stats(r2["trades"])
        rows.append({
            "Upgrade": lbl,
            "R1 CAGR": f"{m_1['CAGR']*100:.1f}%",
            "R1 DD": f"{m_1['Max Drawdown']*100:.1f}%",
            "R1 Cal": f"{m_1['Calmar']:.2f}",
            "R1 Sh": f"{m_1['Sharpe']:.2f}",
            "R1 W%": f"{t_1['Win Rate']*100:.1f}%",
            "R1 Avg": f"{t_1['Avg Return/Trade']*100:.2f}%",
            "R1 PF": f"{t_1['Profit Factor']:.2f}",
            "R2 CAGR": f"{m_2['CAGR']*100:.1f}%",
            "R2 DD": f"{m_2['Max Drawdown']*100:.1f}%",
            "R2 Cal": f"{m_2['Calmar']:.2f}",
            "R2 Sh": f"{m_2['Sharpe']:.2f}",
            "R2 W%": f"{t_2['Win Rate']*100:.1f}%",
            "R2 Avg": f"{t_2['Avg Return/Trade']*100:.2f}%",
            "R2 PF": f"{t_2['Profit Factor']:.2f}",
        })

    pd.set_option("display.max_columns", 20); pd.set_option("display.width", 230)
    print("=== V4+ SINGLE CAGR & MAX-DD UPGRADE STUDY (UNIFIED 513 STOCKS) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    # Test combinations of any upgrades that beat baseline in BOTH R1 and R2!
    print("\n=== COMBINATION CHECK (ONLY CROSS-REGIME WINNERS) ===")
    combos = [
        ("M1 + M3a (Recycle + Uncapped -15% Trail 90d)", sc_base_r1, sc_base_r2, {"recycle_runner_slots": True, "runner_trail_pct": 0.15, "mh2": 90}),
        ("M1 + M3c (Recycle + TP2 +55% 90d)", sc_base_r1, sc_base_r2, {"recycle_runner_slots": True, "tp2": 0.55, "mh2": 90}),
        ("M1 + M4a (Recycle + Deeper Dislocation Rank)", sc_deep_r1, sc_deep_r2, {"recycle_runner_slots": True}),
        ("M2b + M3a (4-Slot Recycle + Uncapped -15% Trail 90d)", sc_base_r1, sc_base_r2, {"max_pos": 4, "recycle_runner_slots": True, "runner_trail_pct": 0.15, "mh2": 90}),
        ("M2b + M3c (4-Slot Recycle + TP2 +55% 90d)", sc_base_r1, sc_base_r2, {"max_pos": 4, "recycle_runner_slots": True, "tp2": 0.55, "mh2": 90}),
        ("M3a + M4a (Uncapped -15% Trail + Deeper Rank)", sc_deep_r1, sc_deep_r2, {"runner_trail_pct": 0.15, "mh2": 90}),
    ]
    c_rows = []
    for lbl, sc1, sc2, kw in combos:
        r1 = run_sim(lbl, s_open, s_close, rf_daily, m1, sc1, "2024-03-05", None, **kw)
        r2 = run_sim(lbl, s_open, s_close, rf_daily, m2, sc2, "2016-01-04", "2024-03-04", **kw)
        m_1, _ = compute_metrics(r1, rf_daily); t_1 = compute_trade_stats(r1["trades"])
        m_2, _ = compute_metrics(r2, rf_daily); t_2 = compute_trade_stats(r2["trades"])
        c_rows.append({
            "Combo": lbl,
            "R1 CAGR": f"{m_1['CAGR']*100:.1f}%", "R1 DD": f"{m_1['Max Drawdown']*100:.1f}%", "R1 Cal": f"{m_1['Calmar']:.2f}", "R1 Sh": f"{m_1['Sharpe']:.2f}", "R1 W%": f"{t_1['Win Rate']*100:.1f}%", "R1 PF": f"{t_1['Profit Factor']:.2f}",
            "R2 CAGR": f"{m_2['CAGR']*100:.1f}%", "R2 DD": f"{m_2['Max Drawdown']*100:.1f}%", "R2 Cal": f"{m_2['Calmar']:.2f}", "R2 Sh": f"{m_2['Sharpe']:.2f}", "R2 W%": f"{t_2['Win Rate']*100:.1f}%", "R2 PF": f"{t_2['Profit Factor']:.2f}",
        })
    print(pd.DataFrame(c_rows).to_string(index=False))


if __name__ == "__main__":
    main()
