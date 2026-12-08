"""High-win-rate, low-loss Fundamental + Valuation + Technical Sniper research (anti-overfitting)."""

from dataclasses import dataclass
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from backtest_engine import (
    ONE_WAY_COST,
    build_eligibility_mask,
    compute_ema,
    compute_metrics,
    compute_rsi,
    get_risk_free_series,
)
from sniper_backtest import build_point_in_time_fundamentals, compute_trade_stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
INIT_CAPITAL = 100_000.0


@dataclass
class Pos:
    ticker: str
    shares: float
    entry_date: pd.Timestamp
    entry_price: float
    peak_close: float
    days_held: int = 0


def run_cash_play_sim(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    signal_mask: np.ndarray,
    score_arr: np.ndarray,
    start_date: str,
    end_date: Optional[str] = None,
    max_pos: int = 5,
    max_hold: int = 63,
    take_profit: float = 0.25,
    stop_pct: float = 0.20,
    trailing_stop: bool = False,
) -> dict:
    """Dedicated extra-cash swing simulator (T+1 open execution, 7 bps one-way, SHY on idle cash)."""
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
    positions: Dict[str, Pos] = {}
    pending_exits: List[Tuple[str, str]] = []
    pending_entries: List[Tuple[str, float]] = []

    n_out = end_idx - start_idx
    equity_vals = np.full(n_out, np.nan)
    gross_exp_vals = np.zeros(n_out)
    turnover_vals = np.zeros(n_out)
    trades: List[dict] = []

    prev_equity = 1.0
    wt = 1.0 / max_pos

    for i in range(start_idx, end_idx):
        dt = dates[i]
        out_idx = i - start_idx
        day_traded = 0.0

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
            gross = pos.shares * px
            cash += gross * (1.0 - ONE_WAY_COST)
            day_traded += gross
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

        for ticker, target_frac in pending_entries:
            if ticker in positions:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                continue
            alloc = min(target_frac * prev_equity, max(0.0, cash / (1.0 + ONE_WAY_COST)))
            if alloc <= 1e-6:
                continue
            cash -= alloc * (1.0 + ONE_WAY_COST)
            day_traded += alloc
            positions[ticker] = Pos(ticker=ticker, shares=alloc / px, entry_date=dt, entry_price=px, peak_close=px)

        pending_exits = []
        pending_entries = []

        if cash > 0.0:
            cash *= (1.0 + rf_d_arr[i])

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
        turnover_vals[out_idx] = day_traded / prev_equity if prev_equity > 0 else 0.0
        prev_equity = equity

        if i + 1 < end_idx:
            rem_pos: Dict[str, Pos] = {}
            for t, pos in positions.items():
                c_idx = col_map[t]
                px = close_arr[i, c_idx]
                reason = None
                if pos.days_held >= max_hold:
                    reason = f"max_hold_{max_hold}d"
                elif np.isfinite(px) and px > 0:
                    if px / pos.entry_price - 1.0 >= take_profit:
                        reason = f"tp_{int(take_profit*100)}pct"
                    else:
                        ref_px = pos.peak_close if trailing_stop else pos.entry_price
                        if px / ref_px - 1.0 <= -stop_pct:
                            reason = f"{'trail' if trailing_stop else 'fixed'}_stop_{int(stop_pct*100)}pct"
                if reason is not None:
                    pending_exits.append((t, reason))
                else:
                    rem_pos[t] = pos

            slots = max_pos - len(rem_pos)
            if slots > 0:
                idxs = np.where(signal_mask[i])[0]
                if len(idxs) > 0:
                    cands = []
                    for j in idxs:
                        t = cols[j]
                        if t in rem_pos:
                            continue
                        sc = score_arr[i, j]
                        cands.append((sc if np.isfinite(sc) else 0.0, t))
                    cands.sort(key=lambda x: x[0], reverse=True)
                    pending_entries = [(t, wt) for _, t in cands[:slots]]

    eq_series = pd.Series(equity_vals, index=dates[start_idx:end_idx], name=name)
    return {
        "name": name,
        "equity": eq_series,
        "gross_exposure": pd.Series(gross_exp_vals, index=dates[start_idx:end_idx]),
        "turnover": pd.Series(turnover_vals, index=dates[start_idx:end_idx]),
        "trades": pd.DataFrame(trades),
    }


def eval_all_independent(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    signal_mask: np.ndarray,
    start_date: str,
    end_date: Optional[str],
    max_hold: int,
    take_profit: float,
    stop_pct: float,
    trailing_stop: bool,
    cooldown: int = 15,
) -> pd.DataFrame:
    dates = close_df.index
    cols = close_df.columns
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    end_idx = len(dates) if end_date is None else int(dates.searchsorted(pd.Timestamp(end_date), side="right"))
    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    mtm_close_arr = close_df.ffill().to_numpy(dtype=np.float64)

    trades = []
    for j, ticker in enumerate(cols):
        pos: Optional[Pos] = None
        last_exit = -999
        pend_in = False
        pend_out: Optional[str] = None
        for i in range(start_idx, end_idx):
            dt = dates[i]
            if pend_out is not None and pos is not None:
                px = open_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = mtm_close_arr[i, j]
                net_ret = (px * (1.0 - ONE_WAY_COST)) / (pos.entry_price * (1.0 + ONE_WAY_COST)) - 1.0
                trades.append({"ticker": ticker, "entry_date": pos.entry_date, "exit_date": dt, "net_return": net_ret, "hold_days": pos.days_held, "exit_reason": pend_out})
                pos = None
                last_exit = i
                pend_out = None
            if pend_in and pos is None:
                px = open_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = close_arr[i, j]
                if np.isfinite(px) and px > 0:
                    pos = Pos(ticker=ticker, shares=1.0, entry_date=dt, entry_price=px, peak_close=px)
                pend_in = False
            if pos is not None:
                px_c = close_arr[i, j]
                if not np.isfinite(px_c) or px_c <= 0:
                    px_c = mtm_close_arr[i, j]
                pos.days_held += 1
                if px_c > pos.peak_close:
                    pos.peak_close = px_c
                if i + 1 < end_idx:
                    if pos.days_held >= max_hold:
                        pend_out = f"max_hold_{max_hold}d"
                    elif px_c / pos.entry_price - 1.0 >= take_profit:
                        pend_out = f"tp_{int(take_profit*100)}pct"
                    else:
                        ref_px = pos.peak_close if trailing_stop else pos.entry_price
                        if px_c / ref_px - 1.0 <= -stop_pct:
                            pend_out = "stop"
            else:
                if i + 1 < end_idx and (i - last_exit) >= cooldown and signal_mask[i, j]:
                    pend_in = True
    return pd.DataFrame(trades)


def prep_feats(close_df: pd.DataFrame, vol_df: pd.DataFrame, meta_df: Optional[pd.DataFrame] = None) -> dict:
    daily_ret = close_df.pct_change(fill_method=None)
    high_252 = close_df.rolling(252, min_periods=150).max()
    dd252 = (close_df / high_252 - 1.0).to_numpy(dtype=np.float64)
    rsi14 = compute_rsi(close_df, 14)
    ema10 = compute_ema(close_df, 10).to_numpy(dtype=np.float64)
    ret5 = (close_df / close_df.shift(5) - 1.0).to_numpy(dtype=np.float64)
    ret252 = close_df / close_df.shift(252) - 1.0
    vol252 = daily_ret.rolling(252, min_periods=180).std() * np.sqrt(252.0)
    prior_sharpe = (ret252 / vol252.clip(lower=0.05)).shift(21).to_numpy(dtype=np.float64)
    ret504 = (close_df / close_df.shift(504) - 1.0).to_numpy(dtype=np.float64)
    prior_uptrend = (close_df.shift(63) > close_df.shift(315)).fillna(False).to_numpy(dtype=bool)
    if meta_df is not None:
        elig = build_eligibility_mask(close_df, vol_df, meta_df).to_numpy(dtype=bool)
    else:
        med_dv20 = (close_df * vol_df).rolling(20, min_periods=10).median()
        elig = (close_df.notna() & (close_df > 5.0) & (med_dv20 > 10_000_000.0)).to_numpy(dtype=bool)
    return {
        "elig": elig,
        "close": close_df.to_numpy(dtype=np.float64),
        "dd252": dd252,
        "rsi14": rsi14.to_numpy(dtype=np.float64),
        "rsi14_prev": rsi14.shift(1).to_numpy(dtype=np.float64),
        "rsi14_min15": rsi14.rolling(15, min_periods=5).min().to_numpy(dtype=np.float64),
        "ema10": ema10,
        "ret5": ret5,
        "prior_sharpe": prior_sharpe,
        "ret504": ret504,
        "prior_uptrend": prior_uptrend,
    }


def make_mask(feat: dict, qual: np.ndarray, dd_min: float = -0.15, dd_max: float = -0.55, rsi_lvl: float = 38.0) -> np.ndarray:
    return (
        feat["elig"]
        & qual
        & (feat["dd252"] <= dd_min)
        & (feat["dd252"] >= dd_max)
        & (feat["rsi14_min15"] < rsi_lvl)
        & (feat["rsi14"] > rsi_lvl)
        & (feat["rsi14"] > feat["rsi14_prev"])
        & (feat["close"] > feat["ema10"])
        & (feat["ret5"] > 0.0)
    )


def summarize(res: dict, all_sig_df: pd.DataFrame, rf_daily: pd.Series, regime: str, label: str) -> dict:
    m, _ = compute_metrics(res, rf_daily)
    ps = compute_trade_stats(res["trades"])
    als = compute_trade_stats(all_sig_df)
    end_val = INIT_CAPITAL * (1.0 + m["Total Return"])
    worst_tr = float(res["trades"]["net_return"].min()) if not res["trades"].empty else np.nan
    return {
        "Regime": regime,
        "Variant": label,
        "End $100k": end_val,
        "Profit $": end_val - INIT_CAPITAL,
        "MaxDD": m["Max Drawdown"],
        "Sharpe": m["Sharpe"],
        "Cash%": 1.0 - m["Avg Exposure"],
        "Trades": ps["Trades"],
        "Win%": ps["Win Rate"],
        "AvgRet": ps["Avg Return/Trade"],
        "MedRet": ps["Median Return/Trade"],
        "AvgWin": ps["Avg Win"],
        "AvgLoss": ps["Avg Loss"],
        "PF": ps["Profit Factor"],
        "Worst": worst_tr,
        "AllSig Win%": als["Win Rate"],
        "AllSig AvgRet": als["Avg Return/Trade"],
        "AllSig PF": als["Profit Factor"],
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    rf_daily, _ = get_risk_free_series(benchmarks)

    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))

    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)

    sf = prep_feats(s_close, s_vol)
    # Valuation compression: 1 - (P / P_high252) / (1 + rev_growth)
    mult_comp = 1.0 - (1.0 + sf["dd252"]) / np.maximum(0.5, 1.0 + np.nan_to_num(rev_g, nan=0.0))

    q_base = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.10)
        & ((np.nan_to_num(op_m, nan=-9.0) >= 0.15) | (np.nan_to_num(fcf_m, nan=-9.0) >= 0.10))
        & ni_pos
    )
    q_val_comp = q_base & (mult_comp >= 0.30)
    q_elite_profit = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.12)
        & (np.nan_to_num(op_m, nan=-9.0) >= 0.20)
        & (np.nan_to_num(fcf_m, nan=-9.0) >= 0.15)
        & ni_pos
    )
    q_uptrend = q_base & sf["prior_uptrend"]
    q_val_uptrend = q_val_comp & sf["prior_uptrend"]

    score_fund = np.nan_to_num(rev_g, nan=0.0) + np.nan_to_num(op_m, nan=0.0)
    score_val = mult_comp + np.nan_to_num(op_m, nan=0.0)

    q_oos_base = (np.nan_to_num(sf["ret504"], nan=-9.0) > 0.25) & (np.nan_to_num(sf["prior_sharpe"], nan=-9.0) > 0.50)
    q_oos_uptrend = q_oos_base & sf["prior_uptrend"]
    score_oos = np.nan_to_num(sf["prior_sharpe"], nan=0.0)

    # Full 503-stock S&P 500 check
    sp_open = pd.read_pickle(os.path.join(DATA_DIR, "open.pkl"))
    sp_close = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
    sp_vol = pd.read_pickle(os.path.join(DATA_DIR, "volume.pkl"))
    sp_meta = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))
    spf = prep_feats(sp_close, sp_vol, meta_df=sp_meta)
    q_sp_base = (np.nan_to_num(spf["ret504"], nan=-9.0) > 0.25) & (np.nan_to_num(spf["prior_sharpe"], nan=-9.0) > 0.50)
    q_sp_uptrend = q_sp_base & spf["prior_uptrend"]
    score_sp = np.nan_to_num(spf["prior_sharpe"], nan=0.0)

    rows = []

    # ------------------------------------------------------------------
    # PART 1: Exit Design Comparison (Trailing vs Fixed Entry Stop)
    # ------------------------------------------------------------------
    exit_specs = [
        ("E0: Baseline (-15% Trail, +35% TP, 63d)", 63, 0.35, 0.15, True),
        ("E1: Fixed -15% Entry Stop, +25% TP, 63d", 63, 0.25, 0.15, False),
        ("E2: Fixed -20% Entry Stop, +25% TP, 63d", 63, 0.25, 0.20, False),
        ("E3: Fixed -20% Entry Stop, +30% TP, 75d", 75, 0.30, 0.20, False),
    ]

    m_r1 = make_mask(sf, q_base)
    m_r2 = make_mask(sf, q_oos_base)
    m_r3 = make_mask(spf, q_sp_base)

    for lbl, mh, tp, sp, is_tr in exit_specs:
        for r_lbl, o_d, c_d, msk, sc, s_dt, e_dt in [
            ("R1: 2024-26 Fund (127)", s_open, s_close, m_r1, score_fund, "2024-03-05", None),
            ("R2: 2016-24 OOS (127)", s_open, s_close, m_r2, score_oos, "2016-01-04", "2024-03-04"),
            ("R3: 2016-26 SP500 (503)", sp_open, sp_close, m_r3, score_sp, "2016-01-04", None),
        ]:
            res = run_cash_play_sim(lbl, o_d, c_d, rf_daily, msk, sc, s_dt, e_dt, max_hold=mh, take_profit=tp, stop_pct=sp, trailing_stop=is_tr)
            als = eval_all_independent(o_d, c_d, msk, s_dt, e_dt, mh, tp, sp, is_tr)
            rows.append(summarize(res, als, rf_daily, r_lbl, lbl))

    # ------------------------------------------------------------------
    # PART 2: Valuation Compression + Quality Filters (using E2 Fixed -20%, +25% TP, 63d)
    # ------------------------------------------------------------------
    val_specs_r1 = [
        ("V1: E2 + Mult Compression >=30%", q_val_comp, score_val),
        ("V2: E2 + Elite Margins (Op>=20%, FCF>=15%)", q_elite_profit, score_fund),
        ("V3: E2 + Prior 1Y Uptrend Intact", q_uptrend, score_fund),
        ("V4: E2 + Mult Comp >=30% + Prior Uptrend", q_val_uptrend, score_val),
        ("V5: E3 (-20% Fix, +30% TP, 75d) + Mult Comp + Uptrend", q_val_uptrend, score_val),
    ]
    for lbl, qual, sc in val_specs_r1:
        mh, tp = (75, 0.30) if "E3" in lbl else (63, 0.25)
        msk = make_mask(sf, qual)
        res = run_cash_play_sim(lbl, s_open, s_close, rf_daily, msk, sc, "2024-03-05", None, max_hold=mh, take_profit=tp, stop_pct=0.20, trailing_stop=False)
        als = eval_all_independent(s_open, s_close, msk, "2024-03-05", None, mh, tp, 0.20, False)
        rows.append(summarize(res, als, rf_daily, "R1: 2024-26 Fund (127)", lbl))

    # Check Prior Uptrend on R2 & R3 with E2 and E3
    for lbl, mh, tp in [("V3: E2 + Prior 1Y Uptrend Intact", 63, 0.25), ("V3b: E3 + Prior 1Y Uptrend Intact", 75, 0.30)]:
        for r_lbl, o_d, c_d, msk, sc, s_dt, e_dt in [
            ("R2: 2016-24 OOS (127)", s_open, s_close, make_mask(sf, q_oos_uptrend), score_oos, "2016-01-04", "2024-03-04"),
            ("R3: 2016-26 SP500 (503)", sp_open, sp_close, make_mask(spf, q_sp_uptrend), score_sp, "2016-01-04", None),
        ]:
            res = run_cash_play_sim(lbl, o_d, c_d, rf_daily, msk, sc, s_dt, e_dt, max_hold=mh, take_profit=tp, stop_pct=0.20, trailing_stop=False)
            als = eval_all_independent(o_d, c_d, msk, s_dt, e_dt, mh, tp, 0.20, False)
            rows.append(summarize(res, als, rf_daily, r_lbl, lbl))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(os.path.join(RESULTS_DIR, "high_winrate_study.csv"), index=False)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 230)
    disp = out_df.copy()
    for c in ["End $100k", "Profit $"]:
        disp[c] = disp[c].apply(lambda v: f"${v:,.0f}")
    for c in ["MaxDD", "Cash%", "Win%", "AvgRet", "MedRet", "AvgWin", "AvgLoss", "Worst", "AllSig Win%", "AllSig AvgRet"]:
        disp[c] = disp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["Sharpe", "PF", "AllSig PF"]:
        disp[c] = disp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print("=== HIGH-WIN-RATE EXIT & VALUATION-COMPRESSION STUDY ===")
    print(disp.to_string(index=False))

    # ------------------------------------------------------------------
    # PART 3: Plateau Robustness Check on E2 (Fixed -20% Entry Stop, +25% TP, 63d)
    # ------------------------------------------------------------------
    plat_rows = []
    for p_lbl, dd_min, rsi_l, mh, tp, sp in [
        ("Center E2 (-15%dd, RSI38, 63d, +25%, -20%fix)", -0.15, 38.0, 63, 0.25, 0.20),
        ("Fixed Stop -16%", -0.15, 38.0, 63, 0.25, 0.16),
        ("Fixed Stop -24%", -0.15, 38.0, 63, 0.25, 0.24),
        ("Take Profit +20%", -0.15, 38.0, 63, 0.20, 0.20),
        ("Take Profit +30%", -0.15, 38.0, 63, 0.30, 0.20),
        ("Max Hold 50d", -0.15, 38.0, 50, 0.25, 0.20),
        ("Max Hold 75d", -0.15, 38.0, 75, 0.25, 0.20),
        ("Pullback Min -12%", -0.12, 38.0, 63, 0.25, 0.20),
        ("Pullback Min -18%", -0.18, 38.0, 63, 0.25, 0.20),
        ("RSI 35", -0.15, 35.0, 63, 0.25, 0.20),
        ("RSI 42", -0.15, 42.0, 63, 0.25, 0.20),
    ]:
        r1_m = make_mask(sf, q_base, dd_min=dd_min, rsi_lvl=rsi_l)
        r2_m = make_mask(sf, q_oos_base, dd_min=dd_min, rsi_lvl=rsi_l)
        res1 = run_cash_play_sim(p_lbl, s_open, s_close, rf_daily, r1_m, score_fund, "2024-03-05", None, max_hold=mh, take_profit=tp, stop_pct=sp, trailing_stop=False)
        res2 = run_cash_play_sim(p_lbl, s_open, s_close, rf_daily, r2_m, score_oos, "2016-01-04", "2024-03-04", max_hold=mh, take_profit=tp, stop_pct=sp, trailing_stop=False)
        s1 = compute_trade_stats(res1["trades"])
        s2 = compute_trade_stats(res2["trades"])
        m1, _ = compute_metrics(res1, rf_daily)
        m2, _ = compute_metrics(res2, rf_daily)
        plat_rows.append({
            "Perturbation": p_lbl,
            "R1 Profit$": INIT_CAPITAL * m1["Total Return"],
            "R1 Win%": s1["Win Rate"],
            "R1 AvgRet": s1["Avg Return/Trade"],
            "R1 PF": s1["Profit Factor"],
            "R2 Profit$": INIT_CAPITAL * m2["Total Return"],
            "R2 Win%": s2["Win Rate"],
            "R2 AvgRet": s2["Avg Return/Trade"],
            "R2 PF": s2["Profit Factor"],
        })

    plat_df = pd.DataFrame(plat_rows)
    plat_df.to_csv(os.path.join(RESULTS_DIR, "high_winrate_plateau.csv"), index=False)
    pdisp = plat_df.copy()
    for c in ["R1 Profit$", "R2 Profit$"]:
        pdisp[c] = pdisp[c].apply(lambda v: f"${v:,.0f}")
    for c in ["R1 Win%", "R1 AvgRet", "R2 Win%", "R2 AvgRet"]:
        pdisp[c] = pdisp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["R1 PF", "R2 PF"]:
        pdisp[c] = pdisp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print("\n=== E2 FIXED-STOP PARAMETER PLATEAU CHECK (ZERO CLIFFS?) ===")
    print(pdisp.to_string(index=False))


if __name__ == "__main__":
    main()
