"""Test 6 non-overfit structural upgrades on Sniper V3 across 3 regimes + plateau & bootstrap checks."""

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

EXTRA_SECTORS = {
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


@dataclass
class V4Pos:
    ticker: str
    sector: str
    shares: float
    init_shares: float
    entry_date: pd.Timestamp
    entry_price: float
    peak_close: float
    days_held: int = 0
    scaled_out: bool = False
    realized_pnl_frac: float = 0.0  # weighted realized return of scaled-out half


def run_v4_sim(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    vol20_arr: np.ndarray,
    sector_map: Dict[str, str],
    signal_mask: np.ndarray,
    score_arr: np.ndarray,
    start_date: str,
    end_date: Optional[str] = None,
    max_pos: int = 5,
    max_hold: int = 63,
    take_profit: float = 0.25,
    stop_pct: float = 0.20,
    max_per_sector: Optional[int] = None,
    inv_vol_sizing: bool = False,
    scale_out: bool = False,
    scale_tp1: float = 0.20,
    scale_tp2: float = 0.45,
    scale_max_hold: int = 75,
) -> dict:
    """Leak-free T+1 open extra-cash simulator supporting L1-L6 structural levers."""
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
    positions: Dict[str, V4Pos] = {}
    pending_exits: List[Tuple[str, str, float]] = []  # (ticker, reason, frac_to_sell)
    pending_entries: List[Tuple[str, float]] = []  # (ticker, target_frac)

    n_out = end_idx - start_idx
    equity_vals = np.full(n_out, np.nan)
    gross_exp_vals = np.zeros(n_out)
    turnover_vals = np.zeros(n_out)
    trades: List[dict] = []

    prev_equity = 1.0
    base_wt = 1.0 / max_pos

    for i in range(start_idx, end_idx):
        dt = dates[i]
        out_idx = i - start_idx
        day_traded = 0.0

        # 1. Pending exits / partial scale-outs at open[i]
        for ticker, reason, frac in pending_exits:
            pos = positions.get(ticker)
            if pos is None:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = mtm_close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = pos.peak_close

            if frac < 0.999 and not pos.scaled_out:
                sell_shares = pos.shares * frac
                gross = sell_shares * px
                cash += gross * (1.0 - ONE_WAY_COST)
                day_traded += gross
                part_ret = (px * (1.0 - ONE_WAY_COST)) / (pos.entry_price * (1.0 + ONE_WAY_COST)) - 1.0
                pos.shares -= sell_shares
                pos.scaled_out = True
                pos.realized_pnl_frac = frac * part_ret
            else:
                gross = pos.shares * px
                cash += gross * (1.0 - ONE_WAY_COST)
                day_traded += gross
                rem_ret = (px * (1.0 - ONE_WAY_COST)) / (pos.entry_price * (1.0 + ONE_WAY_COST)) - 1.0
                if pos.scaled_out:
                    rem_frac = pos.shares / pos.init_shares
                    net_ret = pos.realized_pnl_frac + rem_frac * rem_ret
                else:
                    net_ret = rem_ret
                trades.append({
                    "strategy": name,
                    "ticker": ticker,
                    "sector": pos.sector,
                    "entry_date": pos.entry_date,
                    "exit_date": dt,
                    "entry_price": pos.entry_price,
                    "exit_price": px,
                    "net_return": net_ret,
                    "hold_days": pos.days_held,
                    "exit_reason": reason,
                    "scaled_out": pos.scaled_out,
                })
                del positions[ticker]

        # 2. Pending entries at open[i]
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
            sh = alloc / px
            positions[ticker] = V4Pos(
                ticker=ticker,
                sector=sector_map.get(ticker, "Other"),
                shares=sh,
                init_shares=sh,
                entry_date=dt,
                entry_price=px,
                peak_close=px,
            )

        pending_exits = []
        pending_entries = []

        # 3. Idle cash earns SHY
        if cash > 0.0:
            cash *= (1.0 + rf_d_arr[i])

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
        turnover_vals[out_idx] = day_traded / prev_equity if prev_equity > 0 else 0.0
        prev_equity = equity

        # 5. Evaluate exits & entries at close[i] for i+1
        if i + 1 < end_idx:
            rem_pos: Dict[str, V4Pos] = {}
            for t, pos in positions.items():
                c_idx = col_map[t]
                px = close_arr[i, c_idx]
                action = None
                if scale_out:
                    mh_eff = scale_max_hold if pos.scaled_out else max_hold
                    if pos.days_held >= mh_eff:
                        action = (t, f"max_hold_{mh_eff}d", 1.0)
                    elif np.isfinite(px) and px > 0:
                        ret_now = px / pos.entry_price - 1.0
                        if not pos.scaled_out:
                            if ret_now >= scale_tp1:
                                action = (t, f"scale_half_{int(scale_tp1*100)}pct", 0.5)
                            elif ret_now <= -stop_pct:
                                action = (t, f"fixed_stop_{int(stop_pct*100)}pct", 1.0)
                        else:
                            if ret_now >= scale_tp2:
                                action = (t, f"runner_tp_{int(scale_tp2*100)}pct", 1.0)
                            elif ret_now <= 0.0:
                                action = (t, "runner_breakeven", 1.0)
                else:
                    if pos.days_held >= max_hold:
                        action = (t, f"max_hold_{max_hold}d", 1.0)
                    elif np.isfinite(px) and px > 0:
                        ret_now = px / pos.entry_price - 1.0
                        if ret_now >= take_profit:
                            action = (t, f"tp_{int(take_profit*100)}pct", 1.0)
                        elif ret_now <= -stop_pct:
                            action = (t, f"fixed_stop_{int(stop_pct*100)}pct", 1.0)

                if action is not None:
                    pending_exits.append(action)
                    if action[2] < 0.999:
                        rem_pos[t] = pos
                else:
                    rem_pos[t] = pos

            slots = max_pos - len(rem_pos)
            if slots > 0:
                sec_counts: Dict[str, int] = {}
                for pos in rem_pos.values():
                    sec_counts[pos.sector] = sec_counts.get(pos.sector, 0) + 1

                idxs = np.where(signal_mask[i])[0]
                if len(idxs) > 0:
                    cands = []
                    for j in idxs:
                        t = cols[j]
                        if t in rem_pos:
                            continue
                        sc = score_arr[i, j]
                        cands.append((sc if np.isfinite(sc) else 0.0, j, t))
                    cands.sort(key=lambda x: x[0], reverse=True)

                    chosen = []
                    for _, j, t in cands:
                        if len(chosen) >= slots:
                            break
                        sec = sector_map.get(t, "Other")
                        if max_per_sector is not None and sec_counts.get(sec, 0) >= max_per_sector:
                            continue
                        if inv_vol_sizing and np.isfinite(vol20_arr[i, j]) and vol20_arr[i, j] > 0.05:
                            # Target ~6% annualized vol contribution per slot (~30% vol stock gets 20% wt)
                            wt = float(np.clip(0.06 / vol20_arr[i, j], 0.10, 0.25))
                        else:
                            wt = base_wt
                        chosen.append((t, wt))
                        sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    pending_entries = chosen

    eq_series = pd.Series(equity_vals, index=dates[start_idx:end_idx], name=name)
    return {
        "name": name,
        "equity": eq_series,
        "gross_exposure": pd.Series(gross_exp_vals, index=dates[start_idx:end_idx]),
        "turnover": pd.Series(turnover_vals, index=dates[start_idx:end_idx]),
        "trades": pd.DataFrame(trades),
    }


def eval_all_signals_v4(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    signal_mask: np.ndarray,
    start_date: str,
    end_date: Optional[str],
    max_hold: int = 63,
    take_profit: float = 0.25,
    stop_pct: float = 0.20,
    scale_out: bool = False,
    scale_tp1: float = 0.20,
    scale_tp2: float = 0.45,
    scale_max_hold: int = 75,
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
        pos: Optional[V4Pos] = None
        last_exit = -999
        pend_in = False
        pend_out: Optional[Tuple[str, float]] = None
        for i in range(start_idx, end_idx):
            dt = dates[i]
            if pend_out is not None and pos is not None:
                reason, frac = pend_out
                px = open_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = mtm_close_arr[i, j]
                part_ret = (px * (1.0 - ONE_WAY_COST)) / (pos.entry_price * (1.0 + ONE_WAY_COST)) - 1.0
                if frac < 0.999 and not pos.scaled_out:
                    pos.scaled_out = True
                    pos.shares *= (1.0 - frac)
                    pos.realized_pnl_frac = frac * part_ret
                else:
                    net_ret = (pos.realized_pnl_frac + 0.5 * part_ret) if pos.scaled_out else part_ret
                    trades.append({"ticker": ticker, "entry_date": pos.entry_date, "exit_date": dt, "net_return": net_ret, "hold_days": pos.days_held, "exit_reason": reason})
                    pos = None
                    last_exit = i
                pend_out = None
            if pend_in and pos is None:
                px = open_arr[i, j]
                if not np.isfinite(px) or px <= 0:
                    px = close_arr[i, j]
                if np.isfinite(px) and px > 0:
                    pos = V4Pos(ticker=ticker, sector="", shares=1.0, init_shares=1.0, entry_date=dt, entry_price=px, peak_close=px)
                pend_in = False
            if pos is not None:
                px_c = close_arr[i, j]
                if not np.isfinite(px_c) or px_c <= 0:
                    px_c = mtm_close_arr[i, j]
                pos.days_held += 1
                if px_c > pos.peak_close:
                    pos.peak_close = px_c
                if i + 1 < end_idx:
                    ret_now = px_c / pos.entry_price - 1.0
                    if scale_out:
                        mh_eff = scale_max_hold if pos.scaled_out else max_hold
                        if pos.days_held >= mh_eff:
                            pend_out = (f"max_hold_{mh_eff}d", 1.0)
                        elif not pos.scaled_out:
                            if ret_now >= scale_tp1:
                                pend_out = ("scale_half", 0.5)
                            elif ret_now <= -stop_pct:
                                pend_out = ("fixed_stop", 1.0)
                        else:
                            if ret_now >= scale_tp2:
                                pend_out = ("runner_tp", 1.0)
                            elif ret_now <= 0.0:
                                pend_out = ("runner_be", 1.0)
                    else:
                        if pos.days_held >= max_hold:
                            pend_out = ("max_hold", 1.0)
                        elif ret_now >= take_profit:
                            pend_out = ("tp", 1.0)
                        elif ret_now <= -stop_pct:
                            pend_out = ("fixed_stop", 1.0)
            else:
                if i + 1 < end_idx and (i - last_exit) >= cooldown and signal_mask[i, j]:
                    pend_in = True
    return pd.DataFrame(trades)


def prep_v4_feats(close_df: pd.DataFrame, vol_df: pd.DataFrame, meta_df: Optional[pd.DataFrame] = None) -> dict:
    daily_ret = close_df.pct_change(fill_method=None)
    vol20 = daily_ret.rolling(20, min_periods=10).std() * np.sqrt(252.0)
    vol63 = daily_ret.rolling(63, min_periods=45).std() * np.sqrt(252.0)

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

    # L4: Accumulation volume (up-day volume > down-day volume over last 5 days)
    up_vol = vol_df.where(daily_ret > 0, 0.0).rolling(5, min_periods=3).sum()
    dn_vol = vol_df.where(daily_ret < 0, 0.0).rolling(5, min_periods=3).sum()
    vol_accum = (up_vol > dn_vol).fillna(False).to_numpy(dtype=bool)

    # L5: Higher-low / base structure (lowest close of last 3 days is strictly above lowest close of prior 12 days)
    min_last3 = close_df.rolling(3, min_periods=3).min()
    min_prior12 = close_df.shift(3).rolling(12, min_periods=8).min()
    higher_low = (min_last3 > min_prior12).fillna(False).to_numpy(dtype=bool)

    if meta_df is not None:
        elig = build_eligibility_mask(close_df, vol_df, meta_df).to_numpy(dtype=bool)
    else:
        med_dv20 = (close_df * vol_df).rolling(20, min_periods=10).median()
        elig = (close_df.notna() & (close_df > 5.0) & (med_dv20 > 10_000_000.0)).to_numpy(dtype=bool)

    return {
        "elig": elig,
        "close": close_df.to_numpy(dtype=np.float64),
        "vol20": vol20.to_numpy(dtype=np.float64),
        "vol63": vol63.to_numpy(dtype=np.float64),
        "dd252": dd252,
        "rsi14": rsi14.to_numpy(dtype=np.float64),
        "rsi14_prev": rsi14.shift(1).to_numpy(dtype=np.float64),
        "rsi14_min15": rsi14.rolling(15, min_periods=5).min().to_numpy(dtype=np.float64),
        "ema10": ema10,
        "ret5": ret5,
        "prior_sharpe": prior_sharpe,
        "ret504": ret504,
        "prior_uptrend": prior_uptrend,
        "vol_accum": vol_accum,
        "higher_low": higher_low,
    }


def make_v3_mask(
    feat: dict,
    qual: np.ndarray,
    dd_min: float = -0.15,
    dd_max: float = -0.55,
    rsi_lvl: float = 38.0,
    use_vol_accum: bool = False,
    use_higher_low: bool = False,
    min_vol63: Optional[float] = None,
) -> np.ndarray:
    m = (
        feat["elig"]
        & qual
        & feat["prior_uptrend"]
        & (feat["dd252"] <= dd_min)
        & (feat["dd252"] >= dd_max)
        & (feat["rsi14_min15"] < rsi_lvl)
        & (feat["rsi14"] > rsi_lvl)
        & (feat["rsi14"] > feat["rsi14_prev"])
        & (feat["close"] > feat["ema10"])
        & (feat["ret5"] > 0.0)
    )
    if use_vol_accum:
        m = m & feat["vol_accum"]
    if use_higher_low:
        m = m & feat["higher_low"]
    if min_vol63 is not None:
        m = m & (np.nan_to_num(feat["vol63"], nan=0.0) >= min_vol63)
    return m


def summarize(res: dict, als_df: pd.DataFrame, rf_daily: pd.Series, regime: str, label: str) -> dict:
    m, _ = compute_metrics(res, rf_daily)
    ps = compute_trade_stats(res["trades"])
    als = compute_trade_stats(als_df)
    end_val = INIT_CAPITAL * (1.0 + m["Total Return"])
    worst = float(res["trades"]["net_return"].min()) if not res["trades"].empty else np.nan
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
        "Worst": worst,
        "AllSig Win%": als["Win Rate"],
        "AllSig AvgRet": als["Avg Return/Trade"],
        "AllSig PF": als["Profit Factor"],
    }


def bootstrap_trades(trades_df: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> dict:
    rets = trades_df["net_return"].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rets), size=(n_boot, len(rets)))
    samp = rets[idx]
    win_rates = (samp > 0).mean(axis=1)
    means = samp.mean(axis=1)
    pos_sums = np.where(samp > 0, samp, 0.0).sum(axis=1)
    neg_sums = np.abs(np.where(samp <= 0, samp, 0.0).sum(axis=1))
    pfs = pos_sums / np.maximum(neg_sums, 1e-9)
    return {
        "n": len(rets),
        "win_ci95": (float(np.percentile(win_rates, 2.5)), float(np.percentile(win_rates, 97.5))),
        "mean_ci95": (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))),
        "pf_ci95": (float(np.percentile(pfs, 2.5)), float(np.percentile(pfs, 97.5))),
        "prob_positive_exp": float((means > 0).mean()),
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    rf_daily, _ = get_risk_free_series(benchmarks)

    sp_meta = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))
    sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
    sector_map.update(EXTRA_SECTORS)

    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))

    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)

    sf = prep_v4_feats(s_close, s_vol)
    q_fund = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.10)
        & ((np.nan_to_num(op_m, nan=-9.0) >= 0.15) | (np.nan_to_num(fcf_m, nan=-9.0) >= 0.10))
        & ni_pos
    )
    sc_fund = np.nan_to_num(rev_g, nan=0.0) + np.nan_to_num(op_m, nan=0.0)

    q_oos = (np.nan_to_num(sf["ret504"], nan=-9.0) > 0.25) & (np.nan_to_num(sf["prior_sharpe"], nan=-9.0) > 0.50)
    sc_oos = np.nan_to_num(sf["prior_sharpe"], nan=0.0)

    sp_open = pd.read_pickle(os.path.join(DATA_DIR, "open.pkl"))
    sp_close = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
    sp_vol = pd.read_pickle(os.path.join(DATA_DIR, "volume.pkl"))
    spf = prep_v4_feats(sp_close, sp_vol, meta_df=sp_meta)
    q_sp = (np.nan_to_num(spf["ret504"], nan=-9.0) > 0.25) & (np.nan_to_num(spf["prior_sharpe"], nan=-9.0) > 0.50)
    sc_sp = np.nan_to_num(spf["prior_sharpe"], nan=0.0)

    regimes = [
        ("R1: 2024-26 Fund (127)", s_open, s_close, sf, q_fund, sc_fund, "2024-03-05", None),
        ("R2: 2016-24 OOS (127)", s_open, s_close, sf, q_oos, sc_oos, "2016-01-04", "2024-03-04"),
        ("R3: 2016-26 SP500 (503)", sp_open, sp_close, spf, q_sp, sc_sp, "2016-01-04", None),
    ]

    # 6 single-change structural levers on top of Sniper V3
    levers = [
        ("V3 Baseline", {}, {}),
        ("L1: Sector Cap (Max 2/Sector)", {}, {"max_per_sector": 2}),
        ("L2: Inv-Vol Risk Sizing (10-25%)", {}, {"inv_vol_sizing": True}),
        ("L3: Scale-Out (50%@+20% -> BE/+45%/75d)", {}, {"scale_out": True}),
        ("L4: Up-Volume Accumulation (5d)", {"use_vol_accum": True}, {}),
        ("L5: Higher-Low Base (3d > prior 12d)", {"use_higher_low": True}, {}),
        ("L6: Exclude Low-Vol Traps (Vol63>=22%)", {"min_vol63": 0.22}, {}),
    ]

    rows = []
    for r_lbl, o_d, c_d, feat, qual, sc, s_dt, e_dt in regimes:
        for l_lbl, m_kw, s_kw in levers:
            msk = make_v3_mask(feat, qual, **m_kw)
            res = run_v4_sim(l_lbl, o_d, c_d, rf_daily, feat["vol20"], sector_map, msk, sc, s_dt, e_dt, **s_kw)
            als = eval_all_signals_v4(o_d, c_d, msk, s_dt, e_dt, scale_out=s_kw.get("scale_out", False))
            rows.append(summarize(res, als, rf_daily, r_lbl, l_lbl))

    abl_df = pd.DataFrame(rows)

    # Gate evaluation: must improve >=2 regimes (including R1 or strong R2+R3 without hurting R1)
    print("=== STRUCTURAL LEVER GATE DECISIONS (VS V3 BASELINE) ===")
    accepted_m_kw: Dict[str, object] = {}
    accepted_s_kw: Dict[str, object] = {}

    for l_lbl, m_kw, s_kw in levers[1:]:
        deltas = []
        wins_cnt = 0
        no_major_hurt = True
        for r_lbl, *_ in regimes:
            b = abl_df[(abl_df["Regime"] == r_lbl) & (abl_df["Variant"] == "V3 Baseline")].iloc[0]
            h = abl_df[(abl_df["Regime"] == r_lbl) & (abl_df["Variant"] == l_lbl)].iloc[0]
            d_win = h["Win%"] - b["Win%"]
            d_pf = h["PF"] - b["PF"]
            d_dd = h["MaxDD"] - b["MaxDD"]  # positive means smaller drawdown
            d_sh = h["Sharpe"] - b["Sharpe"]
            d_al_pf = h["AllSig PF"] - b["AllSig PF"]
            improved = (
                (d_pf >= 0.03 and d_win >= -0.01)
                or (d_win >= 0.02 and d_pf >= -0.02)
                or (d_dd >= 0.025 and d_sh >= -0.01 and d_pf >= -0.02)
            )
            hurt = (d_pf < -0.08) or (d_win < -0.035) or (d_sh < -0.06)
            if improved and not hurt:
                wins_cnt += 1
            if hurt:
                no_major_hurt = False
            deltas.append(f"{r_lbl[:2]}(dW={d_win*100:+.1f}%,dPF={d_pf:+.2f},dDD={d_dd*100:+.1f}%,dSh={d_sh:+.2f},dAllPF={d_al_pf:+.2f})")

        passed = (wins_cnt >= 2) and no_major_hurt
        print(f"  {l_lbl:42s} -> {'ACCEPTED' if passed else 'REJECTED':8s} | " + " | ".join(deltas))
        if passed:
            accepted_m_kw.update(m_kw)
            accepted_s_kw.update(s_kw)

    print(f"\nFinal Accepted Mask Kwargs: {accepted_m_kw}")
    print(f"Final Accepted Sim Kwargs : {accepted_s_kw}")

    # Evaluate Combined V4 Final across all 3 regimes + Yearly returns + Bootstrap
    v4_results = {}
    for r_lbl, o_d, c_d, feat, qual, sc, s_dt, e_dt in regimes:
        msk = make_v3_mask(feat, qual, **accepted_m_kw)
        res = run_v4_sim("V4 Final (Combined)", o_d, c_d, rf_daily, feat["vol20"], sector_map, msk, sc, s_dt, e_dt, **accepted_s_kw)
        als = eval_all_signals_v4(o_d, c_d, msk, s_dt, e_dt, scale_out=accepted_s_kw.get("scale_out", False))
        rows.append(summarize(res, als, rf_daily, r_lbl, "V4 Final (Combined)"))
        v4_results[r_lbl] = (res, als)

    full_df = pd.DataFrame(rows)
    full_df.to_csv(os.path.join(RESULTS_DIR, "v4_ablation.csv"), index=False)

    pd.set_option("display.max_columns", 25)
    pd.set_option("display.width", 230)
    disp = full_df.copy()
    for c in ["End $100k", "Profit $"]:
        disp[c] = disp[c].apply(lambda v: f"${v:,.0f}")
    for c in ["MaxDD", "Cash%", "Win%", "AvgRet", "MedRet", "AvgWin", "AvgLoss", "Worst", "AllSig Win%", "AllSig AvgRet"]:
        disp[c] = disp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["Sharpe", "PF", "AllSig PF"]:
        disp[c] = disp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print("\n=== FULL V4 STRUCTURAL ABLATION TABLE ===")
    print(disp.to_string(index=False))

    # Bootstrap 95% CIs on V4 Final
    print("\n=== V4 FINAL BOOTSTRAP 95% CONFIDENCE INTERVALS (2,000 RESAMPLES) ===")
    for r_lbl, (res, als) in v4_results.items():
        bp = bootstrap_trades(res["trades"])
        ba = bootstrap_trades(als)
        print(
            f"  {r_lbl:25s} | Port (n={bp['n']:3d}): Win95=[{bp['win_ci95'][0]*100:.1f}%, {bp['win_ci95'][1]*100:.1f}%], "
            f"Avg95=[{bp['mean_ci95'][0]*100:+.2f}%, {bp['mean_ci95'][1]*100:+.2f}%], PF95=[{bp['pf_ci95'][0]:.2f}, {bp['pf_ci95'][1]:.2f}], P(>0)={bp['prob_positive_exp']*100:.1f}%"
        )
        print(
            f"  {'':25s} | AllS (n={ba['n']:3d}): Win95=[{ba['win_ci95'][0]*100:.1f}%, {ba['win_ci95'][1]*100:.1f}%], "
            f"Avg95=[{ba['mean_ci95'][0]*100:+.2f}%, {ba['mean_ci95'][1]*100:+.2f}%], PF95=[{ba['pf_ci95'][0]:.2f}, {ba['pf_ci95'][1]:.2f}], P(>0)={ba['prob_positive_exp']*100:.1f}%"
        )

    # Yearly returns for V4 Final (127-universe 2016-2024 + 2024-2026 & 503-universe 2016-2026)
    print("\n=== V4 FINAL YEAR-BY-YEAR PORTFOLIO RETURNS ===")
    for r_lbl in ["R1: 2024-26 Fund (127)", "R2: 2016-24 OOS (127)", "R3: 2016-26 SP500 (503)"]:
        _, yr = compute_metrics(v4_results[r_lbl][0], rf_daily)
        yr_str = " | ".join(f"{y}:{v*100:+.1f}%" for y, v in yr.items())
        pos_yrs = int((yr > 0).sum())
        print(f"  {r_lbl:25s} ({pos_yrs}/{len(yr)} green yrs): {yr_str}")

    # Plateau Check on V4 Final (+/-20%)
    plat_rows = []
    for p_lbl, dd_min, rsi_l, mh, sp in [
        ("V4 Center", -0.15, 38.0, 63, 0.20),
        ("Stop -16%", -0.15, 38.0, 63, 0.16),
        ("Stop -24%", -0.15, 38.0, 63, 0.24),
        ("Hold 50d", -0.15, 38.0, 50, 0.20),
        ("Hold 75d", -0.15, 38.0, 75, 0.20),
        ("Pullback -12%", -0.12, 38.0, 63, 0.20),
        ("Pullback -18%", -0.18, 38.0, 63, 0.20),
        ("RSI 35", -0.15, 35.0, 63, 0.20),
        ("RSI 42", -0.15, 42.0, 63, 0.20),
    ]:
        s_kw = dict(accepted_s_kw)
        s_kw.update({"max_hold": mh, "stop_pct": sp})
        m1 = make_v3_mask(sf, q_fund, dd_min=dd_min, rsi_lvl=rsi_l, **accepted_m_kw)
        m2 = make_v3_mask(sf, q_oos, dd_min=dd_min, rsi_lvl=rsi_l, **accepted_m_kw)
        res1 = run_v4_sim(p_lbl, s_open, s_close, rf_daily, sf["vol20"], sector_map, m1, sc_fund, "2024-03-05", None, **s_kw)
        res2 = run_v4_sim(p_lbl, s_open, s_close, rf_daily, sf["vol20"], sector_map, m2, sc_oos, "2016-01-04", "2024-03-04", **s_kw)
        st1 = compute_trade_stats(res1["trades"])
        st2 = compute_trade_stats(res2["trades"])
        mt1, _ = compute_metrics(res1, rf_daily)
        mt2, _ = compute_metrics(res2, rf_daily)
        plat_rows.append({
            "Perturbation": p_lbl,
            "R1 Profit$": INIT_CAPITAL * mt1["Total Return"],
            "R1 Win%": st1["Win Rate"],
            "R1 AvgRet": st1["Avg Return/Trade"],
            "R1 PF": st1["Profit Factor"],
            "R2 Profit$": INIT_CAPITAL * mt2["Total Return"],
            "R2 Win%": st2["Win Rate"],
            "R2 AvgRet": st2["Avg Return/Trade"],
            "R2 PF": st2["Profit Factor"],
        })

    plat_df = pd.DataFrame(plat_rows)
    plat_df.to_csv(os.path.join(RESULTS_DIR, "v4_plateau.csv"), index=False)
    pdisp = plat_df.copy()
    for c in ["R1 Profit$", "R2 Profit$"]:
        pdisp[c] = pdisp[c].apply(lambda v: f"${v:,.0f}")
    for c in ["R1 Win%", "R1 AvgRet", "R2 Win%", "R2 AvgRet"]:
        pdisp[c] = pdisp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["R1 PF", "R2 PF"]:
        pdisp[c] = pdisp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print("\n=== V4 FINAL PARAMETER PLATEAU CHECK ===")
    print(pdisp.to_string(index=False))


if __name__ == "__main__":
    main()
