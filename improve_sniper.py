"""Anti-overfitting improvement study for Sniper A: failure diagnosis, cross-regime ablation, and plateau check."""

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
class SniperPos:
    ticker: str
    shares: float
    entry_date: pd.Timestamp
    entry_price: float
    peak_close: float
    stop_pct: float
    days_held: int = 0


def run_sniper_sim(
    name: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    rf_daily: pd.Series,
    spy_close: pd.Series,
    spy_sma200: pd.Series,
    spy_ema10: pd.Series,
    spy_ret5: pd.Series,
    sigma20_arr: np.ndarray,
    signal_mask: np.ndarray,
    score_arr: np.ndarray,
    start_date: str,
    end_date: Optional[str] = None,
    max_pos: int = 5,
    max_hold: int = 63,
    take_profit: float = 0.35,
    base_stop: float = 0.15,
    use_vol_stop: bool = False,
    vol_mult: float = 7.0,
    cooldown_after_stop: int = 0,
    market_stab_filter: bool = False,
    profit_lock: bool = False,
    spy_waiting_room: bool = False,
) -> dict:
    """Parameterized leak-free T+1 open swing simulator matching Sniper A baseline."""
    dates = close_df.index
    cols = close_df.columns
    col_map = {c: idx for idx, c in enumerate(cols)}
    start_idx = int(dates.searchsorted(pd.Timestamp(start_date)))
    end_idx = len(dates) if end_date is None else int(dates.searchsorted(pd.Timestamp(end_date), side="right"))

    open_arr = open_df.to_numpy(dtype=np.float64)
    close_arr = close_df.to_numpy(dtype=np.float64)
    mtm_close_arr = close_df.ffill().to_numpy(dtype=np.float64)
    rf_d_arr = rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)

    spy_c = spy_close.reindex(dates).to_numpy(dtype=np.float64)
    spy_ret_d = spy_close.reindex(dates).pct_change().fillna(0.0).to_numpy(dtype=np.float64)
    spy_s200 = spy_sma200.reindex(dates).to_numpy(dtype=np.float64)
    spy_e10 = spy_ema10.reindex(dates).to_numpy(dtype=np.float64)
    spy_r5 = spy_ret5.reindex(dates).to_numpy(dtype=np.float64)

    cash = 1.0
    in_spy_wait = False
    positions: Dict[str, SniperPos] = {}
    pending_exits: List[Tuple[str, str]] = []
    pending_entries: List[Tuple[str, float, float]] = []  # (ticker, frac, stop_pct)
    cooldown_until: Dict[str, int] = {}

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
        day_traded_notional = 0.0
        cash_before_trades = cash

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
            if cooldown_after_stop > 0 and reason.startswith("trailing_stop") and net_ret < 0:
                cooldown_until[ticker] = i + cooldown_after_stop
            del positions[ticker]

        # 2. Execute pending entries at open[i]
        for ticker, target_frac, stop_pct in pending_entries:
            if ticker in positions:
                continue
            c_idx = col_map[ticker]
            px = open_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                px = close_arr[i, c_idx]
            if not np.isfinite(px) or px <= 0:
                continue
            desired = target_frac * prev_equity
            max_buy = max(0.0, cash / (1.0 + ONE_WAY_COST))
            alloc = min(desired, max_buy)
            if alloc <= 1e-6:
                continue
            shares = alloc / px
            cash -= alloc * (1.0 + ONE_WAY_COST)
            day_traded_notional += alloc
            positions[ticker] = SniperPos(
                ticker=ticker,
                shares=shares,
                entry_date=dt,
                entry_price=px,
                peak_close=px,
                stop_pct=stop_pct,
                days_held=0,
            )

        pending_exits = []
        pending_entries = []

        # 3. Cash yield (SHY or SPY waiting room)
        if cash > 0.0:
            if spy_waiting_room:
                # Regime known strictly at close[i-1]
                want_spy = (i > 0) and np.isfinite(spy_s200[i - 1]) and (spy_c[i - 1] > spy_s200[i - 1])
                if want_spy != in_spy_wait:
                    # Switching waiting room between SHY and SPY incurs 7 bps on cash
                    cash *= (1.0 - ONE_WAY_COST)
                    day_traded_notional += cash
                    in_spy_wait = want_spy
                elif in_spy_wait:
                    # Moving cash in/out of SPY to fund stock entries/exits incurs 7 bps on delta
                    delta_cash = abs(cash - cash_before_trades)
                    if delta_cash > 1e-6:
                        cash -= delta_cash * ONE_WAY_COST
                        day_traded_notional += delta_cash
                if in_spy_wait:
                    cash *= (1.0 + spy_ret_d[i])
                else:
                    cash *= (1.0 + rf_d_arr[i])
            else:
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
        turnover_vals[out_idx] = day_traded_notional / prev_equity if prev_equity > 0 else 0.0
        prev_equity = equity

        # 5. Evaluate exits & entries at close[i] for i+1
        if i + 1 < end_idx:
            rem_pos: Dict[str, SniperPos] = {}
            for t, pos in positions.items():
                c_idx = col_map[t]
                px = close_arr[i, c_idx]
                reason = None
                if pos.days_held >= max_hold:
                    reason = f"max_hold_{max_hold}d"
                elif np.isfinite(px) and px > 0:
                    if px / pos.entry_price - 1.0 >= take_profit:
                        reason = f"take_profit_{int(take_profit*100)}pct"
                    else:
                        eff_stop = pos.stop_pct
                        if profit_lock and (pos.peak_close / pos.entry_price - 1.0 >= 0.20):
                            eff_stop = min(eff_stop, 0.10)
                        if px / pos.peak_close - 1.0 <= -eff_stop:
                            reason = "trailing_stop_lock" if (profit_lock and eff_stop < pos.stop_pct) else "trailing_stop"
                if reason is not None:
                    pending_exits.append((t, reason))
                else:
                    rem_pos[t] = pos

            slots = max_pos - len(rem_pos)
            allow_entry = True
            if market_stab_filter:
                allow_entry = bool(
                    (np.isfinite(spy_e10[i]) and spy_c[i] > spy_e10[i])
                    or (np.isfinite(spy_r5[i]) and spy_r5[i] > -0.02)
                )

            if slots > 0 and allow_entry:
                idxs = np.where(signal_mask[i])[0]
                if len(idxs) > 0:
                    cands = []
                    for j in idxs:
                        t = cols[j]
                        if t in rem_pos:
                            continue
                        if cooldown_after_stop > 0 and i < cooldown_until.get(t, -1):
                            continue
                        sc = score_arr[i, j]
                        if not np.isfinite(sc):
                            sc = 0.0
                        cands.append((sc, j, t))
                    cands.sort(key=lambda x: x[0], reverse=True)
                    for _, j, t in cands[:slots]:
                        if use_vol_stop and np.isfinite(sigma20_arr[i, j]):
                            sp = float(np.clip(vol_mult * sigma20_arr[i, j], 0.10, 0.22))
                        else:
                            sp = base_stop
                        pending_entries.append((t, wt, sp))

    eq_series = pd.Series(equity_vals, index=dates[start_idx:end_idx], name=name)
    return {
        "name": name,
        "equity": eq_series,
        "gross_exposure": pd.Series(gross_exp_vals, index=dates[start_idx:end_idx]),
        "turnover": pd.Series(turnover_vals, index=dates[start_idx:end_idx]),
        "trades": pd.DataFrame(trades),
    }


def prepare_universe_features(
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    meta_df: Optional[pd.DataFrame] = None,
) -> dict:
    daily_ret = close_df.pct_change(fill_method=None)
    sigma20 = daily_ret.rolling(20, min_periods=10).std().to_numpy(dtype=np.float64)
    high_252 = close_df.rolling(252, min_periods=150).max()
    dd252 = (close_df / high_252 - 1.0).to_numpy(dtype=np.float64)

    rsi14 = compute_rsi(close_df, 14)
    rsi14_arr = rsi14.to_numpy(dtype=np.float64)
    rsi14_prev = rsi14.shift(1).to_numpy(dtype=np.float64)
    rsi14_min15 = rsi14.rolling(15, min_periods=5).min().to_numpy(dtype=np.float64)
    ema10 = compute_ema(close_df, 10).to_numpy(dtype=np.float64)
    ret5 = (close_df / close_df.shift(5) - 1.0).to_numpy(dtype=np.float64)
    ret252 = close_df / close_df.shift(252) - 1.0
    vol252 = daily_ret.rolling(252, min_periods=180).std() * np.sqrt(252.0)
    prior_sharpe = (ret252 / vol252.clip(lower=0.05)).shift(21).to_numpy(dtype=np.float64)
    ret504 = (close_df / close_df.shift(504) - 1.0).to_numpy(dtype=np.float64)

    if meta_df is not None:
        elig = build_eligibility_mask(close_df, vol_df, meta_df).to_numpy(dtype=bool)
    else:
        med_dv20 = (close_df * vol_df).rolling(20, min_periods=10).median()
        elig = (close_df.notna() & (close_df > 5.0) & (med_dv20 > 10_000_000.0)).to_numpy(dtype=bool)

    return {
        "elig": elig,
        "close": close_df.to_numpy(dtype=np.float64),
        "sigma20": sigma20,
        "dd252": dd252,
        "rsi14": rsi14_arr,
        "rsi14_prev": rsi14_prev,
        "rsi14_min15": rsi14_min15,
        "ema10": ema10,
        "ret5": ret5,
        "prior_sharpe": prior_sharpe,
        "ret504": ret504,
    }


def make_signal_mask(
    feat: dict,
    quality_mask: np.ndarray,
    dd_min: float = -0.15,
    dd_max: float = -0.55,
    rsi_level: float = 38.0,
) -> np.ndarray:
    return (
        feat["elig"]
        & quality_mask
        & (feat["dd252"] <= dd_min)
        & (feat["dd252"] >= dd_max)
        & (feat["rsi14_min15"] < rsi_level)
        & (feat["rsi14"] > rsi_level)
        & (feat["rsi14"] > feat["rsi14_prev"])
        & (feat["close"] > feat["ema10"])
        & (feat["ret5"] > 0.0)
    )


def summarize_run(res: dict, rf_daily: pd.Series, regime: str, hyp: str) -> dict:
    m, _ = compute_metrics(res, rf_daily)
    ts = compute_trade_stats(res["trades"])
    end_val = INIT_CAPITAL * (1.0 + m["Total Return"])
    return {
        "Regime": regime,
        "Variant": hyp,
        "End $100k": end_val,
        "CAGR": m["CAGR"],
        "Sharpe": m["Sharpe"],
        "MaxDD": m["Max Drawdown"],
        "AvgCash": 1.0 - m["Avg Exposure"],
        "Trades": ts["Trades"],
        "WinRate": ts["Win Rate"],
        "AvgRet": ts["Avg Return/Trade"],
        "AvgWin": ts["Avg Win"],
        "AvgLoss": ts["Avg Loss"],
        "PF": ts["Profit Factor"],
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    rf_daily, _ = get_risk_free_series(benchmarks)
    spy_close = benchmarks["close"]["SPY"]
    qqq_close = benchmarks["close"]["QQQ"]
    spy_sma200 = spy_close.rolling(200, min_periods=200).mean()
    spy_ema10 = compute_ema(spy_close.to_frame("SPY"), 10)["SPY"]
    spy_ret5 = spy_close / spy_close.shift(5) - 1.0

    # Load 127-stock Sniper Universe + Fundamentals
    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))

    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)
    rev_g = pit["rev_growth_yoy"].to_numpy(dtype=np.float64)
    op_m = pit["op_margin"].to_numpy(dtype=np.float64)
    fcf_m = pit["fcf_margin"].to_numpy(dtype=np.float64)
    ni_pos = pit["net_income_pos"].to_numpy(dtype=bool)

    s_feat = prepare_universe_features(s_close, s_vol, meta_df=None)
    fund_quality = (
        (np.nan_to_num(rev_g, nan=-9.0) >= 0.10)
        & ((np.nan_to_num(op_m, nan=-9.0) >= 0.15) | (np.nan_to_num(fcf_m, nan=-9.0) >= 0.10))
        & ni_pos
    )
    fund_score = np.nan_to_num(rev_g, nan=0.0) + np.nan_to_num(op_m, nan=0.0)
    proxy_quality_127 = (
        (np.nan_to_num(s_feat["ret504"], nan=-9.0) > 0.25)
        & (np.nan_to_num(s_feat["prior_sharpe"], nan=-9.0) > 0.50)
    )
    proxy_score_127 = np.nan_to_num(s_feat["prior_sharpe"], nan=0.0)

    # Load 503-stock S&P 500 Universe
    sp_open = pd.read_pickle(os.path.join(DATA_DIR, "open.pkl"))
    sp_close = pd.read_pickle(os.path.join(DATA_DIR, "close.pkl"))
    sp_vol = pd.read_pickle(os.path.join(DATA_DIR, "volume.pkl"))
    sp_meta = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))
    sp_feat = prepare_universe_features(sp_close, sp_vol, meta_df=sp_meta)
    proxy_quality_503 = (
        (np.nan_to_num(sp_feat["ret504"], nan=-9.0) > 0.25)
        & (np.nan_to_num(sp_feat["prior_sharpe"], nan=-9.0) > 0.50)
    )
    proxy_score_503 = np.nan_to_num(sp_feat["prior_sharpe"], nan=0.0)

    # ------------------------------------------------------------------
    # STEP 1: Verify Baseline Sniper A & Failure-Mode Diagnosis
    # ------------------------------------------------------------------
    sig_r1 = make_signal_mask(s_feat, fund_quality)
    sig_r2 = make_signal_mask(s_feat, proxy_quality_127)
    sig_r3 = make_signal_mask(sp_feat, proxy_quality_503)

    base_r1 = run_sniper_sim(
        "Baseline", s_open, s_close, rf_daily, spy_close, spy_sma200, spy_ema10, spy_ret5,
        s_feat["sigma20"], sig_r1, fund_score, start_date="2024-03-05"
    )
    base_m1 = summarize_run(base_r1, rf_daily, "R1: 2024-26 Fund (127)", "Baseline")
    print(f"Baseline Sniper A Verification: End=${base_m1['End $100k']:,.0f}, Trades={base_m1['Trades']}, WinRate={base_m1['WinRate']*100:.2f}%, PF={base_m1['PF']:.2f}")

    # Failure-Mode Diagnosis on Baseline R1 trades
    tr = base_r1["trades"].copy()
    print("\n=== FAILURE-MODE DIAGNOSIS: BASELINE SNIPER A (2024-2026, 80 TRADES) ===")
    print("\nBy Exit Reason:")
    for reason, grp in tr.groupby("exit_reason"):
        print(f"  {reason:20s}: n={len(grp):2d} | win%={(grp['net_return']>0).mean()*100:5.1f}% | avg={grp['net_return'].mean()*100:+6.2f}% | avg_hold={grp['hold_days'].mean():4.1f}d")

    fast = tr[tr["hold_days"] <= 10]
    slow = tr[tr["hold_days"] > 10]
    print(f"\nFast Exits (<=10d): n={len(fast)} | win%={(fast['net_return']>0).mean()*100:.1f}% | avg={fast['net_return'].mean()*100:+.2f}% | total_loss_sum={fast[fast['net_return']<0]['net_return'].sum()*100:+.1f}%")
    print(f"Normal Holds (>10d): n={len(slow)} | win%={(slow['net_return']>0).mean()*100:.1f}% | avg={slow['net_return'].mean()*100:+.2f}%")

    # Volatility tercile & SPY regime at entry
    col_map_s = {c: idx for idx, c in enumerate(s_close.columns)}
    date_map_s = {d: idx for idx, d in enumerate(s_close.index)}
    entry_vols = []
    entry_spy_ok = []
    for _, row in tr.iterrows():
        di = max(0, date_map_s[pd.Timestamp(row["entry_date"])] - 1)  # signal day
        ci = col_map_s[row["ticker"]]
        entry_vols.append(s_feat["sigma20"][di, ci])
        dt_sig = s_close.index[di]
        entry_spy_ok.append(bool(spy_close.loc[dt_sig] > spy_ema10.loc[dt_sig]))
    tr["entry_vol"] = entry_vols
    tr["spy_above_ema10"] = entry_spy_ok
    tr["vol_bucket"] = pd.qcut(tr["entry_vol"], 3, labels=["LowVol", "MidVol", "HighVol"])
    print("\nBy Entry Volatility Tercile:")
    for vb, grp in tr.groupby("vol_bucket", observed=False):
        print(f"  {str(vb):8s}: n={len(grp):2d} | win%={(grp['net_return']>0).mean()*100:5.1f}% | avg={grp['net_return'].mean()*100:+6.2f}% | stopped={(grp['exit_reason']=='trailing_stop').mean()*100:4.1f}%")
    print("\nBy SPY > EMA(10) at Signal Day:")
    for flag, grp in tr.groupby("spy_above_ema10"):
        print(f"  SPY>EMA10={str(flag):5s}: n={len(grp):2d} | win%={(grp['net_return']>0).mean()*100:5.1f}% | avg={grp['net_return'].mean()*100:+6.2f}%")

    # ------------------------------------------------------------------
    # STEP 2: Cross-Regime Single-Change Ablation (5 Hypotheses x 3 Regimes)
    # ------------------------------------------------------------------
    hypotheses = [
        ("Baseline", {}),
        ("H1: Vol-Scaled Stop", {"use_vol_stop": True, "vol_mult": 7.0}),
        ("H2: 15d Post-Stop Cooldown", {"cooldown_after_stop": 15}),
        ("H3: Market Stab Filter", {"market_stab_filter": True}),
        ("H4: Profit-Lock Trail (+20%->10%)", {"profit_lock": True}),
        ("H5: SPY Waiting Room", {"spy_waiting_room": True}),
    ]

    regimes = [
        ("R1: 2024-26 Fund (127)", s_open, s_close, s_feat["sigma20"], sig_r1, fund_score, "2024-03-05", None),
        ("R2: 2016-24 OOS (127)", s_open, s_close, s_feat["sigma20"], sig_r2, proxy_score_127, "2016-01-04", "2024-03-04"),
        ("R3: 2016-26 SP500 (503)", sp_open, sp_close, sp_feat["sigma20"], sig_r3, proxy_score_503, "2016-01-04", None),
    ]

    ablation_rows = []
    for r_name, o_df, c_df, sig20, s_msk, sc_arr, s_dt, e_dt in regimes:
        for h_name, kw in hypotheses:
            res = run_sniper_sim(
                h_name, o_df, c_df, rf_daily, spy_close, spy_sma200, spy_ema10, spy_ret5,
                sig20, s_msk, sc_arr, start_date=s_dt, end_date=e_dt, **kw
            )
            ablation_rows.append(summarize_run(res, rf_daily, r_name, h_name))

    abl_df = pd.DataFrame(ablation_rows)

    # Programmatic Anti-Overfitting Gate Evaluation
    print("\n=== CROSS-REGIME ABLATION GATE DECISIONS ===")
    accepted_trade_kwargs: Dict[str, object] = {}
    accepted_list = []
    h5_accepted = False

    for h_name, kw in hypotheses[1:]:
        r1_b = abl_df[(abl_df["Regime"] == "R1: 2024-26 Fund (127)") & (abl_df["Variant"] == "Baseline")].iloc[0]
        r2_b = abl_df[(abl_df["Regime"] == "R2: 2016-24 OOS (127)") & (abl_df["Variant"] == "Baseline")].iloc[0]
        r3_b = abl_df[(abl_df["Regime"] == "R3: 2016-26 SP500 (503)") & (abl_df["Variant"] == "Baseline")].iloc[0]

        r1_h = abl_df[(abl_df["Regime"] == "R1: 2024-26 Fund (127)") & (abl_df["Variant"] == h_name)].iloc[0]
        r2_h = abl_df[(abl_df["Regime"] == "R2: 2016-24 OOS (127)") & (abl_df["Variant"] == h_name)].iloc[0]
        r3_h = abl_df[(abl_df["Regime"] == "R3: 2016-26 SP500 (503)") & (abl_df["Variant"] == h_name)].iloc[0]

        def improves(h_row, b_row) -> bool:
            # Improves Sharpe OR PF without hurting the other materially (>0.03 Sharpe or >0.05 PF)
            better_sharpe = h_row["Sharpe"] > b_row["Sharpe"] + 0.005
            better_pf = h_row["PF"] > b_row["PF"] + 0.01
            better_dd = (h_row["MaxDD"] > b_row["MaxDD"] + 0.02) and (h_row["Sharpe"] >= b_row["Sharpe"] - 0.02)
            no_catastrophe = (h_row["Sharpe"] >= b_row["Sharpe"] - 0.03) and (h_row["PF"] >= b_row["PF"] - 0.05)
            return (better_sharpe or better_pf or better_dd) and no_catastrophe

        ok_r1 = improves(r1_h, r1_b)
        ok_r2 = improves(r2_h, r2_b)
        ok_r3 = improves(r3_h, r3_b)
        no_break_r2 = r2_h["Sharpe"] >= r2_b["Sharpe"] - 0.04
        no_break_r3 = r3_h["Sharpe"] >= r3_b["Sharpe"] - 0.04

        passed = ok_r1 and (ok_r2 or ok_r3) and no_break_r2 and no_break_r3
        status = "ACCEPTED" if passed else "REJECTED"
        print(
            f"  {h_name:34s} -> {status:8s} | "
            f"R1 dSharpe={r1_h['Sharpe']-r1_b['Sharpe']:+.2f}, dPF={r1_h['PF']-r1_b['PF']:+.2f} | "
            f"R2 dSharpe={r2_h['Sharpe']-r2_b['Sharpe']:+.2f}, dPF={r2_h['PF']-r2_b['PF']:+.2f} | "
            f"R3 dSharpe={r3_h['Sharpe']-r3_b['Sharpe']:+.2f}, dPF={r3_h['PF']-r3_b['PF']:+.2f}"
        )
        if passed:
            accepted_list.append(h_name)
            if h_name.startswith("H5:"):
                h5_accepted = True
            else:
                accepted_trade_kwargs.update(kw)

    # ------------------------------------------------------------------
    # STEP 3: Evaluate Combined Sniper A+ (Cash) and Sniper A+ (SPY Wait)
    # ------------------------------------------------------------------
    combined_variants = [("Sniper A+ (Cash)", accepted_trade_kwargs)]
    if h5_accepted:
        kw_spy = dict(accepted_trade_kwargs)
        kw_spy["spy_waiting_room"] = True
        combined_variants.append(("Sniper A+ (SPY Wait)", kw_spy))

    for r_name, o_df, c_df, sig20, s_msk, sc_arr, s_dt, e_dt in regimes:
        for v_name, kw in combined_variants:
            res = run_sniper_sim(
                v_name, o_df, c_df, rf_daily, spy_close, spy_sma200, spy_ema10, spy_ret5,
                sig20, s_msk, sc_arr, start_date=s_dt, end_date=e_dt, **kw
            )
            ablation_rows.append(summarize_run(res, rf_daily, r_name, v_name))

        # Add SPY and QQQ benchmarks for each regime
        for b_lbl, b_ser in [("SPY (Benchmark)", spy_close), ("QQQ (Benchmark)", qqq_close)]:
            sub = b_ser.loc[s_dt:e_dt].dropna() if e_dt else b_ser.loc[s_dt:].dropna()
            eq = (sub / sub.iloc[0]).rename(b_lbl)
            bres = {"name": b_lbl, "equity": eq, "gross_exposure": pd.Series(1.0, index=eq.index), "turnover": pd.Series(0.0, index=eq.index), "trades": pd.DataFrame()}
            ablation_rows.append(summarize_run(bres, rf_daily, r_name, b_lbl))

    full_abl_df = pd.DataFrame(ablation_rows)
    full_abl_df.to_csv(os.path.join(RESULTS_DIR, "ablation_summary.csv"), index=False)

    # Print formatted ablation table
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    disp = full_abl_df.copy()
    disp["End $100k"] = disp["End $100k"].apply(lambda v: f"${v:,.0f}")
    for c in ["CAGR", "MaxDD", "AvgCash", "WinRate", "AvgRet", "AvgWin", "AvgLoss"]:
        disp[c] = disp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["Sharpe", "PF"]:
        disp[c] = disp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print("\n=== FULL CROSS-REGIME ABLATION & SNIPER A+ COMPARISON ===")
    print(disp.to_string(index=False))

    # ------------------------------------------------------------------
    # STEP 4: Parameter Plateau Robustness Check (+/-20% 1-at-a-time)
    # ------------------------------------------------------------------
    plateau_rows = []
    perturbations = [
        ("Center (Sniper A+ Cash)", -0.15, 38.0, 63, 0.35, 0.15, 7.0),
        ("Pullback Min -12%", -0.12, 38.0, 63, 0.35, 0.15, 7.0),
        ("Pullback Min -18%", -0.18, 38.0, 63, 0.35, 0.15, 7.0),
        ("RSI Level 35", -0.15, 35.0, 63, 0.35, 0.15, 7.0),
        ("RSI Level 42", -0.15, 42.0, 63, 0.35, 0.15, 7.0),
        ("Max Hold 50d", -0.15, 38.0, 50, 0.35, 0.15, 7.0),
        ("Max Hold 75d", -0.15, 38.0, 75, 0.35, 0.15, 7.0),
        ("Take Profit 30%", -0.15, 38.0, 63, 0.30, 0.15, 7.0),
        ("Take Profit 40%", -0.15, 38.0, 63, 0.40, 0.15, 7.0),
    ]
    if accepted_trade_kwargs.get("use_vol_stop"):
        perturbations.extend([
            ("Vol Stop 6.0x", -0.15, 38.0, 63, 0.35, 0.15, 6.0),
            ("Vol Stop 8.0x", -0.15, 38.0, 63, 0.35, 0.15, 8.0),
        ])
    else:
        perturbations.extend([
            ("Flat Stop -12%", -0.15, 38.0, 63, 0.35, 0.12, 7.0),
            ("Flat Stop -18%", -0.15, 38.0, 63, 0.35, 0.18, 7.0),
        ])

    for p_label, dd_min, rsi_lvl, mh, tp, bst, vmult in perturbations:
        kw = dict(accepted_trade_kwargs)
        kw.update({"max_hold": mh, "take_profit": tp, "base_stop": bst})
        if kw.get("use_vol_stop"):
            kw["vol_mult"] = vmult

        # R1 (2024-26 Fund)
        msk1 = make_signal_mask(s_feat, fund_quality, dd_min=dd_min, rsi_level=rsi_lvl)
        r1 = run_sniper_sim(
            p_label, s_open, s_close, rf_daily, spy_close, spy_sma200, spy_ema10, spy_ret5,
            s_feat["sigma20"], msk1, fund_score, start_date="2024-03-05", **kw
        )
        m1 = summarize_run(r1, rf_daily, "R1 (2024-26)", p_label)

        # R2 (2016-24 OOS)
        msk2 = make_signal_mask(s_feat, proxy_quality_127, dd_min=dd_min, rsi_level=rsi_lvl)
        r2 = run_sniper_sim(
            p_label, s_open, s_close, rf_daily, spy_close, spy_sma200, spy_ema10, spy_ret5,
            s_feat["sigma20"], msk2, proxy_score_127, start_date="2016-01-04", end_date="2024-03-04", **kw
        )
        m2 = summarize_run(r2, rf_daily, "R2 (2016-24 OOS)", p_label)

        plateau_rows.append({
            "Perturbation": p_label,
            "R1 CAGR": m1["CAGR"],
            "R1 Sharpe": m1["Sharpe"],
            "R1 Win%": m1["WinRate"],
            "R1 AvgRet": m1["AvgRet"],
            "R1 PF": m1["PF"],
            "R2 CAGR": m2["CAGR"],
            "R2 Sharpe": m2["Sharpe"],
            "R2 Win%": m2["WinRate"],
            "R2 AvgRet": m2["AvgRet"],
            "R2 PF": m2["PF"],
        })

    plat_df = pd.DataFrame(plateau_rows)
    plat_df.to_csv(os.path.join(RESULTS_DIR, "plateau_check.csv"), index=False)

    p_disp = plat_df.copy()
    for c in ["R1 CAGR", "R1 Win%", "R1 AvgRet", "R2 CAGR", "R2 Win%", "R2 AvgRet"]:
        p_disp[c] = p_disp[c].apply(lambda v: f"{v*100:.2f}%" if pd.notna(v) else "-")
    for c in ["R1 Sharpe", "R1 PF", "R2 Sharpe", "R2 PF"]:
        p_disp[c] = p_disp[c].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
    print("\n=== PARAMETER PLATEAU ROBUSTNESS CHECK (+/-20% 1-AT-A-TIME) ===")
    print(p_disp.to_string(index=False))


if __name__ == "__main__":
    main()
