r"""
Fetch multi-year institutional quality & momentum metrics from free Yahoo Finance
for Screener candidates and cache daily to data/history_metrics.parquet:
  - ROIC & 4Y ROIC trend (NOPAT / Invested Capital from 4Y income_stmt + balance_sheet)
  - 4Y Share Count CAGR (buybacks < 0 vs dilution > 0 from balance_sheet / income_stmt)
  - 30-day Analyst EPS Revisions (up vs down for current & next FY from eps_revisions)
  - 4-Quarter EPS Beat Streak (from earnings_history)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import random
import sys
import time
import numpy as np
import pandas as pd
from data_store import HISTORY_METRICS_PATH, read_table, write_table
import yfinance as yf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
HIST_METRICS_PATH = HISTORY_METRICS_PATH


def _pick_row(df: pd.DataFrame, candidates: tuple[str, ...]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    idx_map = {str(k).strip().lower(): k for k in df.index}
    for name in candidates:
        hit = idx_map.get(name.lower())
        if hit is not None:
            s = pd.to_numeric(df.loc[hit], errors="coerce").dropna()
            if not s.empty:
                return s
    return None


def _safe_float(v) -> float:
    try:
        if v is None:
            return np.nan
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except Exception:
        return np.nan


REQUIRED_COLS = (
    "roic", "roic_4y_med", "roic_trend", "share_cagr_3y",
    "eps_rev_up_30d", "eps_rev_down_30d", "eps_beat_4q", "eps_beat_n",
    "eps_rev_pct_30d_y0", "eps_rev_pct_90d_y0", "eps_rev_pct_30d_y1", "eps_rev_pct_90d_y1",
    "fwd_rev_g_y0", "fwd_rev_g_y1", "fwd_eps_g_y0", "fwd_eps_g_y1", "fwd_margin_delta_y1",
)
# What analysts change on any day. Everything else in a row only changes when the company reports.
ESTIMATE_COLS = REQUIRED_COLS[REQUIRED_COLS.index("eps_rev_up_30d"):]


SH_NEW_COLS = ("sh_qoq", "sh_yoy", "sh_fytd", "sh_fytd_q", "sh_last_fy", "sh_last_fy_label", "sh_asof")

# Last-12-months numbers for the business bars. Display only, so not in REQUIRED_COLS.
TTM_COLS = ("ttm_end", "ttm_rev", "ttm_ni", "ttm_fcf")


def _clean_shares(s: pd.Series | None) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[s > 0]
    s.index = pd.to_datetime(s.index)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _share_ratio(new: float, old: float) -> float:
    """Change as a fraction. A ratio outside 0.6-1.7 is most likely an unadjusted split, so it is dropped."""
    if not (np.isfinite(new) and np.isfinite(old)) or old <= 0:
        return np.nan
    r = new / old
    return float(r - 1.0) if 0.6 <= r <= 1.7 else np.nan


def share_change_metrics(q_shares: pd.Series | None, a_shares: pd.Series | None) -> dict:
    """Fresh share-count (dilution) numbers from the quarterly and annual balance sheets.

    Both inputs are date-indexed Series of shares outstanding. Results are fractions (0.05 = +5%), NaN when
    they can not be worked out. Keys: sh_qoq (latest vs previous quarter), sh_yoy (latest vs 4 quarters back,
    only if that quarter ended 330-400 days earlier), sh_fytd + sh_fytd_q (latest vs the last fiscal year-end and
    the quarters since; missing when the latest quarter IS the year-end), sh_last_fy + sh_last_fy_label (last two
    annual points, "FY2025"), sh_asof (latest quarter-end date).
    """
    nan = np.nan
    out = {"sh_qoq": nan, "sh_yoy": nan, "sh_fytd": nan, "sh_fytd_q": nan,
           "sh_last_fy": nan, "sh_last_fy_label": nan, "sh_asof": nan}
    q, a = _clean_shares(q_shares), _clean_shares(a_shares)
    if len(q) >= 1:
        latest_dt = q.index[-1]
        out["sh_asof"] = latest_dt.strftime("%Y-%m-%d")
        if len(q) >= 2:
            out["sh_qoq"] = _share_ratio(float(q.iloc[-1]), float(q.iloc[-2]))
        if len(q) >= 5:
            gap = (latest_dt - q.index[-5]).days
            if 330 <= gap <= 400:
                out["sh_yoy"] = _share_ratio(float(q.iloc[-1]), float(q.iloc[-5]))
        if len(a) >= 1:
            fye = a.index[-1]
            if fye < latest_dt and (latest_dt - fye).days <= 400:
                base = float(q.loc[fye]) if fye in q.index else float(a.iloc[-1])
                out["sh_fytd"] = _share_ratio(float(q.iloc[-1]), base)
                out["sh_fytd_q"] = float(int((q.index > fye).sum()))
    if len(a) >= 2:
        out["sh_last_fy"] = _share_ratio(float(a.iloc[-1]), float(a.iloc[-2]))
        if np.isfinite(out["sh_last_fy"]):
            out["sh_last_fy_label"] = f"FY{a.index[-1].year}"
    return out


def ttm_metrics(inc, ttm_inc, ttm_cf, q_inc, q_cf) -> dict:
    """Yahoo's own last-12-months revenue, profit and free cash flow, in the reporting currency.

    Row names come from the annual table, as for the yearly bars. A number that differs from the
    sum of the last four quarters by over 5% (split-ups, restatements) is left empty on its own.
    """
    out = dict.fromkeys(TTM_COLS, np.nan)
    if inc is None or ttm_inc is None or inc.empty or ttm_inc.empty:
        return out
    end = max(ttm_inc.columns)
    rows = (("ttm_rev", ("Total Revenue", "Operating Revenue", "Revenue"), ttm_inc, q_inc),
            ("ttm_ni", ("Net Income", "Net Income Common Stockholders"), ttm_inc, q_inc),
            ("ttm_fcf", ("Free Cash Flow",), ttm_cf, q_cf))
    for key, names, tbl, q in rows:
        name = names[0] if key == "ttm_fcf" else next((n for n in names if n in inc.index), None)
        if tbl is None or tbl.empty or name not in tbl.index or max(tbl.columns) != end:
            continue
        v = _safe_float(tbl.at[name, end])
        if q is not None and not q.empty and name in q.index:
            cols = sorted(q.columns, reverse=True)[:4]
            vals = [_safe_float(q.at[name, c]) for c in cols]
            if len(cols) == 4 and cols[0] == end and 250 <= (cols[0] - cols[-1]).days <= 290 and all(np.isfinite(vals)):
                if abs(v - sum(vals)) > 0.05 * max(abs(v), abs(sum(vals))):
                    continue
        out[key] = v
    if any(np.isfinite(out[k]) for k in TTM_COLS[1:]):
        out["ttm_end"] = pd.Timestamp(end).strftime("%Y-%m-%d")
    return out


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    if df is None or df.empty:
        return None
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        hit = col_map.get(name.lower())
        if hit is not None:
            return hit
    return None


def fetch_one_history(ticker: str, reported: bool = True) -> dict:
    """`reported=False` asks for analyst numbers only (ESTIMATE_COLS); the rest of the row is left empty."""
    out = {
        "ticker": ticker,
        "roic": np.nan,
        "roic_4y_med": np.nan,
        "roic_trend": np.nan,
        "share_cagr_3y": np.nan,
        "eps_rev_up_30d": np.nan,
        "eps_rev_down_30d": np.nan,
        "eps_beat_4q": np.nan,
        "eps_beat_n": np.nan,
        "eps_rev_pct_30d_y0": np.nan,
        "eps_rev_pct_90d_y0": np.nan,
        "eps_rev_pct_30d_y1": np.nan,
        "eps_rev_pct_90d_y1": np.nan,
        "fwd_rev_g_y0": np.nan,
        "fwd_rev_g_y1": np.nan,
        "fwd_eps_g_y0": np.nan,
        "fwd_eps_g_y1": np.nan,
        "fwd_margin_delta_y1": np.nan,
        **{c: np.nan for c in SH_NEW_COLS},
        **{c: np.nan for c in TTM_COLS},
    }
    try:
        tk = yf.Ticker(ticker)

        if reported:
            # 1. Multi-year ROIC & Share Count CAGR from 4Y annual statements
            inc = tk.income_stmt
            bs = tk.balance_sheet
            if inc is not None and not inc.empty and bs is not None and not bs.empty:
                ebit_s = _pick_row(inc, ("EBIT", "Operating Income", "Total Operating Income As Reported"))
                tax_s = _pick_row(inc, ("Tax Provision",))
                pretax_s = _pick_row(inc, ("Pretax Income",))
                debt_s = _pick_row(bs, ("Total Debt", "Long Term Debt And Capital Lease Obligation", "Long Term Debt"))
                eq_s = _pick_row(bs, ("Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"))
                cash_s = _pick_row(bs, ("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"))

                if ebit_s is not None and eq_s is not None:
                    # Align common fiscal year-end columns chronologically (oldest -> newest)
                    common_cols = sorted(set(ebit_s.index) & set(eq_s.index))
                    roics = []
                    for col in common_cols:
                        ebit = _safe_float(ebit_s.get(col))
                        eq = _safe_float(eq_s.get(col))
                        debt = _safe_float(debt_s.get(col)) if (debt_s is not None and col in debt_s.index) else 0.0
                        cash = _safe_float(cash_s.get(col)) if (cash_s is not None and col in cash_s.index) else 0.0
                        if not np.isfinite(debt):
                            debt = 0.0
                        if not np.isfinite(cash):
                            cash = 0.0

                        # Effective tax rate clamped safely to [0%, 35%] (default 21% if unavailable)
                        tax_rate = 0.21
                        if tax_s is not None and pretax_s is not None and col in tax_s.index and col in pretax_s.index:
                            tx, pt = _safe_float(tax_s.get(col)), _safe_float(pretax_s.get(col))
                            if np.isfinite(tx) and np.isfinite(pt) and pt > 0:
                                tax_rate = float(np.clip(tx / pt, 0.0, 0.35))

                        # Invested Capital = Total Debt + max(Stockholders Equity, 0) - Excess Cash
                        # Flooring negative equity prevents buyback-induced ROIC blowups (e.g. MCK/SBUX)
                        eq_eff = max(eq, 0.0) if np.isfinite(eq) else np.nan
                        total_cap = eq_eff + debt
                        ic_raw = total_cap - cash
                        if not np.isfinite(ebit) or not np.isfinite(total_cap) or total_cap <= 0:
                            continue
                        ic = max(ic_raw, 0.35 * total_cap) if ic_raw > 0 else (0.35 * total_cap)
                        if ic > 0:
                            r = float(np.clip((ebit * (1.0 - tax_rate)) / ic, -0.50, 1.25))
                            roics.append(r)

                    if roics:
                        out["roic"] = roics[-1]
                        out["roic_4y_med"] = float(np.median(roics))
                        if len(roics) >= 2:
                            out["roic_trend"] = float(roics[-1] - roics[0])

                # 2. Multi-year Share Count CAGR (buybacks < 0 vs dilution > 0)
                sh_s = _pick_row(inc, ("Diluted Average Shares", "Basic Average Shares"))
                if sh_s is None or len(sh_s) < 2:
                    sh_s = _pick_row(bs, ("Ordinary Shares Number", "Share Issued"))
                if sh_s is not None and len(sh_s) >= 2:
                    sh_s = sh_s.sort_index()
                    sh_s = sh_s[sh_s > 0]
                    if len(sh_s) >= 2:
                        dt_span_yrs = max(1.0, (pd.Timestamp(sh_s.index[-1]) - pd.Timestamp(sh_s.index[0])).days / 365.25)
                        ratio = float(sh_s.iloc[-1] / sh_s.iloc[0])
                        if np.isfinite(ratio) and ratio > 0.25 and ratio < 4.0:
                            out["share_cagr_3y"] = float(np.clip(ratio ** (1.0 / dt_span_yrs) - 1.0, -0.25, 0.35))

            # 2b. Fresh share counts from the last 5 quarterly balance sheets (display + warning only)
            try:
                q_sh = _pick_row(tk.quarterly_balance_sheet, ("Ordinary Shares Number", "Share Issued"))
                a_sh = _pick_row(bs, ("Ordinary Shares Number", "Share Issued"))
                out.update(share_change_metrics(q_sh, a_sh))
            except Exception:
                pass

            # 2c. Last-12-months revenue, profit and free cash flow (display only)
            try:
                out.update(ttm_metrics(inc, tk.ttm_income_stmt, tk.ttm_cashflow,
                                       tk.quarterly_income_stmt, tk.quarterly_cashflow))
            except Exception:
                pass

        # 3. 30-day Analyst EPS Revisions (current FY 0y + next FY +1y)
        try:
            rev = tk.eps_revisions
            if rev is not None and not rev.empty:
                sub = rev.loc[[k for k in ("0y", "+1y") if k in rev.index]] if any(k in rev.index for k in ("0y", "+1y")) else rev
                up_col = next((c for c in sub.columns if "up" in str(c).lower() and "30" in str(c).lower()), None)
                dn_col = next((c for c in sub.columns if "down" in str(c).lower() and "30" in str(c).lower()), None)
                if up_col and dn_col:
                    up_v = pd.to_numeric(sub[up_col], errors="coerce").fillna(0).sum()
                    dn_v = pd.to_numeric(sub[dn_col], errors="coerce").fillna(0).sum()
                    out["eps_rev_up_30d"] = float(up_v)
                    out["eps_rev_down_30d"] = float(dn_v)
        except Exception:
            pass

        # 4. 4-Quarter EPS Beat Streak
        try:
            eh = tk.earnings_history
            if eh is not None and not eh.empty:
                act_c = next((c for c in eh.columns if "actual" in str(c).lower()), None)
                est_c = next((c for c in eh.columns if "estimate" in str(c).lower()), None)
                if act_c and est_c:
                    sub_e = eh[[act_c, est_c]].apply(pd.to_numeric, errors="coerce").dropna().tail(4)
                    if len(sub_e) >= 2:
                        beats = int((sub_e[act_c] >= sub_e[est_c]).sum())
                        out["eps_beat_4q"] = float(beats)
                        out["eps_beat_n"] = float(len(sub_e))
        except Exception:
            pass

        # 5. EPS Trend Magnitude (tk.eps_trend: 0y & +1y, current vs 30d & 90d ago)
        try:
            et = tk.eps_trend
            if et is not None and not et.empty:
                c_cur = _find_col(et, ("current",))
                c_30 = _find_col(et, ("30daysAgo", "30daysago"))
                c_90 = _find_col(et, ("90daysAgo", "90daysago"))
                if c_cur:
                    for period_k, suf in (("0y", "y0"), ("+1y", "y1")):
                        if period_k not in et.index:
                            continue
                        cur_v = _safe_float(et.at[period_k, c_cur])
                        if not np.isfinite(cur_v):
                            continue
                        if c_30:
                            b30 = _safe_float(et.at[period_k, c_30])
                            if np.isfinite(b30) and abs(b30) >= 0.05:
                                out[f"eps_rev_pct_30d_{suf}"] = float(np.clip((cur_v - b30) / abs(b30), -0.50, 0.50))
                        if c_90:
                            b90 = _safe_float(et.at[period_k, c_90])
                            if np.isfinite(b90) and abs(b90) >= 0.05:
                                out[f"eps_rev_pct_90d_{suf}"] = float(np.clip((cur_v - b90) / abs(b90), -0.60, 0.60))
        except Exception:
            pass

        # 6. Consensus Forward Revenue & EPS Growth (0y & +1y)
        try:
            re_df = tk.revenue_estimate
            if re_df is not None and not re_df.empty:
                g_col = _find_col(re_df, ("growth",))
                if g_col:
                    for period_k, out_k in (("0y", "fwd_rev_g_y0"), ("+1y", "fwd_rev_g_y1")):
                        if period_k in re_df.index:
                            gv = _safe_float(re_df.at[period_k, g_col])
                            if np.isfinite(gv):
                                out[out_k] = float(np.clip(gv, -0.50, 1.50))
        except Exception:
            pass

        try:
            ee_df = tk.earnings_estimate
            if ee_df is not None and not ee_df.empty:
                g_col = _find_col(ee_df, ("growth",))
                if g_col:
                    for period_k, out_k in (("0y", "fwd_eps_g_y0"), ("+1y", "fwd_eps_g_y1")):
                        if period_k in ee_df.index:
                            gv = _safe_float(ee_df.at[period_k, g_col])
                            if np.isfinite(gv):
                                out[out_k] = float(np.clip(gv, -0.60, 1.50))
        except Exception:
            pass

        if np.isfinite(out["fwd_eps_g_y1"]) and np.isfinite(out["fwd_rev_g_y1"]):
            out["fwd_margin_delta_y1"] = float(out["fwd_eps_g_y1"] - out["fwd_rev_g_y1"])

    except Exception:
        pass
    return out


def load_or_fetch_history_metrics(
    tickers: list[str],
    force: bool = False,
    max_workers: int = 10,
    allow_network: bool = True,
) -> pd.DataFrame:
    today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
    cached = pd.DataFrame()
    if os.path.exists(HIST_METRICS_PATH):
        try:
            cached = read_table(HIST_METRICS_PATH)
        except Exception:
            cached = pd.DataFrame()

    has_schema = (not cached.empty) and all(c in cached.columns for c in REQUIRED_COLS)
    if not force and has_schema and os.path.exists(HIST_METRICS_PATH):
        age_hours = (time.time() - os.path.getmtime(HIST_METRICS_PATH)) / 3600.0
        if age_hours < 20.0 or not allow_network:
            fresh = cached.copy()
            have = set(fresh["ticker"])
            missing = [t for t in tickers if t not in have] if allow_network else []
        else:
            fresh = pd.DataFrame()
            missing = list(tickers)
    else:
        fresh = cached.copy() if (not force and not allow_network and not cached.empty) else pd.DataFrame()
        missing = list(tickers) if allow_network else []

    if not missing:
        return fresh.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if not fresh.empty else pd.DataFrame()

    # Fail-fast DNS check before launching thread pool across 341 tickers
    import socket
    try:
        socket.getaddrinfo("query1.finance.yahoo.com", 443)
    except OSError as e:
        print(f"  [Abort] DNS/network unreachable ({e}); returning cached history metrics.")
        return cached.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if not cached.empty else pd.DataFrame()

    print(f"Fetching 4Y ROIC, share buyback/dilution & EPS revisions for {len(missing)} stocks...")
    rows = []
    done = 0
    consec_empty = 0
    aborted = False
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(fetch_one_history, t): t for t in missing}
        for fut in as_completed(futs):
            res = fut.result()
            has_any = any(np.isfinite(res.get(c, np.nan)) for c in REQUIRED_COLS)
            if not has_any:
                consec_empty += 1
                if consec_empty >= 3:
                    # Verify DNS hasn't dropped mid-run
                    try:
                        socket.getaddrinfo("query1.finance.yahoo.com", 443)
                    except OSError:
                        print("  [Abort] 3 consecutive empty fetches & DNS unreachable; cancelling remaining tasks.")
                        aborted = True
                        for f in futs:
                            f.cancel()
                        break
            else:
                consec_empty = 0
            res["fetched_date"] = today_str
            rows.append(res)
            done += 1
            if done % 100 == 0 or done == len(missing):
                print(f"  History metrics progress: {done}/{len(missing)}")

    if aborted:
        return cached.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if not cached.empty else pd.DataFrame()

    new_df = pd.DataFrame(rows)
    out_df = pd.concat([fresh, new_df], ignore_index=True) if not fresh.empty else new_df
    out_df = out_df.drop_duplicates(subset=["ticker"], keep="last")
    os.makedirs(DATA_DIR, exist_ok=True)
    write_table(out_df, HIST_METRICS_PATH)
    return out_df.set_index("ticker")


def backfill_missing_history_metrics(
    tickers: list[str] | None = None,
    max_workers: int = 2,
    jitter_s: float = 0.35,
    checkpoint_every: int = 100,
    max_consec_fail: int = 5,
) -> pd.DataFrame:
    """
    Throttled one-time backfill for equities missing from data/history_metrics.parquet.
    Uses 2 workers, ~0.35s jitter per call, checkpoints every 100 tickers, and stops
    on 5 consecutive failures (resetting on any success).
    """
    today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
    cached = pd.DataFrame()
    if os.path.exists(HIST_METRICS_PATH):
        try:
            cached = read_table(HIST_METRICS_PATH)
        except Exception:
            cached = pd.DataFrame()

    if tickers is None:
        close_path = os.path.join(DATA_DIR, "sniper_close.pkl")
        meta_path = os.path.join(DATA_DIR, "universe_meta.csv")
        crypto_set = {"BTC-USD", "ETH-USD", "SOL-USD"}
        if os.path.exists(meta_path):
            meta = pd.read_csv(meta_path)
            if "AssetType" in meta.columns:
                crypto_set.update(meta[meta["AssetType"] == "crypto"]["Symbol"].astype(str))
        if os.path.exists(close_path):
            s_close = pd.read_pickle(close_path)
            tickers = [str(t) for t in s_close.columns if str(t) not in crypto_set]
        elif os.path.exists(meta_path):
            meta = pd.read_csv(meta_path)
            tickers = [str(t) for t in meta[meta["AssetType"] == "equity"]["Symbol"].tolist()]
        else:
            tickers = []

    have = set(cached["ticker"].astype(str)) if (not cached.empty and "ticker" in cached.columns) else set()
    missing = [t for t in tickers if t not in have]
    print(f"[Backfill] BEFORE count: {len(have)} | target equities: {len(tickers)} | missing: {len(missing)}")
    if not missing:
        return cached.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if not cached.empty else pd.DataFrame()

    import socket
    try:
        socket.getaddrinfo("query1.finance.yahoo.com", 443)
    except OSError as e:
        print(f"  [Abort] DNS/network unreachable ({e}); keeping cached history_metrics.parquet.")
        return cached.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if not cached.empty else pd.DataFrame()

    def _fetch_throttled(tkr: str) -> dict:
        if jitter_s > 0:
            time.sleep(random.uniform(0.5 * jitter_s, 1.5 * jitter_s))
        return fetch_one_history(tkr)

    def _save_checkpoint(cur_cached: pd.DataFrame, valid_rows: list[dict]) -> pd.DataFrame:
        if not valid_rows:
            return cur_cached
        new_df = pd.DataFrame(valid_rows)
        merged = pd.concat([cur_cached, new_df], ignore_index=True) if not cur_cached.empty else new_df
        merged = merged.drop_duplicates(subset=["ticker"], keep="last")
        os.makedirs(DATA_DIR, exist_ok=True)
        write_table(merged, HIST_METRICS_PATH)
        return merged

    rows: list[dict] = []
    done = 0
    skipped = 0
    consec_fail = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_throttled, t): t for t in missing}
        for fut in as_completed(futs):
            tkr = futs[fut]
            try:
                res = fut.result()
            except Exception as e:
                print(f"  [Skip] {tkr}: exception ({e})")
                res = {"ticker": tkr}

            has_any = any(np.isfinite(res.get(c, np.nan)) for c in REQUIRED_COLS)
            done += 1
            if not has_any:
                skipped += 1
                consec_fail += 1
                print(f"  [Skip] {tkr}: no history metrics (possibly delisted/unavailable) [consec_fail={consec_fail}]")
                if consec_fail >= max_consec_fail:
                    print(f"  [Circuit Breaker] {max_consec_fail} consecutive failures; saving checkpoint and stopping.")
                    for f in futs:
                        f.cancel()
                    break
            else:
                consec_fail = 0
                res["fetched_date"] = today_str
                rows.append(res)

            if done % checkpoint_every == 0 or done == len(missing):
                cached = _save_checkpoint(cached, rows)
                rows.clear()
                have_now = cached["ticker"].nunique() if (not cached.empty and "ticker" in cached.columns) else 0
                print(f"  [Checkpoint] processed {done}/{len(missing)} | saved total={have_now} | skipped={skipped}")

    if rows:
        cached = _save_checkpoint(cached, rows)

    after_cnt = cached["ticker"].nunique() if (not cached.empty and "ticker" in cached.columns) else 0
    print(f"[Backfill] AFTER count: {after_cnt} (skipped: {skipped})")
    return cached.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if not cached.empty else pd.DataFrame()


if __name__ == "__main__":
    import json
    if "--backfill-missing" in sys.argv:
        df = backfill_missing_history_metrics(max_workers=2, jitter_s=0.35, checkpoint_every=100, max_consec_fail=5)
        print(f"Backfill complete -> {len(df)} tickers in {HIST_METRICS_PATH}")
    else:
        scr_path = os.path.join(BASE_DIR, "results", "screener_data.json")
        if os.path.exists(scr_path):
            tk_list = [s["ticker"] for s in json.load(open(scr_path, encoding="utf-8")).get("stocks", [])]
        else:
            tk_list = ["NVDA", "INTU", "ADBE", "ASML", "MELI", "HOOD", "NOW"]
        df = load_or_fetch_history_metrics(tk_list, force="--force" in sys.argv)
        print(f"Saved {len(df)} tickers -> {HIST_METRICS_PATH}")
        sample = [t for t in ("NVDA", "INTU", "ADBE", "ASML", "MELI", "HOOD", "NOW", "DAVE") if t in df.index]
        if sample:
            print(df.loc[sample, ["roic", "roic_4y_med", "share_cagr_3y", "eps_rev_up_30d", "eps_rev_down_30d", "eps_beat_4q", "eps_beat_n"]].to_string())
