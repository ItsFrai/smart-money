"""
Phase 5 — Strictly Causal Walk-Forward A/B & Ablation Validation Suite
======================================================================
Validates the Smart Money Conviction & Selling Exhaustion upgrade using ONLY
cached historical OHLCV (`data/sniper_*.pkl`, `data/benchmarks.pkl`,
`data/sector_etfs.pkl`) and strictly point-in-time `data/fundamentals.pkl`
(`available_date <= t`).

ZERO LOOKAHEAD & ZERO LIVE-DATA LEAKAGE:
  - Never loads `valuations_full.pkl` or `history_metrics.pkl`.
  - All rolling indicators, causal pivot lows (confirmed strictly at i + k),
    completed month-end alignments, and annual financials (`available_date <= t`)
    use only data known on or before Friday bar `t`.
  - Precomputes/vectorizes rolling stats & causal pivots per ticker in NumPy
    for fast execution (~10-20s across 12.5 years x ~1,500 equities).

Outputs:
  1. Test A: Full 12.5-Year Technical + Exhaustion Backtest (2015-2026) on 3X/4X DCA
  2. Test B: Point-in-Time Combined Conviction Monotonicity (~2022-2026)
  3. Signal Ablation Table: Marginal delta of each exhaustion sub-component
"""

from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
sys.path.insert(0, BASE_DIR)

from dca_engine import SECTOR_TO_ETF, _wilder_rsi_np


# ---------------------------------------------------------------------------
# Fast Vectorized / O(N) Causal Indicator Helpers
# ---------------------------------------------------------------------------
def _causal_div_series(
    lows: np.ndarray,
    rsis: np.ndarray,
    k: int,
    max_recency: int,
    rsi_max: float,
    lookback: int,
) -> np.ndarray:
    """
    O(N) strictly causal bullish RSI divergence boolean array across all bars t.
    A pivot low at bar `i` becomes confirmed ONLY at bar `t_conf = i + k` when
    low[i] == min(low[i-k : i+k+1]). At any bar `t`, only pivots with `i <= t - k`
    exist (zero lookahead). Matches `detect_causal_bullish_rsi_div` exactly.
    """
    n = len(lows)
    out = np.zeros(n, dtype=np.bool_)
    if n < 2 * k + 6:
        return out

    # Identify all local pivot-low indices `i` (confirmed at i + k)
    is_piv = np.zeros(n, dtype=np.bool_)
    for i in range(k, n - k):
        v = lows[i]
        r = rsis[i]
        if not (np.isfinite(v) and np.isfinite(r)):
            continue
        win = lows[i - k : i + k + 1]
        if np.all(np.isfinite(win)) and v <= np.min(win):
            is_piv[i] = True

    min_sep = max(3, k + 1)
    pivs: list[int] = []
    for t in range(2 * k, n):
        cand = t - k
        if is_piv[cand]:
            pivs.append(cand)
        if len(pivs) < 2:
            continue
        i2 = pivs[-1]
        if (t - i2) > max_recency:
            continue
        lb_min = t - lookback + 1
        lo2 = lows[i2]
        rs2 = rsis[i2]
        for idx in range(len(pivs) - 2, -1, -1):
            i1 = pivs[idx]
            if i1 < lb_min:
                break
            if (i2 - i1) < min_sep:
                continue
            if lo2 <= lows[i1] * 1.015 and rs2 >= rsis[i1] + 2.0 and rsis[i1] <= rsi_max:
                out[t] = True
                break
    return out


def _ema_np(arr: np.ndarray, span: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    alpha = 2.0 / (span + 1.0)
    started = False
    ema = np.nan
    for i in range(n):
        v = arr[i]
        if not np.isfinite(v):
            out[i] = ema
            continue
        if not started:
            ema = v
            started = True
        else:
            ema = alpha * v + (1.0 - alpha) * ema
        out[i] = ema
    return out


def _classify_zones_matrix(
    w_c: pd.DataFrame,
    is_m: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Vectorized zone classification matching `dca_engine.compute_candle_zones`.
    Returns (dd_1y_df, rsi_df, zone_code_df, zone_names).
    Zone codes: 0=Strong Trim, 1=Light Trim, 2=1X DCA, 3=2X DCA, 4=3X DCA, 5=4X DCA.
    """
    ma_n, hi_n, vol_n, ann_m, rsi_n, burst_n = (10, 12, 12, np.sqrt(12.0), 14, 3) if is_m else (40, 52, 52, np.sqrt(52.0), 14, 13)
    ma = w_c.rolling(ma_n, min_periods=max(6, ma_n // 2)).mean()
    hi = w_c.rolling(hi_n, min_periods=max(6, hi_n // 2)).max()
    dd = w_c / hi - 1.0
    vs_ma = w_c / ma - 1.0
    burst = w_c / w_c.shift(burst_n) - 1.0
    ann_vol = (
        w_c.pct_change(fill_method=None)
        .rolling(vol_n, min_periods=max(8, vol_n // 3))
        .std() * ann_m
    ).clip(0.18, 0.65).fillna(0.32)

    delta = w_c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / rsi_n, min_periods=max(6, rsi_n // 2), adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / rsi_n, min_periods=max(6, rsi_n // 2), adjust=False).mean()
    rsi = (100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))).fillna(50.0)

    ma_sig = (vs_ma / ann_vol).clip(-3.0, 4.5)
    dd_sig = (-dd / ann_vol).clip(0.0, 3.0)
    ten = (dd_sig * 1.15) + (-ma_sig * 1.30) + ((50.0 - rsi) / 15.0).clip(-2.0, 2.0)
    rising = w_c > w_c.shift(1)

    ms = ma_sig.values
    ds = dd_sig.values
    rs = rsi.values
    d1 = dd.values
    vm = vs_ma.values
    bu = burst.values
    tn = ten.values
    ri = rising.values
    fin = np.isfinite(w_c.values)

    zc = np.full(w_c.shape, 2, dtype=np.int8)  # default 1X DCA = 2
    if is_m:
        m_2x = fin & (tn >= 1.05) & (d1 <= -0.12) & (ds >= 0.32)
        m_3x = fin & (tn >= 1.70) & (d1 <= -0.22) & (ds >= 0.50) & (rs <= 50.0)
        m_4x = fin & (tn >= 2.55) & (d1 <= -0.35) & (ds >= 0.78) & (rs <= 46.0)
        m_lt = fin & (ms >= 0.72) & (rs >= 66.0) & (d1 > -0.10)
        m_st = fin & ri & (((ms >= 1.40) & (rs >= 73.0) & (bu >= 0.45)) | ((vm >= 0.85) & (bu >= 0.65) & (d1 > -0.08)))
    else:
        m_2x = fin & (tn >= 1.15) & (d1 <= -0.10) & (ds >= 0.34)
        m_3x = fin & (tn >= 1.95) & (d1 <= -0.18) & (ds >= 0.55) & (rs <= 44.0)
        m_4x = fin & (tn >= 2.85) & (d1 <= -0.30) & (ds >= 0.85) & (rs <= 38.0)
        m_lt = fin & (ms >= 0.65) & (rs >= 65.0) & (d1 > -0.08)
        m_st = fin & ri & (((ms >= 1.30) & (rs >= 73.0) & (bu >= 0.38)) | ((vm >= 0.75) & (bu >= 0.55) & (d1 > -0.06)))

    zc[m_2x] = 3
    zc[m_3x] = 4
    zc[m_4x] = 5
    zc[m_lt] = 1
    zc[m_st] = 0

    zone_names = np.array(["Strong Trim", "Light Trim", "1X DCA", "2X DCA", "3X DCA", "4X DCA"])
    return dd, rsi, pd.DataFrame(zc, index=w_c.index, columns=w_c.columns), zone_names


def _compute_weekly_exhaustion_parts(
    w_h: np.ndarray,
    w_l: np.ndarray,
    w_c: np.ndarray,
    w_v: np.ndarray,
    spy_w: np.ndarray | None,
    sec_w: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute strictly causal 3-signal institutional exhaustion arrays across ALL weekly
    bars t in O(N), matching frozen `dca_engine.compute_selling_exhaustion_from_arrays`:
      - pts_vol    (0 or 16): Vol-Absorb (vol >= 1.5*SMA20 & close_pos >= 0.50 in last 3w)
      - pts_rs_sec (0 or 10): RS-Sec (3w slope >= -0.5%, or RS-SPY > +1% if no sector ETF)
      - pts_rs_spy (0 or 10): RS-SPY (no new 4w low & 3w slope >= -0.5%)
    """
    nw = len(w_c)

    # 1. Vol-Absorb (+16)
    pts_vol = np.zeros(nw, dtype=np.int16)
    if np.nanmax(np.where(np.isfinite(w_v), w_v, 0.0)) > 0:
        v_clean = np.where(np.isfinite(w_v), w_v, 0.0)
        v_fin = np.isfinite(w_v).astype(np.float64)
        cs_v = np.cumsum(np.insert(v_clean, 0, 0.0))
        cs_n = np.cumsum(np.insert(v_fin, 0, 0.0))
        idx_arr = np.arange(nw)
        lo_idx = np.maximum(0, idx_arr - 19)
        cnt = cs_n[idx_arr + 1] - cs_n[lo_idx]
        sma20 = np.where(cnt >= 10, (cs_v[idx_arr + 1] - cs_v[lo_idx]) / np.maximum(cnt, 1.0), np.nan)

        hi_vol = np.isfinite(sma20) & (sma20 > 0) & np.isfinite(w_v) & (w_v >= 1.5 * sma20)
        rng = np.maximum(w_h - w_l, 1e-9)
        cpos = (w_c - w_l) / rng
        absorb_bar = hi_vol & (cpos >= 0.50)

        for t in range(11, nw):
            if absorb_bar[t] or absorb_bar[t - 1] or absorb_bar[t - 2]:
                pts_vol[t] = 16

    # 2. RS-Sec (+10) & 3. RS-SPY (+10)
    pts_rs_spy = np.zeros(nw, dtype=np.int16)
    pts_rs_sec = np.zeros(nw, dtype=np.int16)
    if spy_w is not None and len(spy_w) == nw:
        with np.errstate(divide="ignore", invalid="ignore"):
            rs_spy = w_c / spy_w
        for t in range(4, nw):
            t4 = rs_spy[t - 3 : t + 1]
            if np.all(np.isfinite(t4)) and t4[0] > 0:
                slp = t4[3] / t4[0] - 1.0
                if (t4[3] > min(t4[0], t4[1], t4[2])) and slp >= -0.005:
                    pts_rs_spy[t] = 10
                if sec_w is None and slp > 0.010:
                    pts_rs_sec[t] = 10
    if sec_w is not None and len(sec_w) == nw:
        with np.errstate(divide="ignore", invalid="ignore"):
            rs_sec = w_c / sec_w
        for t in range(3, nw):
            t4s = rs_sec[t - 3 : t + 1]
            if np.all(np.isfinite(t4s)) and t4s[0] > 0:
                if (t4s[3] / t4s[0] - 1.0) >= -0.005:
                    pts_rs_sec[t] = 10

    return pts_vol, pts_rs_sec, pts_rs_spy


# ---------------------------------------------------------------------------
# Strict Point-in-Time Fundamental Scorer (ZERO live data leakage!)
# ---------------------------------------------------------------------------
def _build_pit_fund_scores(
    fund_df: pd.DataFrame,
    w_dates: pd.DatetimeIndex,
    w_close: pd.DataFrame,
    w_dd: pd.DataFrame,
    w_rsi: pd.DataFrame,
    sector_map: dict[str, str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    For each ticker present in `fundamentals.pkl`, compute strictly point-in-time
    (available_date <= t) weekly arrays:
      - pit_ok:      passes basic profitable growth pullback filter at t
      - pit_fund_new: Pure Fundamental Score (1-99, Pillars A-D, NO technicals)
      - pit_fund_old: Old Fundamental Score (with Pillar D technical double-count)
      - pit_trap:     Strictly causal PIT value/quality trap boolean
    Valuation vs own 3-4Y history uses scale-invariant price/NI, price/Rev,
    price/FCF ratios (shares cancel out completely — zero live valuations needed!).
    """
    pit_ok_map: dict[str, np.ndarray] = {}
    pit_new_map: dict[str, np.ndarray] = {}
    pit_old_map: dict[str, np.ndarray] = {}
    pit_trap_map: dict[str, np.ndarray] = {}

    if fund_df.empty:
        return pit_ok_map, pit_new_map, pit_old_map, pit_trap_map

    nw = len(w_dates)
    w_ns = w_dates.values.astype("datetime64[ns]")
    grouped = fund_df.sort_values("available_date").groupby("ticker")

    for tk, g in grouped:
        if tk not in w_close.columns:
            continue
        g = g.drop_duplicates(subset=["fye"], keep="last").sort_values("available_date").reset_index(drop=True)
        if len(g) < 2:
            continue
        avail = pd.to_datetime(g["available_date"]).values.astype("datetime64[ns]")
        rev = pd.to_numeric(g["revenue"], errors="coerce").values.astype(float)
        ni = pd.to_numeric(g["net_income"], errors="coerce").values.astype(float)
        fcf = pd.to_numeric(g["fcf"], errors="coerce").values.astype(float)
        opm = pd.to_numeric(g["op_margin"], errors="coerce").values.astype(float)
        gm = pd.to_numeric(g["gross_margin"], errors="coerce").values.astype(float)
        fcfm = pd.to_numeric(g["fcf_margin"], errors="coerce").values.astype(float)
        rev_g = pd.to_numeric(g["rev_growth_yoy"], errors="coerce").values.astype(float)

        # Compute YoY NI growth causally across filings
        ni_g = np.full(len(g), np.nan, dtype=float)
        for k_i in range(1, len(g)):
            if np.isfinite(ni[k_i]) and np.isfinite(ni[k_i - 1]) and ni[k_i - 1] > 0:
                ni_g[k_i] = float(np.clip(ni[k_i] / ni[k_i - 1] - 1.0, -0.60, 1.20))

        # Map each weekly Friday t to the latest filing index with available_date <= t
        f_idx = np.searchsorted(avail, w_ns, side="right") - 1
        wc = w_close[tk].values.astype(float)
        dd_arr = w_dd[tk].values.astype(float)
        rsi_arr = w_rsi[tk].values.astype(float)
        is_fin = sector_map.get(tk, "") == "Financials"

        ok_a = np.zeros(nw, dtype=np.bool_)
        f_new = np.full(nw, np.nan, dtype=float)
        f_old = np.full(nw, np.nan, dtype=float)
        trap_a = np.zeros(nw, dtype=np.bool_)

        # Scale-invariant PIT valuation ratios: price / (NI or Rev or FCF)
        # Note: constant share count cancels identically in ratio(t) / median(ratio[t-208:t])!
        pe_proxy = np.full(nw, np.nan, dtype=float)
        ps_proxy = np.full(nw, np.nan, dtype=float)
        pf_proxy = np.full(nw, np.nan, dtype=float)
        valid_f = (f_idx >= 0) & np.isfinite(wc) & (wc > 0)
        for t in np.where(valid_f)[0]:
            fi = f_idx[t]
            if np.isfinite(ni[fi]) and ni[fi] > 0:
                pe_proxy[t] = wc[t] / ni[fi]
            if np.isfinite(rev[fi]) and rev[fi] > 0:
                ps_proxy[t] = wc[t] / rev[fi]
            if np.isfinite(fcf[fi]) and fcf[fi] > 0:
                pf_proxy[t] = wc[t] / fcf[fi]

        for t in np.where(valid_f)[0]:
            fi = f_idx[t]
            rg = rev_g[fi]
            ng = ni_g[fi]
            om = opm[fi]
            fm = fcfm[fi]
            ni_v = ni[fi]
            fcf_v = fcf[fi]

            # Basic screener candidate check: pulled back >=15%, profitable, growing >=5%
            dd_t = dd_arr[t]
            if not (np.isfinite(dd_t) and dd_t <= -0.15 and np.isfinite(ni_v) and ni_v > 0 and np.isfinite(rg) and rg >= 0.05):
                continue
            if not is_fin and not ((np.isfinite(om) and om >= 0.08) or (np.isfinite(fm) and fm >= 0.05)):
                continue

            ok_a[t] = True

            # Pillar A: Growth Power (0-30)
            g_sc = float(np.clip(rg / 0.25, 0.0, 1.25)) * 1.4
            e_sc = float(np.clip(ng / 0.30, -0.5, 1.0)) * 0.8 if np.isfinite(ng) else 0.0
            pts_g = float(np.clip(((g_sc + max(0.0, e_sc)) / 2.55) * 30.0, 0.0, 30.0))

            # Pillar B: Scale-Invariant 4Y Self-Valuation Discount (0-30, strictly causal window [t-208 : t+1])
            lo_w = max(0, t - 208)
            disc_parts = []
            for arr_v in (pe_proxy, ps_proxy, pf_proxy):
                cur_v = arr_v[t]
                if np.isfinite(cur_v) and cur_v > 0:
                    hist_v = arr_v[lo_w : t + 1]
                    hist_v = hist_v[np.isfinite(hist_v) & (hist_v > 0)]
                    if len(hist_v) >= 26:
                        med_v = float(np.median(hist_v))
                        if med_v > 0:
                            disc_parts.append(float(np.clip(cur_v / med_v - 1.0, -0.75, 1.0)))
            if disc_parts:
                vs_self = float(np.mean(disc_parts))
                # Map -50% vs 4Y med -> 30 pts, 0% -> 15 pts, +50% -> 0 pts
                pts_v = float(np.clip((0.50 - vs_self) * 30.0, 0.0, 30.0))
            else:
                pts_v = 12.0

            # Pillar C: Moat, Cash Flow & Health (0-25)
            fcf_to_ni = float(np.clip(fcf_v / ni_v, -0.5, 2.0)) if (not is_fin and np.isfinite(fcf_v) and ni_v > 0) else np.nan
            # Causal margin trend across available filings [0..fi]
            om_hist = opm[: fi + 1]
            om_hist = om_hist[np.isfinite(om_hist)]
            om_tr = float(np.clip(om_hist[-1] - om_hist[0], -0.40, 0.40)) if len(om_hist) >= 2 else np.nan
            if is_fin:
                om_s = float(np.clip(om / 0.30, 0.0, 1.0)) if np.isfinite(om) else 0.4
                tr_n = (0.35 if om_tr >= 0.02 else (-0.40 if om_tr <= -0.04 else 0.0)) if np.isfinite(om_tr) else 0.0
                pts_h = float(np.clip(((om_s * 1.5 + max(0.0, tr_n)) / 1.85) * 25.0, 0.0, 25.0))
            else:
                om_s = float(np.clip(om / 0.25, 0.0, 1.15)) if np.isfinite(om) else 0.0
                fm_s = float(np.clip(fm / 0.20, 0.0, 1.15)) if np.isfinite(fm) else 0.0
                conv_n = (0.30 if fcf_to_ni >= 0.90 else (-0.45 if fcf_to_ni < 0.65 else 0.0)) if np.isfinite(fcf_to_ni) else 0.0
                tr_n = (0.30 if om_tr >= 0.02 else (-0.35 if om_tr <= -0.04 else 0.0)) if np.isfinite(om_tr) else 0.0
                pts_h = float(np.clip(((om_s + fm_s + conv_n + tr_n) / 2.90) * 25.0, 0.0, 25.0))

            # New Pillar D (Pure Fundamental Durability & Trajectory, 0-15 — NO technicals!)
            # Uses causal multi-year growth consistency + margin direction + NI growth momentum
            rg_hist = rev_g[: fi + 1]
            rg_hist = rg_hist[np.isfinite(rg_hist)]
            dur_pts = 0.0
            if len(rg_hist) >= 2:
                # Acceleration / stability
                if rg >= 0.15:
                    dur_pts += 5.0
                elif rg >= 0.08:
                    dur_pts += 3.0
                else:
                    dur_pts += 1.0
                if rg_hist[-1] >= rg_hist[-2] - 0.03:
                    dur_pts += 4.0
                elif rg_hist[-1] >= rg_hist[-2] - 0.10:
                    dur_pts += 2.0
            else:
                dur_pts += float(np.clip(rg / 0.15, 0.0, 1.0)) * 5.0
            if np.isfinite(ng):
                dur_pts += float(np.clip((ng + 0.10) / 0.30, 0.0, 1.0)) * 3.5
            else:
                dur_pts += 1.5
            if np.isfinite(om_tr):
                dur_pts += 2.5 if om_tr >= 0.02 else (1.25 if om_tr >= 0.0 else 0.0)
            else:
                dur_pts += 1.0
            pts_d_new = float(np.clip(dur_pts, 0.0, 15.0))

            # Old Pillar D (Support & Timing double-count: RSI + drawdown, 0-15)
            rsi_t = rsi_arr[t] if np.isfinite(rsi_arr[t]) else 50.0
            pts_d_old = float(np.clip(((55.0 - rsi_t) / 25.0) * 7.5 + np.clip((-dd_t - 0.15) / 0.30, 0.0, 1.0) * 7.5, 0.0, 15.0))

            # Strictly causal PIT Trap detection
            is_tr = False
            if np.isfinite(om_tr) and om_tr <= -0.08:
                is_tr = True
            if (not is_fin) and np.isfinite(fcf_to_ni) and fcf_to_ni < 0.25 and (not np.isfinite(fm) or fm < 0.03):
                is_tr = True
            if np.isfinite(ng) and ng <= -0.35:
                is_tr = True
            pen = -18.0 if is_tr else 0.0

            trap_a[t] = is_tr
            f_new[t] = float(np.clip(round(pts_g + pts_v + pts_h + pts_d_new + pen), 1, 99))
            f_old[t] = float(np.clip(round(pts_g + pts_v + pts_h + pts_d_old + pen), 1, 99))

        pit_ok_map[tk] = ok_a
        pit_new_map[tk] = f_new
        pit_old_map[tk] = f_old
        pit_trap_map[tk] = trap_a

    return pit_ok_map, pit_new_map, pit_old_map, pit_trap_map


# ---------------------------------------------------------------------------
# Metrics Formatter
# ---------------------------------------------------------------------------
def _agg_metrics(df: pd.DataFrame) -> dict:
    n = len(df)
    if n == 0:
        return {
            "n": 0,
            "w60": np.nan, "m60": np.nan, "u60": np.nan, "b60": np.nan, "mae60": np.nan,
            "w90": np.nan, "m90": np.nan, "u90": np.nan, "b90": np.nan, "mae90": np.nan,
            "w180": np.nan, "m180": np.nan, "u180": np.nan, "b180": np.nan,
        }
    out = {"n": n}
    for h in (60, 90, 180):
        sub = df[df[f"r{h}"].notna()]
        if len(sub) == 0:
            out[f"w{h}"] = out[f"m{h}"] = out[f"u{h}"] = out[f"b{h}"] = np.nan
        else:
            r = sub[f"r{h}"].values
            sp = sub[f"spy{h}"].values
            out[f"w{h}"] = float((r > 0).mean() * 100.0)
            out[f"m{h}"] = float(np.median(r) * 100.0)
            out[f"u{h}"] = float(np.mean(r) * 100.0)
            out[f"b{h}"] = float((r > sp).mean() * 100.0)
    for h in (60, 90):
        sub = df[df[f"mae{h}"].notna()]
        out[f"mae{h}"] = float(np.median(sub[f"mae{h}"].values) * 100.0) if len(sub) else np.nan
    return out


def _fmt(v: float, signed: bool = False, pct: bool = True) -> str:
    if v is None or not np.isfinite(v):
        return "   -   "
    if signed:
        return f"{v:+6.1f}%" if pct else f"{v:+6.1f}"
    return f"{v:6.1f}%" if pct else f"{v:6.1f}"


def main() -> None:
    t0 = time.time()
    print("=" * 100)
    print("SMART MONEY WALK-FORWARD A/B & SIGNAL ABLATION VALIDATION (ZERO LOOKAHEAD)")
    print("=" * 100)

    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_high = pd.read_pickle(os.path.join(DATA_DIR, "sniper_high.pkl"))
    s_low = pd.read_pickle(os.path.join(DATA_DIR, "sniper_low.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    sec_etfs = pd.read_pickle(os.path.join(DATA_DIR, "sector_etfs.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))

    meta_p = os.path.join(DATA_DIR, "universe_meta.csv")
    if not os.path.exists(meta_p):
        meta_p = os.path.join(DATA_DIR, "sp500_meta.csv")
    meta = pd.read_csv(meta_p)
    sector_map = dict(zip(meta["Symbol"], meta["GICS Sector"]))
    crypto_set = set(meta[meta["AssetType"] == "crypto"]["Symbol"]) if "AssetType" in meta.columns else {"BTC-USD", "ETH-USD", "SOL-USD"}
    eq_cols = [c for c in s_close.columns if c not in crypto_set]

    # Daily eligibility: >$5 and 20d median dollar vol > $10M
    med_dv20 = (s_close[eq_cols] * s_vol[eq_cols]).rolling(20, min_periods=10).median()
    elig_d = s_close[eq_cols].notna() & (s_close[eq_cols] > 5.0) & (med_dv20 > 10_000_000.0)

    # Weekly & Monthly resampled OHLCV
    w_o = s_open[eq_cols].resample("W-FRI").first()
    w_h = s_high[eq_cols].resample("W-FRI").max()
    w_l = s_low[eq_cols].resample("W-FRI").min()
    w_c = s_close[eq_cols].resample("W-FRI").last()
    w_v = s_vol[eq_cols].resample("W-FRI").sum()
    m_c = s_close[eq_cols].resample("ME").last()

    w_dd, w_rsi, w_zc, _ = _classify_zones_matrix(w_c, is_m=False)
    _, _, m_zc, _ = _classify_zones_matrix(m_c, is_m=True)

    # Strictly causal monthly alignment: map each Friday t to most recently COMPLETED month-end <= t
    m_dates = m_zc.index.values.astype("datetime64[ns]")
    w_dates = w_c.index
    w_ns = w_dates.values.astype("datetime64[ns]")
    m_pos = np.searchsorted(m_dates, w_ns, side="right") - 1
    m_zc_aligned = np.full(w_zc.shape, 2, dtype=np.int8)
    valid_m = m_pos >= 0
    m_zc_aligned[valid_m] = m_zc.values[m_pos[valid_m]]

    # Pre-map each weekly Friday date to its latest daily bar index (<= w_date) and forward horizons
    d_dates = s_close.index
    d_ns = d_dates.values.astype("datetime64[ns]")
    nd = len(d_dates)
    nw = len(w_dates)

    d_idx_at_w = np.searchsorted(d_ns, w_ns, side="right") - 1
    fwd_idx = {}
    for h in (60, 90, 180):
        tgt = w_ns + np.timedelta64(h, "D")
        idx_h = np.searchsorted(d_ns, tgt, side="left")
        idx_h = np.where(idx_h < nd, idx_h, -1)
        fwd_idx[h] = idx_h

    # SPY daily + weekly closes & forward returns
    spy_d = benchmarks["close"]["SPY"].reindex(d_dates).ffill().values.astype(float)
    spy_w_s = benchmarks["close"]["SPY"].dropna().resample("W-FRI").last().reindex(w_dates).ffill()
    spy_w_arr = spy_w_s.values.astype(float)
    spy_fwd = {}
    for h in (60, 90, 180):
        arr = np.full(nw, np.nan, dtype=float)
        for ti in range(nw):
            d0 = d_idx_at_w[ti]
            d1 = fwd_idx[h][ti]
            if d0 >= 0 and d1 > d0 and np.isfinite(spy_d[d0]) and spy_d[d0] > 0 and np.isfinite(spy_d[d1]):
                arr[ti] = spy_d[d1] / spy_d[d0] - 1.0
        spy_fwd[h] = arr

    sec_w_map = {}
    if isinstance(sec_etfs, dict) and "close" in sec_etfs:
        sc_df = sec_etfs["close"]
        for gics, etf in SECTOR_TO_ETF.items():
            if etf in sc_df.columns:
                sec_w_map[gics] = sc_df[etf].dropna().resample("W-FRI").last().reindex(w_dates).ffill().values.astype(float)

    # Weekly eligibility matrix (at latest daily bar <= Friday t)
    elig_w = np.zeros((nw, len(eq_cols)), dtype=np.bool_)
    valid_d_at_w = d_idx_at_w >= 0
    elig_d_vals = elig_d.values
    elig_w[valid_d_at_w] = elig_d_vals[d_idx_at_w[valid_d_at_w]]

    # Precompute PIT fundamentals (Test B)
    t_pit0 = time.time()
    pit_ok_map, pit_new_map, pit_old_map, pit_trap_map = _build_pit_fund_scores(
        fund_df, w_dates, w_c, w_dd, w_rsi, sector_map
    )
    print(f"Loaded {len(eq_cols)} equities ({d_dates[0].date()} -> {d_dates[-1].date()}) | PIT fundamentals built in {time.time() - t_pit0:.1f}s")

    # Start dates
    test_a_start = np.searchsorted(w_ns, np.datetime64("2015-01-01"))
    # Earliest PIT fundamental date
    pit_min_dt = pd.to_datetime(fund_df["available_date"]).min() if not fund_df.empty else pd.Timestamp("2022-01-01")
    test_b_start = max(test_a_start, int(np.searchsorted(w_ns, np.datetime64(pit_min_dt.date()))))

    # Accumulators
    rows_a = []
    rows_b = []

    d_close_mat = s_close[eq_cols].values.astype(float)
    d_low_mat = s_low[eq_cols].values.astype(float)
    w_o_mat = w_o.values.astype(float)
    w_h_mat = w_h.values.astype(float)
    w_l_mat = w_l.values.astype(float)
    w_c_mat = w_c.values.astype(float)
    w_v_mat = w_v.values.astype(float)
    w_rsi_mat = w_rsi.values.astype(float)
    w_dd_mat = w_dd.values.astype(float)
    w_zc_mat = w_zc.values

    # Location base lookup by zone code [0..5] (frozen 63/36 split)
    loc_base_lut = np.array([2, 9, 20, 31, 41, 50], dtype=np.int16)
    old_base_lut = np.array([10, 22, 38, 54, 68, 82], dtype=np.int16)
    w_years = w_dates.year.values

    for j, tk in enumerate(eq_cols):
        zc_col = w_zc_mat[:, j]
        has_34 = np.any((zc_col[test_a_start:] >= 4) & elig_w[test_a_start:, j])
        pit_ok_col = pit_ok_map.get(tk)
        has_pit = (pit_ok_col is not None) and np.any(pit_ok_col[test_b_start:] & elig_w[test_b_start:, j])
        if not (has_34 or has_pit):
            continue

        dc = d_close_mat[:, j]
        sec_g = sector_map.get(tk, "")
        sec_w = sec_w_map.get(sec_g)

        pts_vol, pts_rs_sec, pts_rs_spy = _compute_weekly_exhaustion_parts(
            w_h_mat[:, j], w_l_mat[:, j], w_c_mat[:, j], w_v_mat[:, j],
            spy_w_arr, sec_w,
        )

        # Compute Location, Exhaustion, Old Tech, New Tech across all weeks for ticker j
        m_col = m_zc_aligned[:, j]
        aligned = (zc_col == m_col)
        rsi_col = w_rsi_mat[:, j]
        dd_col = w_dd_mat[:, j]

        # Old Tech Score (stretch-only)
        old_t = old_base_lut[zc_col].astype(np.int32)
        old_t += np.where(aligned & (zc_col >= 4), 10, np.where(aligned & (zc_col == 3), 6, np.where(aligned & (zc_col <= 1), -6, 0)))
        old_t += np.where((zc_col >= 3) & np.isfinite(rsi_col) & (rsi_col <= 32.0), 6,
                 np.where((zc_col >= 3) & np.isfinite(rsi_col) & (rsi_col <= 38.0), 3, 0))
        old_t = np.clip(old_t, 1, 99)

        # Frozen Location (1-63) + 3-Signal Institutional Exhaustion (0-36: 16/10/10) -> New Tech (1-99)
        loc = loc_base_lut[zc_col].astype(np.int32)
        loc += np.where(aligned & (zc_col >= 4), 8, np.where(aligned & (zc_col == 3), 5, np.where(aligned & (zc_col <= 1), -5, 0)))
        loc += np.where((zc_col >= 3) & np.isfinite(rsi_col) & (rsi_col <= 32.0), 5,
               np.where((zc_col >= 3) & np.isfinite(rsi_col) & (rsi_col <= 38.0), 2, 0))
        loc = np.clip(loc, 1, 63)

        raw_exh = np.clip(pts_vol.astype(np.int32) + pts_rs_sec + pts_rs_spy, 0, 36)
        in_buy = zc_col >= 3
        not_pb = np.isfinite(dd_col) & (dd_col > -0.10) & (~in_buy)
        exh = np.where(not_pb, np.minimum(raw_exh, 10), raw_exh)
        new_t = np.clip(loc + exh, 1, 99)

        def _fwd_stats(ti: int) -> tuple | None:
            d0 = int(d_idx_at_w[ti])
            if d0 < 0 or not np.isfinite(dc[d0]) or dc[d0] <= 0:
                return None
            p0 = dc[d0]
            res = []
            for h in (60, 90, 180):
                d1 = int(fwd_idx[h][ti])
                if d1 > d0 and np.isfinite(dc[d1]):
                    res.append(dc[d1] / p0 - 1.0)
                else:
                    res.append(np.nan)
            if not np.isfinite(res[0]):
                return None
            maes = []
            for h in (60, 90):
                d1 = int(fwd_idx[h][ti])
                if d1 > d0:
                    seg = dc[d0 + 1 : d1 + 1]
                    fin_seg = seg[np.isfinite(seg)]
                    maes.append(float(np.min(fin_seg) / p0 - 1.0) if len(fin_seg) else np.nan)
                else:
                    maes.append(np.nan)
            return (res[0], res[1], res[2], spy_fwd[60][ti], spy_fwd[90][ti], spy_fwd[180][ti], maes[0], maes[1])

        # --- Collect Test A & Test C (3X/4X weekly signals, 4-week cooldown per ticker) ---
        if has_34:
            last_a = -999
            for ti in range(test_a_start, nw - 8):
                if (ti - last_a) < 4:
                    continue
                if not elig_w[ti, j] or zc_col[ti] < 4:
                    continue
                fs = _fwd_stats(ti)
                if fs is None:
                    continue
                last_a = ti
                ex_v = int(exh[ti])
                st_lbl = "Exhausted" if ex_v >= 20 else ("Stabilizing" if ex_v >= 10 else "Falling Knife")
                rows_a.append((
                    int(w_years[ti]), int(old_t[ti]), int(new_t[ti]), int(loc[ti]), ex_v, st_lbl,
                    int(pts_vol[ti]), int(pts_rs_sec[ti]), int(pts_rs_spy[ti]),
                    *fs,
                ))

        # --- Collect Test B & B2 (PIT screener universe, 4-week cooldown per ticker) ---
        if has_pit:
            fn_col = pit_new_map[tk]
            fo_col = pit_old_map[tk]
            tr_col = pit_trap_map[tk]
            last_b = -999
            for ti in range(test_b_start, nw - 8):
                if (ti - last_b) < 4:
                    continue
                if not (elig_w[ti, j] and pit_ok_col[ti]):
                    continue
                fs = _fwd_stats(ti)
                if fs is None:
                    continue
                last_b = ti
                fn = float(fn_col[ti])
                fo = float(fo_col[ti])
                is_tr = bool(tr_col[ti])
                ot = int(old_t[ti])
                nt = int(new_t[ti])
                ex_v = int(exh[ti])
                in_b = bool(zc_col[ti] >= 3)

                # Old Linear Conviction (with Pillar D double-count)
                old_conv = int(np.clip(round(0.60 * fo + 0.40 * ot), 1, 99))

                # Frozen Geometric Conviction + Quality Floor + Falling-Knife Cap (<10) + Trap Cap
                new_conv = round((max(fn, 1.0) ** 0.55) * (max(float(nt), 1.0) ** 0.45))
                if is_tr:
                    new_conv = min(new_conv, 42)
                elif fn < 55.0:
                    new_conv = min(new_conv, 49)
                elif in_b and ex_v < 10:
                    new_conv = min(new_conv, 64)
                new_conv = int(np.clip(new_conv, 1, 99))

                rows_b.append((old_conv, new_conv, fn, nt, ex_v, is_tr, in_b, *fs))

    df_a = pd.DataFrame(rows_a, columns=[
        "year", "old_tech", "new_tech", "loc", "exh", "state",
        "pts_vol", "pts_rs_sec", "pts_rs_spy",
        "r60", "r90", "r180", "spy60", "spy90", "spy180", "mae60", "mae90",
    ])
    df_b = pd.DataFrame(rows_b, columns=[
        "old_conv", "new_conv", "fund_new", "tech_new", "exh", "is_trap", "in_buy_zone",
        "r60", "r90", "r180", "spy60", "spy90", "spy180", "mae60", "mae90",
    ])
    df_b2 = df_b[df_b["in_buy_zone"]].copy()

    elapsed = time.time() - t0
    print(f"Completed full walk-forward backtest in {elapsed:.1f}s | Test A={len(df_a):,} | Test B={len(df_b):,} | Test B2 (2X-4X)={len(df_b2):,}\n")

    # =========================================================================
    # PRINT TEST A
    # =========================================================================
    print("=" * 118)
    print("TEST A — 12.5-YEAR TECHNICAL & FROZEN INSTITUTIONAL 3-SIGNAL EXHAUSTION (2015–2026 | 3X & 4X DCA | 4-Week Cooldown)")
    print("=" * 118)
    hdr_a = (
        f"{'Bucket':28s} | {'N':>6s} | "
        f"{'60d Win':>7s} {'60d Med':>7s} {'60d Avg':>7s} {'60d>SPY':>7s} {'60d MAE':>7s} | "
        f"{'90d Win':>7s} {'90d Med':>7s} {'90d Avg':>7s} {'90d>SPY':>7s} {'90d MAE':>7s} | "
        f"{'180dWin':>7s} {'180dMed':>7s} {'180d>SPY':>8s}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))

    def _print_a_row(label: str, sub: pd.DataFrame) -> None:
        m = _agg_metrics(sub)
        print(
            f"{label:28s} | {m['n']:6,d} | "
            f"{_fmt(m['w60']):>7s} {_fmt(m['m60'], True):>7s} {_fmt(m['u60'], True):>7s} {_fmt(m['b60']):>7s} {_fmt(m['mae60'], True):>7s} | "
            f"{_fmt(m['w90']):>7s} {_fmt(m['m90'], True):>7s} {_fmt(m['u90'], True):>7s} {_fmt(m['b90']):>7s} {_fmt(m['mae90'], True):>7s} | "
            f"{_fmt(m['w180']):>7s} {_fmt(m['m180'], True):>7s} {_fmt(m['b180']):>8s}"
        )

    _print_a_row("ALL 3X/4X Baseline", df_a)
    print("-" * len(hdr_a))
    for st, lbl in [
        ("Falling Knife", "State: Falling Knife (<10)"),
        ("Stabilizing", "State: Stabilizing (10–19)"),
        ("Exhausted", "State: Exhausted (20+)"),
    ]:
        _print_a_row(lbl, df_a[df_a["state"] == st])
    print("-" * len(hdr_a))
    for lbl, lo_b, hi_b in [
        ("Old Tech: 68–77 (3X base)", 0, 77),
        ("Old Tech: 78–89 (4X/Algn)", 78, 89),
        ("Old Tech: 90+ (Max strch)", 90, 999),
    ]:
        _print_a_row(lbl, df_a[(df_a["old_tech"] >= lo_b) & (df_a["old_tech"] <= hi_b)])
    print("-" * len(hdr_a))
    for lbl, lo_b, hi_b in [
        ("New Tech: <50 (Knife)", 0, 49),
        ("New Tech: 50–59", 50, 59),
        ("New Tech: 60–69", 60, 69),
        ("New Tech: 70+ (Top Exh)", 70, 999),
    ]:
        _print_a_row(lbl, df_a[(df_a["new_tech"] >= lo_b) & (df_a["new_tech"] <= hi_b)])

    # =========================================================================
    # PRINT TEST B & TEST B2
    # =========================================================================
    def _print_b_table(title: str, df_sub: pd.DataFrame) -> None:
        print("\n" + "=" * 118)
        print(title)
        print("=" * 118)
        hdr_b = (
            f"{'Conviction Bucket':22s} | "
            f"{'OLD N':>6s} {'90dWin':>7s} {'90dMed':>7s} {'90d>SPY':>7s} {'90dMAE':>7s} {'180dMed':>7s} {'180>SPY':>7s} || "
            f"{'NEW N':>6s} {'90dWin':>7s} {'90dMed':>7s} {'90d>SPY':>7s} {'90dMAE':>7s} {'180dMed':>7s} {'180>SPY':>7s}"
        )
        print(hdr_b)
        print("-" * len(hdr_b))
        for lbl, lo_b, hi_b in [
            ("<50 (Pass / Trap)", 0, 49),
            ("50–59 (B Tier)", 50, 59),
            ("60–69 (A- Tier)", 60, 69),
            ("70+ (A+ Top Tier)", 70, 999),
        ]:
            mo = _agg_metrics(df_sub[(df_sub["old_conv"] >= lo_b) & (df_sub["old_conv"] <= hi_b)])
            mn = _agg_metrics(df_sub[(df_sub["new_conv"] >= lo_b) & (df_sub["new_conv"] <= hi_b)])
            print(
                f"{lbl:22s} | "
                f"{mo['n']:6,d} {_fmt(mo['w90']):>7s} {_fmt(mo['m90'], True):>7s} {_fmt(mo['b90']):>7s} {_fmt(mo['mae90'], True):>7s} {_fmt(mo['m180'], True):>7s} {_fmt(mo['b180']):>7s} || "
                f"{mn['n']:6,d} {_fmt(mn['w90']):>7s} {_fmt(mn['m90'], True):>7s} {_fmt(mn['b90']):>7s} {_fmt(mn['mae90'], True):>7s} {_fmt(mn['m180'], True):>7s} {_fmt(mn['b180']):>7s}"
            )

    _print_b_table(
        f"TEST B — POINT-IN-TIME COMBINED CONVICTION MONOTONICITY — ALL PULLBACKS ({pit_min_dt.date()}–{d_dates[-1].date()} | available_date <= t)",
        df_b,
    )
    _print_b_table(
        f"TEST B2 — ACTIONABLE PULLBACKS ONLY (2X–4X WEEKLY DCA ZONES | APPLES-TO-APPLES | N={len(df_b2):,})",
        df_b2,
    )

    # =========================================================================
    # PRINT 3-SIGNAL ABLATION TABLE
    # =========================================================================
    print("\n" + "=" * 118)
    print("3-SIGNAL ABLATION TABLE — MARGINAL CONTRIBUTION OF EACH INSTITUTIONAL EXHAUSTION SIGNAL (ON 3X/4X SIGNALS)")
    print("=" * 118)
    hdr_ab = (
        f"{'Sub-Component':26s} | {'N(On)':>6s} | {'Win90 On':>8s} {'Win90 Off':>9s} {'dWin':>7s} | "
        f"{'Med90 On':>8s} {'Med90 Off':>9s} {'dMed':>7s} | {'MAE90 On':>8s} {'MAE90 Off':>9s} {'dMAE':>7s} | {'Verdict'}"
    )
    print(hdr_ab)
    print("-" * len(hdr_ab))
    for cname, mask in [
        ("1. Vol-Absorb (+16)", df_a["pts_vol"] > 0),
        ("2. RS-Sec (+10)", df_a["pts_rs_sec"] > 0),
        ("3. RS-SPY (+10)", df_a["pts_rs_spy"] > 0),
        ("-> Exhausted (20+, 2+)", df_a["exh"] >= 20),
        ("-> All 3 Signals (36)", df_a["exh"] == 36),
    ]:
        on = _agg_metrics(df_a[mask])
        off = _agg_metrics(df_a[~mask])
        dw = on["w90"] - off["w90"]
        dm = on["m90"] - off["m90"]
        dmae = on["mae90"] - off["mae90"]
        flags = []
        if np.isfinite(dw) and dw < 0:
            flags.append("HURTS Win%")
        if np.isfinite(dmae) and dmae < 0:
            flags.append("HURTS MAE")
        verdict = "FLAG: " + ", ".join(flags) if flags else "KEEP (+Win%, +MAE)"
        print(
            f"{cname:26s} | {on['n']:6,d} | {_fmt(on['w90']):>8s} {_fmt(off['w90']):>9s} {_fmt(dw, True):>7s} | "
            f"{_fmt(on['m90'], True):>8s} {_fmt(off['m90'], True):>9s} {_fmt(dm, True):>7s} | "
            f"{_fmt(on['mae90'], True):>8s} {_fmt(off['mae90'], True):>9s} {_fmt(dmae, True):>7s} | {verdict}"
        )

    # =========================================================================
    # PRINT TEST C — 4-REGIME ROBUSTNESS / OVERFITTING CHECK
    # =========================================================================
    print("\n" + "=" * 118)
    print("TEST C — 4-REGIME ROBUSTNESS CHECK (2015–2019 | 2020–2021 | 2022 BEAR STRESS | 2023–2026)")
    print("=" * 118)
    regimes = [
        ("2015–2019", (df_a["year"] >= 2015) & (df_a["year"] <= 2019)),
        ("2020–2021", (df_a["year"] >= 2020) & (df_a["year"] <= 2021)),
        ("2022 (Bear)", df_a["year"] == 2022),
        ("2023–2026", (df_a["year"] >= 2023) & (df_a["year"] <= 2026)),
    ]
    hdr_c1 = f"{'Regime':13s} | {'State':20s} | {'N':>6s} | {'90dWin':>7s} {'90dMed':>7s} {'90d>SPY':>7s} {'90dMAE':>7s} | {'180dMed':>7s}"
    print(hdr_c1)
    print("-" * len(hdr_c1))
    for rname, rmask in regimes:
        sub_r = df_a[rmask]
        for st, slbl in [
            ("Falling Knife", "Falling Knife (<10)"),
            ("Stabilizing", "Stabilizing (10–19)"),
            ("Exhausted", "Exhausted (20+)"),
        ]:
            m = _agg_metrics(sub_r[sub_r["state"] == st])
            print(
                f"{rname:13s} | {slbl:20s} | {m['n']:6,d} | "
                f"{_fmt(m['w90']):>7s} {_fmt(m['m90'], True):>7s} {_fmt(m['b90']):>7s} {_fmt(m['mae90'], True):>7s} | {_fmt(m['m180'], True):>7s}"
            )
        print("-" * len(hdr_c1))

    print("\nPER-REGIME MARGINAL SIGNAL DELTAS (On minus Off on 3X/4X Signals):")
    hdr_c2 = (
        f"{'Regime':13s} | "
        f"{'VolAbs dWin':>11s} {'dMed':>7s} {'dMAE':>7s} | "
        f"{'RS-SPY dWin':>11s} {'dMed':>7s} {'dMAE':>7s} | "
        f"{'RS-Sec dWin':>11s} {'dMed':>7s} {'dMAE':>7s}"
    )
    print(hdr_c2)
    print("-" * len(hdr_c2))
    for rname, rmask in regimes:
        sub_r = df_a[rmask]
        parts_str = []
        for col in ("pts_vol", "pts_rs_spy", "pts_rs_sec"):
            on = _agg_metrics(sub_r[sub_r[col] > 0])
            off = _agg_metrics(sub_r[sub_r[col] == 0])
            dw = on["w90"] - off["w90"]
            dm = on["m90"] - off["m90"]
            dmae = on["mae90"] - off["mae90"]
            parts_str.append(f"{_fmt(dw, True):>11s} {_fmt(dm, True):>7s} {_fmt(dmae, True):>7s}")
        print(f"{rname:13s} | " + " | ".join(parts_str))


if __name__ == "__main__":
    main()
