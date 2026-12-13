"""
Phase 5 — Strictly Causal Walk-Forward A/B & Ablation Validation Suite
======================================================================
Validates the Smart Money Conviction & Selling Exhaustion upgrade using ONLY
cached historical OHLCV (`data/sniper_*.pkl`, `data/benchmarks.pkl`,
`data/sector_etfs.pkl`) and strictly point-in-time `data/fundamentals.parquet`
(`available_date <= t`).

ZERO LOOKAHEAD & ZERO LIVE-DATA LEAKAGE:
  - Never loads `valuations_full.parquet` or `history_metrics.parquet`.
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
from data_store import FUNDAMENTALS_PATH, read_table

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
sys.path.insert(0, BASE_DIR)

from dca_engine import (
    EXH_WEIGHTS,
    PIT_CYCLICAL_PENALTY,
    PIT_VALUE_TRAP_PENALTY,
    SECTOR_TO_ETF,
    ZONE_NAMES,
    ZONE_PARAMS,
    classify_zone_codes_np,
    compute_falling_knife_cap,
    pit_quality_cap,
    pit_trap_flags,
    rsi_from_wilder_avgs,
)


# ---------------------------------------------------------------------------
# Fast Vectorized / O(N) Causal Indicator Helpers
# ---------------------------------------------------------------------------
def _classify_zones_matrix(
    w_c: pd.DataFrame,
    w_h: pd.DataFrame,
    is_m: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Vectorized zone classification using shared `dca_engine.ZONE_PARAMS` & `classify_zone_codes_np`.
    Returns (dd_1y_df, rsi_df, tension_df, zone_code_df, zone_names).
    Zone codes: 0=Strong Trim, 1=Light Trim, 2=1X DCA, 3=2X DCA, 4=3X DCA, 5=4X DCA.
    """
    p = ZONE_PARAMS["M" if is_m else "W"]
    ma_n, hi_n, vol_n, ann_m, rsi_n, burst_n = p["win_ma"], p["win_hi"], p["win_vol"], p["ann_mult"], p["rsi_n"], p["burst_n"]
    ma = w_c.rolling(ma_n, min_periods=max(6, ma_n // 3)).mean()
    hi = w_h.rolling(hi_n, min_periods=max(6, hi_n // 3)).max()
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
    rsi = rsi_from_wilder_avgs(gain, loss)

    ma_sig = (vs_ma / ann_vol).clip(-3.0, 4.5)
    dd_sig = (-dd / ann_vol).clip(0.0, 3.0)
    ten = (dd_sig * 1.15) + (-ma_sig * 1.30) + ((50.0 - rsi) / 15.0).clip(-2.0, 2.0)
    rising = w_c > w_c.shift(1)

    zc = classify_zone_codes_np(
        ma_sig=ma_sig.values,
        dd_sig=dd_sig.values,
        rsi=rsi.values,
        dd_1y=dd.values,
        vs_ma=vs_ma.values,
        burst=burst.values,
        tension=ten.values,
        rising=rising.values,
        is_m=is_m,
        valid_mask=np.isfinite(w_c.values),
    )
    return dd, rsi, ten, pd.DataFrame(zc, index=w_c.index, columns=w_c.columns), ZONE_NAMES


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
    bars t in O(N), matching the legacy discrete exhaustion baseline:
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


def _compute_weekly_exhaustion_smooth(
    w_h: np.ndarray,
    w_l: np.ndarray,
    w_c: np.ndarray,
    w_v: np.ndarray,
    spy_w: np.ndarray | None,
    sec_w: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal smooth continuous 3-signal exhaustion arrays across ALL weekly bars t in O(N),
    matching `dca_engine.compute_continuous_exhaustion_from_arrays`:
      Weights come from dca_engine.EXH_WEIGHTS (currently 12/12/12, total 36).
      - Vol-Absorb (0-12): True Range close pos (0.45->0.78) * vol ratio (1.15x->1.60x SMA20),
                           3w decay (1.0 / 0.75 / 0.50) with floor-break invalidation (c[t] < low[idx]).
      - RS-Sec (0-12):     12 * clip((slope_3w_sec + 0.02) / 0.03, 0, 1)
                           (or 12 * clip((slope_3w_spy + 0.005) / 0.025, 0, 1) if no sec_w).
      - RS-SPY (0-12):     12 * clip((slope_3w_spy + 0.02) / 0.03, 0, 1) * low_weight, where
                           low_weight = 0.5 + 0.5 * clip((rs_now / max(rs_4w_low, 1e-9) - 1) / 0.02, 0, 1).
    """
    nw = len(w_c)
    pts_vol = np.zeros(nw, dtype=np.float64)
    if np.nanmax(np.where(np.isfinite(w_v), w_v, 0.0)) > 0:
        v_clean = np.where(np.isfinite(w_v), w_v, 0.0)
        v_fin = np.isfinite(w_v).astype(np.float64)
        cs_v = np.cumsum(np.insert(v_clean, 0, 0.0))
        cs_n = np.cumsum(np.insert(v_fin, 0, 0.0))
        idx_arr = np.arange(nw)
        lo_idx = np.maximum(0, idx_arr - 19)
        cnt = cs_n[idx_arr + 1] - cs_n[lo_idx]
        sma20 = np.where(cnt >= 10, (cs_v[idx_arr + 1] - cs_v[lo_idx]) / np.maximum(cnt, 1.0), np.nan)

        prev_c = np.empty(nw, dtype=np.float64)
        prev_c[0] = w_l[0]
        if nw > 1:
            prev_c[1:] = np.where(np.isfinite(w_c[:-1]), w_c[:-1], w_l[1:])
        tr_high = np.maximum(w_h, prev_c)
        tr_low = np.minimum(w_l, prev_c)
        tr_rng = np.maximum(tr_high - tr_low, 1e-9)
        tr_cpos = (w_c - tr_low) / tr_rng

        with np.errstate(divide="ignore", invalid="ignore"):
            vol_ratio = np.where(np.isfinite(sma20) & (sma20 > 0) & np.isfinite(w_v), w_v / sma20, 0.0)
        vol_f = np.clip((vol_ratio - 1.15) / 0.45, 0.0, 1.0)
        cpos_f = np.clip((tr_cpos - 0.45) / 0.33, 0.0, 1.0)
        w_vol_sel, w_sec_sel, w_spy_sel = float(EXH_WEIGHTS[0]), float(EXH_WEIGHTS[1]), float(EXH_WEIGHTS[2])
        bar_sc = np.where(np.isfinite(vol_f) & np.isfinite(cpos_f), w_vol_sel * vol_f * cpos_f, 0.0)

        for t in range(11, nw):
            cur_c = w_c[t]
            best = bar_sc[t]
            if (not np.isfinite(cur_c)) or (not np.isfinite(w_l[t - 1])) or (cur_c >= w_l[t - 1]):
                best = max(best, 0.75 * bar_sc[t - 1])
            if (not np.isfinite(cur_c)) or (not np.isfinite(w_l[t - 2])) or (cur_c >= w_l[t - 2]):
                best = max(best, 0.50 * bar_sc[t - 2])
            pts_vol[t] = best

    pts_rs_spy = np.zeros(nw, dtype=np.float64)
    pts_rs_sec = np.zeros(nw, dtype=np.float64)
    if spy_w is not None and len(spy_w) == nw:
        with np.errstate(divide="ignore", invalid="ignore"):
            rs_spy = w_c / spy_w
        for t in range(3, nw):
            t4 = rs_spy[t - 3 : t + 1]
            if np.all(np.isfinite(t4)) and t4[0] > 0:
                slp = float(t4[3] / t4[0] - 1.0)
                rs_low = float(np.min(t4))
                slope_f = float(np.clip((slp + 0.02) / 0.03, 0.0, 1.0))
                low_w = 0.5 + 0.5 * float(np.clip((float(t4[3]) / max(rs_low, 1e-9) - 1.0) / 0.02, 0.0, 1.0))
                pts_rs_spy[t] = float(EXH_WEIGHTS[2]) * slope_f * low_w
                if sec_w is None:
                    pts_rs_sec[t] = float(EXH_WEIGHTS[1]) * float(np.clip((slp + 0.005) / 0.025, 0.0, 1.0))
    if sec_w is not None and len(sec_w) == nw:
        with np.errstate(divide="ignore", invalid="ignore"):
            rs_sec = w_c / sec_w
        for t in range(3, nw):
            t4s = rs_sec[t - 3 : t + 1]
            if np.all(np.isfinite(t4s)) and t4s[0] > 0:
                slp_s = float(t4s[3] / t4s[0] - 1.0)
                pts_rs_sec[t] = float(EXH_WEIGHTS[1]) * float(np.clip((slp_s + 0.02) / 0.03, 0.0, 1.0))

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
    For each ticker present in `fundamentals.parquet`, compute strictly point-in-time
    (available_date <= t) weekly arrays:
      - pit_ok:      passes basic profitable growth pullback filter at t
      - pit_fund_new: Pure Fundamental Score (1-99, Pillars A-D, NO technicals)
      - pit_fund_old: Old Fundamental Score (with Pillar D technical double-count)
      - pit_trap:     Strictly causal PIT cyclical/value trap boolean (dca_engine.pit_trap_flags)
    Valuation vs own 3-4Y history uses constant-share price/NI, price/Rev,
    price/FCF proxies (see PIT constant-share approximation note below).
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

        # PIT constant-share approximation: data/fundamentals.parquet lacks historical share counts, so
        # price / (NI | Rev | FCF) assumes constant shares; buybacks, dilution, dividends
        # (auto_adjust=True), and ADR FX shifts are an inherent approximation of these PIT multiples.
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

            # Aligned with live smart_money_sniper.py eligibility gate (rev_growth >= 0%,
            # op_margin >= 15% OR fcf_margin >= 10%; Financials use op_margin >= 15% since PIT fundamentals.parquet has no ROE)
            dd_t = dd_arr[t]
            if not (np.isfinite(dd_t) and dd_t <= -0.15 and np.isfinite(ni_v) and ni_v > 0 and np.isfinite(rg) and rg >= 0.0):
                continue
            if is_fin:
                if not (np.isfinite(om) and om >= 0.15):
                    continue
            elif not ((np.isfinite(om) and om >= 0.15) or (np.isfinite(fm) and fm >= 0.10)):
                continue

            ok_a[t] = True

            # Pillar A: Growth Power (0-30, exact Live formula)
            rg_c = rg if np.isfinite(rg) else 0.0
            growth_sc = float(np.clip(rg_c * 14.0, 0.0, 4.2))
            eps_sc = float(np.clip((ng if np.isfinite(ng) else 0.0) * 3.5, -1.0, 1.4))
            pts_g = float(np.clip((growth_sc + max(0.0, eps_sc)) / 5.6 * 30.0, 0.0, 30.0))

            # Pillar B: Scale-Invariant 4Y Self-Valuation Discount (0-30, strictly causal window [t-208 : t+1])
            lo_w = max(0, t - 208)
            growth_gate = float(np.clip(0.70 + 0.30 * (rg_c / 0.10), 0.50, 1.00))
            sv_parts = []
            for wt, arr_v in ((0.45, pe_proxy), (0.35, pf_proxy), (0.20, ps_proxy)):
                cur_v = arr_v[t]
                if np.isfinite(cur_v) and cur_v > 0:
                    hist_v = arr_v[lo_w : t + 1]
                    hist_v = hist_v[np.isfinite(hist_v) & (hist_v > 0)]
                    if len(hist_v) >= 26:
                        med_v = float(np.median(hist_v))
                        if med_v > 0:
                            sv_parts.append((wt, float(np.clip(cur_v / med_v - 1.0, -0.75, 1.0))))
            vs_self = (sum(w * v for w, v in sv_parts) / sum(w for w, _ in sv_parts)) if sv_parts else 0.0
            px_3y = wc[max(0, t - 156) : t + 1]
            px_3y = px_3y[np.isfinite(px_3y) & (px_3y > 0)]
            vs_3y_px = (float(wc[t]) / float(np.median(px_3y)) - 1.0) if (len(px_3y) >= 26 and np.isfinite(wc[t])) else 0.0
            self_sc = float(np.clip(-vs_self * 3.8, -1.8, 2.2)) * growth_gate
            stretch_pen = float(np.clip((vs_3y_px - 0.35) * 2.2, 0.0, 2.2)) if vs_self > -0.15 else 0.0
            cheap_base = 1.65 - stretch_pen
            pts_v = float(np.clip((cheap_base + self_sc * 1.45) / 7.2 * 30.0, 0.0, 30.0))

            # Pillar C: Moat, Cash Flow & Health (0-25, aligned to Live qual_sc coefficients)
            fcf_to_ni = float(np.clip(fcf_v / ni_v, -0.5, 2.0)) if (not is_fin and np.isfinite(fcf_v) and ni_v > 0) else np.nan
            om_hist = opm[: fi + 1]
            om_hist = om_hist[np.isfinite(om_hist)]
            om_tr = float(np.clip(om_hist[-1] - om_hist[0], -0.40, 0.40)) if len(om_hist) >= 2 else np.nan
            mgn_nudge = float(np.clip(om_tr * 5.0, -0.45, 0.35)) if np.isfinite(om_tr) else 0.0
            if is_fin:
                om_s = float(np.clip((om if np.isfinite(om) else 0.15) / 0.30, 0.0, 1.0)) * 2.6
                pts_h = float(np.clip((om_s + mgn_nudge) / 3.80 * 25.0, 0.0, 25.0))
            else:
                om_c = float(np.clip(om if np.isfinite(om) else 0.0, 0.0, 0.42))
                fm_c = float(np.clip(fm if np.isfinite(fm) else 0.0, 0.0, 0.35))
                qual_sc = om_c * 2.15 + fm_c * 1.60
                fcf_proxy = float(np.clip(fm_c * 3.2, 0.0, 1.15))
                conv_nudge = (0.30 if fcf_to_ni >= 0.90 else (0.0 if fcf_to_ni >= 0.65 else -0.45)) if np.isfinite(fcf_to_ni) else 0.0
                conv_den = 0.30 if np.isfinite(fcf_to_ni) else 0.0
                pts_h = float(np.clip((fcf_proxy + qual_sc + mgn_nudge + conv_nudge) / (3.35 + conv_den) * 25.0, 0.0, 25.0))

            # New Pillar D (orthogonal to Pillar A: neutral Revision 4.5 + rev accel + Margin Direction 0-3 + neutral Beats 1.5; full 0-15 scale)
            rg_hist = rev_g[: fi + 1]
            rg_hist = rg_hist[np.isfinite(rg_hist)]
            acc = 0.0
            if len(rg_hist) >= 2:
                acc = 1.5 if rg_hist[-1] >= rg_hist[-2] - 0.02 else (-1.5 if rg_hist[-1] < rg_hist[-2] - 0.10 else 0.0)
            mgn_dir = (3.0 if om_tr >= 0.03 else (1.5 if om_tr >= 0.0 else 0.0)) if np.isfinite(om_tr) else 1.5
            pts_d_new = float(np.clip(4.5 + acc + mgn_dir + 1.5, 0.0, 15.0))

            # Old Pillar D (Support & Timing double-count: RSI + drawdown, 0-15)
            rsi_t = rsi_arr[t] if np.isfinite(rsi_arr[t]) else 50.0
            pts_d_old = float(np.clip(((55.0 - rsi_t) / 25.0) * 7.5 + np.clip((-dd_t - 0.15) / 0.30, 0.0, 1.0) * 7.5, 0.0, 15.0))

            # Strictly causal PIT trap guards + thin-margin/weak-health cap, shared with
            # dca_engine.compute_pit_fund_for_dates so both history scores stay identical.
            cyc_tr, val_tr = pit_trap_flags(
                rg, rev_g[fi - 1] if fi >= 1 else np.nan, om, ni_v, fcf_v,
                vs_3y_px if len(px_3y) >= 26 else np.nan, vs_self if sv_parts else np.nan, is_fin,
            )
            pen = -(PIT_CYCLICAL_PENALTY if cyc_tr else 0.0) - (PIT_VALUE_TRAP_PENALTY if val_tr else 0.0)

            trap_a[t] = bool(cyc_tr or val_tr)
            f_new[t] = pit_quality_cap(float(np.clip(round(pts_g + pts_v + pts_h + pts_d_new + pen), 1, 99)), om, fm, pts_h, is_fin)
            f_old[t] = pit_quality_cap(float(np.clip(round(pts_g + pts_v + pts_h + pts_d_old + pen), 1, 99)), om, fm, pts_h, is_fin)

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
    fund_df = read_table(FUNDAMENTALS_PATH)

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
    m_h = s_high[eq_cols].resample("ME").max()
    m_c = s_close[eq_cols].resample("ME").last()

    w_dd, w_rsi, w_ten, w_zc, _ = _classify_zones_matrix(w_c, w_h, is_m=False)
    _, _, m_ten, m_zc, _ = _classify_zones_matrix(m_c, m_h, is_m=True)

    # Strictly causal monthly alignment: map each Friday t to most recently COMPLETED month-end <= t
    m_dates = m_zc.index.values.astype("datetime64[ns]")
    w_dates = w_c.index
    w_ns = w_dates.values.astype("datetime64[ns]")
    m_pos = np.searchsorted(m_dates, w_ns, side="right") - 1
    m_zc_aligned = np.full(w_zc.shape, 2, dtype=np.int8)
    m_ten_aligned = np.zeros(w_zc.shape, dtype=float)
    valid_m = m_pos >= 0
    m_zc_aligned[valid_m] = m_zc.values[m_pos[valid_m]]
    m_ten_aligned[valid_m] = np.where(np.isfinite(m_ten.values[m_pos[valid_m]]), m_ten.values[m_pos[valid_m]], 0.0)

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

    # Same-date universe baseline: mean forward return of every eligible stock bought the same Friday.
    # A signal only "picks stocks" if it beats this, not just SPY.
    univ_fwd: dict[int, np.ndarray] = {}
    d_close_all = s_close[eq_cols].values.astype(float)
    for h in (90, 180):
        arr = np.full(nw, np.nan, dtype=float)
        for ti in range(nw):
            d0 = int(d_idx_at_w[ti])
            d1 = int(fwd_idx[h][ti])
            if d0 < 0 or d1 <= d0:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                r = d_close_all[d1] / d_close_all[d0] - 1.0
            m = elig_w[ti] & np.isfinite(r)
            if m.any():
                arr[ti] = float(np.mean(r[m]))
        univ_fwd[h] = arr

    # Accumulators
    rows_a = []
    rows_b = []
    d_tech_disc_all: list[np.ndarray] = []
    d_tech_sm_all: list[np.ndarray] = []
    d_tech_disc_smv: list[np.ndarray] = []
    d_tech_sm_smv: list[np.ndarray] = []
    d_conv_disc_all: list[np.ndarray] = []
    d_conv_sm_all: list[np.ndarray] = []
    d_conv_disc_smv: list[np.ndarray] = []
    d_conv_sm_smv: list[np.ndarray] = []

    # 3-Way Exhaustion Weight Ablation (A: legacy 16/10/10, B: live 12/12/12 = EXH_WEIGHTS, C: 10/13/13)
    EXH_SCHEMES = [
        ("A", "A. Legacy (16/10/10)", 16.0, 10.0, 10.0),
        ("B", "B. Live (12/12/12)", 12.0, 12.0, 12.0),
        ("C", "C. RS-Tilted (10/13/13)", 10.0, 13.0, 13.0),
    ]
    d_tech_ab_smv: dict[str, list[np.ndarray]] = {k: [] for k, _, _, _, _ in EXH_SCHEMES}
    d_conv_ab_smv: dict[str, list[np.ndarray]] = {k: [] for k, _, _, _, _ in EXH_SCHEMES}

    d_close_mat = s_close[eq_cols].values.astype(float)
    w_h_mat = w_h.values.astype(float)
    w_l_mat = w_l.values.astype(float)
    w_c_mat = w_c.values.astype(float)
    w_v_mat = w_v.values.astype(float)
    w_rsi_mat = w_rsi.values.astype(float)
    w_dd_mat = w_dd.values.astype(float)
    w_ten_mat = w_ten.values.astype(float)
    w_zc_mat = w_zc.values

    # Location base lookup by zone code [0..5] (Discrete Baseline 63/36 split)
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
        pts_vol_sm, pts_rs_sec_sm, pts_rs_spy_sm = _compute_weekly_exhaustion_smooth(
            w_h_mat[:, j], w_l_mat[:, j], w_c_mat[:, j], w_v_mat[:, j],
            spy_w_arr, sec_w,
        )

        # Compute Discrete Baseline & Smooth Continuous Location, Exhaustion, Tech
        m_col = m_zc_aligned[:, j]
        aligned = (zc_col == m_col)
        rsi_col = w_rsi_mat[:, j]
        dd_col = w_dd_mat[:, j]
        wt_col = np.where(np.isfinite(w_ten_mat[:, j]), w_ten_mat[:, j], 0.0)
        mt_col = m_ten_aligned[:, j]
        wr_clean = np.where(np.isfinite(rsi_col), rsi_col, 50.0)

        # Old Tech Score (stretch-only)
        old_t = old_base_lut[zc_col].astype(np.int32)
        old_t += np.where(aligned & (zc_col >= 4), 10, np.where(aligned & (zc_col == 3), 6, np.where(aligned & (zc_col <= 1), -6, 0)))
        old_t += np.where((zc_col >= 3) & np.isfinite(rsi_col) & (rsi_col <= 32.0), 6,
                 np.where((zc_col >= 3) & np.isfinite(rsi_col) & (rsi_col <= 38.0), 3, 0))
        old_t = np.clip(old_t, 1, 99)

        # Discrete Baseline Location + Exhaustion -> Disc Tech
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

        # Smooth Continuous Location (1-63) + Smooth Exhaustion (0-36) -> Smooth Tech (1-99)
        base_sm = np.clip(22.5 + 6.4 * wt_col, 1.0, 50.0)
        w_pull = np.clip(wt_col / 2.5, 0.0, 1.0)
        m_pull = np.clip(mt_col / 2.2, 0.0, 1.0)
        w_heat = np.clip((-wt_col - 1.0) / 2.0, 0.0, 1.0)
        m_heat = np.clip((-mt_col - 1.0) / 2.0, 0.0, 1.0)
        align_sm = 8.0 * w_pull * m_pull - 5.0 * w_heat * m_heat
        rsi_sm = 5.0 * np.clip((42.0 - wr_clean) / 14.0, 0.0, 1.0)
        loc_sm = np.clip(np.round(base_sm + align_sm + rsi_sm), 1, 63).astype(np.int32)

        dip_gate_sm = np.clip((loc_sm.astype(np.float64) - 20.0) / 20.0, 0.0, 1.0)
        raw_exh_sm_f = np.clip(pts_vol_sm + pts_rs_sec_sm + pts_rs_spy_sm, 0.0, 36.0)
        exh_sm = np.clip(np.round(raw_exh_sm_f * dip_gate_sm), 0, 36).astype(np.int32)
        tech_sm = np.clip(loc_sm + exh_sm, 1, 99)

        # 3-Way Exhaustion Weight Ablation (normalized [0..1] sub-components -> A/B/C with dip_gate)
        u_vol = pts_vol_sm / max(float(EXH_WEIGHTS[0]), 1e-9)
        u_sec = pts_rs_sec_sm / max(float(EXH_WEIGHTS[1]), 1e-9)
        u_spy = pts_rs_spy_sm / max(float(EXH_WEIGHTS[2]), 1e-9)
        exh_ab: dict[str, np.ndarray] = {}
        tech_ab: dict[str, np.ndarray] = {}
        for sk, _, wv_s, ws_s, wp_s in EXH_SCHEMES:
            raw_k_f = np.clip(wv_s * u_vol + ws_s * u_sec + wp_s * u_spy, 0.0, 36.0)
            exh_k = np.clip(np.round(raw_k_f * dip_gate_sm), 0, 36).astype(np.int32)
            exh_ab[sk] = exh_k
            tech_ab[sk] = np.clip(loc_sm + exh_k, 1, 99)

        # 1-Week Tech Stability vectors (eligible consecutive weeks from test_a_start)
        wc_col = w_c_mat[:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            w_ret = np.abs(wc_col[1:] / wc_col[:-1] - 1.0)
        consec_elig = elig_w[test_a_start + 1 :, j] & elig_w[test_a_start:-1, j] & np.isfinite(w_ret[test_a_start:])
        if np.any(consec_elig):
            dt_disc = np.abs(new_t[test_a_start + 1 :] - new_t[test_a_start:-1])[consec_elig]
            dt_sm = np.abs(tech_sm[test_a_start + 1 :] - tech_sm[test_a_start:-1])[consec_elig]
            d_tech_disc_all.append(dt_disc)
            d_tech_sm_all.append(dt_sm)
            smv_mask = w_ret[test_a_start:][consec_elig] < 0.01
            if np.any(smv_mask):
                d_tech_disc_smv.append(dt_disc[smv_mask])
                d_tech_sm_smv.append(dt_sm[smv_mask])
                for sk, _, _, _, _ in EXH_SCHEMES:
                    dt_k = np.abs(tech_ab[sk][test_a_start + 1 :] - tech_ab[sk][test_a_start:-1])[consec_elig]
                    d_tech_ab_smv[sk].append(dt_k[smv_mask])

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
                ex_s = int(exh_sm[ti])
                st_lbl = "Exhausted" if ex_v >= 20 else ("Stabilizing" if ex_v >= 10 else "Falling Knife")
                st_sm = "Exhausted" if ex_s >= 20 else ("Stabilizing" if ex_s >= 10 else "Falling Knife")
                ex_a, ex_b, ex_c = int(exh_ab["A"][ti]), int(exh_ab["B"][ti]), int(exh_ab["C"][ti])
                rows_a.append((
                    int(w_years[ti]), int(old_t[ti]),
                    int(new_t[ti]), int(loc[ti]), ex_v, st_lbl,
                    int(tech_sm[ti]), int(loc_sm[ti]), ex_s, st_sm,
                    int(round(pts_vol_sm[ti])), int(round(pts_rs_sec_sm[ti])), int(round(pts_rs_spy_sm[ti])),
                    ex_a, ex_b, ex_c,
                    *fs, j, ti,
                ))

        # --- Collect Test B & B2 + 1-Week Conviction Stability ---
        if has_pit:
            fn_col = pit_new_map[tk]
            fo_col = pit_old_map[tk]
            tr_col = pit_trap_map[tk]

            # Vectorized week-over-week Conviction stability across all consecutive eligible PIT weeks
            conv_disc_arr = np.full(nw, -1, dtype=np.int32)
            conv_sm_arr = np.full(nw, -1, dtype=np.int32)
            conv_ab_arr: dict[str, np.ndarray] = {sk: np.full(nw, -1, dtype=np.int32) for sk, _, _, _, _ in EXH_SCHEMES}
            for ti in range(test_b_start, nw):
                if not (elig_w[ti, j] and pit_ok_col[ti]):
                    continue
                fn = float(fn_col[ti])
                is_tr = bool(tr_col[ti])
                in_b = bool(zc_col[ti] >= 3)

                nt_d = int(new_t[ti])
                ex_d = int(exh[ti])
                cd = round((max(fn, 1.0) ** 0.55) * (max(float(nt_d), 1.0) ** 0.45))
                if is_tr:
                    cd = min(cd, 42)
                elif fn < 55.0:
                    cd = min(cd, 49)
                elif in_b and ex_d < 10:
                    cd = min(cd, 64)
                conv_disc_arr[ti] = int(np.clip(cd, 1, 99))

                qf_cap = int(round(49.0 + 50.0 * float(np.clip((fn - 45.0) / 10.0, 0.0, 1.0)))) if fn < 55.0 else 99
                for sk, _, _, _, _ in EXH_SCHEMES:
                    nt_k = int(tech_ab[sk][ti])
                    ex_k = int(exh_ab[sk][ti])
                    ck = round((max(fn, 1.0) ** 0.55) * (max(float(nt_k), 1.0) ** 0.45))
                    if is_tr:
                        ck = min(ck, 42)
                    else:
                        fk_cap_k = compute_falling_knife_cap(ex_k, in_b)
                        ck = min(ck, qf_cap, fk_cap_k)
                    conv_ab_arr[sk][ti] = int(np.clip(ck, 1, 99))
                sel_key = "B" if EXH_WEIGHTS == (12, 12, 12) else ("C" if EXH_WEIGHTS == (10, 13, 13) else "A")
                conv_sm_arr[ti] = conv_ab_arr[sel_key][ti]

            consec_c = (conv_disc_arr[test_b_start + 1 :] >= 0) & (conv_disc_arr[test_b_start:-1] >= 0) & np.isfinite(w_ret[test_b_start:])
            if np.any(consec_c):
                dc_disc = np.abs(conv_disc_arr[test_b_start + 1 :] - conv_disc_arr[test_b_start:-1])[consec_c]
                dc_sm = np.abs(conv_sm_arr[test_b_start + 1 :] - conv_sm_arr[test_b_start:-1])[consec_c]
                d_conv_disc_all.append(dc_disc)
                d_conv_sm_all.append(dc_sm)
                smv_c = w_ret[test_b_start:][consec_c] < 0.01
                if np.any(smv_c):
                    d_conv_disc_smv.append(dc_disc[smv_c])
                    d_conv_sm_smv.append(dc_sm[smv_c])
                    for sk, _, _, _, _ in EXH_SCHEMES:
                        dc_k = np.abs(conv_ab_arr[sk][test_b_start + 1 :] - conv_ab_arr[sk][test_b_start:-1])[consec_c]
                        d_conv_ab_smv[sk].append(dc_k[smv_c])

            last_b = -999
            for ti in range(test_b_start, nw - 8):
                if (ti - last_b) < 4:
                    continue
                if conv_disc_arr[ti] < 0:
                    continue
                fs = _fwd_stats(ti)
                if fs is None:
                    continue
                last_b = ti
                fn = float(fn_col[ti])
                fo = float(fo_col[ti])
                ot = int(old_t[ti])
                old_conv = int(np.clip(round(0.60 * fo + 0.40 * ot), 1, 99))
                rows_b.append((
                    old_conv, int(conv_disc_arr[ti]), int(conv_sm_arr[ti]),
                    int(conv_ab_arr["A"][ti]), int(conv_ab_arr["B"][ti]), int(conv_ab_arr["C"][ti]),
                    fn, int(tech_sm[ti]), int(exh_sm[ti]), bool(tr_col[ti]), bool(zc_col[ti] >= 3),
                    *fs, j, ti,
                ))

    df_a = pd.DataFrame(rows_a, columns=[
        "year", "old_tech",
        "disc_tech", "disc_loc", "disc_exh", "disc_state",
        "sm_tech", "sm_loc", "sm_exh", "sm_state",
        "pts_vol_sm", "pts_rs_sec_sm", "pts_rs_spy_sm",
        "exh_A", "exh_B", "exh_C",
        "r60", "r90", "r180", "spy60", "spy90", "spy180", "mae60", "mae90", "j", "ti",
    ])
    df_b = pd.DataFrame(rows_b, columns=[
        "old_conv", "disc_conv", "sm_conv",
        "conv_A", "conv_B", "conv_C",
        "fund_new", "tech_sm", "exh_sm", "is_trap", "in_buy_zone",
        "r60", "r90", "r180", "spy60", "spy90", "spy180", "mae60", "mae90", "j", "ti",
    ])
    df_b2 = df_b[df_b["in_buy_zone"]].copy()

    elapsed = time.time() - t0
    print(f"Completed full walk-forward backtest in {elapsed:.1f}s | Test A={len(df_a):,} | Test B={len(df_b):,} | Test B2 (2X-4X)={len(df_b2):,}\n")

    # =========================================================================
    # PRINT TEST A (DISCRETE BASELINE vs SMOOTH CONTINUOUS)
    # =========================================================================
    print("SURVIVORSHIP-BIAS DISCLAIMER: Backtest evaluates today's S&P 1500 + growth constituents;")
    print("delisted/removed companies are absent, so absolute returns overstate live expectancy — focus on cross-bucket spreads & MAE deltas.\n")
    print("=" * 124)
    print("TEST A — 12.5-YEAR TECHNICAL & 3-SIGNAL EXHAUSTION: DISCRETE BASELINE vs SMOOTH CONTINUOUS (2015–2026 | 3X & 4X DCA)")
    print("=" * 124)
    hdr_a = (
        f"{'Bucket':30s} | {'N':>6s} | "
        f"{'60d Win':>7s} {'60d Med':>7s} {'60d>SPY':>7s} {'60d MAE':>7s} | "
        f"{'90d Win':>7s} {'90d Med':>7s} {'90d>SPY':>7s} {'90d MAE':>7s} | "
        f"{'180dWin':>7s} {'180dMed':>7s} {'180d>SPY':>8s}"
    )
    print(hdr_a)
    print("-" * len(hdr_a))

    def _print_a_row(label: str, sub: pd.DataFrame) -> None:
        m = _agg_metrics(sub)
        print(
            f"{label:30s} | {m['n']:6,d} | "
            f"{_fmt(m['w60']):>7s} {_fmt(m['m60'], True):>7s} {_fmt(m['b60']):>7s} {_fmt(m['mae60'], True):>7s} | "
            f"{_fmt(m['w90']):>7s} {_fmt(m['m90'], True):>7s} {_fmt(m['b90']):>7s} {_fmt(m['mae90'], True):>7s} | "
            f"{_fmt(m['w180']):>7s} {_fmt(m['m180'], True):>7s} {_fmt(m['b180']):>8s}"
        )

    _print_a_row("ALL 3X/4X Universe", df_a)
    print("-" * len(hdr_a))
    for st, lbl in [
        ("Falling Knife", "Disc State: Falling Knife"),
        ("Stabilizing", "Disc State: Stabilizing"),
        ("Exhausted", "Disc State: Exhausted (20+)"),
    ]:
        _print_a_row(lbl, df_a[df_a["disc_state"] == st])
    print("-" * len(hdr_a))
    for st, lbl in [
        ("Falling Knife", "Smooth State: Falling Knife"),
        ("Stabilizing", "Smooth State: Stabilizing"),
        ("Exhausted", "Smooth State: Exhausted (20+)"),
    ]:
        _print_a_row(lbl, df_a[df_a["sm_state"] == st])
    print("-" * len(hdr_a))
    for lbl, lo_b, hi_b in [
        ("Disc Tech: <50 (Knife)", 0, 49),
        ("Disc Tech: 50–59", 50, 59),
        ("Disc Tech: 60–69", 60, 69),
        ("Disc Tech: 70+ (Top Exh)", 70, 999),
    ]:
        _print_a_row(lbl, df_a[(df_a["disc_tech"] >= lo_b) & (df_a["disc_tech"] <= hi_b)])
    print("-" * len(hdr_a))
    for lbl, lo_b, hi_b in [
        ("Smooth Tech: <50 (Knife)", 0, 49),
        ("Smooth Tech: 50–59", 50, 59),
        ("Smooth Tech: 60–69", 60, 69),
        ("Smooth Tech: 70+ (Top Exh)", 70, 999),
    ]:
        _print_a_row(lbl, df_a[(df_a["sm_tech"] >= lo_b) & (df_a["sm_tech"] <= hi_b)])

    # =========================================================================
    # PRINT TEST B & TEST B2 (DISCRETE BASELINE vs SMOOTH CONTINUOUS)
    # =========================================================================
    def _print_b_table(title: str, df_sub: pd.DataFrame) -> None:
        print("\n" + "=" * 124)
        print(title)
        print("=" * 124)
        hdr_b = (
            f"{'Conviction Bucket':22s} | "
            f"{'DISC N':>6s} {'90dWin':>7s} {'90dMed':>7s} {'90d>SPY':>7s} {'90dMAE':>7s} {'180dMed':>7s} {'180>SPY':>7s} || "
            f"{'SMTH N':>6s} {'90dWin':>7s} {'90dMed':>7s} {'90d>SPY':>7s} {'90dMAE':>7s} {'180dMed':>7s} {'180>SPY':>7s}"
        )
        print(hdr_b)
        print("-" * len(hdr_b))
        for lbl, lo_b, hi_b in [
            ("<50 (Pass / Trap)", 0, 49),
            ("50–59 (B Tier)", 50, 59),
            ("60–69 (A- Tier)", 60, 69),
            ("70+ (A+ Top Tier)", 70, 999),
        ]:
            md = _agg_metrics(df_sub[(df_sub["disc_conv"] >= lo_b) & (df_sub["disc_conv"] <= hi_b)])
            ms = _agg_metrics(df_sub[(df_sub["sm_conv"] >= lo_b) & (df_sub["sm_conv"] <= hi_b)])
            print(
                f"{lbl:22s} | "
                f"{md['n']:6,d} {_fmt(md['w90']):>7s} {_fmt(md['m90'], True):>7s} {_fmt(md['b90']):>7s} {_fmt(md['mae90'], True):>7s} {_fmt(md['m180'], True):>7s} {_fmt(md['b180']):>7s} || "
                f"{ms['n']:6,d} {_fmt(ms['w90']):>7s} {_fmt(ms['m90'], True):>7s} {_fmt(ms['b90']):>7s} {_fmt(ms['mae90'], True):>7s} {_fmt(ms['m180'], True):>7s} {_fmt(ms['b180']):>7s}"
            )

    print("\nNOTE (Survivorship Bias): Test B / Test B2 uses current constituents only; interpret cross-bucket spreads & MAE deltas, not raw returns.")
    _print_b_table(
        f"TEST B — PIT COMBINED CONVICTION (DISCRETE vs SMOOTH) — ALL PULLBACKS ({pit_min_dt.date()}–{d_dates[-1].date()})",
        df_b,
    )
    _print_b_table(
        f"TEST B2 — ACTIONABLE PULLBACKS ONLY (2X–4X DCA | DISCRETE vs SMOOTH | N={len(df_b2):,})",
        df_b2,
    )

    # =========================================================================
    # PRINT 3-SIGNAL ABLATION TABLE (SMOOTH CONTINUOUS)
    # =========================================================================
    print("\n" + "=" * 124)
    print("3-SIGNAL ABLATION TABLE — SMOOTH CONTINUOUS EXHAUSTION MARGINAL DELTAS (ON 3X/4X SIGNALS)")
    print("=" * 124)
    hdr_ab = (
        f"{'Sub-Component':26s} | {'N(On)':>6s} | {'Win90 On':>8s} {'Win90 Off':>9s} {'dWin':>7s} | "
        f"{'Med90 On':>8s} {'Med90 Off':>9s} {'dMed':>7s} | {'MAE90 On':>8s} {'MAE90 Off':>9s} {'dMAE':>7s} | {'Verdict'}"
    )
    print(hdr_ab)
    print("-" * len(hdr_ab))
    wv_i, ws_i, wp_i = EXH_WEIGHTS
    print(f"Active Smooth Exhaustion Weights (dca_engine.EXH_WEIGHTS): {wv_i}/{ws_i}/{wp_i} (sum={sum(EXH_WEIGHTS)})")
    for cname, mask in [
        (f"1. Vol-Absorb (0-{wv_i} >0)", df_a["pts_vol_sm"] > 0),
        (f"2. RS-Sec (0-{ws_i} >={ws_i // 2})", df_a["pts_rs_sec_sm"] >= (ws_i // 2)),
        (f"3. RS-SPY (0-{wp_i} >={wp_i // 2})", df_a["pts_rs_spy_sm"] >= (wp_i // 2)),
        ("-> Exhausted (20+)", df_a["sm_exh"] >= 20),
        ("-> High Exh (28+)", df_a["sm_exh"] >= 28),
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
    # PRINT TEST C — 4-REGIME ROBUSTNESS CHECK (DISCRETE vs SMOOTH, INCL. 2022 BEAR)
    # =========================================================================
    print("\n" + "=" * 124)
    print("TEST C — 4-REGIME ROBUSTNESS CHECK: DISCRETE vs SMOOTH (2015–2019 | 2020–2021 | 2022 BEAR | 2023–2026)")
    print("=" * 124)
    regimes = [
        ("2015–2019", (df_a["year"] >= 2015) & (df_a["year"] <= 2019)),
        ("2020–2021", (df_a["year"] >= 2020) & (df_a["year"] <= 2021)),
        ("2022 (Bear)", df_a["year"] == 2022),
        ("2023–2026", (df_a["year"] >= 2023) & (df_a["year"] <= 2026)),
    ]
    hdr_c1 = (
        f"{'Regime':13s} | {'State':20s} | "
        f"{'DISC N':>6s} {'90dWin':>7s} {'90dMed':>7s} {'90dMAE':>7s} || "
        f"{'SMTH N':>6s} {'90dWin':>7s} {'90dMed':>7s} {'90dMAE':>7s}"
    )
    print(hdr_c1)
    print("-" * len(hdr_c1))
    for rname, rmask in regimes:
        sub_r = df_a[rmask]
        for st, slbl in [
            ("Falling Knife", "Falling Knife (<10)"),
            ("Stabilizing", "Stabilizing (10–19)"),
            ("Exhausted", "Exhausted (20+)"),
        ]:
            md = _agg_metrics(sub_r[sub_r["disc_state"] == st])
            ms = _agg_metrics(sub_r[sub_r["sm_state"] == st])
            print(
                f"{rname:13s} | {slbl:20s} | "
                f"{md['n']:6,d} {_fmt(md['w90']):>7s} {_fmt(md['m90'], True):>7s} {_fmt(md['mae90'], True):>7s} || "
                f"{ms['n']:6,d} {_fmt(ms['w90']):>7s} {_fmt(ms['m90'], True):>7s} {_fmt(ms['mae90'], True):>7s}"
            )
        print("-" * len(hdr_c1))

    # =========================================================================
    # PRINT 1-WEEK SCORE STABILITY CHECK (DISCRETE vs SMOOTH)
    # =========================================================================
    print("\n" + "=" * 124)
    print("1-WEEK SCORE STABILITY CHECK — CONSECUTIVE ELIGIBLE WEEKS (MEDIAN / P95 / MAX |DELTA|)")
    print("=" * 124)
    hdr_st = f"{'Metric (|Score_t - Score_{t-1}|)':42s} | {'N':>9s} | {'Median':>8s} {'P95':>8s} {'Max':>8s}"
    print(hdr_st)
    print("-" * len(hdr_st))
    for lbl, chunks in [
        ("Tech 1w |Delta| — Discrete (All weeks)", d_tech_disc_all),
        ("Tech 1w |Delta| — Smooth   (All weeks)", d_tech_sm_all),
        ("Tech 1w |Delta| — Discrete (<1% move)", d_tech_disc_smv),
        ("Tech 1w |Delta| — Smooth   (<1% move)", d_tech_sm_smv),
        ("Conv 1w |Delta| — Discrete (All weeks)", d_conv_disc_all),
        ("Conv 1w |Delta| — Smooth   (All weeks)", d_conv_sm_all),
        ("Conv 1w |Delta| — Discrete (<1% move)", d_conv_disc_smv),
        ("Conv 1w |Delta| — Smooth   (<1% move)", d_conv_sm_smv),
    ]:
        arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
        if len(arr):
            print(f"{lbl:42s} | {len(arr):9,d} | {np.median(arr):8.1f} {np.percentile(arr, 95):8.1f} {np.max(arr):8d}")
        else:
            print(f"{lbl:42s} | {0:9d} |        -        -        -")

    # =========================================================================
    # 3-WAY EXHAUSTION WEIGHT ABLATION (A: legacy 16/10/10 vs B: live 12/12/12 vs C: 10/13/13)
    # =========================================================================
    print("\n" + "=" * 124)
    print("3-WAY EXHAUSTION WEIGHT ABLATION — A: Legacy (16/10/10) vs B: Live (12/12/12) vs C: RS-Tilted (10/13/13)")
    print("=" * 124)

    # 1. Test A (3X/4X) — BOTH 90d & 180d
    print("\n[1] Test A (3X/4X | 2015–2026) — Exhaustion State Buckets (90d & 180d)")
    hdr_3a = (
        f"{'Scheme':24s} | {'Bucket':20s} | {'N':>6s} | "
        f"{'90d Win':>7s} {'90d Med':>7s} {'90d>SPY':>7s} {'90d MAE':>7s} | "
        f"{'180dWin':>7s} {'180dMed':>7s} {'180>SPY':>7s}"
    )
    print(hdr_3a)
    print("-" * len(hdr_3a))
    for sk, slbl, _, _, _ in EXH_SCHEMES:
        col = f"exh_{sk}"
        for blbl, bmask in [
            ("Falling Knife (<10)", df_a[col] < 10),
            ("Stabilizing (10–19)", (df_a[col] >= 10) & (df_a[col] <= 19)),
            ("Exhausted (20+)", df_a[col] >= 20),
            ("High Exh (28+)", df_a[col] >= 28),
        ]:
            m = _agg_metrics(df_a[bmask])
            print(
                f"{slbl:24s} | {blbl:20s} | {m['n']:6,d} | "
                f"{_fmt(m['w90']):>7s} {_fmt(m['m90'], True):>7s} {_fmt(m['b90']):>7s} {_fmt(m['mae90'], True):>7s} | "
                f"{_fmt(m['w180']):>7s} {_fmt(m['m180'], True):>7s} {_fmt(m['b180']):>7s}"
            )
        print("-" * len(hdr_3a))

    # 2. Test B2 (2X-4X Actionable Conviction) — BOTH 90d & 180d
    print("\n[2] Test B2 (2X–4X Actionable Pullbacks | PIT Conviction — 90d & 180d)")
    hdr_3b = (
        f"{'Scheme':24s} | {'Tier':16s} | {'N':>6s} | "
        f"{'90d Win':>7s} {'90d Med':>7s} {'90d>SPY':>7s} {'90d MAE':>7s} | "
        f"{'180dWin':>7s} {'180dMed':>7s} {'180>SPY':>7s}"
    )
    print(hdr_3b)
    print("-" * len(hdr_3b))
    for sk, slbl, _, _, _ in EXH_SCHEMES:
        col = f"conv_{sk}"
        for tlbl, lo_b, hi_b in [
            ("A+ (70+)", 70, 999),
            ("A- (60–69)", 60, 69),
            ("B  (50–59)", 50, 59),
            ("<50 (Pass)", 0, 49),
        ]:
            m = _agg_metrics(df_b2[(df_b2[col] >= lo_b) & (df_b2[col] <= hi_b)])
            print(
                f"{slbl:24s} | {tlbl:16s} | {m['n']:6,d} | "
                f"{_fmt(m['w90']):>7s} {_fmt(m['m90'], True):>7s} {_fmt(m['b90']):>7s} {_fmt(m['mae90'], True):>7s} | "
                f"{_fmt(m['w180']):>7s} {_fmt(m['m180'], True):>7s} {_fmt(m['b180']):>7s}"
            )
        print("-" * len(hdr_3b))

    # 3. 2022 Bear Regime (3X/4X)
    print("\n[3] 2022 Bear Regime Stress Test (3X/4X)")
    df_2022 = df_a[df_a["year"] == 2022]
    hdr_3c = f"{'Scheme':24s} | {'Bucket':20s} | {'N':>6s} | {'90d Win':>7s} {'90d Med':>7s} {'90d MAE':>7s}"
    print(hdr_3c)
    print("-" * len(hdr_3c))
    for sk, slbl, _, _, _ in EXH_SCHEMES:
        col = f"exh_{sk}"
        for blbl, bmask in [
            ("Falling Knife (<10)", df_2022[col] < 10),
            ("Stabilizing (10–19)", (df_2022[col] >= 10) & (df_2022[col] <= 19)),
            ("Exhausted (20+)", df_2022[col] >= 20),
        ]:
            m = _agg_metrics(df_2022[bmask])
            print(
                f"{slbl:24s} | {blbl:20s} | {m['n']:6,d} | "
                f"{_fmt(m['w90']):>7s} {_fmt(m['m90'], True):>7s} {_fmt(m['mae90'], True):>7s}"
            )
        print("-" * len(hdr_3c))

    # 4. 1-Week Stability (<1% move)
    print("\n[4] 1-Week Stability on <1% Weekly Price Moves (Median / P95 / Max |Delta|)")
    hdr_3s = f"{'Scheme':24s} | {'Score':6s} | {'N':>9s} | {'Median':>8s} {'P95':>8s} {'Max':>8s}"
    print(hdr_3s)
    print("-" * len(hdr_3s))
    for sk, slbl, _, _, _ in EXH_SCHEMES:
        for sc_lbl, chunks in [("Tech", d_tech_ab_smv[sk]), ("Conv", d_conv_ab_smv[sk])]:
            arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
            if len(arr):
                print(f"{slbl:24s} | {sc_lbl:6s} | {len(arr):9,d} | {np.median(arr):8.1f} {np.percentile(arr, 95):8.1f} {np.max(arr):8d}")
            else:
                print(f"{slbl:24s} | {sc_lbl:6s} | {0:9d} |        -        -        -")
        print("-" * len(hdr_3s))

    _print_honest_edge(df_a, df_b, univ_fwd)


def _honest_edge_row(df: pd.DataFrame, univ_fwd: dict[int, np.ndarray], h: int, hold_weeks: int) -> dict | None:
    """
    One trade per ticker at a time (a new signal counts only after the previous hold has ended),
    measured as excess over SPY and over the same-date eligible universe. No trading costs.
    """
    if df is None or df.empty:
        return None
    df = df.sort_values(["j", "ti"])
    keep = []
    for _, g in df.groupby("j", sort=False):
        last = -10**9
        for idx, ti in zip(g.index, g["ti"].values):
            if ti - last >= hold_weeks:
                keep.append(idx)
                last = ti
    d = df.loc[keep]
    r = d[f"r{h}"].astype(float)
    spy = d[f"spy{h}"].astype(float)
    uni = pd.Series(univ_fwd[h][d["ti"].values.astype(int)], index=d.index)
    ok = r.notna() & spy.notna() & uni.notna()
    if ok.sum() == 0:
        return None
    ex = (r - spy)[ok]
    edge = (r - uni)[ok]
    return {
        "n": int(ok.sum()),
        "weeks": int(d.loc[ok, "ti"].nunique()),
        "beat": float((ex > 0).mean() * 100.0),
        "med_ex": float(ex.median() * 100.0),
        "mean_ex": float(ex.mean() * 100.0),
        "edge": float(edge.mean() * 100.0),
    }


def _print_honest_edge(df_a: pd.DataFrame, df_b: pd.DataFrame, univ_fwd: dict[int, np.ndarray]) -> None:
    """
    The only numbers in this script that speak to whether a signal has an edge. The tables above
    use raw returns and overlapping 4-week-cooldown samples, which flatter every bucket in a rising
    market; they are diagnostics, not performance claims (see review 9, signal backtest).
    """
    print("\n" + "=" * 124)
    print("HONEST EDGE SUMMARY — ONE TRADE PER TICKER AT A TIME, EXCESS OVER SPY AND OVER RANDOM STOCKS ON THE SAME DATES")
    print("=" * 124)
    hdr = f"{'Bucket':34s} | {'Hold':>4s} | {'N':>6s} {'Weeks':>6s} | {'Beat SPY':>8s} {'Med ex':>7s} {'Mean ex':>8s} | {'Edge vs same-date stocks':>24s}"
    print(hdr)
    print("-" * len(hdr))
    groups = []
    if df_a is not None and not df_a.empty:
        groups.append(("Test A: all 3X/4X", df_a))
        for st in ("Falling Knife", "Stabilizing", "Exhausted"):
            groups.append((f"Test A: {st}", df_a[df_a["sm_state"] == st]))
    if df_b is not None and not df_b.empty:
        cb = df_b["sm_conv"].astype(float)
        for lbl, m in (("<50", cb < 50), ("50-59", (cb >= 50) & (cb < 60)), ("60-69", (cb >= 60) & (cb < 70)), ("70+ (A+ tier)", cb >= 70)):
            groups.append((f"Test B: Conviction {lbl}", df_b[m]))
    for lbl, g in groups:
        for h, hw in ((90, 13), (180, 26)):
            r = _honest_edge_row(g, univ_fwd, h, hw)
            if r is None:
                continue
            print(f"{lbl:34s} | {str(h) + 'd':>4s} | {r['n']:6,d} {r['weeks']:6,d} | {r['beat']:7.1f}% {r['med_ex']:+6.1f}% {r['mean_ex']:+7.1f}% | {r['edge']:+23.1f}%")
    print("-" * len(hdr))
    print("Read the last column: a signal picks stocks only if it beats random stocks bought the same week.")
    print("Same-day signals share one market move, so Weeks, not N, is closer to the real sample size.")
    print("Survivorship: today's constituents only, so every column is still flattered.")


if __name__ == "__main__":
    main()
