r"""
Backtest & Validation Audit for the Strictly Causal Monthly Bear Market Signal (1995-present).

1. Ensures `data/bear_indices.pkl` (^GSPC, ^NDX, ^RUT, ^DJI; 1995-01-01 -> today, 1d bars)
   and `data/macro_assets.pkl` (^TNX, ^IRX, DX-Y.NYB, GLD, CL=F; 2014-06-01 -> today, 1d bars)
   exist with valid schemas (NEVER inner-joining macro_assets onto bear_indices).
2. Resamples bear_indices strictly via `resample("ME")` on daily closes, excluding the unclosed
   current month from confirmed signals.
3. Audits the Monthly Bear Signal (CLEAR / WARNING / BEAR: 2+ consecutive completed months
   below 10M SMA with trailing 12M drawdown <= -10%; exit to CLEAR on close >= 10M SMA):
     - Major bears: 2000, 2008, 2020, 2022 (trigger date, entry DD, remaining DD avoided)
     - Corrections: 2011, 2015, 2018, 2025 (false-positive episodes & months)
     - Full 1995-present episode log + causal B&H vs Cash-on-BEAR CAGR/MaxDD
     - Live confirmed completed-month state + intra-month daily preview
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yfinance as yf

from macro_pulse import (
    BEAR_INDEX_NAMES,
    BEAR_INDEX_ORDER,
    BEAR_INDEX_PROXY,
    build_market_pulse,
    compute_monthly_bear_states,
    resample_completed_monthly,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
BEAR_INDICES_PATH = os.path.join(DATA_DIR, "bear_indices.pkl")
MACRO_ASSETS_PATH = os.path.join(DATA_DIR, "macro_assets.pkl")

REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]
MACRO_SYMBOLS = ["^TNX", "^IRX", "DX-Y.NYB", "GLD", "CL=F"]

MAJOR_BEARS = [
    ("2000", "2000-01-01", "2003-03-31"),
    ("2008", "2007-06-01", "2009-06-30"),
    ("2020", "2020-01-01", "2020-06-30"),
    ("2022", "2021-11-01", "2023-01-31"),
]

CORRECTIONS = [
    ("2011", "2011-05-01", "2012-03-31"),
    ("2015", "2015-05-01", "2016-05-31"),
    ("2018", "2018-09-01", "2019-04-30"),
    ("2025", "2025-01-01", "2025-07-31"),
]


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce single-level [Open, High, Low, Close, Volume], tz-naive ascending DatetimeIndex."""
    out = df[[c for c in REQUIRED_COLS if c in df.columns]].dropna(subset=["Close"]).copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    for c in REQUIRED_COLS:
        if c not in out.columns:
            out[c] = 0.0 if c == "Volume" else out["Close"]
    return out[REQUIRED_COLS].astype(float)


def _download_ohlcv_dict(symbols: list[str], start: str) -> dict[str, pd.DataFrame]:
    end = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        symbols,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        threads=True,
        progress=False,
        group_by="ticker",
    )
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    for sym in symbols:
        if isinstance(raw.columns, pd.MultiIndex):
            if sym not in raw.columns.get_level_values(0):
                continue
            sub = raw[sym]
        else:
            sub = raw
        norm = _normalize_ohlcv_df(sub)
        if not norm.empty:
            out[sym] = norm
    return out


def _is_cache_valid(cache: object, expected_keys: list[str], min_start_year: int, max_stale_days: int = 4) -> bool:
    if not isinstance(cache, dict):
        return False
    today = pd.Timestamp.today().normalize()
    for k in expected_keys:
        df = cache.get(k)
        if not isinstance(df, pd.DataFrame) or df.empty:
            return False
        if list(df.columns) != REQUIRED_COLS:
            return False
        if df.index.tz is not None or not df.index.is_monotonic_increasing or df.index.has_duplicates:
            return False
        if df.index[0].year > min_start_year:
            return False
        if (today - df.index[-1]).days > max_stale_days:
            return False
    return True


def ensure_macro_caches(force_refresh: bool = False, allow_network: bool = True) -> tuple[dict, dict]:
    os.makedirs(DATA_DIR, exist_ok=True)
    bear_indices = pd.read_pickle(BEAR_INDICES_PATH) if os.path.exists(BEAR_INDICES_PATH) else None
    macro_assets = pd.read_pickle(MACRO_ASSETS_PATH) if os.path.exists(MACRO_ASSETS_PATH) else None

    need_bear = force_refresh or not _is_cache_valid(bear_indices, BEAR_INDEX_ORDER, min_start_year=1996)
    need_macro = force_refresh or not _is_cache_valid(macro_assets, MACRO_SYMBOLS, min_start_year=2015)

    if need_bear and allow_network:
        print(f"Downloading daily bear_indices ({', '.join(BEAR_INDEX_ORDER)}) 1995-01-01 -> today...")
        downloaded = _download_ohlcv_dict(BEAR_INDEX_ORDER, "1995-01-01")
        if len(downloaded) == len(BEAR_INDEX_ORDER):
            bear_indices = downloaded
            pd.to_pickle(bear_indices, BEAR_INDICES_PATH)
            print(f"Saved {BEAR_INDICES_PATH}")
        elif bear_indices is None:
            raise RuntimeError("Failed to download bear_indices and no cache exists.")

    if need_macro and allow_network:
        print(f"Downloading daily macro_assets ({', '.join(MACRO_SYMBOLS)}) 2014-06-01 -> today...")
        downloaded_m = _download_ohlcv_dict(MACRO_SYMBOLS, "2014-06-01")
        if len(downloaded_m) == len(MACRO_SYMBOLS):
            macro_assets = downloaded_m
            pd.to_pickle(macro_assets, MACRO_ASSETS_PATH)
            print(f"Saved {MACRO_ASSETS_PATH}")
        elif macro_assets is None:
            raise RuntimeError("Failed to download macro_assets and no cache exists.")

    if bear_indices is None or macro_assets is None:
        raise RuntimeError("Missing bear_indices.pkl or macro_assets.pkl and network disabled.")
    return bear_indices, macro_assets


def _extract_episodes(st_df: pd.DataFrame) -> list[dict]:
    episodes = []
    in_bear = False
    start_dt = None
    for dt, row in st_df.iterrows():
        st = row["state"]
        if st == "BEAR" and not in_bear:
            in_bear = True
            start_dt = dt
        elif st != "BEAR" and in_bear:
            in_bear = False
            sub = st_df.loc[start_dt:dt]
            episodes.append({
                "start": start_dt,
                "exit": dt,
                "months": len(sub) - 1,
                "entry_close": float(st_df.loc[start_dt, "close"]),
                "exit_close": float(st_df.loc[dt, "close"]),
                "min_close": float(sub["close"].min()),
            })
    if in_bear and start_dt is not None:
        sub = st_df.loc[start_dt:]
        episodes.append({
            "start": start_dt,
            "exit": None,
            "months": len(sub),
            "entry_close": float(st_df.loc[start_dt, "close"]),
            "exit_close": None,
            "min_close": float(sub["close"].min()),
        })
    return episodes


def run_audit(bear_indices: dict, macro_assets: dict) -> int:
    print("=" * 92)
    print("MONTHLY BEAR MARKET SIGNAL AUDIT (1995 - PRESENT, STRICTLY CAUSAL)")
    print("Rule: BEAR = 2+ consecutive completed months < 10M SMA AND trailing 12M DD <= -10%")
    print("      WARNING = monthly close < 10M SMA (unconfirmed) | CLEAR = monthly close >= 10M SMA")
    print("=" * 92)

    # 1. Schema & Independence verification
    print("\n[1] CACHE SCHEMA & INDEPENDENCE CHECK")
    for sym in BEAR_INDEX_ORDER:
        df = bear_indices[sym]
        assert list(df.columns) == REQUIRED_COLS, f"{sym} bad columns: {df.columns}"
        assert df.index.tz is None and df.index.is_monotonic_increasing and not df.index.has_duplicates
        comp_m, latest_dt, latest_c = resample_completed_monthly(df)
        print(
            f"  bear_indices[{sym:5s}] ({BEAR_INDEX_PROXY[sym]}): {len(df):4d} daily bars "
            f"({df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')}) | "
            f"{len(comp_m):3d} completed ME bars (last={comp_m.index[-1].strftime('%Y-%m-%d')})"
        )
    for sym in MACRO_SYMBOLS:
        df = macro_assets[sym]
        assert list(df.columns) == REQUIRED_COLS, f"{sym} bad columns: {df.columns}"
        assert df.index.tz is None and df.index.is_monotonic_increasing and not df.index.has_duplicates
        print(
            f"  macro_assets[{sym:8s}]: {len(df):4d} daily bars "
            f"({df.index[0].strftime('%Y-%m-%d')} -> {df.index[-1].strftime('%Y-%m-%d')})"
        )

    # 2. Major Bear Markets Audit
    print("\n[2] MAJOR BEAR MARKETS AUDIT (2000, 2008, 2020, 2022)")
    print(f"  {'Index':<12} {'Cycle':<6} {'Peak->Trough':<18} {'Trigger':<10} {'Entry DD':>9} {'Rem DD Avoided':>15}")
    print("  " + "-" * 78)

    all_states: dict[str, pd.DataFrame] = {}
    for sym in BEAR_INDEX_ORDER:
        comp_m, _, _ = resample_completed_monthly(bear_indices[sym])
        st_df = compute_monthly_bear_states(comp_m)
        all_states[sym] = st_df

        for label, s_dt, e_dt in MAJOR_BEARS:
            sub = st_df.loc[s_dt:e_dt]
            pk_dt = sub["close"].idxmax()
            pk_px = float(sub.loc[pk_dt, "close"])
            post_pk = sub.loc[pk_dt:]
            tr_dt = post_pk["close"].idxmin()
            tr_px = float(post_pk.loc[tr_dt, "close"])
            pk_tr_dd = (tr_px / pk_px - 1.0) * 100.0

            bears = post_pk[post_pk["state"] == "BEAR"]
            if bears.empty:
                bears = sub[sub["state"] == "BEAR"]

            if bears.empty:
                trig_s = "MISS"
                ent_s = "N/A"
                rem_s = "0.0%"
            else:
                b_dt = bears.index[0]
                b_px = float(sub.loc[b_dt, "close"])
                ent_dd = (b_px / pk_px - 1.0) * 100.0
                rem_min = float(sub.loc[b_dt:tr_dt, "close"].min()) if b_dt <= tr_dt else b_px
                rem_dd = (rem_min / b_px - 1.0) * 100.0
                trig_s = b_dt.strftime("%Y-%m-%d")
                ent_s = f"{ent_dd:+.1f}%"
                rem_s = f"{rem_dd:+.1f}%"

            idx_lbl = f"{sym} ({BEAR_INDEX_PROXY[sym]})"
            pk_tr_str = f"{pk_dt.strftime('%y-%m')}->{tr_dt.strftime('%y-%m')} ({pk_tr_dd:.0f}%)"
            print(f"  {idx_lbl:<12} {label:<6} {pk_tr_str:<18} {trig_s:<10} {ent_s:>9} {rem_s:>15}")

    # 3. Corrections False-Positive Audit
    print("\n[3] CORRECTIONS FALSE-POSITIVE AUDIT (2011, 2015, 2018, 2025)")
    print(f"  {'Index':<12} {'2011 (BEAR/WARN)':>18} {'2015 (BEAR/WARN)':>18} {'2018 (BEAR/WARN)':>18} {'2025 (BEAR/WARN)':>18}")
    print("  " + "-" * 86)
    for sym in BEAR_INDEX_ORDER:
        st_df = all_states[sym]
        cols = []
        for _, s_dt, e_dt in CORRECTIONS:
            sub = st_df.loc[s_dt:e_dt]
            nb = int((sub["state"] == "BEAR").sum())
            nw = int((sub["state"] == "WARNING").sum())
            cols.append(f"{nb:2d} mo / {nw:2d} mo")
        idx_lbl = f"{sym} ({BEAR_INDEX_PROXY[sym]})"
        print(f"  {idx_lbl:<12} {cols[0]:>18} {cols[1]:>18} {cols[2]:>18} {cols[3]:>18}")

    # 4. Full Episode Log & Strategy Comparison
    print("\n[4] FULL 1995-PRESENT EPISODE LOG & STRATEGY PERFORMANCE (CAUSAL T+1)")
    for sym in BEAR_INDEX_ORDER:
        st_df = all_states[sym]
        eps = _extract_episodes(st_df)
        ep_strs = [
            f"{e['start'].strftime('%Y-%m')}->{e['exit'].strftime('%Y-%m') if e['exit'] else 'NOW'}({e['months']}m)"
            for e in eps
        ]
        m = st_df["close"]
        rets = m.pct_change().fillna(0.0)
        in_mkt = (st_df["state"].shift(1) != "BEAR")
        strat_rets = rets.where(in_mkt, 0.0)

        start_idx = 12
        bh_eq = (1.0 + rets.iloc[start_idx:]).cumprod()
        st_eq = (1.0 + strat_rets.iloc[start_idx:]).cumprod()
        yrs = (m.index[-1] - m.index[start_idx]).days / 365.25
        bh_cagr = (bh_eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
        st_cagr = (st_eq.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
        bh_mdd = ((bh_eq / bh_eq.cummax() - 1.0).min()) * 100.0
        st_mdd = ((st_eq / st_eq.cummax() - 1.0).min()) * 100.0
        bear_pct = (st_df["state"].iloc[start_idx:] == "BEAR").mean() * 100.0

        print(f"  {sym} ({BEAR_INDEX_PROXY[sym]}): {len(eps)} BEAR episodes | Time in BEAR={bear_pct:.1f}%")
        print(f"    B&H CAGR={bh_cagr:.2f}% MaxDD={bh_mdd:.1f}%  |  Cash-on-BEAR CAGR={st_cagr:.2f}% MaxDD={st_mdd:.1f}%")
        print(f"    Episodes: {', '.join(ep_strs)}")

    # 5. Live Signal & Full Market Pulse Integration Verification
    print("\n[5] LIVE SIGNAL & MACRO_PULSE.BUILD_MARKET_PULSE VERIFICATION")
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl")) if os.path.exists(os.path.join(DATA_DIR, "sniper_close.pkl")) else pd.DataFrame()
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl")) if os.path.exists(os.path.join(DATA_DIR, "benchmarks.pkl")) else {}
    vix_s = pd.read_pickle(os.path.join(DATA_DIR, "vix.pkl")) if os.path.exists(os.path.join(DATA_DIR, "vix.pkl")) else None
    sector_etfs = pd.read_pickle(os.path.join(DATA_DIR, "sector_etfs.pkl")) if os.path.exists(os.path.join(DATA_DIR, "sector_etfs.pkl")) else None
    meta_p = os.path.join(DATA_DIR, "universe_meta.csv")
    sector_map = {}
    if os.path.exists(meta_p):
        sp_meta = pd.read_csv(meta_p)
        sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))

    pulse = build_market_pulse(
        s_close=s_close,
        benchmarks=benchmarks,
        bear_indices=bear_indices,
        macro_assets=macro_assets,
        vix_s=vix_s,
        sector_etfs=sector_etfs,
        sector_map=sector_map,
        directory=None,
    )

    expected_keys = {
        "as_of", "vix", "climate", "temperature", "bear_signal",
        "sentiment", "breadth", "sectors", "index_zones", "cross_assets",
    }
    assert set(pulse.keys()) == expected_keys, f"Unexpected keys: {set(pulse.keys())}"
    json.dumps(pulse, allow_nan=False)  # Strict JSON check (zero NaN/Inf)

    bs = pulse["bear_signal"]
    print(f"  Aggregate Bear Status: {bs['status']} (confirmed month-end: {bs['as_of_month']})")
    print(f"  {bs['preview_note']}")
    for proxy in ("SPY", "QQQ", "IWM", "DIA"):
        row = bs[proxy]
        print(
            f"    {proxy} ({row['symbol']}): state={row['state']} ({row['months_in_state']}mo since {row['since']}) | "
            f"close={row['close']} vs 10M={row['sma_10m']} ({row['vs_sma10_pct']:+.2f}%) | "
            f"preview={row['preview_state']} @ {row['preview_date']} ({row['preview_close']})"
        )

    print(f"  VIX: {pulse['vix']} | Climate: {pulse['climate']['state']} since {pulse['climate']['since']}")
    print(f"  Temperature: {pulse['temperature']['status']} since {pulse['temperature']['since']}")
    print(f"  Sentiment: now={pulse['sentiment']['now']['score']} ({pulse['sentiment']['now']['label']}), 1y_ago={pulse['sentiment']['year_ago']['score']}")
    print(f"  Breadth: {pulse['breadth']}")
    ca_txt = ", ".join(f"{k}={v['price']}" for k, v in pulse["cross_assets"].items())
    print(f"  Cross-Assets: {ca_txt}")

    # Empty/None resilience check
    empty_pulse = build_market_pulse(pd.DataFrame(), {}, None, None)
    assert set(empty_pulse.keys()) == expected_keys
    json.dumps(empty_pulse, allow_nan=False)
    print("  Empty/None optional cache fallback + strict JSON (allow_nan=False): PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Monthly Bear Signal and Macro Pulse caches")
    parser.add_argument("--refresh", action="store_true", help="Force re-download bear_indices and macro_assets")
    parser.add_argument("--no-network", action="store_true", help="Use cached pickles only")
    args = parser.parse_args()

    bear_indices, macro_assets = ensure_macro_caches(
        force_refresh=args.refresh,
        allow_network=not args.no_network,
    )
    return run_audit(bear_indices, macro_assets)


if __name__ == "__main__":
    sys.exit(main())
