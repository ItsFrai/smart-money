r"""
Smart Money Screener — Interactive Deep-Value Compounder, Relative Valuation & Macro GUI (513 Stocks).

Just run:
    python c:\Smart_Money\smart_money_sniper.py

Upgrades included:
  1. Full 513-stock valuation cache (true full-S&P sector & sub-industry medians, refreshed daily).
  2. Sub-industry peer comparison (e.g., Semiconductors vs Semiconductors, Software vs Software).
  3. Balance-sheet, earnings-contraction & data-anomaly Value-Trap Guard (separate from Cyclical Traps).
  4. True 4-year historical self-valuation bands (P/E percentile & median + P/S + P/FCF) & clean Financials ROE scoring.
  5. Point-in-time historical factor validation summary embedded in the dashboard.
  6. Unslop-crafted quiet graphite dashboard UI (4px grid, sentence case, tabular figures, interactive SVG chart & valuation band).
"""

from datetime import datetime
import json
import os
import subprocess
import sys
import webbrowser
import numpy as np
import pandas as pd
import yfinance as yf

from backtest_engine import compute_rsi, compute_sma
from fetch_valuations import load_or_fetch_full_valuations
from sniper_backtest import build_point_in_time_fundamentals

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

MIN_REV_GROWTH = 0.00
MIN_OP_MARGIN = 0.15
MIN_FCF_MARGIN = 0.10
MIN_FIN_ROE = 0.10
MIN_DRAWDOWN = -0.15
DUPLICATE_SHARE_CLASSES = {"GOOG", "FOX", "NWS"}


def _norm_idx(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def auto_refresh_prices_and_fundamentals() -> None:
    """Auto-refresh fundamentals weekly (>7d) and daily prices once per trading day."""
    fund_path = os.path.join(DATA_DIR, "fundamentals.pkl")
    close_path = os.path.join(DATA_DIR, "sniper_close.pkl")
    open_path = os.path.join(DATA_DIR, "sniper_open.pkl")
    high_path = os.path.join(DATA_DIR, "sniper_high.pkl")
    low_path = os.path.join(DATA_DIR, "sniper_low.pkl")
    vol_path = os.path.join(DATA_DIR, "sniper_volume.pkl")
    bench_path = os.path.join(DATA_DIR, "benchmarks.pkl")

    if os.path.exists(fund_path):
        age_days = (datetime.now().timestamp() - os.path.getmtime(fund_path)) / 86400.0
        if age_days > 7.0:
            print("Refreshing weekly fundamentals from Yahoo Finance...")
            try:
                subprocess.run([sys.executable, os.path.join(BASE_DIR, "fetch_fundamentals.py"), "--force"], check=True)
            except Exception as e:
                print(f"  (Skipped fundamentals refresh: {e})")

    s_close = pd.read_pickle(close_path)
    last_cached = s_close.index[-1].normalize()
    now_dt = pd.Timestamp.now()
    today = now_dt.normalize()
    # Before market close (4:30 PM), latest completed trading close is the previous weekday
    if today.weekday() == 5:
        expected_latest = today - pd.Timedelta(days=1)
    elif today.weekday() == 6:
        expected_latest = today - pd.Timedelta(days=2)
    elif now_dt.hour < 16 or (now_dt.hour == 16 and now_dt.minute < 30):
        expected_latest = today - pd.Timedelta(days=3 if today.weekday() == 0 else 1)
    else:
        expected_latest = today
    if last_cached >= expected_latest:
        return

    tickers = list(s_close.columns)
    start_dt = "2014-06-01"
    end_dt = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Updating daily prices for {len(tickers)} stocks + benchmarks through {today.date()}...")
    try:
        b_raw = yf.download(["SPY", "QQQ", "SHY", "^IRX", "^VIX"], start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
        if b_raw is None or b_raw.empty:
            return
        b_close = _norm_idx(b_raw["Close"])
        spy_cal = b_close["SPY"].dropna().index
        pd.to_pickle({
            "open": _norm_idx(b_raw["Open"]).reindex(spy_cal),
            "high": _norm_idx(b_raw["High"]).reindex(spy_cal),
            "low": _norm_idx(b_raw["Low"]).reindex(spy_cal),
            "close": b_close.reindex(spy_cal),
            "volume": _norm_idx(b_raw["Volume"]).reindex(spy_cal),
        }, bench_path)

        o_parts, h_parts, l_parts, c_parts, v_parts = [], [], [], [], []
        for i in range(0, len(tickers), 50):
            batch = tickers[i : i + 50]
            raw = yf.download(tickers=batch, start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
            if raw is None or raw.empty:
                continue
            for field, bucket in [("Open", o_parts), ("High", h_parts), ("Low", l_parts), ("Close", c_parts), ("Volume", v_parts)]:
                sub = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: batch[0]})
                if isinstance(sub, pd.Series):
                    sub = sub.to_frame(name=batch[0])
                bucket.append(_norm_idx(sub))

        new_open = pd.concat(o_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_high = pd.concat(h_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_low = pd.concat(l_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_close = pd.concat(c_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        new_vol = pd.concat(v_parts, axis=1).reindex(spy_cal).loc[:, lambda d: ~d.columns.duplicated()].reindex(columns=tickers)
        non_pos = (new_close <= 0) | (new_open <= 0)
        new_open, new_high, new_low, new_close = new_open.mask(non_pos), new_high.mask(non_pos), new_low.mask(non_pos), new_close.mask(non_pos)
        r = new_close.pct_change(fill_method=None)
        spikes = (r > 1.50) | (r < -0.80)
        if spikes.values.any():
            new_open, new_high, new_low, new_close = new_open.mask(spikes), new_high.mask(spikes), new_low.mask(spikes), new_close.mask(spikes)
        new_open.to_pickle(open_path)
        new_high.to_pickle(high_path)
        new_low.to_pickle(low_path)
        new_close.to_pickle(close_path)
        new_vol.to_pickle(vol_path)

        sec_path = os.path.join(DATA_DIR, "sector_etfs.pkl")
        sec_syms = ["XLK", "XLF", "XLV", "XLY", "XLC", "XLI", "XLP", "XLE", "XLU", "XLRE", "XLB"]
        sec_raw = yf.download(sec_syms, start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
        if sec_raw is not None and not sec_raw.empty:
            pd.to_pickle({f.lower(): _norm_idx(sec_raw[f]).reindex(spy_cal) for f in ("Open", "High", "Low", "Close", "Volume")}, sec_path)
    except Exception as e:
        print(f"  (Using cached prices through {last_cached.date()}: {e})")


def compute_macro_snapshot(benchmarks: dict, s_close: pd.DataFrame, sma200: pd.DataFrame, dd252: pd.DataFrame) -> dict:
    b_c = benchmarks["close"]
    spy = b_c["SPY"].dropna()
    qqq = b_c["QQQ"].dropna()
    irx = b_c["^IRX"].dropna() if "^IRX" in b_c.columns else pd.Series([4.0])

    spy_px = float(spy.iloc[-1])
    spy_200 = float(spy.rolling(200).mean().iloc[-1])
    spy_dd = float(spy_px / spy.rolling(252).max().iloc[-1] - 1.0)
    spy_vs200 = spy_px / spy_200 - 1.0

    qqq_px = float(qqq.iloc[-1])
    qqq_200 = float(qqq.rolling(200).mean().iloc[-1])
    qqq_dd = float(qqq_px / qqq.rolling(252).max().iloc[-1] - 1.0)
    qqq_vs200 = qqq_px / qqq_200 - 1.0

    last_c = s_close.iloc[-1]
    last_s200 = sma200.iloc[-1]
    valid_b = last_c.notna() & last_s200.notna()
    breadth_above_200 = float((last_c[valid_b] > last_s200[valid_b]).mean())
    pct_in_bear = float((dd252.iloc[-1].dropna() <= -0.20).mean())
    tbill_rate = float(irx.iloc[-1])

    if spy_vs200 < 0 and breadth_above_200 < 0.45:
        regime = "Broad market fear"
        guidance = "Most of the market is below its 200-day average. Scale in slowly in tranches and stick to clean balance sheets."
        tone = "negative"
    elif pct_in_bear >= 0.35 or qqq_dd <= -0.10 or breadth_above_200 < 0.55:
        regime = "Tech & growth pullback"
        guidance = "SPY is holding near highs while tech and growth stocks have sold off deeply — good setup for picking individual bargains."
        tone = "caution"
    else:
        regime = "Healthy uptrend"
        guidance = "Most stocks are trending up. Be picky and wait for clear discounts vs. peers and multi-year history."
        tone = "positive"

    return {
        "as_of": str(s_close.index[-1].date()),
        "spy_px": round(spy_px, 2),
        "spy_dd": round(spy_dd * 100, 1),
        "spy_vs200": round(spy_vs200 * 100, 1),
        "qqq_px": round(qqq_px, 2),
        "qqq_dd": round(qqq_dd * 100, 1),
        "qqq_vs200": round(qqq_vs200 * 100, 1),
        "breadth_200": round(breadth_above_200 * 100, 1),
        "pct_bear": round(pct_in_bear * 100, 1),
        "tbill": round(tbill_rate, 2),
        "regime": regime,
        "guidance": guidance,
        "tone": tone,
    }


def compute_historical_self_bands(
    s_close: pd.DataFrame,
    fund_df: pd.DataFrame,
    val_df: pd.DataFrame,
    tickers: list[str],
) -> dict[str, dict]:
    """Build true 3-4Y daily implied P/E, P/S, and P/FCF distributions per ticker from lagged annual financials."""
    cal_idx = s_close.index[s_close.index >= (s_close.index[-1] - pd.Timedelta(days=1460))]
    cal = pd.DataFrame({"date": cal_idx.astype("datetime64[ns]")})
    sub_close = s_close.loc[cal_idx]

    grouped = {t: g.sort_values("available_date").copy() for t, g in fund_df.groupby("ticker")}
    bands: dict[str, dict] = {}

    for t in tickers:
        if t not in grouped or t not in sub_close.columns or val_df.empty or t not in val_df.index:
            continue
        shares = float(val_df.at[t, "shares_out"]) if "shares_out" in val_df.columns and pd.notna(val_df.at[t, "shares_out"]) else np.nan
        if not np.isfinite(shares) or shares <= 0:
            continue
        fx = float(val_df.at[t, "fx_to_usd"]) if ("fx_to_usd" in val_df.columns and pd.notna(val_df.at[t, "fx_to_usd"]) and float(val_df.at[t, "fx_to_usd"]) > 0) else 1.0
        g = grouped[t]
        g["available_date"] = pd.to_datetime(g["available_date"]).astype("datetime64[ns]")
        m = pd.merge_asof(
            cal,
            g[["available_date", "revenue", "net_income", "fcf"]],
            left_on="date",
            right_on="available_date",
            direction="backward",
        )
        px_s = sub_close[t].values
        mcap_s = px_s * shares
        ni_s = m["net_income"].values * fx
        rev_s = m["revenue"].values * fx
        fcf_s = m["fcf"].values * fx

        out = {}
        # Historical P/E band (only set pe_cur if latest day actually has positive net income!)
        valid_pe = np.isfinite(mcap_s) & np.isfinite(ni_s) & (ni_s > 0)
        if valid_pe.sum() >= 120:
            pe_arr = np.clip(mcap_s[valid_pe] / ni_s[valid_pe], 2.0, 150.0)
            p5, p50, p95 = float(np.percentile(pe_arr, 5)), float(np.median(pe_arr)), float(np.percentile(pe_arr, 95))
            if p95 > p5:
                out["pe_low"], out["pe_med"], out["pe_high"] = p5, p50, p95
                if bool(valid_pe[-1]):
                    out["pe_cur"] = float(pe_arr[-1])
                out["pe_arr"] = pe_arr

        # Historical P/S band (only set ps_cur if latest day has valid positive revenue)
        valid_ps = np.isfinite(mcap_s) & np.isfinite(rev_s) & (rev_s > 0)
        if valid_ps.sum() >= 120:
            ps_arr = np.clip(mcap_s[valid_ps] / rev_s[valid_ps], 0.1, 80.0)
            p5, p50, p95 = float(np.percentile(ps_arr, 5)), float(np.median(ps_arr)), float(np.percentile(ps_arr, 95))
            if p95 > p5:
                out["ps_low"], out["ps_med"], out["ps_high"] = p5, p50, p95
                if bool(valid_ps[-1]):
                    out["ps_cur"] = float(ps_arr[-1])
                out["ps_arr"] = ps_arr

        # Historical P/FCF band (only set pfcf_cur if latest day actually has positive FCF — never stale prior-year FCF!)
        valid_pf = np.isfinite(mcap_s) & np.isfinite(fcf_s) & (fcf_s > 0)
        if valid_pf.sum() >= 120:
            pf_arr = np.clip(mcap_s[valid_pf] / fcf_s[valid_pf], 2.0, 150.0)
            p5, p50, p95 = float(np.percentile(pf_arr, 5)), float(np.median(pf_arr)), float(np.percentile(pf_arr, 95))
            if p95 > p5:
                out["pfcf_low"], out["pfcf_med"], out["pfcf_high"] = p5, p50, p95
                if bool(valid_pf[-1]):
                    out["pfcf_cur"] = float(pf_arr[-1])
                out["pfcf_arr"] = pf_arr

        if out:
            bands[t] = out
    return bands


def build_dashboard_html(payload: dict, standalone_local: bool = True) -> str:
    """
    Build Unslop-crafted interactive HTML dashboard.
    Direction: Quiet, exact, skeptical institutional desk ledger.
    4px spacing grid, quiet graphite chrome, sentence case, tabular mono figures,
    two focused visual moments (interactive 9m chart + 4Y historical valuation band).
    """
    data_json = json.dumps(payload, separators=(",", ":"))
    if standalone_local:
        theme_css = """
        :root {
          --bg: #141415;
          --surface: #0f0f10;
          --card: #19191b;
          --raised: #232325;
          --border: rgba(237, 237, 237, 0.08);
          --border-strong: rgba(237, 237, 237, 0.15);
          --fg: #ededed;
          --fg-2: #a1a1a6;
          --fg-3: #85858b;
          --accent: #d4a359;
          --pos: #4cc38a;
          --neg: #e5484d;
          --warn: #e5a93b;
          --top-hl: inset 0 1px 0 rgba(255, 255, 255, 0.08);
          --grid-line: rgba(237, 237, 237, 0.07);
        }
        """
        fonts_tag = """<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">"""
        tailwind_tag = ""
    else:
        theme_css = """
        :root {
          --bg: var(--background);
          --surface: color-mix(in srgb, var(--foreground) 3%, var(--card));
          --card: var(--card);
          --raised: color-mix(in srgb, var(--primary) 10%, var(--card));
          --border: var(--border);
          --border-strong: var(--card-border);
          --fg: var(--foreground);
          --fg-2: var(--muted-foreground);
          --fg-3: var(--muted-foreground);
          --accent: var(--primary);
          --pos: var(--success);
          --neg: var(--error);
          --warn: var(--warning);
          --top-hl: inset 0 1px 0 color-mix(in srgb, var(--foreground) 8%, transparent);
          --grid-line: var(--border);
        }
        """
        fonts_tag = ""
        tailwind_tag = '<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Smart Money Screener — {payload['macro']['as_of']}</title>
{fonts_tag}
{tailwind_tag}
<style>
{theme_css}
*, *::before, *::after {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--fg); }}
body {{
  font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  font-size: 14px;
  line-height: 20px;
  font-weight: 400;
  -webkit-font-smoothing: antialiased;
}}
.mono {{ font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace; font-variant-numeric: tabular-nums; }}
.num {{ font-variant-numeric: tabular-nums; text-align: right; }}
.ease {{ transition: color 140ms cubic-bezier(0.22, 1, 0.36, 1), background-color 140ms cubic-bezier(0.22, 1, 0.36, 1), border-color 140ms cubic-bezier(0.22, 1, 0.36, 1), opacity 160ms cubic-bezier(0.22, 1, 0.36, 1); }}

.shell {{ max-width: 1520px; margin: 0 auto; padding: 24px; }}

/* Top bar */
.topbar {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 16px; min-height: 44px; padding-bottom: 20px; border-bottom: 1px solid var(--border);
}}
.brand {{ display: flex; align-items: center; gap: 12px; }}
.brand-mark {{
  width: 24px; height: 24px; border-radius: 6px; background: var(--card); border: 1px solid var(--border-strong);
  display: grid; place-items: center; color: var(--accent);
}}
.brand-title {{ font-size: 18px; line-height: 24px; font-weight: 500; margin: 0; letter-spacing: 0; }}
.brand-meta {{ font-size: 12px; line-height: 16px; color: var(--fg-3); margin-top: 2px; }}

.top-actions {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
.regime-tag {{
  display: inline-flex; align-items: center; gap: 8px; height: 32px; padding: 0 12px;
  border-radius: 8px; background: var(--card); border: 1px solid var(--border);
  font-size: 13px; color: var(--fg);
}}
.dot {{ width: 6px; height: 6px; border-radius: 999px; flex-shrink: 0; }}
.dot-pos {{ background: var(--pos); }}
.dot-warn {{ background: var(--warn); }}
.dot-neg {{ background: var(--neg); }}
.dot-muted {{ background: var(--fg-3); }}

.btn-quiet {{
  display: inline-flex; align-items: center; gap: 8px; height: 32px; padding: 0 12px;
  border-radius: 8px; background: var(--card); border: 1px solid var(--border);
  color: var(--fg-2); font-size: 13px; font-family: inherit; cursor: pointer;
}}
.btn-quiet:hover {{ background: var(--raised); color: var(--fg); border-color: var(--border-strong); }}
.btn-quiet:focus-visible, input:focus-visible, select:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

/* Macro strip */
.macro-section {{ margin-top: 20px; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }}
@media (max-width: 960px) {{ .macro-section {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.stat-card {{
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 20px; display: flex; flex-direction: column; gap: 8px;
}}
.stat-lbl {{ font-size: 12px; line-height: 16px; color: var(--fg-3); }}
.stat-val {{ font-size: 28px; line-height: 32px; font-weight: 500; letter-spacing: -0.01em; }}
.stat-sub {{ font-size: 12px; line-height: 16px; color: var(--fg-2); }}

.desk-note {{
  margin-top: 12px; padding: 12px 16px; border-radius: 8px; background: var(--card);
  border: 1px solid var(--border); font-size: 13px; line-height: 20px; color: var(--fg-2);
  display: flex; align-items: baseline; justify-content: space-between; gap: 16px; flex-wrap: wrap;
}}

/* Collapsible Validation Proof Drawer */
.proof-drawer {{
  margin-top: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 20px; display: none;
}}
.proof-drawer.open {{ display: block; }}
.proof-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 12px; flex-wrap: wrap; }}
.proof-title {{ font-size: 15px; font-weight: 500; margin: 0; }}
.proof-sub {{ font-size: 12px; color: var(--fg-3); }}

/* Toolbar */
.toolbar {{
  margin-top: 24px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
}}
.search-wrap {{
  position: relative; flex: 1; min-width: 220px; max-width: 340px;
}}
.search-icon {{
  position: absolute; left: 12px; top: 50%; transform: translateY(-50%);
  color: var(--fg-3); pointer-events: none; display: flex;
}}
.search-input {{
  width: 100%; height: 36px; padding: 0 36px 0 36px; border-radius: 8px;
  background: var(--card); border: 1px solid var(--border); color: var(--fg);
  font-size: 13px; font-family: inherit;
}}
.search-input::placeholder {{ color: var(--fg-3); }}
.keycap {{
  position: absolute; right: 8px; top: 50%; transform: translateY(-50%);
  height: 20px; min-width: 20px; padding: 0 6px; border-radius: 4px;
  border: 1px solid var(--border-strong); background: var(--raised);
  color: var(--fg-3); font-size: 11px; line-height: 18px; text-align: center;
  pointer-events: none;
}}
.ctrl-select {{
  height: 36px; padding: 0 12px; border-radius: 8px;
  background: var(--card); border: 1px solid var(--border); color: var(--fg);
  font-size: 13px; font-family: inherit; cursor: pointer;
}}
.toggle-chip {{
  display: inline-flex; align-items: center; gap: 8px; height: 36px; padding: 0 12px;
  border-radius: 8px; background: var(--card); border: 1px solid var(--border);
  font-size: 13px; color: var(--fg-2); cursor: pointer; user-select: none;
}}
.toggle-chip input {{ accent-color: var(--accent); margin: 0; cursor: pointer; }}
.toggle-chip.checked {{ color: var(--fg); border-color: var(--border-strong); }}
.result-meta {{ margin-left: auto; font-size: 12px; color: var(--fg-3); }}

/* Main Split Workspace */
.workspace {{
  margin-top: 16px; display: grid;
  grid-template-columns: minmax(0, 1.55fr) minmax(380px, 1fr);
  gap: 16px; align-items: start;
}}
@media (max-width: 1120px) {{ .workspace {{ grid-template-columns: 1fr; }} }}

.panel {{
  background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
}}
.tbl-scroll {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
thead th {{
  text-align: left; height: 40px; padding: 0 12px; border-bottom: 1px solid var(--border);
  color: var(--fg-3); font-weight: 400; font-size: 12px; white-space: nowrap;
  cursor: pointer; user-select: none;
}}
thead th.num {{ text-align: right; }}
thead th:hover {{ color: var(--fg); }}
thead th.sorted {{ color: var(--fg); font-weight: 500; }}

tbody td {{
  height: 44px; padding: 0 12px; border-bottom: 1px solid var(--border); white-space: nowrap;
  color: var(--fg);
}}
tbody tr:last-child td {{ border-bottom: none; }}
tbody tr.row-item {{ cursor: pointer; }}
tbody tr.row-item:hover td {{ background: rgba(237, 237, 237, 0.03); }}
tbody tr.row-item.active td {{
  background: var(--raised);
  box-shadow: var(--top-hl);
}}
tbody tr.row-item.active td:first-child {{
  box-shadow: inset 2px 0 0 var(--accent), var(--top-hl);
}}

.tkr-cell {{ display: flex; flex-direction: column; justify-content: center; gap: 2px; }}
.tkr-sym {{ font-weight: 600; font-size: 13px; line-height: 16px; color: var(--fg); display: flex; align-items: center; gap: 6px; }}
.tkr-sub {{ font-size: 11px; line-height: 14px; color: var(--fg-3); max-width: 160px; overflow: hidden; text-overflow: ellipsis; }}

.zone-cell {{ display: inline-flex; align-items: center; gap: 8px; font-size: 12px; color: var(--fg-2); }}
.flag-mark {{ font-size: 11px; color: var(--neg); font-weight: 400; }}
.pos {{ color: var(--pos); }}
.neg {{ color: var(--neg); }}
.warn {{ color: var(--warn); }}
.muted {{ color: var(--fg-3); }}
.sec-txt {{ color: var(--fg-2); }}

/* Sticky Inspector Panel */
.inspector {{
  position: sticky; top: 20px; padding: 20px;
}}
.insp-head {{
  display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
  padding-bottom: 16px; border-bottom: 1px solid var(--border);
}}
.insp-ticker {{ font-size: 24px; line-height: 28px; font-weight: 500; display: flex; align-items: baseline; gap: 12px; }}
.insp-price {{ font-size: 18px; color: var(--fg-2); font-weight: 400; }}
.insp-sub {{ font-size: 12px; line-height: 16px; color: var(--fg-3); margin-top: 4px; }}
.insp-score-box {{ text-align: right; }}
.insp-score-lbl {{ font-size: 11px; color: var(--fg-3); }}
.insp-score-val {{ font-size: 20px; line-height: 24px; font-weight: 500; color: var(--accent); }}

/* Moment 1: Chart */
.moment-block {{ margin-top: 16px; }}
.moment-head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }}
.moment-title {{ font-size: 12px; color: var(--fg-2); font-weight: 500; }}
.moment-legend {{ display: flex; gap: 12px; font-size: 11px; color: var(--fg-3); }}
.chart-box {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px 12px 8px 12px; position: relative;
}}
.chart-readout {{
  position: absolute; top: 8px; left: 12px; font-size: 11px; color: var(--fg-2);
  pointer-events: none;
}}

/* Moment 2: 4Y Valuation Band Gauge */
.band-box {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px;
}}
.band-track-wrap {{ position: relative; height: 28px; margin: 12px 0 8px 0; }}
.band-rail {{
  position: absolute; left: 0; right: 0; top: 12px; height: 4px; border-radius: 4px;
  background: var(--border-strong);
}}
.band-iqr {{
  position: absolute; top: 12px; height: 4px; border-radius: 4px;
  background: rgba(212, 163, 89, 0.35);
}}
.band-tick {{
  position: absolute; top: 6px; width: 2px; height: 16px; background: var(--fg-3); transform: translateX(-50%);
}}
.band-peer {{
  position: absolute; top: 5px; width: 2px; height: 18px; background: var(--fg-2); transform: translateX(-50%);
}}
.band-dot {{
  position: absolute; top: 8px; width: 12px; height: 12px; border-radius: 999px;
  background: var(--accent); border: 2px solid var(--surface); transform: translateX(-50%);
}}
.band-scale {{ display: flex; justify-content: space-between; font-size: 11px; color: var(--fg-3); }}

/* 4-cell Metric Grid */
.kv-grid {{
  margin-top: 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
}}
.kv-card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 12px; display: flex; flex-direction: column; gap: 4px;
}}
.kv-lbl {{ font-size: 11px; line-height: 14px; color: var(--fg-3); }}
.kv-val {{ font-size: 15px; line-height: 20px; font-weight: 500; }}
.kv-sub {{ font-size: 12px; line-height: 16px; color: var(--fg-2); }}

/* Research Checklist */
.check-list {{
  margin: 16px 0 0 0; padding: 16px 0 0 0; list-style: none;
  border-top: 1px solid var(--border); display: flex; flex-direction: column; gap: 8px;
}}
.check-item {{
  display: grid; grid-template-columns: 16px 1fr; gap: 8px; align-items: start;
  font-size: 12px; line-height: 18px; color: var(--fg-2);
}}
.check-item strong {{ color: var(--fg); font-weight: 500; }}

.foot-credit {{
  margin-top: 24px; padding-top: 16px; border-top: 1px solid var(--border);
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  font-size: 12px; color: var(--fg-3);
}}
</style>
</head>
<body>
<div class="shell">
  <!-- Top Bar -->
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 17l6-6 4 4 8-8"/><path d="M17 7h4v4"/></svg>
      </div>
      <div>
        <h1 class="brand-title">Smart Money Screener</h1>
        <div class="brand-meta mono" id="headerMeta"></div>
      </div>
    </div>
    <div class="top-actions">
      <div class="regime-tag" id="regimeTag"></div>
      <button type="button" class="btn-quiet ease" id="btnProof" aria-expanded="false">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/></svg>
        <span>Factor backtest</span>
      </button>
    </div>
  </header>

  <!-- Macro Strip (4 compact number-only stat cards) -->
  <section class="macro-section" id="macroCards" aria-label="Macro market snapshot"></section>
  <div class="desk-note" id="deskNote"></div>

  <!-- Collapsible Point-in-Time Factor Backtest Drawer -->
  <section class="proof-drawer" id="proofDrawer" aria-label="Point-in-time factor validation"></section>

  <!-- Filter Toolbar -->
  <section class="toolbar" aria-label="Screener filters">
    <div class="search-wrap">
      <span class="search-icon" aria-hidden="true">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>
      </span>
      <input id="qSearch" class="search-input ease" type="text" placeholder="Search ticker or industry" autocomplete="off" />
      <span class="keycap mono">/</span>
    </div>
    <select id="sectorSel" class="ctrl-select ease" aria-label="Filter by sector"><option value="ALL">All sectors</option></select>
    <select id="zoneSel" class="ctrl-select ease" aria-label="Filter by support zone">
      <option value="ALL">All technical zones</option>
      <option value="SUPPORT">At or approaching support</option>
      <option value="OVERSOLD">Oversold (RSI &lt; 40)</option>
      <option value="MA200">Near 200d average</option>
    </select>
    <label class="toggle-chip ease checked" id="lblCyc"><input id="hideCyc" type="checkbox" checked /><span>Hide cyclical traps</span></label>
    <label class="toggle-chip ease checked" id="lblVal"><input id="hideVal" type="checkbox" checked /><span>Hide balance-sheet traps</span></label>
    <label class="toggle-chip ease" id="lblPeers"><input id="peersOnly" type="checkbox" /><span>Cheaper than peers</span></label>
    <span class="result-meta mono" id="countMeta"></span>
  </section>

  <!-- Main Workspace -->
  <main class="workspace">
    <div class="panel">
      <div class="tbl-scroll">
        <table>
          <thead>
            <tr>
              <th data-k="ticker">Ticker</th>
              <th class="num" data-k="price">Price</th>
              <th class="num" data-k="off_52wh">52w draw</th>
              <th class="num" data-k="fwd_pe">Fwd P/E</th>
              <th class="num" data-k="vs_peers_pe">vs Peers</th>
              <th class="num" data-k="vs_self_val">vs 4Y self</th>
              <th class="num" data-k="fcf_yield">FCF yield</th>
              <th class="num" data-k="net_debt_ebitda">Debt/EB</th>
              <th class="num" data-k="rev_gr">Rev gr</th>
              <th data-k="zone">Support zone</th>
              <th class="num sorted" data-k="score">Score</th>
            </tr>
          </thead>
          <tbody id="rowsBody"></tbody>
        </table>
      </div>
    </div>

    <aside class="panel inspector" id="detailPane" aria-label="Selected stock inspector"></aside>
  </main>

  <footer class="foot-credit">
    <span>Full-universe S&amp;P 500 + 10 growth leaders peer medians · Point-in-time lagged annual financials · Use arrows ↑ ↓ to step rows</span>
    <span class="mono">UI craft guided by unslop (CC BY 4.0)</span>
  </footer>
</div>

<script>
const PAYLOAD = {data_json};
let sortKey = 'score';
let sortDir = -1;
let filteredRows = [];
let selectedTicker = null;

const fmtNum = (v, suffix = '', dec = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${{Number(v).toFixed(dec)}}${{suffix}}`;
const fmtPct = (v, sign = false, dec = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${{sign && v > 0 ? '+' : ''}}${{Number(v).toFixed(dec)}}%`;
const fmtIntPct = (v, sign = false) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${{sign && v > 0 ? '+' : ''}}${{Math.round(Number(v))}}%`;

function renderHeaderAndMacro() {{
  const m = PAYLOAD.macro;
  const u = PAYLOAD.universe;
  document.getElementById('headerMeta').textContent = `${{u.total_scanned}} stocks scanned · ${{u.peer_groups}} peer groups · As of ${{m.as_of}}`;

  const dotCls = m.tone === 'positive' ? 'dot-pos' : (m.tone === 'caution' ? 'dot-warn' : 'dot-neg');
  document.getElementById('regimeTag').innerHTML = `<span class="dot ${{dotCls}}"></span><span>${{m.regime}}</span>`;

  const cards = [
    {{ lbl: 'SPY close', val: `$${{m.spy_px.toFixed(2)}}`, sub: `${{fmtPct(m.spy_vs200, true)}} vs 200d · ${{fmtPct(m.spy_dd)}} vs 52w high`, cls: m.spy_vs200 >= 0 ? 'pos' : 'neg' }},
    {{ lbl: 'QQQ close', val: `$${{m.qqq_px.toFixed(2)}}`, sub: `${{fmtPct(m.qqq_vs200, true)}} vs 200d · ${{fmtPct(m.qqq_dd)}} vs 52w high`, cls: m.qqq_vs200 >= 0 ? 'pos' : 'neg' }},
    {{ lbl: 'S&P breadth above 200d', val: `${{m.breadth_200.toFixed(1)}}%`, sub: `${{m.pct_bear.toFixed(1)}}% of stocks down 20% or more`, cls: m.breadth_200 >= 55 ? 'pos' : 'warn' }},
    {{ lbl: '3-month Treasury yield', val: `${{m.tbill.toFixed(2)}}%`, sub: 'Risk-free hurdle for free cash flow yield', cls: 'sec-txt' }},
  ];
  document.getElementById('macroCards').innerHTML = cards.map(c => `
    <div class="stat-card">
      <div class="stat-lbl">${{c.lbl}}</div>
      <div class="stat-val mono">${{c.val}}</div>
      <div class="stat-sub mono"><span class="${{c.cls}}">${{c.sub.split(' · ')[0]}}</span>${{c.sub.includes(' · ') ? ' · ' + c.sub.split(' · ')[1] : ''}}</div>
    </div>
  `).join('');

  document.getElementById('deskNote').innerHTML = `
    <span>${{m.guidance}}</span>
    <span class="mono muted">${{u.passed_gate}} discounted quality candidates · ${{u.clean_count}} clean · ${{u.cyc_count}} cyclical traps · ${{u.val_count}} balance-sheet traps</span>
  `;

  // Render Validation Proof Drawer
  const val = PAYLOAD.validation;
  const drawer = document.getElementById('proofDrawer');
  if (!val || !val.cohorts || !val.cohorts.length) {{
    drawer.innerHTML = `<div class="proof-sub">Validation summary not generated yet. Run validate_screener.py to compute point-in-time cohort returns.</div>`;
  }} else {{
    const rowsHtml = val.cohorts.map((c, idx) => `
      <tr style="${{idx === 0 ? 'background: var(--raised);' : ''}}">
        <td style="font-weight:${{idx === 0 ? 500 : 400}};">${{c.cohort}}</td>
        <td class="num mono muted">${{c.n}}</td>
        <td class="num mono ${{c.avg_6m >= val.spy_avg_6m ? 'pos' : 'sec-txt'}}">${{fmtPct(c.avg_6m, true)}}</td>
        <td class="num mono ${{c.alpha_6m >= 0 ? 'pos' : 'neg'}}">${{fmtPct(c.alpha_6m, true)}}</td>
        <td class="num mono">${{fmtPct(c.win_6m)}}</td>
        <td class="num mono ${{c.avg_12m !== null && c.avg_12m >= val.spy_avg_12m ? 'pos' : 'sec-txt'}}">${{fmtPct(c.avg_12m, true)}}</td>
        <td class="num mono ${{c.alpha_12m !== null && c.alpha_12m >= 0 ? 'pos' : 'neg'}}">${{fmtPct(c.alpha_12m, true)}}</td>
      </tr>
    `).join('');
    drawer.innerHTML = `
      <div class="proof-head">
        <h2 class="proof-title">Point-in-time factor validation (${{val.window}})</h2>
        <div class="proof-sub mono">${{val.months_tested}} monthly snapshots · SPY benchmark: ${{fmtPct(val.spy_avg_6m, true)}} avg 6m · ${{fmtPct(val.spy_avg_12m, true)}} avg 12m</div>
      </div>
      <div class="tbl-scroll">
        <table>
          <thead>
            <tr>
              <th>Cohort (lagged +65d annual financials, zero lookahead)</th>
              <th class="num">Signals</th>
              <th class="num">Avg 6m</th>
              <th class="num">6m vs SPY</th>
              <th class="num">6m win rate</th>
              <th class="num">Avg 12m</th>
              <th class="num">12m vs SPY</th>
            </tr>
          </thead>
          <tbody>${{rowsHtml}}</tbody>
        </table>
      </div>
    `;
  }}
}}

function initControls() {{
  const sectors = [...new Set(PAYLOAD.stocks.map(s => s.sector))].sort();
  const sel = document.getElementById('sectorSel');
  sectors.forEach(s => {{
    const o = document.createElement('option');
    o.value = s; o.textContent = s; sel.appendChild(o);
  }});

  const syncChip = (id, lbl) => {{
    document.getElementById(lbl).classList.toggle('checked', document.getElementById(id).checked);
  }};

  ['qSearch', 'sectorSel', 'zoneSel', 'hideCyc', 'hideVal', 'peersOnly'].forEach(id => {{
    document.getElementById(id).addEventListener('input', () => {{
      syncChip('hideCyc', 'lblCyc');
      syncChip('hideVal', 'lblVal');
      syncChip('peersOnly', 'lblPeers');
      renderTable();
    }});
  }});

  document.querySelectorAll('thead th[data-k]').forEach(th => {{
    th.addEventListener('click', () => {{
      const k = th.dataset.k;
      if (sortKey === k) sortDir *= -1;
      else {{
        sortKey = k;
        sortDir = ['ticker', 'zone', 'fwd_pe', 'vs_peers_pe', 'vs_self_val', 'off_52wh', 'net_debt_ebitda'].includes(k) ? 1 : -1;
      }}
      document.querySelectorAll('thead th').forEach(x => x.classList.remove('sorted'));
      th.classList.add('sorted');
      renderTable();
    }});
  }});

  const btnProof = document.getElementById('btnProof');
  btnProof.addEventListener('click', () => {{
    const open = document.getElementById('proofDrawer').classList.toggle('open');
    btnProof.setAttribute('aria-expanded', open ? 'true' : 'false');
  }});

  // Keyboard shortcuts: / focuses search, ArrowUp/ArrowDown steps selected stock
  document.addEventListener('keydown', (e) => {{
    const activeEl = document.activeElement;
    const typing = activeEl && (activeEl.tagName === 'INPUT' || activeEl.tagName === 'SELECT');
    if (e.key === '/' && !typing) {{
      e.preventDefault();
      document.getElementById('qSearch').focus();
    }} else if (e.key === 'Escape' && typing) {{
      activeEl.blur();
    }} else if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && !typing && filteredRows.length) {{
      e.preventDefault();
      const idx = filteredRows.findIndex(r => r.ticker === selectedTicker);
      const next = e.key === 'ArrowDown' ? Math.min(filteredRows.length - 1, idx + 1) : Math.max(0, idx - 1);
      selectStock(filteredRows[next].ticker);
    }}
  }});
}}

function zoneDotClass(zone) {{
  if (zone.startsWith('At support') || zone.startsWith('Approaching')) return 'dot-pos';
  if (zone.startsWith('Oversold') || zone.startsWith('At 200d')) return 'dot-warn';
  return 'dot-muted';
}}

function renderTable() {{
  const q = document.getElementById('qSearch').value.trim().toLowerCase();
  const sec = document.getElementById('sectorSel').value;
  const zn = document.getElementById('zoneSel').value;
  const hideCyc = document.getElementById('hideCyc').checked;
  const hideVal = document.getElementById('hideVal').checked;
  const peersOnly = document.getElementById('peersOnly').checked;

  filteredRows = PAYLOAD.stocks.filter(s => {{
    if (hideCyc && s.cyclical_trap) return false;
    if (hideVal && s.value_trap) return false;
    if (sec !== 'ALL' && s.sector !== sec) return false;
    if (peersOnly && (s.vs_peers_pe === null || s.vs_peers_pe >= 0)) return false;
    if (zn === 'SUPPORT' && !(s.zone.startsWith('At support') || s.zone.startsWith('Approaching'))) return false;
    if (zn === 'OVERSOLD' && !(s.rsi14 !== null && s.rsi14 < 40)) return false;
    if (zn === 'MA200' && !s.zone.includes('200d')) return false;
    if (q) {{
      const hay = `${{s.ticker}} ${{s.short_name}} ${{s.sector}} ${{s.industry}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});

  filteredRows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === 'string') return va.localeCompare(vb) * sortDir;
    return (va - vb) * sortDir;
  }});

  document.getElementById('countMeta').textContent = `${{filteredRows.length}} of ${{PAYLOAD.stocks.length}} shown`;

  const body = document.getElementById('rowsBody');
  if (!filteredRows.length) {{
    body.innerHTML = `<tr><td colspan="11" style="text-align:center; padding:32px; color:var(--fg-3);">No stocks match the current filters</td></tr>`;
    return;
  }}

  if (!selectedTicker || !filteredRows.some(r => r.ticker === selectedTicker)) {{
    selectedTicker = filteredRows[0].ticker;
  }}

  body.innerHTML = filteredRows.map(s => {{
    const peerCls = s.vs_peers_pe === null ? 'muted' : (s.vs_peers_pe <= -10 ? 'pos' : (s.vs_peers_pe > 15 ? 'neg' : 'sec-txt'));
    const selfCls = s.vs_self_val === null ? 'muted' : (s.vs_self_val <= -15 ? 'pos' : (s.vs_self_val > 15 ? 'neg' : 'sec-txt'));
    const fcfCls = s.fcf_yield === null ? 'muted' : (s.fcf_yield >= 5 ? 'pos' : (s.fcf_yield < 0 ? 'neg' : 'sec-txt'));
    const debtCls = s.net_debt_ebitda === null ? 'muted' : (s.net_debt_ebitda > 3.5 ? 'neg' : (s.net_debt_ebitda < 1.5 ? 'pos' : 'sec-txt'));
    const flagTxt = s.cyclical_trap ? '<span class="flag-mark mono">cyc</span>' : (s.value_trap ? '<span class="flag-mark mono">trap</span>' : '');
    return `
      <tr class="row-item ease ${{s.ticker === selectedTicker ? 'active' : ''}}" data-t="${{s.ticker}}">
        <td>
          <div class="tkr-cell">
            <span class="tkr-sym">${{s.ticker}} ${{flagTxt}}</span>
            <span class="tkr-sub">${{s.industry || s.sector}}</span>
          </div>
        </td>
        <td class="num mono">$${{s.price.toFixed(2)}}</td>
        <td class="num mono sec-txt">${{fmtPct(s.off_52wh, false, 0)}}</td>
        <td class="num mono">${{fmtNum(s.fwd_pe, 'x')}}</td>
        <td class="num mono ${{peerCls}}">${{fmtIntPct(s.vs_peers_pe, true)}}</td>
        <td class="num mono ${{selfCls}}">${{fmtIntPct(s.vs_self_val, true)}}</td>
        <td class="num mono ${{fcfCls}}">${{fmtPct(s.fcf_yield)}}</td>
        <td class="num mono ${{debtCls}}">${{s.is_fin ? 'Fin' : fmtNum(s.net_debt_ebitda, 'x')}}</td>
        <td class="num mono ${{s.rev_gr >= 15 ? 'pos' : 'sec-txt'}}">${{fmtIntPct(s.rev_gr, true)}}</td>
        <td><span class="zone-cell"><span class="dot ${{zoneDotClass(s.zone)}}"></span><span>${{s.zone}}</span></span></td>
        <td class="num mono" style="font-weight:500;">${{s.score.toFixed(1)}}</td>
      </tr>
    `;
  }}).join('');

  body.querySelectorAll('tr.row-item').forEach(tr => {{
    tr.addEventListener('click', () => selectStock(tr.dataset.t));
  }});

  renderDetail(filteredRows.find(r => r.ticker === selectedTicker) || filteredRows[0]);
}}

function selectStock(ticker) {{
  selectedTicker = ticker;
  document.querySelectorAll('#rowsBody tr.row-item').forEach(tr => {{
    tr.classList.toggle('active', tr.dataset.t === ticker);
  }});
  const s = filteredRows.find(r => r.ticker === ticker);
  if (s) renderDetail(s);
}}

function drawPriceChart(s) {{
  const pts = s.chart || [];
  const dates = s.chart_dates || [];
  if (pts.length < 3) return '<div class="muted" style="padding:24px; text-align:center;">Insufficient price history</div>';

  const W = 420, H = 176, padL = 12, padR = 48, padT = 24, padB = 22;
  const refs = [s.supp_6m, s.sma200].filter(v => v !== null && v !== undefined);
  const minV = Math.min(...pts, ...refs) * 0.97;
  const maxV = Math.max(...pts, ...refs) * 1.03;
  const span = Math.max(0.01, maxV - minV);
  const xAt = i => padL + (i / (pts.length - 1)) * (W - padL - padR);
  const yAt = v => padT + (1 - (v - minV) / span) * (H - padT - padB);

  const lineD = pts.map((v, i) => `${{i === 0 ? 'M' : 'L'}}${{xAt(i).toFixed(1)}},${{yAt(v).toFixed(1)}}`).join(' ');
  const areaD = `${{lineD}} L${{xAt(pts.length - 1).toFixed(1)}},${{(H - padB).toFixed(1)}} L${{padL}},${{(H - padB).toFixed(1)}} Z`;

  // 3 clean horizontal grid lines
  const gridTicks = [minV + span * 0.15, minV + span * 0.5, minV + span * 0.85];
  const gridSvg = gridTicks.map(v => {{
    const y = yAt(v).toFixed(1);
    return `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--grid-line)" stroke-width="1"/>
            <text x="${{W - padR + 6}}" y="${{(Number(y) + 3).toFixed(1)}}" fill="var(--fg-3)" font-size="10" class="mono">$${{v.toFixed(0)}}</text>`;
  }}).join('');

  const suppY = s.supp_6m ? yAt(s.supp_6m) : null;
  const smaY = s.sma200 ? yAt(s.sma200) : null;
  const lastX = xAt(pts.length - 1).toFixed(1);
  const lastY = yAt(pts[pts.length - 1]).toFixed(1);

  return `
    <div class="chart-box" id="chartWrap">
      <div class="chart-readout mono" id="chartReadout">${{s.ticker}} · 9m close $${{s.price.toFixed(2)}}</div>
      <svg id="priceSvg" viewBox="0 0 ${{W}} ${{H}}" style="width:100%; height:176px; display:block; cursor:crosshair;">
        <defs>
          <linearGradient id="priceFade" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--accent)" stop-opacity="0.18"/>
            <stop offset="100%" stop-color="var(--accent)" stop-opacity="0.0"/>
          </linearGradient>
        </defs>
        ${{gridSvg}}
        ${{smaY !== null ? `<line x1="${{padL}}" y1="${{smaY.toFixed(1)}}" x2="${{W - padR}}" y2="${{smaY.toFixed(1)}}" stroke="var(--fg-3)" stroke-dasharray="3 3" stroke-width="1"/>` : ''}}
        ${{suppY !== null ? `<line x1="${{padL}}" y1="${{suppY.toFixed(1)}}" x2="${{W - padR}}" y2="${{suppY.toFixed(1)}}" stroke="var(--pos)" stroke-dasharray="4 3" stroke-width="1.2" opacity="0.85"/>` : ''}}
        <path d="${{areaD}}" fill="url(#priceFade)"/>
        <path d="${{lineD}}" fill="none" stroke="var(--accent)" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>
        <circle id="hoverDot" cx="${{lastX}}" cy="${{lastY}}" r="3.5" fill="var(--accent)" stroke="var(--surface)" stroke-width="1.5"/>
        <line id="hoverGuide" x1="${{lastX}}" y1="${{padT}}" x2="${{lastX}}" y2="${{H - padB}}" stroke="var(--border-strong)" stroke-width="1" opacity="0"/>
        <text x="${{padL}}" y="${{H - 5}}" fill="var(--fg-3)" font-size="10" class="mono">${{dates[0] || ''}}</text>
        <text x="${{W - padR}}" y="${{H - 5}}" text-anchor="end" fill="var(--fg-3)" font-size="10" class="mono">${{dates[dates.length - 1] || ''}}</text>
      </svg>
    </div>
  `;
}}

function bindChartHover(s) {{
  const svg = document.getElementById('priceSvg');
  const readout = document.getElementById('chartReadout');
  const dot = document.getElementById('hoverDot');
  const guide = document.getElementById('hoverGuide');
  const pts = s.chart || [];
  const dates = s.chart_dates || [];
  if (!svg || pts.length < 3) return;

  const W = 420, H = 176, padL = 12, padR = 48, padT = 24, padB = 22;
  const refs = [s.supp_6m, s.sma200].filter(v => v !== null && v !== undefined);
  const minV = Math.min(...pts, ...refs) * 0.97;
  const maxV = Math.max(...pts, ...refs) * 1.03;
  const span = Math.max(0.01, maxV - minV);
  const xAt = i => padL + (i / (pts.length - 1)) * (W - padL - padR);
  const yAt = v => padT + (1 - (v - minV) / span) * (H - padT - padB);

  svg.addEventListener('mousemove', (e) => {{
    const rect = svg.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (relX - padL) / (W - padL - padR)));
    const idx = Math.round(frac * (pts.length - 1));
    const cx = xAt(idx).toFixed(1);
    const cy = yAt(pts[idx]).toFixed(1);
    dot.setAttribute('cx', cx);
    dot.setAttribute('cy', cy);
    guide.setAttribute('x1', cx);
    guide.setAttribute('x2', cx);
    guide.setAttribute('opacity', '1');
    readout.textContent = `${{dates[idx] || ''}} · $${{pts[idx].toFixed(2)}}`;
  }});
  svg.addEventListener('mouseleave', () => {{
    const last = pts.length - 1;
    dot.setAttribute('cx', xAt(last).toFixed(1));
    dot.setAttribute('cy', yAt(pts[last]).toFixed(1));
    guide.setAttribute('opacity', '0');
    readout.textContent = `${{s.ticker}} · 9m close $${{s.price.toFixed(2)}}`;
  }});
}}

function drawValuationBand(s) {{
  const curPe = s.trail_pe !== null ? s.trail_pe : s.fwd_pe;
  if (s.hist_pe_low === null || s.hist_pe_high === null || curPe === null) {{
    return `<div class="band-box"><div class="kv-lbl">4-year historical valuation band</div><div class="sec-txt" style="font-size:12px; margin-top:4px;">Price vs 3Y median: <span class="mono">${{fmtIntPct(s.vs_3y_price, true)}}</span> · Implied P/S vs self: <span class="mono">${{fmtIntPct(s.vs_self_ps, true)}}</span></div></div>`;
  }}
  const lo = Math.min(s.hist_pe_low, curPe, s.peer_pe || curPe) * 0.92;
  const hi = Math.max(s.hist_pe_high, curPe, s.peer_pe || curPe) * 1.05;
  const span = Math.max(1, hi - lo);
  const pct = v => Math.max(2, Math.min(98, ((v - lo) / span) * 100));

  const curP = pct(curPe);
  const medP = pct(s.hist_pe_med);
  const peerP = s.peer_pe ? pct(s.peer_pe) : null;
  const bandL = pct(s.hist_pe_low);
  const bandW = Math.max(2, pct(s.hist_pe_high) - bandL);

  return `
    <div class="band-box">
      <div style="display:flex; justify-content:space-between; align-items:baseline;">
        <span class="moment-title">4-year P/E valuation band</span>
        <span class="mono" style="font-size:12px; color:${{s.pe_pctile <= 25 ? 'var(--pos)' : (s.pe_pctile >= 75 ? 'var(--neg)' : 'var(--fg-2)')}};">
          ${{s.pe_pctile !== null ? `${{Math.round(s.pe_pctile)}}th percentile` : ''}}
        </span>
      </div>
      <div class="band-track-wrap">
        <div class="band-rail"></div>
        <div class="band-iqr" style="left:${{bandL.toFixed(1)}}%; width:${{bandW.toFixed(1)}}%;"></div>
        <div class="band-tick" style="left:${{medP.toFixed(1)}}%;" title="Own 4Y median P/E: ${{s.hist_pe_med}}x"></div>
        ${{peerP !== null ? `<div class="band-peer" style="left:${{peerP.toFixed(1)}}%;" title="${{s.peer_group}} median P/E: ${{s.peer_pe}}x"></div>` : ''}}
        <div class="band-dot" style="left:${{curP.toFixed(1)}}%;" title="Current Trailing P/E: ${{curPe}}x"></div>
      </div>
      <div class="band-scale mono">
        <span>4Y low ${{s.hist_pe_low.toFixed(1)}}x</span>
        <span>Self med ${{s.hist_pe_med.toFixed(1)}}x${{s.peer_pe ? ` · Peers ${{s.peer_pe.toFixed(1)}}x` : ''}}</span>
        <span>4Y high ${{s.hist_pe_high.toFixed(1)}}x</span>
      </div>
    </div>
  `;
}}

function renderDetail(s) {{
  const checks = [];
  if (s.cyclical_trap) {{
    checks.push({{ tone: 'neg', text: `<strong>Cyclical trap flag:</strong> ${{s.cyc_reason}}` }});
  }}
  if (s.value_trap) {{
    checks.push({{ tone: 'neg', text: `<strong>Balance-sheet or earnings flag:</strong> ${{s.val_reason}}` }});
  }}
  if (s.vs_peers_pe !== null) {{
    const t = s.vs_peers_pe <= -10 ? 'pos' : (s.vs_peers_pe > 15 ? 'warn' : 'muted');
    checks.push({{ tone: t, text: `<strong>${{s.peer_level}} peers (${{s.peer_group}}, n=${{s.peer_n}}):</strong> ${{fmtNum(s.fwd_pe, 'x')}} Fwd P/E vs ${{fmtNum(s.peer_pe, 'x')}} median (${{fmtIntPct(s.vs_peers_pe, true)}})` }});
  }}
  if (s.vs_self_val !== null) {{
    const t = s.vs_self_val <= -15 ? 'pos' : (s.vs_self_val > 15 ? 'neg' : 'muted');
    checks.push({{ tone: t, text: `<strong>Own 4-year history:</strong> ${{fmtIntPct(s.vs_self_val, true)}} vs own norm (price ${{fmtIntPct(s.vs_3y_price, true)}} vs 3Y median $${{s.med_3y_price.toFixed(2)}})` }});
  }}
  if (s.fwd_eps_growth !== null) {{
    const t = s.fwd_eps_growth >= 5 ? 'pos' : (s.fwd_eps_growth < -5 ? 'neg' : 'muted');
    checks.push({{ tone: t, text: `<strong>Forward earnings path:</strong> ${{fmtPct(s.fwd_eps_growth, true)}} Fwd EPS vs trailing EPS · revenue ${{fmtIntPct(s.rev_gr, true)}} YoY` }});
  }}
  checks.push({{ tone: s.dist_supp !== null && s.dist_supp <= 10 ? 'pos' : 'muted', text: `<strong>Support proximity:</strong> ${{s.zone}} · ${{fmtPct(s.dist_supp, true)}} vs 6m floor ($${{s.supp_6m ? s.supp_6m.toFixed(2) : '—'}}) · RSI(14) ${{fmtNum(s.rsi14)}}` }});

  document.getElementById('detailPane').innerHTML = `
    <div class="insp-head">
      <div>
        <div class="insp-ticker">
          <span>${{s.ticker}}</span>
          <span class="insp-price mono">$${{s.price.toFixed(2)}}</span>
        </div>
        <div class="insp-sub">${{s.short_name}} · ${{s.industry || s.sector}} · MCap ${{s.mcap_b ? '$' + s.mcap_b.toFixed(0) + 'B' : '—'}}</div>
      </div>
      <div class="insp-score-box">
        <div class="insp-score-lbl">Score</div>
        <div class="insp-score-val mono">${{s.score.toFixed(1)}}</div>
      </div>
    </div>

    <div class="moment-block">
      <div class="moment-head">
        <span class="moment-title">9-month price and support levels</span>
        <div class="moment-legend mono">
          <span style="color:var(--accent);">— Close</span>
          <span style="color:var(--fg-3);">-- 200d</span>
          <span style="color:var(--pos);">-- 6m floor</span>
        </div>
      </div>
      ${{drawPriceChart(s)}}
    </div>

    <div class="moment-block">${{drawValuationBand(s)}}</div>

    <div class="kv-grid">
      <div class="kv-card">
        <div class="kv-lbl">Fwd P/E vs ${{s.peer_level.toLowerCase()}}</div>
        <div class="kv-val mono">${{fmtNum(s.fwd_pe, 'x')}} <span class="muted" style="font-size:12px;">vs ${{fmtNum(s.peer_pe, 'x')}}</span></div>
        <div class="kv-sub mono ${{s.vs_peers_pe !== null && s.vs_peers_pe < 0 ? 'pos' : 'neg'}}">${{fmtIntPct(s.vs_peers_pe, true)}} vs ${{s.peer_group}}</div>
      </div>
      <div class="kv-card">
        <div class="kv-lbl">Balance sheet &amp; FCF</div>
        <div class="kv-val mono">${{s.is_fin ? `ROE ${{fmtPct(s.roe)}}` : `FCF ${{fmtPct(s.fcf_yield)}}`}}</div>
        <div class="kv-sub mono">${{s.is_fin ? `P/B ${{fmtNum(s.pb_ratio, 'x')}}` : `Net Debt/EBITDA ${{fmtNum(s.net_debt_ebitda, 'x')}}`}}</div>
      </div>
      <div class="kv-card">
        <div class="kv-lbl">Growth &amp; margins</div>
        <div class="kv-val mono">Rev ${{fmtIntPct(s.rev_gr, true)}}</div>
        <div class="kv-sub mono">Op ${{fmtPct(s.op_mgn)}} · Fwd EPS ${{fmtIntPct(s.fwd_eps_growth, true)}}</div>
      </div>
      <div class="kv-card">
        <div class="kv-lbl">Technical posture</div>
        <div class="kv-val mono">RSI ${{fmtNum(s.rsi14)}}</div>
        <div class="kv-sub mono">6m floor $${{s.supp_6m ? s.supp_6m.toFixed(2) : '—'}} · 200d $${{s.sma200 ? s.sma200.toFixed(2) : '—'}}</div>
      </div>
    </div>

    <ul class="check-list">
      ${{checks.map(c => `<li class="check-item"><span class="dot dot-${{c.tone === 'pos' ? 'pos' : (c.tone === 'neg' ? 'neg' : (c.tone === 'warn' ? 'warn' : 'muted'))}}" style="margin-top:6px;"></span><span>${{c.text}}</span></li>`).join('')}}
    </ul>
  `;

  bindChartHover(s);
}}

renderHeaderAndMacro();
initControls();
renderTable();
</script>
</body>
</html>
"""


def run_screener(open_browser: bool = True, start_server: bool = True, force_valuations: bool = False, offline: bool = False) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    offline = offline or ("--offline" in sys.argv)
    if not offline:
        auto_refresh_prices_and_fundamentals()

    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))
    sp_meta_path = os.path.join(DATA_DIR, "universe_meta.csv")
    if not os.path.exists(sp_meta_path):
        sp_meta_path = os.path.join(DATA_DIR, "sp500_meta.csv")
    sp_meta = pd.read_csv(sp_meta_path)
    crypto_set = set(sp_meta[sp_meta["AssetType"] == "crypto"]["Symbol"]) if "AssetType" in sp_meta.columns else {"BTC-USD", "ETH-USD", "SOL-USD"}

    # Upgrade 1: Full equity universe valuations (skip duplicate share classes & crypto!)
    all_tickers = [t for t in s_close.columns if t not in DUPLICATE_SHARE_CLASSES and t not in crypto_set]
    val_pkl = os.path.join(DATA_DIR, "valuations_full.pkl")
    if offline and os.path.exists(val_pkl):
        val_df = pd.read_pickle(val_pkl)
        if "ticker" in val_df.columns:
            val_df = val_df.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
    else:
        val_df = load_or_fetch_full_valuations(all_tickers, force=force_valuations)

    sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
    sector_map.update({
        "SHOP": "Information Technology", "MELI": "Consumer Discretionary", "SPOT": "Communication Services",
        "ASML": "Information Technology", "ARM": "Information Technology", "NET": "Information Technology",
        "SNOW": "Information Technology", "ZS": "Information Technology", "TEAM": "Information Technology",
        "DUOL": "Consumer Discretionary",
    })

    high_252 = s_close.rolling(252, min_periods=150).max()
    dd252 = s_close / high_252 - 1.0
    low_126 = s_close.rolling(126, min_periods=80).min()
    med_3y = s_close.rolling(756, min_periods=252).median()
    sma200 = compute_sma(s_close, 200)
    rsi14 = compute_rsi(s_close, 14)
    med_dv20 = (s_close * s_vol).rolling(20, min_periods=10).median()
    elig = s_close.notna() & (s_close > 5.0) & (med_dv20 > 10_000_000.0)
    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)

    # Build GAAP annual FCF & Revenue lookup (eliminates Yahoo info['freeCashflow'] levered-FCF bugs like MSFT/GOOGL/MELI/BHF!)
    latest_fund = fund_df.sort_values("fye").groupby("ticker").last() if not fund_df.empty else pd.DataFrame()
    last_close_row = s_close.iloc[-1]

    def _clean_eps_growth(fwd_eg: float, rg_ref: float, tpe: float, fpe: float) -> float:
        if not np.isfinite(fwd_eg):
            return np.nan
        # Cap Non-GAAP vs GAAP EPS distortion (e.g. high-SBC SaaS where trailing GAAP EPS is artificially tiny)
        if np.isfinite(tpe) and np.isfinite(fpe) and fpe > 0 and (tpe / fpe) > 2.0 and fwd_eg > 0:
            cap_g = max((rg_ref * 1.5 if np.isfinite(rg_ref) and rg_ref > 0 else 0.15), 0.25)
            return min(fwd_eg, cap_g)
        return float(np.clip(fwd_eg, -0.60, 1.00))

    def _live_metrics(t: str, row_v) -> dict:
        px_l = float(last_close_row[t]) if (t in last_close_row.index and pd.notna(last_close_row[t])) else np.nan
        fx = float(row_v["fx_to_usd"]) if ("fx_to_usd" in row_v and pd.notna(row_v["fx_to_usd"]) and float(row_v["fx_to_usd"]) > 0) else 1.0
        sh = float(row_v["shares_out"]) if ("shares_out" in row_v and pd.notna(row_v["shares_out"]) and float(row_v["shares_out"]) > 0) else np.nan
        feps = float(row_v["fwd_eps"]) if ("fwd_eps" in row_v and pd.notna(row_v["fwd_eps"]) and float(row_v["fwd_eps"]) > 0) else np.nan
        teps = float(row_v["trail_eps"]) if ("trail_eps" in row_v and pd.notna(row_v["trail_eps"]) and float(row_v["trail_eps"]) > 0) else np.nan

        mcap_c = float(row_v["mcap"]) if ("mcap" in row_v and pd.notna(row_v["mcap"]) and float(row_v["mcap"]) > 0) else np.nan
        mcap_l = (px_l * sh) if (np.isfinite(px_l) and np.isfinite(sh) and px_l > 0) else mcap_c
        # Sanity check: only use px*sh if within 25% of Yahoo mcap (protects dual-class share structures like GOOGL/META!)
        if np.isfinite(mcap_c) and np.isfinite(mcap_l) and not (0.75 <= mcap_l / mcap_c <= 1.25):
            cpx = float(row_v["cached_px"]) if ("cached_px" in row_v and pd.notna(row_v["cached_px"]) and float(row_v["cached_px"]) > 0) else np.nan
            mcap_l = (mcap_c * (px_l / cpx)) if (np.isfinite(px_l) and np.isfinite(cpx)) else mcap_c

        fpe = (px_l / feps) if (np.isfinite(px_l) and np.isfinite(feps)) else (float(row_v["fwd_pe"]) if ("fwd_pe" in row_v and pd.notna(row_v["fwd_pe"]) and float(row_v["fwd_pe"]) > 0) else np.nan)
        tpe = (px_l / teps) if (np.isfinite(px_l) and np.isfinite(teps)) else (float(row_v["trail_pe"]) if ("trail_pe" in row_v and pd.notna(row_v["trail_pe"]) and float(row_v["trail_pe"]) > 0) else np.nan)
        ps_c = float(row_v["ps_ratio"]) if ("ps_ratio" in row_v and pd.notna(row_v["ps_ratio"]) and float(row_v["ps_ratio"]) > 0) else np.nan
        if np.isfinite(mcap_l) and np.isfinite(mcap_c) and mcap_c > 0 and np.isfinite(ps_c):
            ps_l = ps_c * (mcap_l / mcap_c)
        else:
            ps_l = ps_c

        # Prefer GAAP Cashflow Statement FCF (converted to USD) over broken Yahoo info['freeCashflow']!
        fcf_y_l = np.nan
        if not latest_fund.empty and t in latest_fund.index and pd.notna(latest_fund.at[t, "fcf"]) and np.isfinite(mcap_l) and mcap_l > 0:
            gaap_fcf_usd = float(latest_fund.at[t, "fcf"]) * fx
            fcf_y_l = gaap_fcf_usd / mcap_l
        if not np.isfinite(fcf_y_l):
            fcf_y_l = float(row_v["fcf_yield"]) if ("fcf_yield" in row_v and pd.notna(row_v["fcf_yield"])) else np.nan

        return {"mcap": mcap_l, "mcap_b": (mcap_l / 1e9) if np.isfinite(mcap_l) else np.nan, "fwd_pe": fpe, "trail_pe": tpe, "ps_ratio": ps_l, "fcf_yield": fcf_y_l, "fx": fx}

    # Upgrade 1 & 3: Compute TRUE full-universe Sub-Industry & GICS Sector Peer Distributions for ALL 7 metrics
    peer_metrics = ["fwd_pe", "trail_pe", "ps_ratio", "ev_ebitda", "pb_ratio", "peg", "p_fcf"]
    ind_dist: dict[str, dict[str, list[float]]] = {m: {} for m in peer_metrics}
    sec_dist: dict[str, dict[str, list[float]]] = {m: {} for m in peer_metrics}
    glob_dist: dict[str, list[float]] = {m: [] for m in peer_metrics}
    bounds = {
        "fwd_pe": (1.5, 120.0), "trail_pe": (1.5, 150.0), "ps_ratio": (0.1, 60.0),
        "ev_ebitda": (1.5, 90.0), "pb_ratio": (0.2, 60.0), "peg": (0.1, 8.0), "p_fcf": (2.0, 150.0),
    }

    live_cache: dict[str, dict] = {}
    if not val_df.empty:
        for t in all_tickers:
            if t not in val_df.index:
                continue
            row_v = val_df.loc[t]
            lm = _live_metrics(t, row_v)
            live_cache[t] = lm
            sec = sector_map.get(t, str(row_v.get("sector_yf") or "Other"))
            ind = str(row_v.get("industry") or "")
            fpe, tpe = lm["fwd_pe"], lm["trail_pe"]
            rg_l = float(row_v["rev_growth_live"]) if ("rev_growth_live" in row_v and pd.notna(row_v["rev_growth_live"])) else np.nan
            eg_raw = float(row_v["fwd_eps_growth"]) if ("fwd_eps_growth" in row_v and pd.notna(row_v["fwd_eps_growth"])) else np.nan
            eg_clean = _clean_eps_growth(eg_raw, rg_l, tpe, fpe)
            g_parts = [x for x in [rg_l, eg_clean] if np.isfinite(x) and x > 0]
            best_g_pct = min(40.0, float(np.mean(g_parts)) * 100.0) if g_parts else 0.0
            peg_v = (fpe / best_g_pct) if (np.isfinite(fpe) and fpe > 0 and best_g_pct >= 4.0) else np.nan

            fy_v = lm.get("fcf_yield", np.nan)
            pfcf_v = (1.0 / fy_v) if (np.isfinite(fy_v) and fy_v > 0.005) else np.nan
            vals_t = {
                "fwd_pe": fpe,
                "trail_pe": tpe,
                "ps_ratio": lm["ps_ratio"],
                "ev_ebitda": float(row_v["ev_ebitda"]) if ("ev_ebitda" in row_v and pd.notna(row_v["ev_ebitda"])) else np.nan,
                "pb_ratio": float(row_v["pb_ratio"]) if ("pb_ratio" in row_v and pd.notna(row_v["pb_ratio"])) else np.nan,
                "peg": peg_v,
                "p_fcf": pfcf_v,
            }
            for m_k, v_num in vals_t.items():
                lo_b, hi_b = bounds[m_k]
                if np.isfinite(v_num) and lo_b < v_num < hi_b:
                    if ind:
                        ind_dist[m_k].setdefault(ind, []).append(v_num)
                    sec_dist[m_k].setdefault(sec, []).append(v_num)
                    glob_dist[m_k].append(v_num)

    def _peer_stats(m_k: str, ind: str, sec: str) -> tuple[np.ndarray, str, str]:
        if ind and len(ind_dist[m_k].get(ind, [])) >= 4:
            return np.array(ind_dist[m_k][ind], dtype=float), ind, "Sub-industry"
        if len(sec_dist[m_k].get(sec, [])) >= 4:
            return np.array(sec_dist[m_k][sec], dtype=float), sec, "Sector"
        arr = np.array(glob_dist[m_k], dtype=float) if glob_dist[m_k] else np.array([18.0])
        return arr, "S&P 1500", "Market"

    global_med_pe = float(np.median(glob_dist["fwd_pe"])) if glob_dist["fwd_pe"] else 20.0
    sector_med_pe = {sec: (float(np.median(vals)), len(vals)) for sec, vals in sec_dist["fwd_pe"].items() if len(vals) >= 4}
    industry_med_pe = {ind: (float(np.median(vals)), len(vals)) for ind, vals in ind_dist["fwd_pe"].items() if len(vals) >= 4}

    # Sector-relative GAAP FCF yield & Leverage baselines across full universe (zero hardcoded sector exemptions!)
    sec_fcf_med: dict[str, float] = {}
    sec_debt_med: dict[str, float] = {}
    if not val_df.empty:
        sec_fcf_lists: dict[str, list[float]] = {}
        sec_debt_lists: dict[str, list[float]] = {}
        for t in all_tickers:
            if t not in val_df.index:
                continue
            sec_t = sector_map.get(t, str(val_df.at[t, "sector_yf"]) or "Other")
            fy_t = live_cache.get(t, {}).get("fcf_yield", np.nan)
            nd_t = float(val_df.at[t, "net_debt_ebitda"]) if pd.notna(val_df.at[t, "net_debt_ebitda"]) else np.nan
            if np.isfinite(fy_t) and -0.50 < fy_t < 0.35:
                sec_fcf_lists.setdefault(sec_t, []).append(fy_t)
            if np.isfinite(nd_t) and -10.0 < nd_t < 25.0:
                sec_debt_lists.setdefault(sec_t, []).append(nd_t)
        for sec_name, vals in sec_fcf_lists.items():
            if len(vals) >= 4:
                sec_fcf_med[sec_name] = float(np.median(vals))
        for sec_name, vals in sec_debt_lists.items():
            if len(vals) >= 4:
                sec_debt_med[sec_name] = float(np.median(vals))

    i = len(s_close.index) - 1
    macro = compute_macro_snapshot(benchmarks, s_close, sma200, dd252)

    pre_cands = []
    n_eligible = 0
    n_pullback = 0
    for j, ticker in enumerate(s_close.columns):
        if ticker in DUPLICATE_SHARE_CLASSES or ticker in crypto_set:
            continue
        px = float(s_close.iat[i, j])
        if not np.isfinite(px) or not bool(elig.iat[i, j]):
            continue
        n_eligible += 1
        dd = float(dd252.iat[i, j])
        if not np.isfinite(dd) or dd > MIN_DRAWDOWN:
            continue
        n_pullback += 1

        rev_g = float(pit["rev_growth_yoy"].iat[i, j])
        op_m = float(pit["op_margin"].iat[i, j])
        fcf_m = float(pit["fcf_margin"].iat[i, j])
        ni_ok = bool(pit["net_income_pos"].iat[i, j])
        sec = sector_map.get(ticker, "Other")
        is_fin = sec == "Financials"

        v = val_df.loc[ticker] if (not val_df.empty and ticker in val_df.index) else {}
        roe = float(v["roe"]) if ("roe" in v and pd.notna(v["roe"])) else np.nan
        rev_live = float(v["rev_growth_live"]) if ("rev_growth_live" in v and pd.notna(v["rev_growth_live"])) else np.nan
        best_rev_g = rev_g if np.isfinite(rev_g) else rev_live

        if is_fin:
            fund_ok = (np.isfinite(best_rev_g) and best_rev_g >= MIN_REV_GROWTH) and ni_ok and (
                (np.isfinite(roe) and roe >= MIN_FIN_ROE) or (np.isfinite(op_m) and op_m >= MIN_OP_MARGIN)
            )
        else:
            fund_ok = (
                np.isfinite(best_rev_g) and best_rev_g >= MIN_REV_GROWTH
                and ((np.isfinite(op_m) and op_m >= MIN_OP_MARGIN) or (np.isfinite(fcf_m) and fcf_m >= MIN_FCF_MARGIN))
                and ni_ok
            )
        if fund_ok:
            pre_cands.append((j, ticker, px, dd, best_rev_g, op_m, fcf_m, sec, is_fin))

    # Upgrade 4: True 4-year historical self-valuation bands (P/E, P/S, P/FCF) + 4Y margin trends + ROIC/dilution/revisions
    cand_tickers = [x[1] for x in pre_cands]
    hist_bands = compute_historical_self_bands(s_close, fund_df, val_df, cand_tickers)
    rev_3y_stats = fund_df.dropna(subset=["revenue"]).groupby("ticker")["revenue"].agg(["mean", "last"])

    # 4-year operating & gross margin trends directly from cached annual financials
    mgn_trends: dict[str, tuple[float, float]] = {}
    if not fund_df.empty:
        for t_m, g_m in fund_df.sort_values("fye").groupby("ticker"):
            om_s = pd.to_numeric(g_m["op_margin"], errors="coerce").dropna()
            gm_s = pd.to_numeric(g_m["gross_margin"], errors="coerce").dropna()
            om_tr = float(np.clip(om_s.iloc[-1] - om_s.iloc[0], -0.40, 0.40)) if len(om_s) >= 2 else np.nan
            gm_tr = float(np.clip(gm_s.iloc[-1] - gm_s.iloc[0], -0.40, 0.40)) if len(gm_s) >= 2 else np.nan
            mgn_trends[t_m] = (om_tr, gm_tr)

    hist_metrics_df = pd.DataFrame()
    try:
        from fetch_history_metrics import load_or_fetch_history_metrics
        hist_metrics_df = load_or_fetch_history_metrics(cand_tickers, force=force_valuations, allow_network=False)
    except Exception:
        hist_metrics_df = pd.DataFrame()

    stocks_payload = []
    for j, ticker, px, dd, rev_g, op_m, fcf_m, sec, is_fin in pre_cands:
        v = val_df.loc[ticker] if (not val_df.empty and ticker in val_df.index) else {}
        lm = live_cache.get(ticker, {})
        short_name = str(v["short_name"]) if ("short_name" in v and pd.notna(v["short_name"])) else ticker
        ind = str(v["industry"]) if ("industry" in v and pd.notna(v["industry"])) else ""
        fwd_pe = lm.get("fwd_pe", np.nan)
        trail_pe = lm.get("trail_pe", np.nan)
        ev_eb = float(v["ev_ebitda"]) if ("ev_ebitda" in v and pd.notna(v["ev_ebitda"]) and float(v["ev_ebitda"]) > 0) else np.nan
        ps_ratio = lm.get("ps_ratio", np.nan)
        pb_ratio = float(v["pb_ratio"]) if ("pb_ratio" in v and pd.notna(v["pb_ratio"]) and float(v["pb_ratio"]) > 0) else np.nan
        roe = float(v["roe"]) if ("roe" in v and pd.notna(v["roe"])) else np.nan
        fcf_y = lm.get("fcf_yield", np.nan)
        net_debt_eb = float(v["net_debt_ebitda"]) if ("net_debt_ebitda" in v and pd.notna(v["net_debt_ebitda"])) else np.nan
        fwd_eps_g_raw = float(v["fwd_eps_growth"]) if ("fwd_eps_growth" in v and pd.notna(v["fwd_eps_growth"])) else np.nan
        mcap_b = lm.get("mcap_b", np.nan)
        rev_live = float(v["rev_growth_live"]) if ("rev_growth_live" in v and pd.notna(v["rev_growth_live"])) else np.nan
        op_m_live = float(v["op_margin_live"]) if ("op_margin_live" in v and pd.notna(v["op_margin_live"])) else np.nan
        op_m_eff = op_m_live if np.isfinite(op_m_live) else op_m

        # Use latest live quarterly growth instead of blindly taking max(stale_annual, live) — catches decelerators like BSX (+20% -> +1.4%)!
        if np.isfinite(rev_live) and np.isfinite(rev_g):
            best_rg = rev_live if rev_live < rev_g else (0.65 * rev_live + 0.35 * rev_g)
        elif np.isfinite(rev_live):
            best_rg = rev_live
        else:
            best_rg = rev_g
        rev_decel = bool(np.isfinite(rev_live) and np.isfinite(rev_g) and (rev_g - rev_live >= 0.12) and (rev_live < 0.05))
        fwd_eps_g = _clean_eps_growth(fwd_eps_g_raw, best_rg, trail_pe, fwd_pe)

        # Sub-industry peer lookup (fallback to GICS sector median)
        if ind and ind in industry_med_pe:
            peer_pe, peer_n = industry_med_pe[ind]
            peer_group = ind
            peer_level = "Sub-industry"
        elif sec in sector_med_pe:
            peer_pe, peer_n = sector_med_pe[sec]
            peer_group = sec
            peer_level = "Sector"
        else:
            peer_pe, peer_n = global_med_pe, len(glob_dist["fwd_pe"])
            peer_group = "S&P 1500"
            peer_level = "Market"

        vs_peers_pe = (fwd_pe / peer_pe - 1.0) if (np.isfinite(fwd_pe) and peer_pe > 0) else np.nan

        # True Apples-to-Apples 4-Year Self-Valuation (latest annual P/E & P/S on the exact same basis as the 4Y band!)
        hb = hist_bands.get(ticker, {})
        hist_pe_low = hb.get("pe_low", np.nan)
        hist_pe_med = hb.get("pe_med", np.nan)
        hist_pe_high = hb.get("pe_high", np.nan)
        pe_cur_band = hb.get("pe_cur", np.nan)
        ps_cur_band = hb.get("ps_cur", np.nan)
        pe_pctile = np.nan
        vs_self_pe = np.nan
        if np.isfinite(pe_cur_band) and "pe_arr" in hb and np.isfinite(hist_pe_med) and hist_pe_med > 0:
            vs_self_pe = pe_cur_band / hist_pe_med - 1.0
            pe_pctile = float(np.clip((hb["pe_arr"] <= pe_cur_band).mean() * 100.0, 1.0, 99.0))
        elif np.isfinite(trail_pe) and "pe_arr" in hb and np.isfinite(hist_pe_med) and hist_pe_med > 0:
            vs_self_pe = trail_pe / hist_pe_med - 1.0
            pe_pctile = float(np.clip((hb["pe_arr"] <= trail_pe).mean() * 100.0, 1.0, 99.0))

        m3y = float(med_3y.iat[i, j])
        vs_3y_price = (px / m3y - 1.0) if (np.isfinite(m3y) and m3y > 0) else np.nan
        vs_self_ps = np.nan
        ps_pctile = np.nan
        if np.isfinite(ps_cur_band) and "ps_arr" in hb and hb["ps_med"] > 0:
            vs_self_ps = ps_cur_band / hb["ps_med"] - 1.0
            ps_pctile = float(np.clip((hb["ps_arr"] <= ps_cur_band).mean() * 100.0, 1.0, 99.0))
        elif np.isfinite(ps_ratio) and "ps_arr" in hb and hb["ps_med"] > 0:
            vs_self_ps = ps_ratio / hb["ps_med"] - 1.0
            ps_pctile = float(np.clip((hb["ps_arr"] <= ps_ratio).mean() * 100.0, 1.0, 99.0))
        elif np.isfinite(m3y) and m3y > 0 and ticker in rev_3y_stats.index:
            r_mean = float(rev_3y_stats.at[ticker, "mean"])
            r_last = float(rev_3y_stats.at[ticker, "last"])
            if r_mean > 0 and r_last > 0:
                vs_self_ps = (px / m3y) / (r_last / r_mean) - 1.0

        # Build 5 crisp apples-to-apples valuation comparison bands (vs own 4Y history & vs sub-industry peers)
        g_parts_s = [x for x in [best_rg, fwd_eps_g] if np.isfinite(x) and x > 0]
        best_g_pct = min(40.0, float(np.mean(g_parts_s)) * 100.0) if g_parts_s else 0.0
        peg_val = (fwd_pe / best_g_pct) if (np.isfinite(fwd_pe) and fwd_pe > 0 and best_g_pct >= 4.0) else np.nan

        val_bands = []
        # 1. Forward P/E vs Sub-Industry Peers
        if np.isfinite(fwd_pe):
            arr, pg, _ = _peer_stats("fwd_pe", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= fwd_pe).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "Forward P/E", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(fwd_pe, 1), "low": round(p_lo, 1), "med": round(p_med, 1), "high": round(p_hi, 1),
                "peer": round(p_med, 1), "rank_pct": int(round(np.clip((arr <= fwd_pe).mean() * 100.0, 1.0, 99.0))),
                "tag": f"Cheaper than {cheaper_pct}% of peers" if fwd_pe <= p_med else f"Pricier than {100 - cheaper_pct}% of peers",
                "cheap": fwd_pe <= p_med,
            })

        # 2. Trailing P/E vs Own 4-Year Trailing P/E (exact apples-to-apples!)
        pe_disp = pe_cur_band if np.isfinite(pe_cur_band) else trail_pe
        if np.isfinite(pe_disp) and "pe_arr" in hb and np.isfinite(hist_pe_med):
            arr_p, _, _ = _peer_stats("trail_pe", ind, sec)
            peer_tpe = float(np.median(arr_p))
            p_rank = int(round(pe_pctile))
            val_bands.append({
                "name": "Annual P/E", "basis": "vs own 4Y history", "unit": "x",
                "val": round(pe_disp, 1), "low": round(hist_pe_low, 1), "med": round(hist_pe_med, 1), "high": round(hist_pe_high, 1),
                "peer": round(peer_tpe, 1), "rank_pct": p_rank,
                "tag": f"Bottom {p_rank}% of 4Y range" if p_rank <= 40 else (f"Top {100 - p_rank}% of 4Y range" if p_rank >= 65 else "Mid 4Y range"),
                "cheap": pe_disp <= hist_pe_med,
            })

        # 3. PEG Ratio (Fwd P/E / Clean Growth %) vs Peers
        if np.isfinite(peg_val) and peg_val < 8.0:
            arr, pg, _ = _peer_stats("peg", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= peg_val).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "PEG ratio", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(peg_val, 2), "low": round(p_lo, 2), "med": round(p_med, 2), "high": round(p_hi, 2),
                "peer": round(p_med, 2), "rank_pct": int(round(np.clip((arr <= peg_val).mean() * 100.0, 1.0, 99.0))),
                "tag": "Under 1.0x growth bargain" if peg_val <= 1.0 else (f"Cheaper than {cheaper_pct}% of peers" if peg_val <= p_med else f"Above peer med ({p_med:.2f}x)"),
                "cheap": peg_val <= min(p_med, 1.5),
            })

        # 4. Price / FCF vs Own 4-Year P/FCF (non-financials with positive current FCF only!)
        cur_fcf_pos = bool(np.isfinite(fcf_y) and fcf_y > 0.005)
        pfcf_cur = hb.get("pfcf_cur", np.nan) if (not is_fin and cur_fcf_pos) else np.nan
        if not is_fin and cur_fcf_pos and not np.isfinite(pfcf_cur):
            pfcf_cur = 1.0 / fcf_y
        vs_self_pfcf = np.nan
        pfcf_pctile = np.nan
        if not is_fin and np.isfinite(pfcf_cur) and "pfcf_arr" in hb and hb.get("pfcf_med", 0) > 0:
            vs_self_pfcf = pfcf_cur / hb["pfcf_med"] - 1.0
            pfcf_pctile = float(np.clip((hb["pfcf_arr"] <= pfcf_cur).mean() * 100.0, 1.0, 99.0))
            arr_p, _, _ = _peer_stats("p_fcf", ind, sec)
            peer_pfcf = float(np.median(arr_p))
            p_rank = int(round(pfcf_pctile))
            val_bands.append({
                "name": "Price / FCF", "basis": "vs own 4Y history", "unit": "x",
                "val": round(pfcf_cur, 1), "low": round(hb["pfcf_low"], 1), "med": round(hb["pfcf_med"], 1), "high": round(hb["pfcf_high"], 1),
                "peer": round(peer_pfcf, 1), "rank_pct": p_rank,
                "tag": f"Bottom {p_rank}% of 4Y range" if p_rank <= 40 else (f"Top {100 - p_rank}% of 4Y range" if p_rank >= 65 else "Mid 4Y range"),
                "cheap": pfcf_cur <= hb["pfcf_med"],
            })

        # 5. Price / Sales vs Own 4-Year P/S (exact apples-to-apples!)
        ps_disp = ps_cur_band if np.isfinite(ps_cur_band) else ps_ratio
        if np.isfinite(ps_disp) and "ps_arr" in hb:
            arr_p, _, _ = _peer_stats("ps_ratio", ind, sec)
            peer_ps = float(np.median(arr_p))
            p_rank = int(round(ps_pctile))
            val_bands.append({
                "name": "Price / Sales", "basis": "vs own 4Y history", "unit": "x",
                "val": round(ps_disp, 1), "low": round(hb["ps_low"], 1), "med": round(hb["ps_med"], 1), "high": round(hb["ps_high"], 1),
                "peer": round(peer_ps, 1), "rank_pct": p_rank,
                "tag": f"Bottom {p_rank}% of 4Y range" if p_rank <= 40 else (f"Top {100 - p_rank}% of 4Y range" if p_rank >= 65 else "Mid 4Y range"),
                "cheap": ps_disp <= hb["ps_med"],
            })

        # 6. EV / EBITDA (or Price / Book for Financials) vs Sub-Industry Peers
        if is_fin and np.isfinite(pb_ratio):
            arr, pg, _ = _peer_stats("pb_ratio", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= pb_ratio).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "Price / Book", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(pb_ratio, 2), "low": round(p_lo, 2), "med": round(p_med, 2), "high": round(p_hi, 2),
                "peer": round(p_med, 2), "rank_pct": int(round(np.clip((arr <= pb_ratio).mean() * 100.0, 1.0, 99.0))),
                "tag": f"Cheaper than {cheaper_pct}% of peers" if pb_ratio <= p_med else f"Above peer med ({p_med:.2f}x)",
                "cheap": pb_ratio <= p_med,
            })
        elif not is_fin and np.isfinite(ev_eb) and ev_eb < 90.0:
            arr, pg, _ = _peer_stats("ev_ebitda", ind, sec)
            p_lo, p_med, p_hi = float(np.percentile(arr, 10)), float(np.median(arr)), float(np.percentile(arr, 90))
            cheaper_pct = int(round(np.clip((arr >= ev_eb).mean() * 100.0, 1.0, 99.0)))
            val_bands.append({
                "name": "EV / EBITDA", "basis": f"vs {pg} peers", "unit": "x",
                "val": round(ev_eb, 1), "low": round(p_lo, 1), "med": round(p_med, 1), "high": round(p_hi, 1),
                "peer": round(p_med, 1), "rank_pct": int(round(np.clip((arr <= ev_eb).mean() * 100.0, 1.0, 99.0))),
                "tag": f"Cheaper than {cheaper_pct}% of peers" if ev_eb <= p_med else f"Above peer med ({p_med:.1f}x)",
                "cheap": ev_eb <= p_med,
            })

        # Blend self-valuation: 4Y P/E (45%) + 4Y P/FCF (35%) + 4Y P/S (20%) with graceful fallback
        sv_parts = []
        if np.isfinite(vs_self_pe):
            sv_parts.append((0.45, vs_self_pe))
        if np.isfinite(vs_self_pfcf):
            sv_parts.append((0.35, vs_self_pfcf))
        if np.isfinite(vs_self_ps):
            sv_parts.append((0.20, vs_self_ps))
        if sv_parts:
            w_sum = sum(w for w, _ in sv_parts)
            vs_self_val = sum(w * v_s for w, v_s in sv_parts) / w_sum
        else:
            vs_self_val = np.nan

        # Historical Moat, Margin Trend, Dilution, Cash Conversion & Forward Consensus Metrics
        hm = hist_metrics_df.loc[ticker] if (not hist_metrics_df.empty and ticker in hist_metrics_df.index) else {}
        roic_v = float(hm["roic"]) if ("roic" in hm and pd.notna(hm["roic"])) else np.nan
        roic_med = float(hm["roic_4y_med"]) if ("roic_4y_med" in hm and pd.notna(hm["roic_4y_med"])) else np.nan
        roic_tr = float(hm["roic_trend"]) if ("roic_trend" in hm and pd.notna(hm["roic_trend"])) else np.nan
        share_cagr = float(hm["share_cagr_3y"]) if ("share_cagr_3y" in hm and pd.notna(hm["share_cagr_3y"])) else np.nan
        rev_up = float(hm["eps_rev_up_30d"]) if ("eps_rev_up_30d" in hm and pd.notna(hm["eps_rev_up_30d"])) else np.nan
        rev_dn = float(hm["eps_rev_down_30d"]) if ("eps_rev_down_30d" in hm and pd.notna(hm["eps_rev_down_30d"])) else np.nan
        beat_4q = float(hm["eps_beat_4q"]) if ("eps_beat_4q" in hm and pd.notna(hm["eps_beat_4q"])) else np.nan
        beat_n = float(hm["eps_beat_n"]) if ("eps_beat_n" in hm and pd.notna(hm["eps_beat_n"])) else np.nan
        rev_pct_30d_y0 = float(hm["eps_rev_pct_30d_y0"]) if ("eps_rev_pct_30d_y0" in hm and pd.notna(hm["eps_rev_pct_30d_y0"])) else np.nan
        rev_pct_90d_y0 = float(hm["eps_rev_pct_90d_y0"]) if ("eps_rev_pct_90d_y0" in hm and pd.notna(hm["eps_rev_pct_90d_y0"])) else np.nan
        rev_pct_30d_y1 = float(hm["eps_rev_pct_30d_y1"]) if ("eps_rev_pct_30d_y1" in hm and pd.notna(hm["eps_rev_pct_30d_y1"])) else np.nan
        rev_pct_90d_y1 = float(hm["eps_rev_pct_90d_y1"]) if ("eps_rev_pct_90d_y1" in hm and pd.notna(hm["eps_rev_pct_90d_y1"])) else np.nan
        fwd_rev_y0 = float(hm["fwd_rev_g_y0"]) if ("fwd_rev_g_y0" in hm and pd.notna(hm["fwd_rev_g_y0"])) else np.nan
        fwd_rev_y1 = float(hm["fwd_rev_g_y1"]) if ("fwd_rev_g_y1" in hm and pd.notna(hm["fwd_rev_g_y1"])) else np.nan
        fwd_eps_y0 = float(hm["fwd_eps_g_y0"]) if ("fwd_eps_g_y0" in hm and pd.notna(hm["fwd_eps_g_y0"])) else np.nan
        fwd_eps_y1 = float(hm["fwd_eps_g_y1"]) if ("fwd_eps_g_y1" in hm and pd.notna(hm["fwd_eps_g_y1"])) else np.nan
        fwd_mgn_d_y1 = float(hm["fwd_margin_delta_y1"]) if ("fwd_margin_delta_y1" in hm and pd.notna(hm["fwd_margin_delta_y1"])) else np.nan
        op_mgn_tr, gross_mgn_tr = mgn_trends.get(ticker, (np.nan, np.nan))

        # Cash conversion (FCF / Net Income) for non-Financials from existing fundamentals.pkl
        fcf_to_ni = np.nan
        if not is_fin and not latest_fund.empty and ticker in latest_fund.index:
            lf_fcf = latest_fund.at[ticker, "fcf"]
            lf_ni = latest_fund.at[ticker, "net_income"]
            if pd.notna(lf_fcf) and pd.notna(lf_ni) and float(lf_ni) > 0:
                fcf_to_ni = float(np.clip(float(lf_fcf) / float(lf_ni), -0.5, 2.0))

        # Guard A: Surgical Cyclical / Extended Peak Traps (Extended price + EXPANDED multiple, or extreme spike / Energy low-P/E)
        cyc_reasons = []
        if np.isfinite(vs_3y_price) and vs_3y_price > 1.25 and (
            (np.isfinite(vs_self_ps) and vs_self_ps > 0.15) or (np.isfinite(vs_self_pe) and vs_self_pe > 0.15)
        ):
            cyc_reasons.append(f"Extended price (+{vs_3y_price*100:.0f}% vs 3Y med) with expanded multiple")
        if best_rg > 1.50:
            cyc_reasons.append(f"Peak cyclical/M&A rev spike (+{best_rg*100:.0f}%)")
        if sec == "Energy" and np.isfinite(fwd_pe) and fwd_pe < 12.0:
            cyc_reasons.append("Commodity energy cycle low-P/E risk")
        cyclical_trap = len(cyc_reasons) > 0

        # Guard B: Sector-Relative Balance-Sheet, Deceleration & Earnings Value Traps (data-driven, zero overfitting!)
        val_reasons = []
        s_fcf_m = sec_fcf_med.get(sec, 0.03)
        s_debt_m = sec_debt_med.get(sec, 1.8)
        debt_limit = max(3.5, s_debt_m + 1.5)
        fcf_floor = (s_fcf_m - 0.05) if s_fcf_m < 0.0 else 0.0  # Sectors where median FCF is negative (e.g. Utilities -7.8%) only flag extreme outliers below sector norm
        if not is_fin and np.isfinite(net_debt_eb) and net_debt_eb > debt_limit:
            val_reasons.append(f"High leverage ({net_debt_eb:.1f}x vs {sec} med {s_debt_m:.1f}x)")
        if not is_fin and np.isfinite(fcf_y) and fcf_y < fcf_floor:
            val_reasons.append(f"Negative FCF ({fcf_y*100:.1f}% vs {sec} med {s_fcf_m*100:.1f}%)")
        if np.isfinite(fwd_eps_g) and fwd_eps_g < -0.10:
            val_reasons.append(f"Shrinking forward EPS ({fwd_eps_g*100:.0f}% vs trailing)")
        if rev_decel:
            val_reasons.append(f"Sharp revenue deceleration ({rev_g*100:+.0f}% annual -> {rev_live*100:+.1f}% latest)")
        if np.isfinite(best_rg) and best_rg < 0.08 and np.isfinite(vs_3y_price) and vs_3y_price < -0.15:
            val_reasons.append(f"Slow-growth downtrend (Rev {best_rg*100:+.1f}%, {vs_3y_price*100:.0f}% vs 3Y med)")
        if np.isfinite(fcf_y) and fcf_y > 0.25:
            val_reasons.append(f"Anomalous FCF yield ({fcf_y*100:.1f}% — check M&A/divestiture)")
        if np.isfinite(trail_pe) and np.isfinite(fwd_pe) and (trail_pe / fwd_pe > 3.5) and (
            (np.isfinite(op_m_eff) and op_m_eff < 0.12) or (np.isfinite(best_rg) and best_rg < 0.10)
        ):
            val_reasons.append(f"Wide Trailing/Fwd P/E gap ({trail_pe:.1f}x vs {fwd_pe:.1f}x with thin margin/slow growth)")
        if np.isfinite(rev_pct_90d_y1) and rev_pct_90d_y1 <= -0.12:
            val_reasons.append(f"Severe estimate slash ({rev_pct_90d_y1*100:+.1f}% 90d FY+1 EPS rev)")
        if np.isfinite(fwd_rev_y1) and fwd_rev_y1 < 0.0 and np.isfinite(rev_pct_90d_y1) and rev_pct_90d_y1 < -0.03:
            val_reasons.append(f"Contracting FY+1 rev ({fwd_rev_y1*100:+.1f}%) with negative EPS rev ({rev_pct_90d_y1*100:+.1f}%)")
        value_trap = len(val_reasons) > 0
        lev_exempt = is_fin or (s_debt_m > 3.0)

        # Technical Support Context (Sentence case)
        s200 = float(sma200.iat[i, j])
        l126 = float(low_126.iat[i, j])
        h252 = float(high_252.iat[i, j])
        r14 = float(rsi14.iat[i, j])
        dist_supp = (px / l126 - 1.0) if (np.isfinite(l126) and l126 > 0) else np.nan
        vs_200 = (px / s200 - 1.0) if (np.isfinite(s200) and s200 > 0) else np.nan

        if np.isfinite(r14) and r14 < 35 and np.isfinite(dist_supp) and dist_supp <= 0.08:
            tech_zone = "At support, oversold"
        elif np.isfinite(dist_supp) and dist_supp <= 0.10:
            tech_zone = "Approaching support"
        elif np.isfinite(r14) and r14 < 40:
            tech_zone = "Oversold"
        elif np.isfinite(vs_200) and -0.05 <= vs_200 <= 0.05:
            tech_zone = "At 200d average"
        else:
            tech_zone = "Basing"

        # Growth & Cash Flow Valuation Power
        fcf_eff = np.clip(fcf_y * 100.0, 0.0, 15.0) if np.isfinite(fcf_y) else (np.clip(roe * 40.0, 0.0, 12.0) if (is_fin and np.isfinite(roe)) else np.clip(np.nan_to_num(fcf_m, nan=0.0) * 15.0, 0.0, 12.0))
        growth_cf_power = np.clip(best_rg * 100.0, 2.0, 55.0) + fcf_eff
        pe_to_power = (fwd_pe / growth_cf_power) if (np.isfinite(fwd_pe) and fwd_pe < 120.0) else np.nan
        if np.isfinite(fwd_pe) and fwd_pe > 45.0 and (not np.isfinite(pe_to_power) or pe_to_power > 1.0):
            continue

        # Calibrated Institutional Compounder Score (fixes steady-compounder penalty, /4.6 ceiling bug, and binary timing cliffs)
        rg_clean = best_rg if np.isfinite(best_rg) else 0.0
        # Full valuation gate at >=10% rev growth (so 10-15% compounders like INTU/ADBE/CRM aren't slashed by 33%!)
        growth_gate = float(np.clip((rg_clean - 0.02) / 0.08, 0.45, 1.0))

        # Pillar A: Growth Power (0-30) — Pure Revenue + Clean Fwd EPS growth (no analyst double-counting)
        growth_sc = float(np.clip(rg_clean * 14.0, 0.0, 4.2))
        eps_sc = float(np.clip(np.nan_to_num(fwd_eps_g, nan=0.0) * 3.5, -1.0, 1.4))
        p_growth_f = float(np.clip((growth_sc + max(0.0, eps_sc)) / 5.6 * 30.0, 0.0, 30.0))

        # Pillar B: Valuation Discount (0-30) — growth-gated; blends 4Y P/E + 4Y P/FCF + 4Y P/S + vs Peers
        cheap_sc = ((1.6 / max(pe_to_power, 0.36)) if np.isfinite(pe_to_power) else 0.0) * growth_gate
        peer_sc = (float(np.clip(-vs_peers_pe * 4.0, -1.5, 2.0)) if np.isfinite(vs_peers_pe) else 0.0) * growth_gate
        self_sc = (float(np.clip(-vs_self_val * 3.8, -1.8, 2.2)) if np.isfinite(vs_self_val) else 0.0) * growth_gate
        p_val_f = float(np.clip((cheap_sc + peer_sc + self_sc) / 7.2 * 30.0, 0.0, 30.0))

        # Pillar C: Moat, Cash Flow & Health (0-25) — GAAP FCF + Margins + ROIC + 4Y Margin Trend + Buybacks/Dilution + Cash Conversion + Debt
        share_nudge = float(np.clip(-share_cagr * 12.0, -0.50, 0.35)) if np.isfinite(share_cagr) else 0.0
        mgn_nudge = float(np.clip(op_mgn_tr * 5.0, -0.45, 0.35)) if np.isfinite(op_mgn_tr) else 0.0
        if is_fin:
            fcf_sc = float(np.clip((np.nan_to_num(roe, nan=0.12) - 0.08) * 10.0, 0.0, 2.0))
            qual_sc = float(np.clip(np.nan_to_num(roe, nan=0.12) * 7.0, 0.0, 2.0))
            debt_sc = 0.0
            p_health_f = float(np.clip((fcf_sc + qual_sc + share_nudge) / 4.15 * 25.0, 0.0, 25.0))
        else:
            fcf_sc = float(np.clip(np.nan_to_num(fcf_y, nan=0.0) * 18.0, -1.5, 1.8))
            qual_sc = float(np.clip(np.nan_to_num(op_m_eff, nan=0.0), 0.0, 0.42) * 2.15 + np.clip(np.nan_to_num(fcf_m, nan=0.0), 0.0, 0.35) * 1.60)
            debt_sc = float(np.clip((1.5 - net_debt_eb) * 0.35, -0.8, 0.50)) if (not lev_exempt and np.isfinite(net_debt_eb)) else 0.0
            if np.isfinite(fcf_to_ni):
                conv_nudge = 0.30 if fcf_to_ni >= 0.90 else (0.0 if fcf_to_ni >= 0.65 else -0.45)
                conv_denom = 0.30
            else:
                conv_nudge = 0.0
                conv_denom = 0.0
            if np.isfinite(roic_v):
                roic_eff = (0.65 * roic_v + 0.35 * roic_med) if np.isfinite(roic_med) else roic_v
                roic_sc = float(np.clip(roic_eff * 3.2, -0.3, 1.05))
                raw_h = max(0.0, fcf_sc) + qual_sc + roic_sc + mgn_nudge + share_nudge + conv_nudge + max(-0.4, debt_sc)
                p_health_f = float(np.clip(raw_h / (5.0 + conv_denom) * 25.0, 0.0, 25.0))
            else:
                raw_h = max(0.0, fcf_sc) + qual_sc + mgn_nudge + share_nudge + conv_nudge + max(-0.4, debt_sc)
                p_health_f = float(np.clip(raw_h / (4.2 + conv_denom) * 25.0, 0.0, 25.0))

        # Pillar D: Forward Consensus & Revision Momentum (0-15) — 100% fundamental, zero technical double-counting!
        # 1. Revision Trend (0-7 pts)
        rt_parts = []
        if np.isfinite(rev_pct_90d_y1):
            rt_parts.append((0.50, rev_pct_90d_y1))
        if np.isfinite(rev_pct_30d_y1):
            rt_parts.append((0.30, rev_pct_30d_y1))
        if np.isfinite(rev_pct_90d_y0):
            rt_parts.append((0.20, rev_pct_90d_y0))
        if rt_parts:
            rev_trend_blend = sum(w * v_rt for w, v_rt in rt_parts) / sum(w for w, _ in rt_parts)
            rev_trend_pts = float(np.clip((rev_trend_blend + 0.10) / 0.20 * 7.0, 0.0, 7.0))
        elif np.isfinite(rev_up) and np.isfinite(rev_dn) and (rev_up + rev_dn) >= 3.0:
            rev_trend_blend = np.nan
            breadth_r = (rev_up - rev_dn) / (rev_up + rev_dn)
            rev_trend_pts = float(np.clip((breadth_r + 1.0) / 2.0 * 7.0, 0.0, 7.0))
        else:
            rev_trend_blend = np.nan
            rev_trend_pts = 3.5

        # 2. Forward Multi-Year Growth Durability (0-5 pts)
        rev_y1_eff = fwd_rev_y1 if np.isfinite(fwd_rev_y1) else best_rg
        eps_y1_eff = fwd_eps_y1 if np.isfinite(fwd_eps_y1) else fwd_eps_g
        rev_dur_pts = float(np.clip(rev_y1_eff / 0.15 * 2.5, 0.0, 2.5)) if np.isfinite(rev_y1_eff) else 0.0
        eps_dur_pts = float(np.clip(eps_y1_eff / 0.20 * 2.5, 0.0, 2.5)) if np.isfinite(eps_y1_eff) else 0.0

        # 3. Forward Margin Direction + Beat Consistency (0-3 pts)
        if np.isfinite(fwd_mgn_d_y1):
            fwd_mgn_pts = 1.5 if fwd_mgn_d_y1 >= 0.03 else (0.75 if fwd_mgn_d_y1 >= 0.0 else 0.0)
        else:
            fwd_mgn_pts = 0.0
        beat_rate = (beat_4q / beat_n) if (np.isfinite(beat_4q) and np.isfinite(beat_n) and beat_n > 0) else np.nan
        if np.isfinite(beat_n) and beat_n >= 3.0 and np.isfinite(beat_rate) and beat_rate >= 0.75:
            beat_pts = 1.5
        elif np.isfinite(beat_n) and beat_n >= 2.0 and np.isfinite(beat_rate) and beat_rate >= 0.50:
            beat_pts = 0.75
        else:
            beat_pts = 0.0

        p_forward_f = float(np.clip(rev_trend_pts + rev_dur_pts + eps_dur_pts + fwd_mgn_pts + beat_pts, 0.0, 15.0))

        p_growth = int(round(p_growth_f))
        p_val = int(round(p_val_f))
        p_health = int(round(p_health_f))
        p_forward = int(round(p_forward_f))
        trap_deduct = (25 if cyclical_trap else 0) + (18 if value_trap else 0)
        total_score = float(p_growth_f + p_val_f + p_health_f + p_forward_f - trap_deduct)
        score_100 = int(np.clip(p_growth + p_val + p_health + p_forward - trap_deduct, 1, 99))
        score_parts = {
            "growth": p_growth,
            "valuation": p_val,
            "health": p_health,
            "forward": p_forward,
            "penalty": trap_deduct,
        }

        # 9-month (180 trading days) downsampled price & date series for interactive SVG chart
        hist = s_close.iloc[max(0, i - 180) : i + 1, j].dropna()
        step = max(1, len(hist) // 64)
        sub_h = hist.iloc[::step]
        chart_pts = [round(float(x), 2) for x in sub_h.tolist()]
        chart_dates = [d.strftime("%b %d") for d in sub_h.index]
        if chart_pts and chart_pts[-1] != round(px, 2):
            chart_pts.append(round(px, 2))
            chart_dates.append(hist.index[-1].strftime("%b %d"))

        def _r(val, mult=1.0):
            return round(float(val) * mult, 2) if (val is not None and np.isfinite(val)) else None

        stocks_payload.append({
            "ticker": ticker,
            "short_name": short_name,
            "sector": sec,
            "industry": ind,
            "is_fin": is_fin,
            "price": round(px, 2),
            "high_52w": round(h252, 2),
            "off_52wh": _r(dd, 100),
            "fwd_pe": _r(fwd_pe),
            "trail_pe": _r(trail_pe),
            "peer_pe": _r(peer_pe),
            "peer_group": peer_group,
            "peer_level": peer_level,
            "peer_n": int(peer_n),
            "vs_peers_pe": _r(vs_peers_pe, 100),
            "ev_ebitda": _r(ev_eb),
            "pb_ratio": _r(pb_ratio),
            "roe": _r(roe, 100),
            "fcf_yield": _r(fcf_y, 100),
            "net_debt_ebitda": _r(net_debt_eb),
            "fwd_eps_growth": _r(fwd_eps_g, 100),
            "rev_gr": _r(best_rg, 100),
            "op_mgn": _r(op_m_eff, 100),
            "fcf_mgn": _r(fcf_m, 100),
            "med_3y_price": round(m3y, 2) if np.isfinite(m3y) else round(px, 2),
            "vs_3y_price": _r(vs_3y_price, 100),
            "vs_self_pe": _r(vs_self_pe, 100),
            "vs_self_ps": _r(vs_self_ps, 100),
            "vs_self_pfcf": _r(vs_self_pfcf, 100),
            "vs_self_val": _r(vs_self_val, 100),
            "p_fcf": _r(pfcf_cur),
            "roic": _r(roic_v, 100),
            "roic_4y_med": _r(roic_med, 100),
            "roic_trend": _r(roic_tr, 100),
            "op_mgn_trend": _r(op_mgn_tr, 100),
            "gross_mgn_trend": _r(gross_mgn_tr, 100),
            "share_cagr_3y": _r(share_cagr, 100),
            "eps_rev_up_30d": int(round(rev_up)) if np.isfinite(rev_up) else None,
            "eps_rev_down_30d": int(round(rev_dn)) if np.isfinite(rev_dn) else None,
            "eps_beat_4q": int(round(beat_4q)) if np.isfinite(beat_4q) else None,
            "eps_beat_n": int(round(beat_n)) if np.isfinite(beat_n) else None,
            "rev_trend_30d_y0": _r(rev_pct_30d_y0, 100),
            "rev_trend_90d_y0": _r(rev_pct_90d_y0, 100),
            "rev_trend_30d_y1": _r(rev_pct_30d_y1, 100),
            "rev_trend_90d_y1": _r(rev_pct_90d_y1, 100),
            "rev_trend_blend": _r(rev_trend_blend, 100),
            "fwd_rev_g_y0": _r(fwd_rev_y0, 100),
            "fwd_rev_g_y1": _r(fwd_rev_y1, 100),
            "fwd_eps_g_y0": _r(fwd_eps_y0, 100),
            "fwd_eps_g_y1": _r(fwd_eps_y1, 100),
            "fwd_margin_delta_y1": _r(fwd_mgn_d_y1, 100),
            "fcf_to_ni": _r(fcf_to_ni),
            "hist_pe_low": _r(hist_pe_low),
            "hist_pe_med": _r(hist_pe_med),
            "hist_pe_high": _r(hist_pe_high),
            "pe_pctile": _r(pe_pctile),
            "rsi14": _r(r14),
            "sma200": _r(s200),
            "supp_6m": _r(l126),
            "dist_supp": _r(dist_supp, 100),
            "mcap_b": _r(mcap_b),
            "zone": tech_zone,
            "cyclical_trap": cyclical_trap,
            "cyc_reason": "; ".join(cyc_reasons),
            "value_trap": value_trap,
            "val_reason": "; ".join(val_reasons),
            "score": score_100,
            "raw_score": round(float(total_score), 2),
            "score_parts": score_parts,
            "val_bands": val_bands,
            "chart": chart_pts,
            "chart_dates": chart_dates,
        })

    stocks_payload.sort(key=lambda x: x["score"], reverse=True)

    # Load or run point-in-time validation summary
    val_summary = None
    val_json_path = os.path.join(RESULTS_DIR, "validation_summary.json")
    if os.path.exists(val_json_path):
        try:
            with open(val_json_path, "r", encoding="utf-8") as f:
                val_summary = json.load(f)
        except Exception:
            val_summary = None
    if val_summary is None and not val_df.empty:
        try:
            from validate_screener import run_validation
            val_summary = run_validation()
        except Exception as e:
            print(f"  (Validation skipped: {e})")

    clean_count = sum(1 for s in stocks_payload if not s["cyclical_trap"] and not s["value_trap"])
    cyc_count = sum(1 for s in stocks_payload if s["cyclical_trap"])
    val_count = sum(1 for s in stocks_payload if s["value_trap"])

    payload = {
        "macro": macro,
        "universe": {
            "total_scanned": len(all_tickers),
            "peer_groups": len(industry_med_pe) + len(sector_med_pe),
            "passed_gate": len(stocks_payload),
            "clean_count": clean_count,
            "cyc_count": cyc_count,
            "val_count": val_count,
            "funnel": {
                "scanned": len(all_tickers),
                "eligible": n_eligible,
                "pullback": n_pullback,
                "profitable_growth": len(pre_cands),
                "passed_val_cap": len(stocks_payload),
                "clean_compounders": clean_count,
                "traps_filtered": len(stocks_payload) - clean_count,
            },
        },
        "validation": val_summary,
        "stocks": stocks_payload,
    }

    json_path = os.path.join(RESULTS_DIR, "screener_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    html_path = os.path.join(RESULTS_DIR, "dashboard.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(build_dashboard_html(payload, standalone_local=True))

    # Crisp terminal printout
    secular = [s for s in stocks_payload if not s["cyclical_trap"] and not s["value_trap"]][:15]
    cyc_list = [s["ticker"] for s in stocks_payload if s["cyclical_trap"]][:10]
    val_list = [s["ticker"] for s in stocks_payload if s["value_trap"] and not s["cyclical_trap"]][:10]

    print(f"\n=== SMART MONEY SCREENER | {macro['as_of']} | MACRO: {macro['regime']} ===")
    print(f"SPY: ${macro['spy_px']} ({macro['spy_vs200']:+.1f}% vs 200d) | QQQ: ${macro['qqq_px']} ({macro['qqq_vs200']:+.1f}% vs 200d) | Breadth >200d: {macro['breadth_200']:.1f}% | 3M T-Bill: {macro['tbill']:.2f}%")
    print(f"Scanned {len(all_tickers)} stocks -> {len(stocks_payload)} discounted quality -> {clean_count} clean secular compounders\n")
    t_rows = [{
        "Ticker": s["ticker"], "Price": f"${s['price']:.2f}", "Off52w": f"{s['off_52wh']:.0f}%",
        "FwdPE": f"{s['fwd_pe']:.1f}x" if s["fwd_pe"] else "-",
        "vsPeers": f"{s['vs_peers_pe']:+.0f}%" if s["vs_peers_pe"] is not None else "-",
        "vsSelf4Y": f"{s['vs_self_val']:+.0f}%" if s["vs_self_val"] is not None else "-",
        "PE%ile": f"{s['pe_pctile']:.0f}%" if s["pe_pctile"] is not None else "-",
        "FCFYld": f"{s['fcf_yield']:.1f}%" if s["fcf_yield"] is not None else "-",
        "Debt/EB": "Fin" if s["is_fin"] else (f"{s['net_debt_ebitda']:.1f}x" if s["net_debt_ebitda"] is not None else "-"),
        "RevGr": f"{s['rev_gr']:+.0f}%", "Zone": s["zone"], "Score": f"{s['score']:.1f}",
    } for s in secular]
    pd.set_option("display.max_columns", 16)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(t_rows).to_string(index=False))
    print(f"\nCyclical traps hidden by default: {', '.join(cyc_list)}")
    print(f"Balance-sheet / value traps hidden by default: {', '.join(val_list)}")
    print(f"Static fallback saved to: {html_path}")

    if start_server and "--no-server" not in sys.argv:
        from web_app import serve_app
        serve_app(port=8765, open_browser=(open_browser and "--no-browser" not in sys.argv))
    elif open_browser and "--no-browser" not in sys.argv:
        try:
            webbrowser.open(f"file:///{html_path.replace(os.sep, '/')}")
        except Exception:
            pass
    return payload


if __name__ == "__main__":
    run_screener(open_browser=True, start_server=True)
