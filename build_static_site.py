r"""
Static GitHub Pages Exporter for Smart Money.

Builds a 100% self-contained static website inside c:\Smart_Money\docs\:
  - docs/index.html                 (exact web_ui.html, auto-detects static mode)
  - docs/.nojekyll
  - docs/data/bootstrap.json        (macro, pulse, 11 sectors, screener + funnel + earnings, all ~1,525 directory tickers)
  - docs/data/dca/<TICKER>.json     (Weekly & Monthly candles, Vol Demand, Fib .786-.843, unified scores & earnings)

Zero backend required — serves free forever on GitHub Pages with instant CDN loads.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

from dca_engine import SECTOR_ETF_MAP, SECTOR_TO_ETF, build_dca_chart_payload
from news_engine import load_or_fetch_earnings_map
from web_app import AppState, BASE_DIR, DATA_DIR, UI_HTML_PATH

DOCS_DIR = os.path.join(BASE_DIR, "docs")
OUT_DATA = os.path.join(DOCS_DIR, "data")
OUT_DCA = os.path.join(OUT_DATA, "dca")
EARNINGS_CACHE_PATH = os.path.join(DATA_DIR, "earnings_dates.json")

WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def _safe_name(ticker: str) -> str:
    s = re.sub(r"[^A-Z0-9._-]", "_", ticker.upper().strip())
    return f"_{s}" if s in WIN_RESERVED else s


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if (obj == obj and obj != float("inf") and obj != float("-inf")) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(obj), f, separators=(",", ":"), allow_nan=False)


def build_static_site(fetch_earnings: bool = True, screener_only: bool = False) -> dict:
    t0 = time.time()
    os.makedirs(OUT_DCA, exist_ok=True)

    # Clean up legacy removed folders/files so docs/ stays lean
    legacy_news = os.path.join(OUT_DATA, "news")
    if os.path.isdir(legacy_news):
        shutil.rmtree(legacy_news, ignore_errors=True)
    for old_f in ("market_news.json", "track_universe.json"):
        p = os.path.join(OUT_DATA, old_f)
        if os.path.exists(p):
            os.remove(p)

    # 1. Copy UI HTML + .nojekyll
    shutil.copy2(UI_HTML_PATH, os.path.join(DOCS_DIR, "index.html"))
    with open(os.path.join(DOCS_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    # 2. Load live AppState + refresh upcoming earnings dates for all screener + watchlist stocks
    state = AppState()
    earn_targets = list(dict.fromkeys(
        [s["ticker"] for s in state.screener_payload.get("stocks", [])]
        + state.load_watchlist()
        + ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "NVDA", "AVGO", "NFLX", "AMD", "PLTR", "ASTS", "ZETA", "HOOD"]
    ))
    earn_map = load_or_fetch_earnings_map(earn_targets, EARNINGS_CACHE_PATH, allow_network=fetch_earnings)
    state.earnings_map = earn_map
    for s in state.screener_payload.get("stocks", []):
        s["earnings"] = earn_map.get(s["ticker"])
    for d in state.directory:
        d["earnings"] = earn_map.get(d["ticker"])
    soon_count = sum(1 for e in earn_map.values() if e.get("soon"))
    print(f"Earnings coverage: {len(earn_map)} upcoming dates loaded ({soon_count} within 7 days)")

    boot = {
        "loaded_at": state.loaded_at,
        "macro": state.screener_payload.get("macro", {}),
        "pulse": state.market_pulse,
        "sectors": state.sectors,
        "universe": state.screener_payload.get("universe", {}),
        "stocks": state.screener_payload.get("stocks", []),
        "directory": state.directory,
        "watchlist": state.load_watchlist(),
        "refresh": {"running": False, "message": "Static daily build", "last_finished": state.loaded_at},
    }
    _write_json(os.path.join(OUT_DATA, "bootstrap.json"), boot)

    # 3. Pre-compute DCA JSON for all directory tickers + 11 sector ETFs (or screener-only fast refresh)
    spy_w = state.benchmarks["close"]["SPY"].dropna().resample("W-FRI").last() if "SPY" in state.benchmarks.get("close", {}) else None
    se_c = state.sector_etfs.get("close") if isinstance(state.sector_etfs, dict) else None
    sec_w_map = {}
    if se_c is not None and not se_c.empty:
        for gics, etf_sym in SECTOR_TO_ETF.items():
            if etf_sym in se_c.columns:
                sec_w_map[gics] = se_c[etf_sym].dropna().resample("W-FRI").last()

    if screener_only:
        all_tickers = [s["ticker"] for s in state.screener_payload.get("stocks", [])]
    else:
        all_tickers = [d["ticker"] for d in state.directory]
        for etf, _, _ in SECTOR_ETF_MAP:
            if etf not in all_tickers:
                all_tickers.append(etf)

    built_dca = 0
    for idx, tkr in enumerate(all_tickers, 1):
        ohlcv, meta = state.get_ohlcv_and_meta(tkr)
        if ohlcv is None or len(ohlcv) < 30:
            continue
        meta = dict(meta)
        meta["earnings"] = earn_map.get(tkr)
        sec_w = sec_w_map.get(str(meta.get("sector") or ""))
        w_pay = build_dca_chart_payload(ohlcv, ticker=tkr, tf="W", years=10.0, stock_meta=meta, val_df=state.val_df, spy_w_close=spy_w, sec_w_close=sec_w)
        m_pay = build_dca_chart_payload(ohlcv, ticker=tkr, tf="M", years=10.0, stock_meta=meta, val_df=state.val_df, spy_w_close=spy_w, sec_w_close=sec_w)
        _write_json(os.path.join(OUT_DCA, f"{_safe_name(tkr)}.json"), {"W": w_pay, "M": m_pay})
        built_dca += 1
        if idx % 300 == 0 or idx == len(all_tickers):
            print(f"  Exported DCA bundles: {built_dca}/{len(all_tickers)}")

    elapsed = round(time.time() - t0, 1)
    summary = {"docs_dir": DOCS_DIR, "dca_bundles": built_dca, "earnings_dates": len(earn_map), "earnings_soon_7d": soon_count, "seconds": elapsed}
    print(f"Built static GitHub Pages site in {elapsed}s -> {built_dca} DCA bundles, {len(earn_map)} earnings dates ({soon_count} within 7d)")
    return summary


if __name__ == "__main__":
    no_net = "--no-news" in sys.argv or "--no-earnings" in sys.argv
    scr_only = "--screener-only" in sys.argv
    build_static_site(fetch_earnings=not no_net, screener_only=scr_only)
