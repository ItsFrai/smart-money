r"""
Static GitHub Pages Exporter for Smart Money.

Builds a 100% self-contained static website inside c:\Smart_Money\docs\:
  - docs/index.html                 (exact web_ui.html, auto-detects static mode)
  - docs/.nojekyll
  - docs/data/bootstrap.json        (macro, pulse, 11 sectors, screener + funnel, all ~1,530 directory tickers)
  - docs/data/track_universe.json   (full universe DCA signal track record + Weighted vs Blind 1X)
  - docs/data/market_news.json      (latest Market Wire headlines)
  - docs/data/dca/<TICKER>.json     (Weekly & Monthly candles, Vol Demand, Fib .786-.843, RSI div, scores & track record)
  - docs/data/news/<TICKER>.json    (headlines, relative move & earnings for top screener, watchlist, ETFs & crypto)

Zero backend required — serves free forever on GitHub Pages with instant CDN loads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import shutil
import sys
import time

from dca_engine import SECTOR_ETF_MAP, build_dca_chart_payload, compute_candle_zones, resample_ohlcv
from news_engine import get_earnings, get_market_news, get_ticker_news
from track_record import (
    HORIZONS,
    build_universe_track_record,
    compare_weighted_vs_blind_dca,
    load_universe_track_record,
    summarize,
    zone_entries,
)
from web_app import AppState, BASE_DIR, UI_HTML_PATH

DOCS_DIR = os.path.join(BASE_DIR, "docs")
OUT_DATA = os.path.join(DOCS_DIR, "data")
OUT_DCA = os.path.join(OUT_DATA, "dca")
OUT_NEWS = os.path.join(OUT_DATA, "news")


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


def build_static_site(fetch_news: bool = True, max_news_tickers: int = 45) -> dict:
    t0 = time.time()
    os.makedirs(OUT_DCA, exist_ok=True)
    os.makedirs(OUT_NEWS, exist_ok=True)

    # 1. Copy UI HTML + .nojekyll
    shutil.copy2(UI_HTML_PATH, os.path.join(DOCS_DIR, "index.html"))
    with open(os.path.join(DOCS_DIR, ".nojekyll"), "w", encoding="utf-8") as f:
        f.write("")

    # 2. Load live AppState
    state = AppState()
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

    # 3. Universe track record
    u_track = load_universe_track_record() or build_universe_track_record()
    _write_json(os.path.join(OUT_DATA, "track_universe.json"), u_track)

    # 4. Pre-compute DCA + per-ticker Track Record JSON for all directory tickers + 11 sector ETFs
    spy_daily = state.benchmarks["close"]["SPY"].dropna()
    spy_w = spy_daily.resample("W-FRI").last()
    spy_m = spy_daily.resample("ME").last()

    all_tickers = [d["ticker"] for d in state.directory]
    for etf, _, _ in SECTOR_ETF_MAP:
        if etf not in all_tickers:
            all_tickers.append(etf)

    built_dca = 0
    for idx, tkr in enumerate(all_tickers, 1):
        ohlcv, meta = state.get_ohlcv_and_meta(tkr)
        if ohlcv is None or len(ohlcv) < 30:
            continue
        w_pay = build_dca_chart_payload(ohlcv, ticker=tkr, tf="W", years=10.0, stock_meta=meta, val_df=state.val_df)
        m_pay = build_dca_chart_payload(ohlcv, ticker=tkr, tf="M", years=10.0, stock_meta=meta, val_df=state.val_df)

        # Compact per-ticker track record for Weekly & Monthly
        w_bars = resample_ohlcv(ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv.get("volume"), "W")
        m_bars = resample_ohlcv(ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv.get("volume"), "M")
        wz = compute_candle_zones(w_bars, "W")
        mz = compute_candle_zones(m_bars, "M")
        w_ent = zone_entries(wz, None, spy_w, HORIZONS, warmup=52)
        m_ent = zone_entries(mz, None, spy_m, {"3m": 3, "6m": 6, "12m": 12}, warmup=12)

        bundle = {
            "W": w_pay,
            "M": m_pay,
            "track": {
                "W": {
                    "symbol": tkr,
                    "start": str(wz.index[0].date()) if len(wz) else "",
                    "zones": summarize(w_ent),
                    "vs_blind": compare_weighted_vs_blind_dca(wz, tf="W", years=5.0),
                },
                "M": {
                    "symbol": tkr,
                    "start": str(mz.index[0].date()) if len(mz) else "",
                    "zones": summarize(m_ent),
                    "vs_blind": compare_weighted_vs_blind_dca(mz, tf="M", years=5.0),
                },
            },
        }
        _write_json(os.path.join(OUT_DCA, f"{_safe_name(tkr)}.json"), bundle)
        built_dca += 1
        if idx % 300 == 0 or idx == len(all_tickers):
            print(f"  Exported DCA bundles: {built_dca}/{len(all_tickers)}")

    # 5. Export Top Priority Ticker News (optional offline skip with --no-news)
    built_news = 0
    if fetch_news:
        # Priority list: top clean screener stocks + watchlist + ETFs + Crypto + notable traps
        priority = []
        seen = set()
        top_clean = [s["ticker"] for s in boot["stocks"] if not s["cyclical_trap"] and not s["value_trap"]][:25]
        seed = top_clean + boot["watchlist"] + ["BTC-USD", "ETH-USD", "SOL-USD", "SPY", "QQQ", "HOOD", "ZETA", "ASTS", "ORCL", "FICO", "MU"]
        for t in seed:
            if t not in seen:
                seen.add(t)
                priority.append(t)
        priority = priority[:max_news_tickers]

        def _fetch_one_news(t: str) -> tuple[str, dict]:
            d = state.dir_by_ticker.get(t) or state.screener_by_ticker.get(t) or {}
            name = d.get("short_name") or t
            p = dict(get_ticker_news(t, name))
            p["relative"] = state.compute_relative_move(t)
            p["earnings"] = get_earnings(t)
            return t, p

        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_fetch_one_news, t) for t in priority]
            for fut in as_completed(futs):
                try:
                    t, p = fut.result()
                    _write_json(os.path.join(OUT_NEWS, f"{_safe_name(t)}.json"), p)
                    built_news += 1
                except Exception:
                    pass
    else:
        pass

    elapsed = round(time.time() - t0, 1)
    summary = {"docs_dir": DOCS_DIR, "dca_bundles": built_dca, "news_bundles": built_news, "seconds": elapsed}
    print(f"Built static GitHub Pages site in {elapsed}s -> {built_dca} DCA bundles, {built_news} news bundles at {DOCS_DIR}")
    return summary


if __name__ == "__main__":
    no_news = "--no-news" in sys.argv
    build_static_site(fetch_news=not no_news)
