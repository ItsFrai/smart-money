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

from dca_engine import SECTOR_ETF_MAP, SECTOR_TO_ETF, build_dca_chart_payload, annualised_vol, extract_financials_4y, fcf_negative_last, loss_years_4y, strong_setup_flag, volatility_thirds
from news_engine import load_or_fetch_earnings_map
from market_calendar import holiday_list
from signal_ledger import summarize_ledger
from web_app import AppState, BASE_DIR, DATA_DIR, LEGAL_DIR, LEGAL_PAGES, UI_HTML_PATH

DOCS_DIR = os.path.join(BASE_DIR, "docs")
OUT_DATA = os.path.join(DOCS_DIR, "data")
OUT_DCA = os.path.join(OUT_DATA, "dca")
EARNINGS_CACHE_PATH = os.path.join(DATA_DIR, "earnings_dates.json")

WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}

LEAN_STOCK_KEYS = (
    "ticker", "short_name", "sector", "industry", "is_fin", "price", "off_52wh",
    "fwd_pe", "trail_pe", "vs_peers_pe", "vs_self_val", "rev_gr", "fwd_rev_g_y1",
    "fwd_eps_g_y1", "fwd_eps_growth", "rev_trend_90d_y1", "roe", "pb_ratio",
    "fcf_yield", "net_debt_ebitda", "roic", "roic_4y_med", "fcf_to_ni", "op_mgn",
    "op_mgn_trend", "share_cagr_3y", "sh_yoy", "eps_rev_up_30d", "eps_rev_down_30d",
    "eps_beat_4q", "eps_beat_n", "score", "score_cap_reason", "score_parts", "val_bands",
    "cyclical_trap", "value_trap", "capex_cycle", "cyc_reason", "val_reason", "peer_group",
    "supp_6m", "qualified_setup", "setup_note",
    "dca_zone", "dca_mult", "dca_zone_m", "dca_mult_m", "location_score",
    "exhaustion_score", "exhaustion_state", "exhaustion_signals", "exhaustion_parts",
    "exhaustion_capped", "tech_score", "conviction", "conviction_cap_reason", "earnings",
    "new_trigger", "trigger_reason", "daily_rsi", "rsi_bull_div", "balance_sheet", "dilution_warning",
    "loss_years_4y", "fcf_neg_last", "strong_setup", "vol_lbl",
)
VAL_BAND_KEYS = ("name", "val", "low", "med", "high", "peer", "basis", "unit", "cheap")


def _lean_stock_item(s: dict) -> dict:
    out = {}
    for k in LEAN_STOCK_KEYS:
        if k not in s:
            continue
        v = s[k]
        if k == "val_bands" and isinstance(v, list):
            nb = []
            for b in v:
                if not isinstance(b, dict):
                    continue
                b2 = {bk: b[bk] for bk in VAL_BAND_KEYS if bk in b}
                if "4Y" in str(b2.get("basis", "")):
                    b2["basis"] = "4Y"
                else:
                    b2.pop("basis", None)
                if not b2.get("cheap"):
                    b2.pop("cheap", None)
                nb.append(b2)
            v = nb
        if k == "sh_yoy" and not (isinstance(v, (int, float)) and v > 3):
            continue  # only the warning case, to save bytes
        if v is None or v == "" or v == [] or v is False:
            continue
        out[k] = v
    return out


DIR_OMIT_KEYS = frozenset((
    "score_series", "daily_score_series", "chart", "chart_dates", "financials_4y",
    "exhaustion_parts", "exhaustion_parts_raw", "exhaustion_signals", "in_screener",
    "dca_mult_m", "dca_zone_m", "location_score", "fundamentals_as_of", "swing_levels",
))


def _lean_dir_item(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if k in DIR_OMIT_KEYS:
            continue
        if k == "earnings" and isinstance(v, dict) and not v.get("soon"):
            continue
        if v is None or v == "" or v == [] or v is False:
            continue
        out[k] = v
    return out


def _with_loss_years(s: dict, state) -> dict:
    """Copy of a screener row with `loss_years_4y` (years of net loss in the last 4) and `fcf_neg_last` (free cash flow
    negative in the latest reported year, not for financials). Each is set only when true, to save bytes."""
    rows = extract_financials_4y(s["ticker"], fund_df=getattr(state, "fund_df", None), val_df=getattr(state, "val_df", None))
    out = dict(s)
    n = loss_years_4y(rows)
    if n > 0:
        out["loss_years_4y"] = n
    if fcf_negative_last(rows, bool(s.get("is_fin"))):
        out["fcf_neg_last"] = 1
    return out


def _is_plain_stock(sector) -> bool:
    return str(sector or "") not in ("Crypto", "Index ETF", "Sector ETF", "")


def compute_vol_labels(state) -> dict:
    """{ticker: 's'|'n'|'v'} for plain stocks: annualised daily-return volatility over 252 days, split in thirds."""
    vols = {}
    for d in state.directory:
        if not _is_plain_stock(d.get("sector")):
            continue
        ohlcv, _ = state.get_ohlcv_and_meta(d["ticker"])
        if ohlcv is None or "close" not in ohlcv.columns:
            continue
        v = annualised_vol(ohlcv["close"].dropna().tolist())
        if v is not None:
            vols[d["ticker"]] = v
    return volatility_thirds(vols)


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


def _tag(item: dict, ticker: str, vol_lbl: dict, strong: set) -> dict:
    """Copy of a row with the build-time tags: `vol_lbl` (volatility third) and `strong_setup`."""
    out = dict(item)
    if ticker in vol_lbl:
        out["vol_lbl"] = vol_lbl[ticker]
    if ticker in strong:
        out["strong_setup"] = 1
    return out


def _build_boot(state, stock_items: list, vol_lbl: dict, strong: set) -> dict:
    return {
        "loaded_at": state.loaded_at,
        "macro": state.screener_payload.get("macro", {}),
        "pulse": state.market_pulse,
        "sectors": state.sectors,
        "universe": state.screener_payload.get("universe", {}),
        "stocks": [_lean_stock_item(_tag(s, s["ticker"], vol_lbl, strong)) for s in stock_items],
        "directory": [_lean_dir_item(_tag(d, d["ticker"], vol_lbl, strong)) for d in state.directory],
        "ledger": summarize_ledger(prices=(state.s_open, state.s_close, state.benchmarks)),
        "watchlist": state.load_watchlist(),
        "refresh": {"running": False, "message": "Static daily build", "last_finished": state.loaded_at},
        # NYSE closures so the browser can tell when `as_of` has fallen behind (late-data banner).
        "market_holidays": holiday_list([time.gmtime().tm_year - 1, time.gmtime().tm_year, time.gmtime().tm_year + 1]),
    }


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
    for legal_page in LEGAL_PAGES:
        shutil.copy2(os.path.join(LEGAL_DIR, legal_page), os.path.join(DOCS_DIR, legal_page))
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

    raw_stocks = state.screener_payload.get("stocks", [])
    has_qual_flag = any("qualified_setup" in s for s in raw_stocks)
    qualified_stocks = [s for s in raw_stocks if s.get("qualified_setup")] if has_qual_flag else raw_stocks
    vol_lbl = compute_vol_labels(state)
    strong = set()  # tickers with the "Strong setup" tag, filled in the DCA loop below
    stock_items = [_with_loss_years(s, state) for s in qualified_stocks]


    # 3. Pre-compute DCA JSON for all directory tickers + 11 sector ETFs (or screener-only fast refresh)
    b_c = state.benchmarks.get("close") if isinstance(state.benchmarks, dict) else None
    spy_d = b_c["SPY"].dropna() if (b_c is not None and "SPY" in b_c.columns) else None
    spy_w = spy_d.resample("W-FRI").last() if spy_d is not None else None
    se_c = state.sector_etfs.get("close") if isinstance(state.sector_etfs, dict) else None
    sec_d_map = {}
    sec_w_map = {}
    if se_c is not None and not se_c.empty:
        for gics, etf_sym in SECTOR_TO_ETF.items():
            if etf_sym in se_c.columns:
                sec_d = se_c[etf_sym].dropna()
                sec_d_map[gics] = sec_d
                sec_w_map[gics] = sec_d.resample("W-FRI").last()

    if screener_only:
        all_tickers = [s["ticker"] for s in state.screener_payload.get("stocks", [])]
    else:
        all_tickers = [d["ticker"] for d in state.directory]
        for etf, _, _ in SECTOR_ETF_MAP:
            if etf not in all_tickers:
                all_tickers.append(etf)

    built_dca = 0
    fund_df = getattr(state, "fund_df", None)
    for idx, tkr in enumerate(all_tickers, 1):
        ohlcv, meta = state.get_ohlcv_and_meta(tkr)
        if ohlcv is None or len(ohlcv) < 30:
            continue
        meta = dict(meta)
        meta["earnings"] = earn_map.get(tkr)
        sec_key = str(meta.get("sector") or "")
        sec_d = sec_d_map.get(sec_key)
        sec_w = sec_w_map.get(sec_key)
        w_pay = build_dca_chart_payload(
            ohlcv, ticker=tkr, tf="W", years=10.0, stock_meta=meta, val_df=state.val_df,
            fund_df=fund_df, spy_w_close=spy_w, sec_w_close=sec_w, spy_d_close=spy_d, sec_d_close=sec_d,
        )
        m_pay = build_dca_chart_payload(
            ohlcv, ticker=tkr, tf="M", years=10.0, stock_meta=meta, val_df=state.val_df,
            fund_df=fund_df, spy_w_close=spy_w, sec_w_close=sec_w, spy_d_close=spy_d, sec_d_close=sec_d,
        )
        _write_json(os.path.join(OUT_DCA, f"{_safe_name(tkr)}.json"), {"W": w_pay, "M": m_pay})
        _ss = w_pay.get("score_series") or []
        if _ss and _ss[-1].get("fund_mode") != "tech_only" and _is_plain_stock(meta.get("sector")):
            _cd = w_pay.get("candles") or []
            if len(_cd) == len(_ss) and strong_setup_flag(
                [c.get("c") for c in _cd], [r.get("conv") for r in _ss], _cd[-1].get("z")
            ):
                strong.add(tkr)
        built_dca += 1
        if idx % 300 == 0 or idx == len(all_tickers):
            print(f"  Exported DCA bundles: {built_dca}/{len(all_tickers)}")

    # 4. The bootstrap is written last, because the Strong setup tags come from the weekly DCA series above.
    boot = _build_boot(state, stock_items, vol_lbl, strong)
    _write_json(os.path.join(OUT_DATA, "bootstrap.json"), boot)

    elapsed = round(time.time() - t0, 1)
    summary = {"docs_dir": DOCS_DIR, "dca_bundles": built_dca, "earnings_dates": len(earn_map), "earnings_soon_7d": soon_count, "seconds": elapsed}
    print(f"Built static GitHub Pages site in {elapsed}s -> {built_dca} DCA bundles, {len(earn_map)} earnings dates ({soon_count} within 7d)")
    return summary


if __name__ == "__main__":
    no_net = "--no-news" in sys.argv or "--no-earnings" in sys.argv
    scr_only = "--screener-only" in sys.argv
    build_static_site(fetch_earnings=not no_net, screener_only=scr_only)
