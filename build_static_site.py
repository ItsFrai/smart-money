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

import csv
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from data_store import extra_tickers
from dca_engine import SECTOR_ETF_MAP, SECTOR_TO_ETF, build_dca_chart_payload, annualised_vol, entry_price, fcf_negative_last, loss_years_4y, strong_setup_flag, volatility_thirds, weeks_since_gap_cross
from news_engine import load_or_fetch_earnings_map
from market_calendar import holiday_list
from signal_ledger import summarize_ledger
from web_app import AppState, BASE_DIR, DATA_DIR, LEGAL_DIR, LEGAL_PAGES, UI_HTML_PATH

DOCS_DIR = os.path.join(BASE_DIR, "docs")
OUT_DATA = os.path.join(DOCS_DIR, "data")
OUT_DCA = os.path.join(OUT_DATA, "dca")
EARNINGS_CACHE_PATH = os.path.join(DATA_DIR, "earnings_dates.json")

WIN_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}

# Only fields the page reads (or the quality gate checks). Everything else stays in results/screener_data.json.
# peer_group / vs_peers_pe / val_bands.peer stay on purpose: the Value score uses peers (CLAUDE.md).
LEAN_STOCK_KEYS = (
    "ticker", "short_name", "sector", "industry", "is_fin", "price", "off_52wh",
    "fwd_pe", "trail_pe", "vs_peers_pe", "vs_self_val", "rev_gr", "fwd_rev_g_y1",
    "roic", "share_cagr_3y", "sh_yoy", "eps_rev_up_30d", "eps_rev_down_30d",
    "score", "val_bands",
    "cyclical_trap", "value_trap", "capex_cycle", "cyc_reason", "val_reason", "peer_group",
    "qualified_setup", "setup_note", "biz",
    "dca_zone", "dca_mult",
    "exhaustion_score", "exhaustion_state", "conviction", "earnings",
    "rsi_bull_div", "balance_sheet", "dilution_warning",
    "loss_years_4y", "loss_years_n", "lose_now", "fcf_neg_last", "strong_setup", "vol_lbl", "thin_margin", "trap_warn",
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
    # never read by the page (17 Dec cleanup); still in results/screener_data.json and the local app
    "daily_rsi", "tech_score", "w_rsi", "exhaustion_capped", "trigger_reason", "new_trigger",
    "conviction_cap_reason",
))


def _lean_dir_item(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if k in DIR_OMIT_KEYS:
            continue
        # The page counts the days itself, so a date up to 12 days out covers a long weekend with no new build.
        if k == "earnings" and isinstance(v, dict) and not 0 <= v.get("days", 99) <= 12:
            continue
        if v is None or v == "" or v == [] or v is False:
            continue
        out[k] = v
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
    return volatility_thirds(vols, extra_tickers())


def _safe_name(ticker: str) -> str:
    s = re.sub(r"[^A-Z0-9._-]", "_", ticker.upper().strip())
    return f"_{s}" if s in WIN_RESERVED else s


def _num(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def business_basis(meta: dict) -> tuple[dict, dict, bool] | None:
    """(now, before, by_year): the two periods the business section compares. The last 12 months against the last fiscal
    year, but a year that ended two quarters ago or less is still most of those 12 months, so a steady grower would read
    as flat (Cintas +2%, really +8%). Then the last year is compared with the one before (`by_year`), unless either
    step shows a loss or a fall: then the newest numbers count. Only reported numbers, never an estimate of last year's 12 months."""
    rows, ttm = meta.get("financials_4y") or [], meta.get("financials_ttm")
    if not rows or (not ttm and len(rows) < 2):
        return None
    if not ttm:
        return rows[-1], rows[-2], True
    held = lambda a, b: (all(_num(x.get(k)) and x[k] > 0 for x in (a, b) for k in ("rev", "ni"))
                         and a["rev"] >= 0.97 * b["rev"] and a["ni"] >= 0.9 * b["ni"])
    if ttm.get("early") and len(rows) > 1 and held(ttm, rows[-1]) and held(rows[-1], rows[-2]):
        return rows[-1], rows[-2], True
    return ttm, rows[-1], False


def business_code(meta: dict) -> str | None:
    """Did the business fall too? Sales and profit (`business_basis`) plus analysts' profit-per-share growth for this
    year. The page words these codes (`didHtml`) and the list's "Still growing" toggle keeps `grow`. None when a needed
    number is missing."""
    basis = business_basis(meta)
    if not basis:
        return None
    now, was, _ = basis
    if not all(_num(x.get(k)) for x in (now, was) for k in ("rev", "ni")) or now["rev"] <= 0 or was["rev"] <= 0:
        return None
    if now["ni"] < 0:
        return "loss"
    if was["ni"] <= 0:
        return "back"
    s, p = (now["rev"] / was["rev"] - 1) * 100, (now["ni"] / was["ni"] - 1) * 100
    e = meta.get("fwd_eps_g_y0") if _num(meta.get("fwd_eps_g_y0")) else None
    if s > -3 and p > -3 and e is not None and e < -10:
        return "exp"
    if s < -3 or p < -10:
        return "shrink"
    if s > 3 and p > 3 and (e is None or e > 0):
        return "grow"
    return "mixed"


def row_warning_fields(meta: dict, trap_warn: str = "") -> dict:
    """Warning facts for a list row, read from the weekly payload's `meta` (what the stock page reads), so the
    list never calls a stock clean while its page warns. Only the fields that apply are returned, to save bytes."""
    num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)
    rows = meta.get("financials_4y") or []
    is_fin = bool(meta.get("is_fin"))
    out = {}
    lost = loss_years_4y(rows)
    if lost > 0:
        out["loss_years_4y"] = lost
        years = sum(num((r or {}).get("ni")) for r in rows)
        if years != 4:  # the page counts the years on file; rows assume 4
            out["loss_years_n"] = years
    ttm = meta.get("financials_ttm") or {}
    if fcf_negative_last(rows, is_fin, ttm):
        out["fcf_neg_last"] = 1
    if num(ttm.get("ni")) and ttm["ni"] < 0:
        out["lose_now"] = 1
    margin = rows[-1].get("margin_pct") if rows else None
    if not is_fin and num(margin) and 0 <= margin < 5:
        out["thin_margin"] = margin
    down, up = meta.get("eps_rev_down_30d"), meta.get("eps_rev_up_30d")
    if num(down) and num(up) and down > up:
        out["eps_rev_down_30d"], out["eps_rev_up_30d"] = down, up
    if num(meta.get("sh_yoy")) and meta["sh_yoy"] > 3:
        out["sh_yoy"] = meta["sh_yoy"]
    for k in ("val_reason", "cyc_reason"):
        if meta.get(k):
            out[k] = meta[k]
    # Stocks outside the screener have no trap flags; the page warns from the quality check's text instead.
    if trap_warn and not meta.get("value_trap") and not meta.get("cyclical_trap"):
        out["trap_warn"] = re.sub(r"^[^:]*: ?", "", trap_warn)
    return out


def full_name(yahoo: str, listed: str) -> str:
    """Yahoo cuts company names at 31 characters ("Capital One Financial Corporati"). For those, use the name in
    the index list ("Capital One"), without Wikipedia's "(The)" and footnote marks."""
    yahoo = yahoo or ""
    listed = re.sub(r"\s*\(The\)$|\[\w+\]", "", listed or "").strip()
    cut = len(yahoo) >= 30 and not re.search(r"\b(Inc|Incorporated|Corp|Corporation|Company|Ltd|PLC|Trust)\.?$", yahoo)
    return listed if cut and listed and listed != "nan" else yahoo


SPARK_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"  # sparkPoints in web_ui.html reads the same order


def spark_text(candles: list, weeks: int = 53) -> str:
    """The past year's weekly closes for the list's mini chart, one character a week: 0 = $0, 63 = the year's top
    close. About 60 bytes a stock. Empty when there are fewer than 13 weeks or a week has no close."""
    closes = [c.get("c") for c in candles[-weeks:]]
    if len(closes) < 13 or not all(isinstance(c, (int, float)) and math.isfinite(c) and c > 0 for c in closes):
        return ""
    top = max(closes)
    return "".join(SPARK_CHARS[round(c / top * 63)] for c in closes)


def gap_bars_back(series: list, weeks: int) -> int:
    """`gap_x` counts finished weeks. A stock's unfinished week is one more bar on the mini chart, with no Buy gap yet."""
    unfinished = series[-1].get("fund_mode") == "live" and series[-1].get("conv_hist") is None
    return weeks + (1 if unfinished else 0)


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


def _tag(item: dict, ticker: str, vol_lbl: dict, strong: set, warns: dict) -> dict:
    """Copy of a row with the build-time tags: warning facts, `vol_lbl` (volatility third) and `strong_setup`."""
    out = {**item, **warns.get(ticker, {})}
    if ticker in vol_lbl:
        out["vol_lbl"] = vol_lbl[ticker]
    if ticker in strong:
        out["strong_setup"] = 1
    return out


def _build_boot(state, stock_items: list, vol_lbl: dict, strong: set, warns: dict) -> dict:
    return {
        "loaded_at": state.loaded_at,
        "macro": state.screener_payload.get("macro", {}),
        "pulse": state.market_pulse,
        "sectors": state.sectors,
        "universe": state.screener_payload.get("universe", {}),
        "stocks": [_lean_stock_item(_tag(s, s["ticker"], vol_lbl, strong, warns)) for s in stock_items],
        "directory": [_lean_dir_item(_tag(d, d["ticker"], vol_lbl, strong, warns)) for d in state.directory],
        # repo_url names the owner's GitHub account, which the public site must not show.
        "ledger": {k: v for k, v in summarize_ledger(prices=(state.s_open, state.s_close, state.benchmarks)).items() if k != "repo_url"},
        "watchlist": state.load_watchlist(),
        "refresh": {"running": False, "message": "Static daily build", "last_finished": state.loaded_at},
        # NYSE closures so the browser can tell when `as_of` has fallen behind (late-data banner).
        "market_holidays": holiday_list([time.gmtime().tm_year - 1, time.gmtime().tm_year, time.gmtime().tm_year + 1]),
    }


_SHARED = None  # what every stock reads; set before the workers are forked, so none of it is copied to them


def _build_stock(tkr: str) -> dict | None:
    """Write one stock's file and return what its list row needs; None when there is too little history."""
    state, earn_map, spy_w, spy_d, sec_w_map, sec_d_map = _SHARED
    out = {}
    fund_df = getattr(state, "fund_df", None)
    ohlcv, meta = state.get_ohlcv_and_meta(tkr)
    if ohlcv is None or len(ohlcv) < 30:
        return None
    meta = dict(meta)
    meta["earnings"] = earn_map.get(tkr)
    sec_key = str(meta.get("sector") or "")
    meta["is_fin"] = sec_key == "Financials"  # rows outside the screener don't carry it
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
    if _is_plain_stock(meta.get("sector")):
        out["warns"] = row_warning_fields(w_pay.get("meta") or {}, w_pay.get("trap_warn") or "")
        biz = business_code(w_pay.get("meta") or {})
        if biz:  # before the write: the stock page reads it, and the list row carries the same one
            out["warns"]["biz"] = w_pay["meta"]["biz"] = biz
            w_pay["meta"]["biz_by_year"] = business_basis(w_pay["meta"])[2]
    row = state.dir_by_ticker.get(tkr) or {}
    if _is_plain_stock(meta.get("sector")) and row.get("dca_zone") != "4X DCA":
        # Stock file only, so bootstrap.json doesn't grow. null = out of reach; no key = data from before this.
        level = entry_price(ohlcv)
        # Down to the cent: rounding up can lift it back out of Deep discount.
        w_pay.setdefault("meta", {})["entry_at"] = None if level is None else math.floor(level * 100) / 100
    _write_json(os.path.join(OUT_DCA, f"{_safe_name(tkr)}.json"), {"W": w_pay, "M": m_pay})
    if _is_plain_stock(meta.get("sector")):
        cap = (w_pay.get("meta") or {}).get("mcap_b")
        if isinstance(cap, (int, float)) and cap > 0:
            out["size"] = float(f"{cap:.3g}")
    _ss = w_pay.get("score_series") or []
    out["spark"] = spark_text(w_pay.get("candles") or [])
    weeks = weeks_since_gap_cross(_ss, w_pay.get("candles") or [])
    if weeks is not None:
        out["gap_x"] = weeks
        out["gap_bar"] = gap_bars_back(_ss, weeks)
    if _ss and _ss[-1].get("fund_mode") != "tech_only" and _is_plain_stock(meta.get("sector")):
        _cd = w_pay.get("candles") or []
        if len(_cd) == len(_ss) and strong_setup_flag(
            [c.get("c") for c in _cd], [r.get("conv") for r in _ss], _cd[-1].get("z")
        ):
            out["strong"] = True
    return out


def _map_stocks(tickers: list[str]):
    """`_build_stock` over every ticker, one process per core. BUILD_WORKERS=1, or no fork (Windows), runs in turn."""
    n = int(os.environ.get("BUILD_WORKERS") or os.cpu_count() or 1)
    if n < 2 or "fork" not in multiprocessing.get_all_start_methods():
        yield from map(_build_stock, tickers)
        return
    with ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("fork")) as pool:
        yield from pool.map(_build_stock, tickers, chunksize=8)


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
    for legal_page in (*LEGAL_PAGES, "share.png", "icon.png"):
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
    listed = {}
    meta_path = os.path.join(DATA_DIR, "universe_meta.csv")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8", newline="") as f:
            listed = {r["Symbol"]: r["Security"] for r in csv.DictReader(f)}
    for item in [*state.screener_payload.get("stocks", []), *state.directory]:
        item["short_name"] = full_name(item.get("short_name"), listed.get(item["ticker"]))
    soon_count = sum(1 for e in earn_map.values() if e.get("soon"))
    print(f"Earnings coverage: {len(earn_map)} upcoming dates loaded ({soon_count} within 7 days)")

    raw_stocks = state.screener_payload.get("stocks", [])
    has_qual_flag = any("qualified_setup" in s for s in raw_stocks)
    qualified_stocks = [s for s in raw_stocks if s.get("qualified_setup")] if has_qual_flag else raw_stocks
    vol_lbl = compute_vol_labels(state)
    strong = set()  # tickers with the "Strong setup" tag, filled in the DCA loop below
    warns = {}  # ticker -> row_warning_fields, filled in the DCA loop below
    gap_x = {}  # ticker -> weeks since the last signal (buy_gap_signals), filled in the DCA loop below
    gap_bar = {}  # same signals, as weekly bars back from the newest one: where the mini chart draws its dot
    sparks = {}  # ticker -> spark_text, filled in the DCA loop below
    sizes = {}  # ticker -> market value in $ billions, for the company size filter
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
    global _SHARED
    _SHARED = (state, earn_map, spy_w, spy_d, sec_w_map, sec_d_map)
    for idx, (tkr, out) in enumerate(zip(all_tickers, _map_stocks(all_tickers)), 1):
        if out is None:
            continue
        for key, bucket in (("warns", warns), ("size", sizes), ("spark", sparks), ("gap_x", gap_x), ("gap_bar", gap_bar)):
            if key in out:
                bucket[tkr] = out[key]
        if out.get("strong"):
            strong.add(tkr)
        built_dca += 1
        if idx % 300 == 0 or idx == len(all_tickers):
            print(f"  Exported DCA bundles: {built_dca}/{len(all_tickers)}")
    _SHARED = None

    # 4. The bootstrap is written last, because the Strong setup tags come from the weekly DCA series above.
    for d in state.directory:
        if d["ticker"] in gap_x:
            d["gap_x"] = gap_x[d["ticker"]]
            d["gap_bar"] = gap_bar[d["ticker"]]
        d["spark"] = sparks.get(d["ticker"], "")
        d["mcap_b"] = sizes.get(d["ticker"])
    boot = _build_boot(state, qualified_stocks, vol_lbl, strong, warns)
    _write_json(os.path.join(OUT_DATA, "bootstrap.json"), boot)

    elapsed = round(time.time() - t0, 1)
    summary = {"docs_dir": DOCS_DIR, "dca_bundles": built_dca, "earnings_dates": len(earn_map), "earnings_soon_7d": soon_count, "seconds": elapsed}
    print(f"Built static GitHub Pages site in {elapsed}s -> {built_dca} DCA bundles, {len(earn_map)} earnings dates ({soon_count} within 7d)")
    return summary


if __name__ == "__main__":
    no_net = "--no-news" in sys.argv or "--no-earnings" in sys.argv
    scr_only = "--screener-only" in sys.argv
    build_static_site(fetch_earnings=not no_net, screener_only=scr_only)
