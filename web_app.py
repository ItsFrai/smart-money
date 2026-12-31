r"""
Smart Money Local Web App Server (Zero external web dependencies — Python stdlib ThreadingHTTPServer).

Serves the 2-tab colorblind-safe Jarvis UI:
  - Tab 1: Screener (with 0-100 Score Breakdown + 5 Apples-to-Apples Valuation Bands + Market Pulse)
  - Tab 2: Weekly & Monthly OHLC Candlestick DCA Optimizer (all 510 stocks + SPY/QQQ + custom tickers)
"""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
import re
import socket
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser
from zoneinfo import ZoneInfo

import pandas as pd
from data_store import FUNDAMENTALS_PATH, VALUATIONS_PATH, read_table, extra_tickers

from dca_engine import (
    EXTRA_SECTOR_OVERRIDES,
    SECTOR_ETF_MAP,
    SECTOR_TO_ETF,
    _get_grouped_fundamentals,
    _normalize_single_ohlcv,
    build_dca_chart_payload,
    build_universe_directory,
    compute_balance_sheet_health,
    compute_dilution_warning,
    compute_sector_radar,
    fetch_custom_ticker_ohlcv,
)
import macro_pulse
from news_engine import get_earnings, load_or_fetch_earnings_map
from market_calendar import holiday_list
from signal_ledger import summarize_ledger

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
WATCHLIST_PATH = os.path.join(DATA_DIR, "watchlist.json")

# Request guards for the local server (see make_handler).
MAX_BODY_BYTES = 64 * 1024
LOCAL_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}
TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,11}$")
# Charts also cover index and futures symbols such as ^TNX, DX-Y.NYB and CL=F.
CHART_TICKER_RE = re.compile(r"^\^?[A-Z0-9][A-Z0-9.=\-]{0,11}$")


def is_loopback_host(host: str) -> bool:
    """True when the server only listens on this machine."""
    h = (host or "").strip().strip("[]").lower()
    if h in LOCAL_HOSTNAMES:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _hostname_of(host_header: str) -> str:
    """'127.0.0.1:8765' -> '127.0.0.1', '[::1]:8765' -> '::1'."""
    h = (host_header or "").strip().lower()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else h
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h
UI_HTML_PATH = os.path.join(BASE_DIR, "web_ui.html")
LEGAL_DIR = os.path.join(BASE_DIR, "legal")
LEGAL_PAGES = ("legal.html", "404.html")  # served at the site root; copied into docs/ by build_static_site.py

DEFAULT_WATCHLIST = {
    "tickers": ["NVDA", "AVGO", "APP", "ADBE", "INTU", "MSFT", "SPY", "QQQ"],
}


class AppState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.s_open = pd.DataFrame()
        self.s_high = pd.DataFrame()
        self.s_low = pd.DataFrame()
        self.s_close = pd.DataFrame()
        self.s_vol = pd.DataFrame()
        self.benchmarks: dict = {}
        self.sector_etfs: dict = {}
        self.sectors: list[dict] = []
        self.vix_s: pd.Series | None = None
        self.val_df = pd.DataFrame()
        self.fund_df = pd.DataFrame()
        self.bear_indices: dict = {}
        self.macro_assets: dict = {}
        self.crypto_ohlcv: dict = {}
        self.sector_map: dict = {}
        self.screener_payload: dict = {}
        self.screener_by_ticker: dict = {}
        self.directory: list[dict] = []
        self.dir_by_ticker: dict = {}
        self.market_pulse: dict = {}
        self.earnings_map: dict[str, dict] = {}
        self.custom_cache: dict[str, tuple[pd.DataFrame, dict]] = {}
        self.loaded_at: str = ""
        self.last_refresh_ts: float = 0.0
        self.cloud_mode: bool = (os.environ.get("CLOUD_MODE") == "1" or bool(os.environ.get("SPACE_ID")))
        self.refresh_state = {"running": False, "message": "Idle", "last_finished": None}
        self.reload()

    def reload(self) -> None:
        with self.lock:
            self.s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
            self.s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
            self.s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
            hi_p = os.path.join(DATA_DIR, "sniper_high.pkl")
            lo_p = os.path.join(DATA_DIR, "sniper_low.pkl")
            self.s_high = pd.read_pickle(hi_p) if os.path.exists(hi_p) else self.s_close
            self.s_low = pd.read_pickle(lo_p) if os.path.exists(lo_p) else self.s_close
            self.benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
            sec_etf_p = os.path.join(DATA_DIR, "sector_etfs.pkl")
            self.sector_etfs = pd.read_pickle(sec_etf_p) if os.path.exists(sec_etf_p) else {}

            vix_p = os.path.join(DATA_DIR, "vix.pkl")
            self.vix_s = pd.read_pickle(vix_p) if os.path.exists(vix_p) else None

            val_path = VALUATIONS_PATH
            if os.path.exists(val_path):
                self.val_df = read_table(val_path).drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
            else:
                self.val_df = pd.DataFrame()

            self.fund_df = read_table(FUNDAMENTALS_PATH)

            bear_path = os.path.join(DATA_DIR, "bear_indices.pkl")
            self.bear_indices = pd.read_pickle(bear_path) if os.path.exists(bear_path) else {}

            macro_path = os.path.join(DATA_DIR, "macro_assets.pkl")
            self.macro_assets = pd.read_pickle(macro_path) if os.path.exists(macro_path) else {}

            crypto_path = os.path.join(DATA_DIR, "crypto_ohlcv.pkl")
            self.crypto_ohlcv = pd.read_pickle(crypto_path) if os.path.exists(crypto_path) else {}

            meta_p = os.path.join(DATA_DIR, "universe_meta.csv")
            if not os.path.exists(meta_p):
                meta_p = os.path.join(DATA_DIR, "sp500_meta.csv")
            sp_meta = pd.read_csv(meta_p)
            self.sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
            self.sector_map.update(EXTRA_SECTOR_OVERRIDES)

            scr_path = os.path.join(RESULTS_DIR, "screener_data.json")
            if os.path.exists(scr_path):
                with open(scr_path, "r", encoding="utf-8") as f:
                    self.screener_payload = json.load(f)
            else:
                self.screener_payload = {"macro": {}, "universe": {}, "stocks": []}

            self.screener_by_ticker = {s["ticker"]: s for s in self.screener_payload.get("stocks", [])}
            self.directory = build_universe_directory(
                self.s_open, self.s_high, self.s_low, self.s_close,
                self.benchmarks, self.val_df, self.sector_map, self.screener_by_ticker,
                s_vol=self.s_vol, sector_etfs=self.sector_etfs, crypto_ohlcv=self.crypto_ohlcv,
            )
            self.dir_by_ticker = {d["ticker"]: d for d in self.directory}
            # Market-wide numbers (breadth, sector counts) are measured on the original group only.
            extra = extra_tickers()
            for d in self.directory:
                if d["ticker"] in extra:
                    d["extra"] = 1
            base_close = self.s_close.drop(columns=list(extra), errors="ignore")
            base_dir = [d for d in self.directory if not d.get("extra")]
            self.sectors = compute_sector_radar(self.sector_etfs, base_close, self.sector_map, base_dir)
            self.market_pulse = macro_pulse.build_market_pulse(
                base_close,
                self.benchmarks,
                self.bear_indices,
                self.macro_assets,
                vix_s=self.vix_s,
                sector_etfs=self.sector_etfs,
                sector_map=self.sector_map,
                directory=base_dir,
            )
            try:
                spy_w = self.benchmarks["close"]["SPY"].dropna().resample("W-FRI").last()
                spy_40 = spy_w.rolling(40, min_periods=30).mean()
                gap = float(spy_w.iloc[-1] / spy_40.iloc[-1] - 1.0)
                self.market_pulse["regime"] = {"spy_vs_40w": round(gap * 100, 1), "broad_selloff": bool(gap < 0)}
            except Exception:
                self.market_pulse["regime"] = {"spy_vs_40w": None, "broad_selloff": False}

            # Load cached upcoming earnings dates (0-7d gap-risk badge across Screener & DCA)
            earn_path = os.path.join(DATA_DIR, "earnings_dates.json")
            scr_tickers = [s["ticker"] for s in self.screener_payload.get("stocks", [])] + self.load_watchlist()
            self.earnings_map = load_or_fetch_earnings_map(scr_tickers, earn_path, allow_network=False)

            # Attach live Weekly & Monthly DCA zones + Location, Exhaustion, Tech & Conviction scores + Earnings to each screener stock
            for s in self.screener_payload.get("stocks", []):
                d = self.dir_by_ticker.get(s["ticker"])
                s["dca_zone"] = d["dca_zone"] if d else "1X DCA"
                s["dca_mult"] = d["dca_mult"] if d else 1.0
                s["dca_zone_m"] = d["dca_zone_m"] if d else "1X DCA"
                s["dca_mult_m"] = d["dca_mult_m"] if d else 1.0
                s["location_score"] = d["location_score"] if d else 20
                s["exhaustion_score"] = d["exhaustion_score"] if d else 0
                s["exhaustion_state"] = d["exhaustion_state"] if d else "Neutral"
                s["exhaustion_signals"] = d["exhaustion_signals"] if d else []
                s["exhaustion_parts"] = d["exhaustion_parts"] if d else {"vol": 0, "rs_sec": 0, "rs_spy": 0}
                s["exhaustion_capped"] = d["exhaustion_capped"] if d else False
                s["tech_score"] = d["tech_score"] if d else 20
                # No directory entry means no price-based scores: show "no conviction" rather than
                # passing the Fundamental score off as Conviction.
                s["conviction"] = d["conviction"] if d else None
                s["conviction_cap_reason"] = d["conviction_cap_reason"] if d else "No price data in the Universe directory"
                s["new_trigger"] = bool(d.get("new_trigger")) if d else False
                s["trigger_reason"] = d.get("trigger_reason") if d else None
                s["daily_rsi"] = d.get("daily_rsi") if d else None
                s["rsi_bull_div"] = bool(d.get("rsi_bull_div")) if d else False
                if "balance_sheet" not in s or s["balance_sheet"] is None:
                    v_row = self.val_df.loc[s["ticker"]] if (not self.val_df.empty and s["ticker"] in self.val_df.index) else None
                    g_f = _get_grouped_fundamentals(self.fund_df).get(s["ticker"])
                    f_row = g_f.iloc[-1] if (g_f is not None and not g_f.empty) else None
                    s["balance_sheet"] = compute_balance_sheet_health(
                        val_row=v_row, fund_row=f_row, is_fin=bool(s.get("is_fin")), is_crypto_or_etf=False,
                    )
                if "dilution_warning" not in s:
                    s["dilution_warning"] = compute_dilution_warning(s.get("share_cagr_3y"), is_pct=True, sh_yoy=s.get("sh_yoy"))
                s["qualified_setup"] = bool(s["qualified_setup"]) if "qualified_setup" in s else True
                s["setup_note"] = s.get("setup_note", "Qualified")
                s["earnings"] = self.earnings_map.get(s["ticker"])
            for d in self.directory:
                s = self.screener_by_ticker.get(d["ticker"])
                if s is not None:
                    d["qualified_setup"] = bool(s["qualified_setup"]) if "qualified_setup" in s else True
                    d["setup_note"] = s.get("setup_note", "")
                d["earnings"] = self.earnings_map.get(d["ticker"])

            self.loaded_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def get_ohlcv_and_meta(self, ticker: str) -> tuple[pd.DataFrame | None, dict]:
        t = ticker.upper().strip()
        with self.lock:
            b_c = self.benchmarks.get("close", pd.DataFrame())
            if t in b_c.columns:
                df = pd.DataFrame({
                    "open": self.benchmarks["open"][t],
                    "high": self.benchmarks["high"][t],
                    "low": self.benchmarks["low"][t],
                    "close": self.benchmarks["close"][t],
                    "volume": self.benchmarks["volume"][t],
                }).dropna(subset=["close"])
                d = self.dir_by_ticker.get(t, {"ticker": t, "short_name": t, "sector": "Index ETF"})
                return df, dict(d)
            se_c = self.sector_etfs.get("close", pd.DataFrame())
            if isinstance(se_c, pd.DataFrame) and t in se_c.columns:
                df = pd.DataFrame({
                    "open": self.sector_etfs["open"][t],
                    "high": self.sector_etfs["high"][t],
                    "low": self.sector_etfs["low"][t],
                    "close": self.sector_etfs["close"][t],
                    "volume": self.sector_etfs["volume"][t],
                }).dropna(subset=["close"])
                sec_lbl = next((g for e, g, _ in SECTOR_ETF_MAP if e == t), "Sector ETF")
                return df, {"ticker": t, "short_name": f"{sec_lbl} ETF", "sector": "Sector ETF", "industry": sec_lbl}
            if isinstance(self.crypto_ohlcv, dict) and t in self.crypto_ohlcv:
                df = _normalize_single_ohlcv(self.crypto_ohlcv[t])
                if not df.empty:
                    meta = dict(self.dir_by_ticker.get(t) or {"ticker": t, "short_name": t, "sector": "Crypto", "industry": "Cryptocurrency"})
                    return df, meta
            if t in self.s_close.columns:
                df = pd.DataFrame({
                    "open": self.s_open[t],
                    "high": self.s_high[t],
                    "low": self.s_low[t],
                    "close": self.s_close[t],
                    "volume": self.s_vol[t],
                }).dropna(subset=["close"])
                meta = dict(self.screener_by_ticker.get(t) or self.dir_by_ticker.get(t) or {"ticker": t})
                return df, meta
            if t in self.custom_cache:
                return self.custom_cache[t]

        df, meta = fetch_custom_ticker_ohlcv(t)
        if df is not None:
            with self.lock:
                self.custom_cache[t] = (df, meta)
        return df, meta

    def load_watchlist(self) -> list[str]:
        if os.path.exists(WATCHLIST_PATH):
            try:
                with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("tickers"), list):
                    return [str(x).upper().strip() for x in data["tickers"] if str(x).strip()]
            except Exception:
                pass
        return list(DEFAULT_WATCHLIST["tickers"])

    def save_watchlist(self, tickers: list[str]) -> list[str]:
        clean = []
        seen = set()
        if not isinstance(tickers, list):
            tickers = []
        for raw in tickers:
            t = str(raw).upper().strip()
            if t and TICKER_RE.match(t) and t not in seen:
                seen.add(t)
                clean.append(t)
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(WATCHLIST_PATH, "w", encoding="utf-8") as f:
            json.dump({"tickers": clean[:50]}, f, indent=2)
        return clean[:50]

    def trigger_refresh(self, force_valuations: bool = False, bypass_cooldown: bool = False) -> dict:
        with self.lock:
            if self.refresh_state["running"]:
                return dict(self.refresh_state)
            if self.cloud_mode and not bypass_cooldown and (time.time() - self.last_refresh_ts) < 180:
                return {
                    "running": False,
                    "cooldown": True,
                    "message": "Recently refreshed — up to date",
                    "last_finished": self.refresh_state.get("last_finished"),
                }
            self.refresh_state = {
                "running": True,
                "message": "Refreshing prices, OHLC, VIX & valuations...",
                "last_finished": self.refresh_state.get("last_finished"),
            }

        def _worker():
            try:
                from smart_money_sniper import run_screener
                run_screener(open_browser=False, start_server=False, force_valuations=force_valuations)
                self.reload()
                with self.lock:
                    self.last_refresh_ts = time.time()
                    self.refresh_state = {
                        "running": False,
                        "message": f"Updated at {self.loaded_at}",
                        "last_finished": self.loaded_at,
                    }
            except Exception as e:
                with self.lock:
                    self.refresh_state = {
                        "running": False,
                        "message": f"Refresh note: {e}",
                        "last_finished": self.refresh_state.get("last_finished"),
                    }

        threading.Thread(target=_worker, daemon=True).start()
        return dict(self.refresh_state)


def _sanitize_json(obj):
    if isinstance(obj, float):
        return obj if (obj == obj and obj != float("inf") and obj != float("-inf")) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def make_handler(state: AppState, local_only: bool = True):
    """Build the request handler.

    local_only=True (the default, server bound to 127.0.0.1): requests must name a
    local host, which blocks DNS-rebinding pages from reaching the API.
    local_only=False (HOST=0.0.0.0 or similar): anyone on the network can reach the
    server, so it runs read-only: no shared watchlist writes, and refreshes keep
    the cloud-mode cooldown with force_valuations ignored.

    Every POST must be JSON from the same origin and at most MAX_BODY_BYTES, so a
    web page you happen to visit can't send commands to the server.
    """
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, obj: dict, status: int = 200) -> None:
            raw = json.dumps(_sanitize_json(obj), separators=(",", ":"), allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html_str: str, status: int = 200) -> None:
            raw = html_str.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _host_ok(self) -> bool:
            if not local_only:
                return True
            if is_loopback_host(_hostname_of(self.headers.get("Host", ""))):
                return True
            self._send_json({"error": "Forbidden host"}, 403)
            return False

        def _post_ok(self) -> bool:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self._send_json({"error": "Content-Type must be application/json"}, 415)
                return False
            origin = self.headers.get("Origin")
            if origin is not None:
                o = urlparse(origin)
                if o.netloc.lower() != (self.headers.get("Host") or "").strip().lower():
                    self._send_json({"error": "Cross-origin request refused"}, 403)
                    return False
            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                self._send_json({"error": "Bad Content-Length"}, 400)
                return False
            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json({"error": "Request body too large"}, 413)
                return False
            return True

        def do_GET(self):
            if not self._host_ok():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html"):
                if not os.path.exists(UI_HTML_PATH):
                    self._send_html("<h1>web_ui.html missing</h1>", 500)
                    return
                with open(UI_HTML_PATH, "r", encoding="utf-8") as f:
                    self._send_html(f.read())
                return

            if path.lstrip("/") in LEGAL_PAGES:
                with open(os.path.join(LEGAL_DIR, path.lstrip("/")), "r", encoding="utf-8") as f:
                    self._send_html(f.read())
                return

            if path == "/healthz":
                self._send_json({"ok": True, "loaded_at": state.loaded_at, "cloud": state.cloud_mode})
                return

            if path == "/api/bootstrap":
                with state.lock:
                    payload = {
                        "loaded_at": state.loaded_at,
                        "cloud": state.cloud_mode,
                        "macro": state.screener_payload.get("macro", {}),
                        "pulse": state.market_pulse,
                        "sectors": state.sectors,
                        "universe": state.screener_payload.get("universe", {}),
                        "stocks": state.screener_payload.get("stocks", []),
                        "directory": state.directory,
                        "ledger": summarize_ledger(prices=(state.s_open, state.s_close, state.benchmarks)),
                        "watchlist": state.load_watchlist(),
                        "refresh": dict(state.refresh_state),
                        "market_holidays": holiday_list([datetime.now().year - 1, datetime.now().year, datetime.now().year + 1]),
                    }
                self._send_json(payload)
                return

            if path == "/api/dca":
                ticker = (qs.get("ticker", ["NVDA"])[0] or "NVDA").upper().strip()
                tf = (qs.get("tf", ["W"])[0] or "W").upper().strip()
                if not CHART_TICKER_RE.match(ticker):
                    self._send_json({"error": "Invalid ticker."}, 400)
                    return
                if tf not in ("W", "M"):
                    tf = "W"
                try:
                    years = min(max(float(qs.get("years", ["5"])[0]), 1.0), 30.0)
                except ValueError:
                    years = 5.0

                ohlcv, meta = state.get_ohlcv_and_meta(ticker)
                if ohlcv is None or len(ohlcv) < 30:
                    self._send_json({"error": f"Ticker '{ticker}' not found or insufficient price history."}, 404)
                    return

                with state.lock:
                    b_c = state.benchmarks.get("close", pd.DataFrame())
                    spy_d = b_c["SPY"].dropna() if "SPY" in b_c.columns else None
                    spy_w = spy_d.resample("W-FRI").last() if spy_d is not None else None
                    sec_etf_sym = SECTOR_TO_ETF.get(str(meta.get("sector") or ""))
                    se_c = state.sector_etfs.get("close", pd.DataFrame()) if isinstance(state.sector_etfs, dict) else pd.DataFrame()
                    sec_d = se_c[sec_etf_sym].dropna() if (sec_etf_sym and isinstance(se_c, pd.DataFrame) and sec_etf_sym in se_c.columns) else None
                    sec_w = sec_d.resample("W-FRI").last() if sec_d is not None else None
                    fund_df = state.fund_df
                res = build_dca_chart_payload(
                    ohlcv, ticker=ticker, tf=tf, years=years, stock_meta=meta, val_df=state.val_df,
                    spy_w_close=spy_w, sec_w_close=sec_w, fund_df=fund_df,
                    spy_d_close=spy_d, sec_d_close=sec_d,
                )
                if not res.get("meta", {}).get("earnings"):
                    e_info = state.earnings_map.get(ticker)
                    if e_info is None and not ticker.endswith("-USD"):
                        e_raw = get_earnings(ticker)
                        if e_raw and e_raw.get("days") is not None and e_raw["days"] >= 0:
                            e_info = dict(e_raw, soon=bool(0 <= e_raw["days"] <= 7))
                            state.earnings_map[ticker] = e_info
                    res.setdefault("meta", {})["earnings"] = e_info
                self._send_json(res)
                return

            if path == "/api/refresh/status":
                with state.lock:
                    self._send_json(dict(state.refresh_state))
                return

            self._send_json({"error": "Not found"}, 404)

        def do_POST(self):
            if not self._host_ok() or not self._post_ok():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                data = json.loads(body) if body.strip() else {}
            except Exception:
                data = {}

            if not isinstance(data, dict):
                data = {}

            if path == "/api/watchlist":
                if not local_only:
                    self._send_json({"error": "Read-only on a network host; your watchlist is kept in this browser."}, 403)
                    return
                tickers = state.save_watchlist(data.get("tickers", []))
                self._send_json({"tickers": tickers})
                return

            if path == "/api/refresh":
                force = bool(data.get("force_valuations", False)) and local_only
                self._send_json(state.trigger_refresh(force_valuations=force))
                return

            self._send_json({"error": "Not found"}, 404)

    return Handler


def find_open_port(preferred: int = 8765) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def _start_daily_refresh_loop(state: AppState) -> None:
    """In cloud/Space mode, auto-refresh once per weekday after 16:30 ET if cached data is behind."""
    def _loop():
        time.sleep(15)
        while True:
            try:
                now_et = datetime.now(ZoneInfo("America/New_York"))
                if now_et.weekday() < 5 and (now_et.hour > 16 or (now_et.hour == 16 and now_et.minute >= 30)):
                    today_str = now_et.strftime("%Y-%m-%d")
                    with state.lock:
                        as_of = str(state.screener_payload.get("macro", {}).get("as_of", ""))
                        running = state.refresh_state.get("running", False)
                    if not running and as_of < today_str:
                        print(f"[auto-refresh] Cache as_of={as_of} < {today_str} ET; refreshing in background...")
                        state.trigger_refresh(force_valuations=False, bypass_cooldown=True)
            except Exception as e:
                print(f"[auto-refresh] check skipped: {e}")
            time.sleep(1800)

    threading.Thread(target=_loop, daemon=True).start()


def serve_app(port: int | None = None, open_browser: bool = True, host: str | None = None) -> None:
    bind_host = host or os.environ.get("HOST", "127.0.0.1")
    req_port = int(port if port is not None else os.environ.get("PORT", "8765"))
    state = AppState()
    local_only = is_loopback_host(bind_host)
    if not local_only:
        # Reachable from other machines: browsers keep their own watchlists and
        # refreshes get the cloud cooldown (see make_handler).
        state.cloud_mode = True
        print(f"[security] Listening on {bind_host}: anyone who can reach this address can view the app. "
              "Running read-only (no shared watchlist writes, refresh cooldown on).")
    if os.environ.get("AUTO_REFRESH_DAILY") == "1":
        _start_daily_refresh_loop(state)
    chosen_port = find_open_port(req_port) if bind_host == "127.0.0.1" else req_port
    server = ThreadingHTTPServer((bind_host, chosen_port), make_handler(state, local_only=local_only))
    url = f"http://{bind_host}:{chosen_port}"
    print(f"\nSmart Money Web App running at: {url} (cloud={state.cloud_mode})")
    print("Press Ctrl+C to stop the server.\n")
    if open_browser and bind_host == "127.0.0.1":
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Smart Money Web App.")
    finally:
        server.server_close()


if __name__ == "__main__":
    serve_app(open_browser="--no-browser" not in os.sys.argv)
