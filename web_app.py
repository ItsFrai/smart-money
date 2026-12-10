r"""
Smart Money Local Web App Server (Zero external web dependencies — Python stdlib ThreadingHTTPServer).

Serves the 2-tab colorblind-safe Jarvis UI:
  - Tab 1: Screener (with 0-100 Score Breakdown + 5 Apples-to-Apples Valuation Bands + Market Pulse)
  - Tab 2: Weekly & Monthly OHLC Candlestick DCA Optimizer (all 510 stocks + SPY/QQQ + custom tickers)
"""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser
from zoneinfo import ZoneInfo

import pandas as pd

from dca_engine import (
    SECTOR_ETF_MAP,
    SECTOR_TO_ETF,
    build_dca_chart_payload,
    build_universe_directory,
    compute_market_pulse,
    compute_sector_radar,
    fetch_custom_ticker_ohlcv,
)
from news_engine import get_earnings, get_market_news, get_ticker_news, load_or_fetch_earnings_map
from track_record import (
    HORIZONS,
    compare_weighted_vs_blind_dca,
    load_universe_track_record,
    summarize,
    zone_entries,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
WATCHLIST_PATH = os.path.join(DATA_DIR, "watchlist.json")
UI_HTML_PATH = os.path.join(BASE_DIR, "web_ui.html")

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

            val_path = os.path.join(DATA_DIR, "valuations_full.pkl")
            if os.path.exists(val_path):
                self.val_df = pd.read_pickle(val_path).drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
            else:
                self.val_df = pd.DataFrame()

            meta_p = os.path.join(DATA_DIR, "universe_meta.csv")
            if not os.path.exists(meta_p):
                meta_p = os.path.join(DATA_DIR, "sp500_meta.csv")
            sp_meta = pd.read_csv(meta_p)
            self.sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
            self.sector_map.update({
                "SHOP": "Information Technology", "MELI": "Consumer Discretionary", "SPOT": "Communication Services",
                "ASML": "Information Technology", "ARM": "Information Technology", "NET": "Information Technology",
                "SNOW": "Information Technology", "ZS": "Information Technology", "TEAM": "Information Technology",
                "DUOL": "Consumer Discretionary",
            })

            scr_path = os.path.join(RESULTS_DIR, "screener_data.json")
            if os.path.exists(scr_path):
                with open(scr_path, "r", encoding="utf-8") as f:
                    self.screener_payload = json.load(f)
            else:
                self.screener_payload = {"macro": {}, "universe": {}, "validation": None, "stocks": []}

            self.screener_by_ticker = {s["ticker"]: s for s in self.screener_payload.get("stocks", [])}
            self.directory = build_universe_directory(
                self.s_open, self.s_high, self.s_low, self.s_close,
                self.benchmarks, self.val_df, self.sector_map, self.screener_by_ticker,
                s_vol=self.s_vol, sector_etfs=self.sector_etfs,
            )
            self.dir_by_ticker = {d["ticker"]: d for d in self.directory}
            self.sectors = compute_sector_radar(self.sector_etfs, self.s_close, self.sector_map, self.directory)
            self.market_pulse = compute_market_pulse(self.s_close, self.benchmarks, self.vix_s)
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
                s["location_score"] = d["location_score"] if d else 18
                s["exhaustion_score"] = d["exhaustion_score"] if d else 0
                s["exhaustion_state"] = d["exhaustion_state"] if d else "Neutral"
                s["exhaustion_signals"] = d["exhaustion_signals"] if d else []
                s["exhaustion_parts"] = d["exhaustion_parts"] if d else {"div": 0, "vol": 0, "reclaim": 0, "rs": 0}
                s["tech_score"] = d["tech_score"] if d else 18
                s["conviction"] = d["conviction"] if d else s["score"]
                s["conviction_cap_reason"] = d["conviction_cap_reason"] if d else None
                s["earnings"] = self.earnings_map.get(s["ticker"])
            for d in self.directory:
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

    def compute_relative_move(self, ticker: str) -> dict | None:
        """Is it the stock, its industry, or the whole market? 1-week & 1-month return comparison."""
        t = ticker.upper().strip()
        with self.lock:
            if t not in self.s_close.columns:
                return None
            closes = self.s_close.ffill(limit=5)
            spy = self.benchmarks["close"]["SPY"].ffill()
            ind = ""
            if not self.val_df.empty and t in self.val_df.index and "industry" in self.val_df.columns:
                ind = str(self.val_df.loc[t, "industry"] or "")
            sec = self.sector_map.get(t, "")
            if t.endswith("-USD"):
                peers = [c for c in closes.columns if str(c).endswith("-USD")]
                ind, peer_lbl = "Crypto", "Crypto (BTC/ETH/SOL)"
            elif ind:
                peers = [c for c in self.val_df.index[self.val_df["industry"] == ind] if c in closes.columns]
                peer_lbl = ind
            else:
                peers = []
                peer_lbl = ""
            if len(peers) < 4 and sec:
                peers = [c for c, s in self.sector_map.items() if s == sec and c in closes.columns]
                peer_lbl = sec
            sec_peers = [c for c, s in self.sector_map.items() if s == sec and c in closes.columns] if sec else []

            def _ret(series: pd.Series, n: int) -> float | None:
                s = series.dropna()
                if len(s) <= n:
                    return None
                return round(float(s.iloc[-1] / s.iloc[-1 - n] - 1.0) * 100.0, 1)

            def _grp(cols: list[str], n: int) -> float | None:
                if not cols:
                    return None
                sub = closes[cols].dropna(how="all", axis=1)
                if sub.shape[0] <= n:
                    return None
                r = (sub.iloc[-1] / sub.iloc[-1 - n] - 1.0).dropna()
                return round(float(r.median()) * 100.0, 1) if len(r) else None

            out = {"ticker": t, "peer_label": peer_lbl, "peer_n": len(peers), "sector": sec, "rows": []}
            for lbl, n in (("1 week", 5), ("1 month", 21)):
                out["rows"].append({
                    "window": lbl,
                    "stock": _ret(closes[t], n),
                    "peers": _grp(peers, n),
                    "sector": _grp(sec_peers, n) if sec and sec != peer_lbl else None,
                    "spy": _ret(spy, n),
                })

        w = out["rows"][0]
        s, p, m = w["stock"], w["peers"], w["spy"]
        if s is None:
            out["verdict"] = ""
        elif p is not None and s - p <= -4.0:
            out["verdict"] = f"Stock-specific: lagging its {peer_lbl} peers by {abs(s - p):.1f} pts this week. Check the headlines below."
        elif p is not None and s - p >= 4.0:
            out["verdict"] = f"Stock-specific strength: beating its {peer_lbl} peers by {s - p:.1f} pts this week."
        elif p is not None and m is not None and p - m <= -2.5:
            out["verdict"] = f"Group-wide: the whole {peer_lbl} group is lagging the S&P 500 by {abs(p - m):.1f} pts. It's moving with its industry."
        elif p is not None and m is not None and p - m >= 2.5:
            out["verdict"] = f"Group-wide strength: {peer_lbl} is leading the S&P 500 by {p - m:.1f} pts."
        else:
            out["verdict"] = "Moving roughly in line with its peers and the market."
        return out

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
        for raw in tickers:
            t = str(raw).upper().strip()
            if t and t not in seen:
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
                try:
                    import fetch_ohlc_vix
                    fetch_ohlc_vix.main()
                except Exception:
                    pass
                self.reload()
                try:
                    from track_record import build_universe_track_record
                    build_universe_track_record()
                except Exception:
                    pass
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


def make_handler(state: AppState):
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

        def do_GET(self):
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
                        "watchlist": state.load_watchlist(),
                        "refresh": dict(state.refresh_state),
                    }
                self._send_json(payload)
                return

            if path == "/api/dca":
                ticker = (qs.get("ticker", ["NVDA"])[0] or "NVDA").upper().strip()
                tf = (qs.get("tf", ["W"])[0] or "W").upper().strip()
                years = float(qs.get("years", ["5"])[0])

                ohlcv, meta = state.get_ohlcv_and_meta(ticker)
                if ohlcv is None or len(ohlcv) < 30:
                    self._send_json({"error": f"Ticker '{ticker}' not found or insufficient price history."}, 404)
                    return

                with state.lock:
                    spy_w = state.benchmarks["close"]["SPY"].dropna().resample("W-FRI").last() if "SPY" in state.benchmarks.get("close", pd.DataFrame()).columns else None
                    sec_etf_sym = SECTOR_TO_ETF.get(str(meta.get("sector") or ""))
                    se_c = state.sector_etfs.get("close", pd.DataFrame()) if isinstance(state.sector_etfs, dict) else pd.DataFrame()
                    sec_w = se_c[sec_etf_sym].dropna().resample("W-FRI").last() if (sec_etf_sym and isinstance(se_c, pd.DataFrame) and sec_etf_sym in se_c.columns) else None
                res = build_dca_chart_payload(
                    ohlcv, ticker=ticker, tf=tf, years=years, stock_meta=meta, val_df=state.val_df,
                    spy_w_close=spy_w, sec_w_close=sec_w,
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

            if path == "/api/news":
                ticker = (qs.get("ticker", [""])[0] or "").upper().strip()
                try:
                    if not ticker:
                        self._send_json(get_market_news())
                        return
                    with state.lock:
                        d = state.dir_by_ticker.get(ticker) or state.screener_by_ticker.get(ticker) or {}
                    name = d.get("short_name") or ticker
                    payload = dict(get_ticker_news(ticker, name))
                    payload["relative"] = state.compute_relative_move(ticker)
                    payload["earnings"] = get_earnings(ticker)
                    self._send_json(payload)
                except Exception as e:
                    self._send_json({"items": [], "digest": None, "error": f"News unavailable: {e}"})
                return

            if path == "/api/track":
                ticker = (qs.get("ticker", [""])[0] or "").upper().strip()
                tf = "M" if (qs.get("tf", ["W"])[0] or "W").upper() == "M" else "W"
                out = {"universe": load_universe_track_record(), "ticker": None, "tf": tf}
                if ticker:
                    ohlcv, _meta = state.get_ohlcv_and_meta(ticker)
                    if ohlcv is not None and len(ohlcv) > 200:
                        from dca_engine import compute_candle_zones, resample_ohlcv
                        bars = resample_ohlcv(ohlcv["open"], ohlcv["high"], ohlcv["low"], ohlcv["close"], ohlcv.get("volume"), tf)
                        zdf = compute_candle_zones(bars, tf)
                        hz = {"3m": 3, "6m": 6, "12m": 12} if tf == "M" else HORIZONS
                        with state.lock:
                            spy = state.benchmarks["close"]["SPY"].dropna()
                        spy_r = spy.resample("ME" if tf == "M" else "W-FRI").last()
                        ent = zone_entries(zdf, None, spy_r, hz, warmup=12 if tf == "M" else 52)
                        vs_blind = compare_weighted_vs_blind_dca(zdf, tf=tf, years=5.0)
                        out["ticker"] = {
                            "symbol": ticker,
                            "start": str(zdf.index[0].date()) if len(zdf) else "",
                            "zones": summarize(ent),
                            "vs_blind": vs_blind,
                        }
                self._send_json(out)
                return

            if path == "/api/refresh/status":
                with state.lock:
                    self._send_json(dict(state.refresh_state))
                return

            self._send_json({"error": "Not found"}, 404)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            try:
                data = json.loads(body) if body.strip() else {}
            except Exception:
                data = {}

            if path == "/api/watchlist":
                tickers = state.save_watchlist(data.get("tickers", []))
                self._send_json({"tickers": tickers})
                return

            if path == "/api/refresh":
                self._send_json(state.trigger_refresh(force_valuations=bool(data.get("force_valuations", False))))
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
    if not os.path.exists(os.path.join(RESULTS_DIR, "zone_track_record.json")):
        def _bg_track():
            try:
                from track_record import build_universe_track_record
                build_universe_track_record()
            except Exception:
                pass
        threading.Thread(target=_bg_track, daemon=True).start()
    if os.environ.get("AUTO_REFRESH_DAILY") == "1":
        _start_daily_refresh_loop(state)
    chosen_port = find_open_port(req_port) if bind_host == "127.0.0.1" else req_port
    server = ThreadingHTTPServer((bind_host, chosen_port), make_handler(state))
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
