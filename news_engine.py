"""
Free financial news engine for Smart Money (zero API keys).

Sources (both free, no signup):
  1. Yahoo Finance ticker news (via yfinance .news)
  2. Google News RSS search (aggregates Reuters, WSJ, Barron's, Bloomberg, CNBC, Forbes, Nasdaq, ...)

Headlines are merged, de-duplicated, tagged with catalyst themes, and given a simple
keyword-based tone (Bullish / Bearish / Neutral). Results are cached in memory for
CACHE_TTL seconds so the browser can poll every few minutes without hammering sources.
"""

from __future__ import annotations

import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

CACHE_TTL = 300  # 5 minutes
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SmartMoneyLocal/1.0"}
_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()

CRYPTO_NAMES = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana"}
ETF_QUERIES = {"SPY": "stock market S&P 500", "QQQ": "Nasdaq 100 tech stocks"}

# ---------------- Catalyst themes ----------------
THEMES: list[tuple[str, list[str]]] = [
    ("Earnings", ["earnings", "quarterly results", "eps", "revenue beat", "revenue miss", "q1 ", "q2 ", "q3 ", "q4 ", "results"]),
    ("Guidance", ["guidance", "outlook", "forecast", "raises view", "cuts view"]),
    ("Analyst", ["downgrade", "upgrade", "price target", "initiates", "overweight", "underweight", "outperform", "underperform", "analyst"]),
    ("Regulation", ["sec ", "s.e.c", "congress", "senate", "senator", "lawmakers", "antitrust", "ftc", "doj", "probe", "investigation", "subpoena", "regulator", "hearing", "export control", "ban"]),
    ("Legal", ["lawsuit", "sues", "sued", "court", "settlement", "class action", "fraud"]),
    ("Leadership", ["ceo", "cfo", "chief executive", "resigns", "steps down", "appoint", "founder", "huang", "musk", "board"]),
    ("Fed & Rates", ["fed ", "federal reserve", "rate hike", "rate cut", "interest rate", "powell", "treasury yield", "inflation", "cpi", "jobs report"]),
    ("M&A", ["acquire", "acquisition", "merger", "buyout", "takeover", "deal to buy", "stake"]),
    ("AI & Chips", ["ai", "a.i.", "artificial intelligence", "chip", "chips", "chipmaker", "semiconductor", "gpu", "data center", "datacenter", "nvidia", "hyperscaler"]),
    ("Capital", ["stock sale", "offering", "dilut", "buyback", "repurchase", "dividend", "debt", "bond"]),
    ("Insider", ["insider", "sells shares", "sold shares", "bought shares", "13f", "stake sale"]),
    ("Crypto", ["bitcoin", "ethereum", "solana", "crypto", "etf inflow", "etf outflow"]),
]

BEAR_WORDS = [
    "falls", "fall", "fell", "drops", "drop", "dropped", "plunges", "sinks", "sank", "slump", "slides", "slid",
    "tumble", "tumbles", "losses", "loses", "lost", "lower", "downgrade", "downgrades", "slashes", "warns", "warning",
    "probe", "investigation", "lawsuit", "sued", "fraud", "scandal", "fears", "worries", "jitters", "selloff",
    "crash", "bear", "bearish", "weak", "miss", "misses", "disappoint", "decline", "declines", "grill", "grills", "costly", "squeeze", "dilut",
    "halt", "ban", "recall", "layoff", "layoffs", "resigns", "sidelines", "underperform", "overvalued", "bubble", "delay", "margin call",
    "red week", "plunge", "collapse", "dips", "lead big", "sell-off",
]
BULL_WORDS = [
    "rises", "rise", "rose", "jumps", "jump", "jumped", "soars", "soar", "surges", "surge", "rally", "rallies", "rebound",
    "rebounds", "gains", "climbs", "climb", "higher", "upgrade", "upgrades", "beats", "record high", "raises", "boost",
    "outperform", "bullish", "top pick", "breakout", "wins", "approval", "approved", "partnership", "partnering", "expands", "load up",
    "undervalued", "bargain", "trims losses", "recovers", "buy back", "buyback",
]


def _count_hits(words: list[str], txt: str) -> int:
    return sum(1 for w in words if re.search(r"\b" + re.escape(w.strip()) + (r"" if w.endswith("dilut") else r"\b"), txt))


def _tone(title: str, summary: str = "") -> str:
    txt = title.lower()
    bear = _count_hits(BEAR_WORDS, txt)
    bull = _count_hits(BULL_WORDS, txt)
    if bull == bear and summary:
        s = summary.lower()[:280]
        bear += 0.5 * _count_hits(BEAR_WORDS, s)
        bull += 0.5 * _count_hits(BULL_WORDS, s)
    if bear > bull:
        return "Bearish"
    if bull > bear:
        return "Bullish"
    return "Neutral"


def _themes(title: str, summary: str = "") -> list[str]:
    txt = f"{title.lower()} {summary.lower()[:300]}"
    out = [name for name, kws in THEMES if any(re.search(r"\b" + re.escape(k.strip()) + ("" if k.strip() == "dilut" else r"\b"), txt) for k in kws)]
    return out[:3]


def _norm_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())[:60]


def _clean_company(name: str) -> str:
    n = re.sub(r"[,.]?\s+(Inc|Incorporated|Corp|Corporation|Company|Co|Ltd|Limited|plc|PLC|N\.V|S\.A|Holdings|Group|Class [A-C])\.?$", "", name.strip())
    n = re.sub(r"[,.]?\s+(Inc|Corp|Corporation|Holdings|Ltd)\.?$", "", n)
    return n.strip() or name


def _http_get(url: str, timeout: float = 8.0) -> bytes:
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _google_news(query: str, limit: int = 25, category: str = "") -> list[dict]:
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    try:
        root = ET.fromstring(_http_get(url))
    except Exception:
        return []
    out = []
    for it in root.findall(".//item")[: limit * 2]:
        title = (it.findtext("title") or "").strip()
        src = (it.findtext("source") or "").strip()
        if src and title.endswith(f" - {src}"):
            title = title[: -(len(src) + 3)].strip()
        try:
            ts = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(timezone.utc).timestamp()
        except Exception:
            ts = 0.0
        if not title:
            continue
        out.append({"title": title, "source": src or "Google News", "url": it.findtext("link") or "", "ts": ts, "summary": "", "category": category})
        if len(out) >= limit:
            break
    return out


def _yahoo_news(ticker: str, limit: int = 15, category: str = "") -> list[dict]:
    try:
        import yfinance as yf
        raw = yf.Ticker(ticker).news or []
    except Exception:
        return []
    out = []
    for item in raw[:limit]:
        c = item.get("content", item) if isinstance(item, dict) else {}
        title = (c.get("title") or "").strip()
        if not title:
            continue
        prov = c.get("provider") or {}
        url = ((c.get("canonicalUrl") or {}).get("url")) or ((c.get("clickThroughUrl") or {}).get("url")) or c.get("link") or ""
        pd_s = c.get("pubDate") or c.get("displayTime")
        ts = 0.0
        if pd_s:
            try:
                ts = datetime.fromisoformat(str(pd_s).replace("Z", "+00:00")).timestamp()
            except Exception:
                ts = 0.0
        elif c.get("providerPublishTime"):
            ts = float(c["providerPublishTime"])
        out.append({
            "title": title,
            "source": prov.get("displayName") or c.get("publisher") or "Yahoo Finance",
            "url": url, "ts": ts,
            "summary": re.sub(r"<[^>]+>", "", c.get("summary") or c.get("description") or "")[:400],
            "category": category,
        })
    return out


def _finalize(items: list[dict], limit: int, max_age_days: float = 10.0) -> list[dict]:
    now = time.time()
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x["ts"], reverse=True):
        k = _norm_key(it["title"])
        if not k or k in seen:
            continue
        if it["ts"] and (now - it["ts"]) > max_age_days * 86400:
            continue
        seen.add(k)
        it["tone"] = _tone(it["title"], it.get("summary", ""))
        it["themes"] = _themes(it["title"], it.get("summary", ""))
        it["id"] = k
        it["iso"] = datetime.fromtimestamp(it["ts"], tz=timezone.utc).isoformat() if it["ts"] else ""
        out.append(it)
        if len(out) >= limit:
            break
    return out


def _digest(items: list[dict], hours: float = 72.0) -> dict:
    now = time.time()
    recent = [i for i in items if i["ts"] and (now - i["ts"]) <= hours * 3600] or items[:10]
    bull = sum(1 for i in recent if i["tone"] == "Bullish")
    bear = sum(1 for i in recent if i["tone"] == "Bearish")
    theme_ct: dict[str, int] = {}
    for i in recent:
        for t in i["themes"]:
            theme_ct[t] = theme_ct.get(t, 0) + 1
    top = sorted(theme_ct.items(), key=lambda kv: -kv[1])[:3]
    if bear >= bull + 2:
        tone = "Bearish"
    elif bull >= bear + 2:
        tone = "Bullish"
    else:
        tone = "Mixed"
    return {"window_h": int(hours), "count": len(recent), "bull": bull, "bear": bear, "tone": tone, "themes": [{"name": k, "n": v} for k, v in top]}


def _cached(key: str, builder) -> dict:
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1]
    data = builder()
    data["fetched_at"] = datetime.now(timezone.utc).isoformat()
    with _lock:
        _cache[key] = (time.time(), data)
    return data


def get_ticker_news(ticker: str, company_name: str = "", limit: int = 14) -> dict:
    t = ticker.upper().strip()

    def _build() -> dict:
        if t in CRYPTO_NAMES:
            q = f"{CRYPTO_NAMES[t]} price when:7d"
        elif t in ETF_QUERIES:
            q = f"{ETF_QUERIES[t]} when:3d"
        else:
            nm = _clean_company(company_name) if company_name and company_name.upper() != t else t
            q = f"\"{nm}\" stock when:7d"
        items = _yahoo_news(t, 15) + _google_news(q, 25)
        fin = _finalize(items, limit)
        return {"ticker": t, "query": q, "items": fin, "digest": _digest(fin)}

    return _cached(f"t:{t}", _build)


def fetch_earnings_date(ticker: str) -> tuple[str, dict | None]:
    """Uncached Yahoo lookup of the next earnings date.

    Returns (status, value): "ok" with {"date", "days", "eps_est"}; "none" when Yahoo answered
    but lists no upcoming date (common for small caps, or right after a report); "error" when
    the request itself failed (rate limit, network). Callers should only treat "error" as a
    failure: "none" is a normal answer and must not trip circuit breakers.
    """
    t = ticker.upper().strip()
    if t in CRYPTO_NAMES or t in ETF_QUERIES:
        return "none", None
    try:
        import yfinance as yf
        cal = yf.Ticker(t).calendar or {}
    except Exception:
        return "error", None
    try:
        today = datetime.now().date()
        dates = cal.get("Earnings Date") or []
        for d in dates:
            if isinstance(d, datetime):
                d = d.date()
            days = (d - today).days
            if days >= -1:
                return "ok", {
                    "date": d.isoformat(),
                    "days": int(days),
                    "eps_est": round(float(cal["Earnings Average"]), 2) if cal.get("Earnings Average") is not None else None,
                }
    except Exception:
        return "none", None
    return "none", None


def get_earnings(ticker: str) -> dict | None:
    """Next scheduled earnings date from Yahoo (cached 12h). None for crypto/ETFs or if unknown."""
    t = ticker.upper().strip()
    if t in CRYPTO_NAMES or t in ETF_QUERIES:
        return None
    now = time.time()
    key = f"e:{t}"
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < 12 * 3600:
            return hit[1].get("v")
    _, val = fetch_earnings_date(t)
    with _lock:
        _cache[key] = (time.time(), {"v": val})
    return val


def load_or_fetch_earnings_map(
    tickers: list[str],
    cache_path: str,
    max_age_hours: float = 18.0,
    max_workers: int = 12,
    allow_network: bool = True,
) -> dict[str, dict]:
    """
    Fetch upcoming earnings dates for a list of tickers and cache daily to JSON.
    Returns {ticker: {"date": "YYYY-MM-DD", "days": int, "soon": bool (0 <= days <= 7), "eps_est": float|None}}.
    """
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed

    today = datetime.now().date()
    today_str = today.isoformat()
    raw_map: dict[str, dict | None] = {}

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            age_h = (time.time() - os.path.getmtime(cache_path)) / 3600.0
            if isinstance(cached, dict) and (age_h < max_age_hours or cached.get("as_of") == today_str or not allow_network):
                raw_map = dict(cached.get("tickers", {}))
        except Exception:
            raw_map = {}

    clean_tickers = [t.upper().strip() for t in tickers if t and not str(t).upper().endswith("-USD") and str(t).upper() not in ETF_QUERIES]
    missing = [t for t in clean_tickers if t not in raw_map]

    if missing and allow_network:
        print(f"Fetching upcoming earnings dates for {len(missing)} tickers...")
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(get_earnings, t): t for t in missing}
            done = 0
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    raw_map[t] = fut.result()
                except Exception:
                    raw_map[t] = None
                done += 1
                if done % 100 == 0 or done == len(missing):
                    print(f"  Earnings progress: {done}/{len(missing)}")
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump({"as_of": today_str, "tickers": raw_map}, f, separators=(",", ":"))
        except Exception:
            pass

    out: dict[str, dict] = {}
    for t, entry in raw_map.items():
        if not entry or not entry.get("date"):
            continue
        try:
            dt = datetime.fromisoformat(str(entry["date"])).date()
            days = (dt - today).days
            if days >= 0:
                out[t] = {
                    "date": dt.isoformat(),
                    "days": int(days),
                    "soon": bool(0 <= days <= 7),
                    "eps_est": entry.get("eps_est"),
                }
        except Exception:
            continue
    return out


def get_market_news(limit: int = 12) -> dict:
    def _build() -> dict:
        items = []
        items += _google_news("stock market today when:1d", 15, "Market")
        items += _google_news("semiconductor stocks when:2d", 10, "Semis")
        items += _google_news("Federal Reserve rates stocks when:2d", 8, "Fed")
        items += _yahoo_news("SPY", 8, "Market")
        items += _yahoo_news("QQQ", 8, "Tech")
        fin = _finalize(items, limit, max_age_days=3)
        return {"items": fin, "digest": _digest(fin, hours=24)}

    return _cached("market", _build)
