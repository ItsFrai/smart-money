"""Rebuild `data/extra_tickers.csv`, the stocks on the site beyond the index lists. Run it about once a month, after
the market closes (Yahoo's screener pages shift while it is open): `python make_extra_tickers.py`.

A saved file, not a nightly lookup, so stocks near a cut-off don't appear and vanish. Rows marked `Extra` are measured
against the original group (`data_store.extra_tickers`). Empty the file to switch them off."""
from __future__ import annotations

import csv
import os
import time

import yfinance as yf
from yfinance import EquityQuery as Q

from data_store import DATA_DIR
from expand_universe import _is_index_sym

OUT_PATH = os.path.join(DATA_DIR, "extra_tickers.csv")
MIN_MCAP, MIN_PRICE, MIN_DOLLAR_VOLUME = 1e9, 5.0, 5e6
MIN_LISTED_DAYS = 90  # the price loader drops anything under 40 trading days
EXCHANGES = {"NMS", "NGM", "NCM", "NYQ", "ASE", "BTS"}  # listed, not over the counter
SECTORS = {  # Yahoo's sector -> ours
    "Basic Materials": "Materials", "Communication Services": "Communication Services",
    "Consumer Cyclical": "Consumer Discretionary", "Consumer Defensive": "Consumer Staples", "Energy": "Energy",
    "Financial Services": "Financials", "Healthcare": "Health Care", "Industrials": "Industrials",
    "Real Estate": "Real Estate", "Technology": "Information Technology", "Utilities": "Utilities",
}


def _dollar_volume(q: dict) -> float:
    return (q.get("averageDailyVolume3Month") or 0) * (q.get("regularMarketPrice") or 0)


def _is_fund(info: dict) -> bool:
    """Yahoo calls closed-end funds, metal trusts and shells "Equity" too."""
    industry = info.get("industry")
    return not industry or industry == "Shell Companies" or (
        industry == "Asset Management" and not info.get("fullTimeEmployees"))


def _info(symbol: str, tries: int = 5, pause: float = 60) -> dict:
    """A refused request comes back as an empty answer, which `_is_fund` would read as a fund: retry, then stop."""
    for attempt in range(tries):
        try:
            info = yf.Ticker(symbol).info or {}
        except Exception:
            info = {}
        if info.get("quoteType"):
            return info
        time.sleep(pause * attempt)
    raise SystemExit(f"Yahoo gave no answer for {symbol}; keeping the old {OUT_PATH}. Try again later.")


def select(found: dict, have: set, info_of, now: float) -> list[tuple[str, str, str]]:
    """(symbol, name, sector) rows to add. `found` = {yahoo sector: screener quotes}, `have` = symbols already on the
    site, `info_of` = symbol -> Yahoo info, asked only for financials (where the funds are)."""
    by_name: dict[str, list[tuple[dict, str]]] = {}
    for sector, quotes in found.items():
        for q in quotes:
            name = q.get("longName") or q.get("shortName") or q.get("symbol")
            by_name.setdefault(name, []).append((q, sector))
    rows = []
    for name, group in by_name.items():
        if any(q["symbol"] in have for q, _ in group):
            continue  # a second share class or a company's notes: the company is already on the site
        ok = [(q, s) for q, s in group
              if _is_index_sym(q["symbol"]) and "-P" not in q["symbol"] and q.get("exchange") in EXCHANGES
              and _dollar_volume(q) >= MIN_DOLLAR_VOLUME
              and (q.get("firstTradeDateMilliseconds") or 0) / 1000 < now - MIN_LISTED_DAYS * 86400]
        if not ok:
            continue
        q, sector = max(ok, key=lambda x: _dollar_volume(x[0]))
        if sector == "Financial Services" and _is_fund(info_of(q["symbol"])):
            continue
        rows.append((q["symbol"], name, SECTORS[sector]))
    return sorted(rows)


def _screen(sector: str) -> list[dict]:
    query = Q("and", [Q("eq", ["region", "us"]), Q("eq", ["sector", sector]),
                      Q("gte", ["intradaymarketcap", MIN_MCAP]), Q("gte", ["intradayprice", MIN_PRICE])])
    out: list[dict] = []
    while True:
        page = yf.screen(query, size=250, offset=len(out), sortField="ticker", sortAsc=True)
        out += page["quotes"]
        if not page["quotes"] or len(out) >= page["total"]:
            return out


def main() -> None:
    with open(os.path.join(DATA_DIR, "universe_meta.csv"), encoding="utf-8", newline="") as f:
        have = {r["Symbol"] for r in csv.DictReader(f) if r.get("Source") != "Extra"}
    found = {sector: _screen(sector) for sector in SECTORS}
    rows = select(found, have, _info, time.time())
    if len(rows) < 500:  # a half-answered screener must not shrink the site
        raise SystemExit(f"Only {len(rows)} stocks came back; keeping the old {OUT_PATH}")
    with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("Symbol", "Security", "GICS Sector"))
        w.writerows(rows)
    print(f"Wrote {len(rows)} extra stocks to {OUT_PATH}")


if __name__ == "__main__":
    main()
