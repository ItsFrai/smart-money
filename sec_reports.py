"""Who has just filed a quarterly or annual report, from the SEC's full-text search (no key, one small request
per 100 filings). Only the alarm: the numbers still come from Yahoo. www.sec.gov and its daily index refuse
GitHub's machines (checked 31 Dec 2026), efts.sec.gov answers them."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
FORMS = "10-Q,10-K,20-F,40-F"


def _get(params: dict) -> dict:
    req = urllib.request.Request(f"{SEARCH_URL}?{urllib.parse.urlencode(params)}", headers={"User-Agent": "research-script/1.0"})
    for attempt in range(6):  # the search answers 500 now and then
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(1 + attempt)


def recent_reports(start: str, end: str, get=_get) -> dict[str, tuple[str, str]]:
    """{ticker: (filed, period_end)} for reports filed from `start` to `end` (YYYY-MM-DD), newest period kept.
    Amendments are left out: they don't bring a new quarter. Raises when the SEC can't be read."""
    out: dict[str, tuple[str, str]] = {}
    day, last = date.fromisoformat(start), date.fromisoformat(end)
    while day <= last:  # one day at a time: long ranges fail more often
        offset = 0
        while True:
            hits = get({"forms": FORMS, "dateRange": "custom", "startdt": str(day), "enddt": str(day), "from": offset})["hits"]
            for hit in hits["hits"]:
                src = hit["_source"]
                filed, period = src.get("file_date"), src.get("period_ending")
                if str(src.get("form", "")).endswith("/A") or not filed or not period:
                    continue
                for name in src.get("display_names", []):
                    m = re.search(r"\(([A-Z0-9.\-, ]+)\)\s+\(CIK \d+\)", name)
                    for tkr in (m.group(1).split(",") if m else []):
                        tkr = tkr.strip()
                        if tkr not in out or period > out[tkr][1]:
                            out[tkr] = (filed, period)
            offset += len(hits["hits"])
            time.sleep(0.2)
            if not hits["hits"] or offset >= hits["total"]["value"]:
                break
        day += timedelta(days=1)
    return out
