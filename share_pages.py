"""One tiny page per stock (docs/s/<TICKER>/index.html), so a shared link shows that company's name.

Link previews (X, iMessage, Slack) never run JavaScript and ignore the part after "#", so every `#t=NVDA` link
showed the same card. These pages carry only a title and a description, then send the reader to the app.
The text has no price or zone on purpose: previews are cached for days and would go out of date.
Stdlib only: it also runs in page-only deploys, where nothing is installed.
"""

import html
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SITE = "https://itsfrai.github.io/smart-money/"
IMAGE = "https://raw.githubusercontent.com/ItsFrai/smart-money/main/legal/share.png"

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{desc}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="SmartMoney">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{site}s/{ticker}/">
<meta property="og:image" content="{image}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@FryTradesX">
<meta http-equiv="refresh" content="0; url=../../#t={ticker}">
<script>location.replace('../../#t={ticker}');</script>
</head><body><p><a href="../../#t={ticker}">Open {ticker} on SmartMoney</a>. Research, not advice.</p></body></html>
"""


def page_html(ticker: str, name: str) -> str:
    name = name or ticker
    esc = lambda s: html.escape(s, quote=True)
    return PAGE.format(
        title=esc(f"{name} ({ticker}): is it below its usual price?"),
        desc=esc(f"See how far {name} is from its usual price and what could be wrong with it. Research, not advice."),
        ticker=ticker, site=SITE, image=IMAGE,
    )


def write_pages(boot_path: str, out_dir: str) -> int:
    with open(boot_path, encoding="utf-8") as f:
        rows = json.load(f)["directory"]
    n = 0
    for r in rows:
        ticker = str(r.get("ticker") or "")
        # Tickers become folder names and go into a script tag: plain letters, digits and dashes only.
        if r.get("sector") == "Crypto" or not re.fullmatch(r"[A-Z0-9][A-Z0-9-]{0,9}", ticker):
            continue
        folder = os.path.join(out_dir, ticker)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "index.html"), "w", encoding="utf-8") as f:
            f.write(page_html(ticker, str(r.get("short_name") or "")))
        n += 1
    return n


if __name__ == "__main__":
    count = write_pages(os.path.join(ROOT, "docs", "data", "bootstrap.json"), os.path.join(ROOT, "docs", "s"))
    print(f"Wrote {count} share pages")
    sys.exit(0 if count else 1)
