"""Opens the real page in a real browser on made-up data. The other page tests run single functions in Node, so a
typo in the start-up code could pass them all and still leave visitors with an empty page.

GitHub's runners have Chrome; without a browser this file is skipped.
"""

import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import build_static_site as bss  # noqa: E402
import dca_engine as de  # noqa: E402
from synthetic import daily_universe, screener_rows  # noqa: E402

CHROME = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chrome", "/opt/pw-browsers/chromium"))), None)
pytestmark = pytest.mark.skipif(CHROME is None, reason="needs Chrome or Chromium")


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    (out / "data" / "dca").mkdir(parents=True)
    shutil.copy(os.path.join(ROOT, "web_ui.html"), out / "index.html")
    tickers, f, bench = daily_universe(12)
    old, de.DATA_DIR = de.DATA_DIR, str(out)
    try:
        rows = de.build_universe_directory(
            f["open"], f["high"], f["low"], f["close"], bench, pd.DataFrame(),
            {t: "Information Technology" for t in tickers}, screener_rows(tickers), s_vol=f["volume"], crypto_ohlcv={})
    finally:
        de.DATA_DIR = old
    for t in tickers:
        ohlcv = pd.DataFrame({k: f[k][t] for k in ("open", "high", "low", "close", "volume")})
        meta = {**next(r for r in rows if r["ticker"] == t), "mcap_b": 12.0}
        pay = {tf: de.build_dca_chart_payload(ohlcv, ticker=t, tf=tf, years=10.0, stock_meta=meta) for tf in ("W", "M")}
        bss._write_json(str(out / "data" / "dca" / f"{t}.json"), pay)
    as_of = str(f["close"].index[-1].date())
    boot = {"directory": [bss._lean_dir_item({**r, "mcap_b": 12.0}) for r in rows], "stocks": [], "macro": {"as_of": as_of}, "pulse": {"as_of": as_of}}
    bss._write_json(str(out / "data" / "bootstrap.json"), boot)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(out)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/index.html", len(rows), tickers[0]
    srv.shutdown()


def _dom(url, tmp_path):
    r = subprocess.run(
        [CHROME, "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp_path}", "--window-size=1280,900",
         "--enable-logging=stderr", "--virtual-time-budget=8000", "--dump-dom", url],
        capture_output=True, text=True, timeout=90)
    assert "Uncaught" not in r.stderr, [line for line in r.stderr.splitlines() if "Uncaught" in line]
    return re.sub(r"<script.*?</script>|<style.*?</style>", "", r.stdout, flags=re.S)


def _rows(dom):
    return dom[dom.index('id="saleGroups"') : dom.index('id="tableTrunc"')]


def test_the_list_opens(site, tmp_path):
    url, n, _ = site
    dom = _dom(url, tmp_path)
    assert dom.count('class="sale-row') == min(n, 20)
    assert f">{n} companies<" in dom and "Prices from" in dom and 'class="zone-bar' in dom and "aria-current" not in _rows(dom)
    assert not re.search(r">[^<]*\b(undefined|NaN)\b", dom)


def test_a_stock_page_opens(site, tmp_path):
    url, _, ticker = site
    dom = _dom(f"{url}#t={ticker}", tmp_path)
    assert re.search(r'id="candleSvg".*?<path', dom, re.S) and "What could be wrong" in dom and "$12.0B, large" in dom
    # Wide screens: the list stays beside the company, with its row lit.
    assert re.search(rf'<a class="sale-row[^>]*data-t="{ticker}"[^>]*aria-current="page"', _rows(dom))
    assert not re.search(r">[^<]*\b(undefined|NaN)\b", dom)


def test_a_wrong_ticker_says_so(site, tmp_path):
    dom = _dom(f"{site[0]}#t=ZZZZ", tmp_path)
    assert "ZZZZ isn't on SmartMoney" in dom and 'id="btnBarStar"' not in dom
