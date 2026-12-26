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
    yield f"http://127.0.0.1:{srv.server_port}/index.html", len(rows), tickers[0], out
    srv.shutdown()


def _dom(url, tmp_path, width=1280):
    r = subprocess.run(
        [CHROME, "--headless", "--no-sandbox", "--disable-gpu", f"--user-data-dir={tmp_path}", f"--window-size={width},900",
         "--enable-logging=stderr", "--virtual-time-budget=8000", "--dump-dom", url],
        capture_output=True, text=True, timeout=90)
    assert "Uncaught" not in r.stderr, [line for line in r.stderr.splitlines() if "Uncaught" in line]
    return re.sub(r"<script.*?</script>|<style.*?</style>", "", r.stdout, flags=re.S)


def _rows(dom):
    return dom[dom.index('id="saleGroups"') : dom.index('id="tableTrunc"')]


def test_the_list_opens(site, tmp_path):
    url, n, *_ = site
    dom = _dom(url, tmp_path)
    assert dom.count('class="sale-row') == min(n, 20)
    assert f">{n} companies<" in dom and "Prices from" in dom and 'class="zone-bar' in dom and "aria-current" not in _rows(dom)
    assert not re.search(r">[^<]*\b(undefined|NaN)\b", dom)


def test_a_stock_page_opens(site, tmp_path):
    url, _, ticker, _ = site
    dom = _dom(f"{url}#t={ticker}", tmp_path)
    assert re.search(r'id="candleSvg".*?<path', dom, re.S) and "What could be wrong" in dom and "$12.0B, large" in dom
    # Wide screens: the list stays beside the company, with its row lit.
    assert re.search(rf'<a class="sale-row[^>]*data-t="{ticker}"[^>]*aria-current="page"', _rows(dom))
    assert not re.search(r">[^<]*\b(undefined|NaN)\b", dom)


def test_a_wrong_ticker_says_so(site, tmp_path):
    dom = _dom(f"{site[0]}#t=ZZZZ", tmp_path)
    assert "ZZZZ isn't on Stocks on Sale" in dom and 'id="btnBarStar"' not in dom


def _play(site, tmp_path, steps, width=1280):
    """The page after a visitor's steps. `at(ms, fn)` runs a step; `out(value)` puts a result in the page."""
    url = site[0]
    out = site[3] / f"{tmp_path.name}.html"
    out.write_text(open(site[3] / "index.html", encoding="utf-8").read() + "<pre id=out></pre><script>const $ = id => document.getElementById(id),"
                   "at = (ms, fn) => setTimeout(fn, ms), out = v => { $('out').textContent += JSON.stringify(v) + '\\n'; };" + steps + "</script>", encoding="utf-8")
    dom = _dom(url.replace("index.html", out.name), tmp_path, width)
    return [json.loads(x.replace("&amp;", "&")) for x in re.search(r'<pre id="out">(.*?)</pre>', dom, re.S).group(1).split("\n") if x]


def test_search_opens_the_match_even_right_after_coming_back_to_the_box(site, tmp_path):
    # Leaving the box closes the menu 140 ms later. Coming back within that time used to open the typed words as a ticker.
    got = _play(site, tmp_path, """
      at(2000, () => { $('globalSearch').focus(); $('globalSearch').blur(); $('globalSearch').focus(); $('globalSearch').value = 't00';
        $('globalSearch').dispatchEvent(new Event('input')); });
      at(2300, () => $('globalSearch').dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' })));
      at(4000, () => out(location.hash));""")
    assert re.fullmatch(r"#t=T00\d", got[0])


def test_the_share_window_draws_and_closes_on_back(site, tmp_path):
    got = _play(site, tmp_path, f"""
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3000, () => {{ $('btnShare').click(); out([$('shareDialog').open, $('shareWait').textContent, $('shareDialog').offsetHeight]); }});
      at(6000, () => {{ out([$('shareImg').naturalWidth, $('lnkSavePic').download, $('shareDialog').offsetHeight]); history.back(); }});
      at(7000, () => out([$('shareDialog').open, stocksMode]));""")
    (opened, wait, before), (width, name, after), closed = got
    assert opened and wait == "Drawing the picture…" and width == 2160 and name.startswith(site[2]) and name.endswith(".png")
    assert before == after  # nothing jumps when the picture arrives
    assert closed == [False, "table"]


def test_candles_in_the_chart_and_in_the_share_picture(site, tmp_path):
    got = _play(site, tmp_path, f"""
      const shot = () => [$('shareImg').src, $('lnkSavePic').href, $('lnkSavePic').download];
      const boxes = () => document.querySelectorAll('#candleSvg rect[stroke^="var(--zl"]').length;
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3000, () => {{ out(boxes()); document.querySelector('#kindSeg [data-k=candle]').click(); out(boxes()); $('btnShare').click(); }});
      at(5000, () => {{ out([...shot(), document.querySelector('#shareKind .active').dataset.k]); document.querySelector('#shareKind [data-k=line]').click(); }});
      at(7000, () => {{ out(shot()); $('shareDialog').close(); document.querySelector('#kindSeg [data-k=line]').click(); out(boxes()); }});""")
    before, candles, first, second, after = got
    assert before == 0 and candles > 20 and after == 0
    assert first[3] == "candle" and first[2].endswith("-candles.png") and not second[2].endswith("-candles.png")
    assert first[0] != second[0] and second[0] == second[1]


def test_candles_are_weekly_until_the_reader_picks_monthly(site, tmp_path):
    got = _play(site, tmp_path, f"""
      const boxes = () => document.querySelectorAll('#candleSvg rect[stroke^="var(--zl"]').length;
      const see = () => out([boxes(), lastChartData.candles.length, $('spanSeg').hidden, $('rsiLegend').textContent.includes('a month')]);
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3000, () => {{ see(); document.querySelector('#kindSeg [data-k=candle]').click(); see(); document.querySelector('#yearsSeg [data-y="10"]').click(); }});
      at(4000, () => {{ see(); document.querySelector('#spanSeg [data-s=month]').click(); see(); }});""", width=500)
    line, five, ten, month = got
    assert line[0] == 0 and line[2]
    assert five[0] == five[1] and ten[0] == ten[1] and not (five[2] or five[3])  # one candle for every week, on a phone too
    assert month[0] < ten[0] / 3 and month[3]


def test_the_hover_reads_months_on_monthly_and_weeks_on_weekly(site, tmp_path):
    got = _play(site, tmp_path, f"""
      const read = f => {{ const s = $('candleSvg'), r = s.getBoundingClientRect();
        s.dispatchEvent(new PointerEvent('pointermove', {{ clientX: r.left + r.width * f, clientY: r.top + 50, pointerType: 'mouse' }}));
        return [...$('candleReadout').children].map(x => x.textContent); }};
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3000, () => {{ document.querySelector('#kindSeg [data-k=candle]').click(); out(read(.5));
        document.querySelector('#spanSeg [data-s=month]').click(); const m = read(.5);
        const key = new Date(m[0] + ' 1 UTC').toISOString().slice(0, 7);
        out([...m, '$' + lastChartData.months.find(x => x.d.startsWith(key)).c.toFixed(2)]);
        document.querySelector('#kindSeg [data-k=line]').click(); out(read(.5)); }});""")
    week, month, line = got
    assert re.fullmatch(r"[A-Z][a-z]{2} \d+, \d{4}", week[0]) and week[-1].startswith("RSI") and line == week
    assert re.fullmatch(r"[A-Z][a-z]{2} \d{4}", month[0]) and month[-2].startswith("Weekly RSI") and month[1] == month[-1]


def test_a_search_click_leaves_the_box_and_reopening_a_company_restores_its_title(site, tmp_path):
    got = _play(site, tmp_path, f"""
      const see = () => out([document.activeElement.id, $('globalSearch').value, document.title.split(':')[0], document.querySelector('.sale-row[aria-current]')?.dataset.t]);
      at(1500, () => {{ $('globalSearch').focus(); $('globalSearch').value = '{site[2]}'; $('globalSearch').dispatchEvent(new Event('input'));
        document.querySelector('#globalSuggest .ac-item').dispatchEvent(new MouseEvent('mousedown', {{ bubbles: true, cancelable: true }})); }});
      at(3000, () => {{ see(); goBackToList(); }});
      at(3500, () => {{ jumpToTicker('{site[2]}'); see(); }});""")
    assert got == [["", "", site[2], site[2]]] * 2


def test_a_switch_tapped_while_the_first_picture_draws_is_not_lost(site, tmp_path):
    got = _play(site, tmp_path, f"""
      const real = HTMLCanvasElement.prototype.toBlob;
      HTMLCanvasElement.prototype.toBlob = function (...a) {{ setTimeout(() => real.apply(this, a), 600); }};  // a slow phone
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3000, () => {{ $('btnShare').click();
        const tap = () => shareFor.run ? document.querySelector('#shareKind [data-k=candle]').click() : setTimeout(tap, 20); tap(); }});
      at(7000, () => out($('lnkSavePic').download));""")
    assert got[0].endswith("-candles.png")


def test_switching_lists_drops_the_picked_zone_and_sector(site, tmp_path):
    got = _play(site, tmp_path, """
      at(1500, () => { setZone(UNIVERSE[0].dca_zone); $('sectorSel').value = 'Information Technology'; applyStocksFilter();
        watchlistTickers = UNIVERSE.map(u => u.ticker); });
      at(2000, () => ['WL'].forEach(f => {
        activeZone = 'Strong Trim'; $('sectorSel').value = 'Information Technology';
        document.querySelector(`#filterPills [data-f="${f}"]`).click();
        out([filteredStocks.length, activeZone, $('sectorSel').value, $('sizeSel').value]);
      }));""")
    assert got == [[site[1], "ALL", "ALL", "ALL"]]


@pytest.mark.parametrize("width", [1000, 1100, 1366, 1440])
def test_bar_labels_never_touch_and_the_warning_count_is_in_the_first_lines(site, tmp_path, width):
    got = _play(site, tmp_path, f"""
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3500, () => {{
        const fin = [32, 88, 300, 342].map((n, i) => ({{ year: 2022 + i, rev: n * 1e6, ni: -n * 1e6, fcf: -n * 1e6, margin_pct: -9 }}));
        lastChartData.meta = {{ ...lastChartData.meta, financials_4y: fin, financials_ttm: {{ rev: 628e6, ni: -628e6, fcf: -628e6, as_of: '2026-09-30' }} }};
        const d = lastChartData, sheet = document.createElement('div');
        sheet.className = 'glance-biz'; sheet.innerHTML = bizCardHtml(d);
        document.querySelector('.glance-biz').replaceWith(sheet);
        const texts = [...sheet.querySelectorAll('.fin-bars *')].filter(e => !e.children.length && e.textContent.trim()).map(e => {{
          const r = document.createRange(); r.selectNodeContents(e); return r.getBoundingClientRect(); }});
        out([texts.length, texts.some((a, i) => texts.slice(i + 1).some(b => a.right > b.left && b.right > a.left && a.bottom > b.top + 2 && b.bottom > a.top + 2))]);
        const n = glanceWarnings(d).length, html = verdictHtml(d, d.meta.dca_zone || '1X DCA');
        out([n, html.includes(`${{n}} warnings</button>`), glanceHtml(d, d.meta.dca_zone || '1X DCA').includes('id="warnCard"')]);
      }});""", width)
    (labels, touching), (n, counted, card) = got
    assert labels >= 20 and not touching
    assert n >= 2 and counted and card


@pytest.mark.parametrize("width", [1000, 1100, 1440])
def test_a_first_visit_shows_research_not_advice_whole_and_twice(site, tmp_path, width):
    got = _play(site, tmp_path, """
      at(2500, () => {
        const box = s => document.querySelector(s).getBoundingClientRect(), a = box('.disc-not-advice'), foot = box('.side-foot');
        out([document.querySelector('.disc-banner').classList.contains('open'), a.width > 100, a.right <= box('.disc-banner-actions').left,
             a.right <= box('.disc-banner-txt').right + 1, foot.bottom <= innerHeight]);
      });""", width)
    assert got == [[True] * 5]


def test_the_entry_point_section_tag_and_chart_line(site, tmp_path):
    for width in (1440, 390):
        got = _play(site, tmp_path, f"""
      at(1500, () => jumpToTicker('{site[2]}'));
      at(3000, () => {{ const u = UNIVERSE_BY_TK.get('{site[2]}'), d = lastChartData; Object.assign(u, {{ vol_lbl: 'v', dca_zone: '1X DCA' }});
        d.meta.entry_at = d.current.price * 0.97; renderGlance(d); renderSyncedCharts(d);
        out([document.querySelector('.entry-tag').textContent, !!document.querySelector('.entry h2'), !!document.querySelector('#candleSvg .entry-line'),
             document.documentElement.scrollWidth <= innerWidth]); }});""", width)
        assert got[-1][0].startswith("Deep discount under $") and got[-1][1:] == [True, True, True], (width, got)
