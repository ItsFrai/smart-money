"""The stock page shows where a stock stands: "Is it just this stock?" and no buy signals."""
import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i : HTML.index("\n}\n", i) + 3]


def _run(expr, universe, spy=-4.6, extra=""):
    lines = [re.search(p, HTML, re.M).group(0) for p in (r"^const escHtml = .*$", r"^const isNum = .*$")]
    boot = {"pulse": {"index_zones": {"SPY": {"dd52": spy}} if spy is not None else {}}}
    js = "\n".join(lines) + (f"const UNIVERSE={json.dumps(universe)}, UNIVERSE_BY_TK=new Map(UNIVERSE.map(u=>[u.ticker,u])), BOOT={json.dumps(boot)};"
                             "const ZONE_LINE={'4X DCA':'var(--zl-deep)'};") + extra + _fn("whereBars") + _fn("whereHtml")
    js += re.search(r"^function offHighOf.*$", HTML, re.M).group(0) + f"\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _row(t, dd, ind="Shoes", sector="Consumer"):
    return {"ticker": t, "dd52": dd, "industry": ind, "sector": sector}


D = "{ticker:'ME', current:{zone:'4X DCA'}}"


@needs_node
def test_industry_of_five_leaves_the_stock_itself_out():
    uni = [_row("ME", -48)] + [_row(f"S{i}", v) for i, v in enumerate((-10, -20, -30, -40, -50))] + [_row("B", -1, "Banks")]
    bars = _run(f"whereBars({D})", uni)
    assert [(b["name"], b["v"]) for b in bars] == [("ME", -48), ("Typical in Shoes", -30), ("S&P 500", -4.6)]
    html = _run(f"whereHtml({D})", uni)
    assert "Is it just this stock?" in html and "Below 1-year high" in html
    assert re.findall(r"<b>([^<]+)</b>", html) == ["−48%", "−30%", "−5%"] and "var(--zl-deep)" in html


@needs_node
def test_fewer_than_five_in_the_industry_falls_back_to_the_sector():
    uni = [_row("ME", -48)] + [_row(f"S{i}", -10) for i in range(4)] + [_row(f"R{i}", -20, "Retail") for i in range(3)]
    assert _run(f"whereBars({D})[1]", uni) == {"name": "Typical in Consumer", "v": -10}
    # no industry at all: the sector
    uni[0]["industry"] = ""
    assert _run(f"whereBars({D})[1].name", uni) == "Typical in Consumer"


@needs_node
def test_missing_numbers_and_a_stock_at_its_high():
    peers = [_row(f"S{i}", -10) for i in range(5)]
    assert [b["name"] for b in _run(f"whereBars({D})", [_row("ME", -48)] + peers, spy=None)] == ["ME", "Typical in Shoes"]
    assert _run(f"whereHtml({D})", [_row("ME", -48, "", "")], spy=None) == ""  # one bar is no comparison
    html = _run(f"whereHtml({D})", [_row("ME", -0.7)] + peers)
    assert "<b>At its high</b>" in html and "−1%" not in html


def test_funds_keep_the_old_row_and_the_s_and_p_number_is_the_market_pages():
    card = _fn("priceCardHtml")
    assert "const where = fund ? whereHtml(d) : '';" in card and "if (!where && isNum(off))" in card
    assert "index_zones || {}).SPY" in _fn("whereBars") and "iz = p.index_zones" in _fn("marketStripHtml")


@needs_node
def test_market_page_shows_the_largest_companies_at_a_discount():
    js = re.search(r"^const isNum = .*$", HTML, re.M).group(0) + _fn("bigNames")
    rows = [{"ticker": t, "dca_zone": z, "mcap_b": m, "sector": s} for t, z, m, s in (
        ("MID", "4X DCA", 50, "Tech"), ("BIG", "3X DCA", 900, "Tech"), ("FAIR", "1X DCA", 3000, "Tech"),
        ("FUND", "4X DCA", 999, "Index ETF"), ("NOCAP", "4X DCA", None, "Tech"), ("C", "3X DCA", 9, "Tech"),
        ("D", "3X DCA", 8, "Tech"), ("E", "3X DCA", 7, "Tech"))]
    r = subprocess.run(["node", "-e", js + f"console.log(JSON.stringify(bigNames({json.dumps(rows)}).map(u=>u.ticker)));"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["BIG", "MID", "C", "D"]


def test_the_chart_marks_the_1_year_high_the_page_talks_about():
    chart = _fn("renderSyncedCharts")
    assert "const yr = yearRange(d)" in chart and "yr.hi / lastPx >= 1.1" in chart  # same high as the 1-year range bar
    assert "${zoneLineSvg(cs, xAt, yAt)}${highSvg}" in chart


def test_phone_tabs_fill_the_bar_and_back_is_named():
    assert HTML.count("<button type=\"button\" data-nav=") == 3 and "grid-template-columns: repeat(3, 1fr); padding-bottom: env" in HTML
    assert ".step-txt, #backLabel" not in HTML


def test_no_signal_or_removed_tool_in_visible_text_and_only_two_lists():
    visible = re.sub(r"<!--.*?-->|<style.*?</style>|<script.*?</script>", "", HTML, flags=re.S)
    visible = re.sub(r'<section class="view" id="view-record".*?</section>', "", visible, flags=re.S)  # the hidden Record tab
    for word in ("signal", "score gap", "fib", "volume shelf", "chart options"):
        assert word not in visible.lower(), word
    for gone in ("New signals", "Score gap", "Fib pocket", "Volume shelf", "Show candles", "Latest new signals", "btnAllSignals"):
        assert gone not in HTML, gone
    assert re.findall(r'class="filter-pill[^"]*" data-f="(\w+)"', HTML) == ["ALL", "WL"]
