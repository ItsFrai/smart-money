"""The list and shell: price scale, zone groups, row text, disclaimer and tabs, run in Node on fixture rows."""
import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js(call):
    parts = [re.search(p, HTML, re.M).group(0) for p in (r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPrice = .*$",
                                                          r"^const ZONE_KEYS = .*$", r"^const ZONE_SLUG = .*$", r"^const WARN_ICON = .*$")]
    z0 = HTML.index("const ZONE_LABEL = {")
    parts.append(HTML[z0 : HTML.index("const zoneShort", z0)])
    e0 = HTML.index("function isErSoon(e) {")
    parts.append(HTML[e0 : HTML.index("/* ---------- Data freshness", e0)])
    parts.append('const nyNowParts = () => ({ iso: "2026-12-14" });')  # "today" for the earnings countdown
    a = HTML.index("const ZONE_DEPTH = ")
    parts.append(HTML[a : HTML.index("/* ==================== TAB 2: STOCKS FILTERING", a)])
    parts.append('const input = JSON.parse(require("fs").readFileSync(0, "utf8"));' + call)
    return "\n".join(parts)


def _run(call, payload):
    r = subprocess.run(["node", "-e", _js(call)], input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def row(t, zone="3X DCA", vs=-20.0, dd=-30.0, **kw):
    d = {"ticker": t, "dca_zone": zone, "vs_self_val": vs, "dd52": dd, "price": 10, "short_name": t + " Inc", "qualified_setup": True}
    d.update(kw)
    return d


@needs_node
def test_ladder_marks_exactly_one_active_step_per_zone():
    for k in ["4X DCA", "3X DCA", "2X DCA", "1X DCA", "Light Trim", "Strong Trim"]:
        h = _run("console.log(JSON.stringify(ladderHtml(input, '−50%')))", k)
        assert h.count('class="lc ') == 6 and h.count(" on\"") == 1 and h.count("−50%") == 1
    assert _run("console.log(JSON.stringify(ladderHtml(input)))", "nonsense").count(" on\"") == 0


@needs_node
def test_rows_stay_in_discount_order_inside_zone_groups_deepest_zone_first():
    rows = [row("A", "3X DCA", vs=-50), row("B", "4X DCA", vs=-10, dd=-20), row("C", "4X DCA", vs=-30, dd=-40), row("D", "1X DCA", vs=0)]
    out = _run("const r = onSaleRows(input, 10); console.log(JSON.stringify(saleGroupsHtml(r)))", rows)
    order = re.findall(r'class="co-tk">(\w+)<', out)
    assert order == ["C", "B", "A", "D"]
    assert out.index("Deep discount") < out.index(">Discount") < out.index("Fair price")


@needs_node
def test_row_counts_its_warnings_and_names_them_on_hover_and_for_screen_readers():
    clean = _run("console.log(JSON.stringify(saleRowHtml(input)))", row("OK"))
    assert '<span class="row-warn"><span class="sr-only">No warning signs found</span></span>' in clean and 'href="#t=OK"' in clean
    bad = _run("console.log(JSON.stringify(saleRowHtml(input)))", row("RSI", dilution_warning=True, share_cagr_3y=15, loss_years_4y=2))
    assert '</svg>2<span class="sr-only"> warnings: Shares diluting, Lost money 2 of 4 yrs</span>' in bad
    assert "Shares diluting" in re.search(r'class="row-warn" title="([^"]+)"', bad).group(1)


def test_the_disclaimer_is_always_in_sight_and_only_small_screens_have_tabs():
    foot = HTML[HTML.index('<footer class="foot">') : HTML.index("</footer>")]
    assert "Research, not advice." in foot and "Full disclaimer" in foot
    assert '<p class="side-foot"><strong>Research, not advice.</strong>' in HTML  # under the list on wide screens, above the tabs on phones
    tabs = HTML[HTML.index('<nav class="tabs"') : HTML.index("</nav>")]
    assert re.findall(r'data-nav="(\w+)"', tabs) == ["sale", "signals", "watchlist", "search"]  # approved with the new look, 23 Dec
    wide = HTML[HTML.index(".tabs {") :].split("}")[0]
    assert "display: none" in wide


def test_stock_page_has_a_back_link_and_no_advanced_section():
    assert 'id="btnBackList"' in HTML
    assert "advDetails" not in HTML and "Advanced: quality details" not in HTML
    assert 'id="btnCandles"' in HTML and "let chartCandles = false;" in HTML
