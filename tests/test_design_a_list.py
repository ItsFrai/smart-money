"""Design A list and shell: price ladder, zone groups, row text, footer and nav, run in Node on fixture rows."""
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
                                                          r"^const ZONE_KEYS = .*$", r"^const ZONE_SLUG = .*$")]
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
        for size in ("row", "big"):
            h = _run(f"console.log(JSON.stringify(ladderHtml(input, '{size}')))", k)
            assert h.count('class="lc ') == 6 and h.count(" on\"") == 1
    assert _run("console.log(JSON.stringify(ladderHtml(input)))", "nonsense").count(" on\"") == 0


@needs_node
def test_rows_stay_in_discount_order_inside_zone_groups_deepest_zone_first():
    rows = [row("A", "3X DCA", vs=-50), row("B", "4X DCA", vs=-10, dd=-20), row("C", "4X DCA", vs=-30, dd=-40), row("D", "1X DCA", vs=0)]
    out = _run("const r = onSaleRows(input, 10); console.log(JSON.stringify(saleGroupsHtml(r, new Set())))", rows)
    order = re.findall(r'class="co-tk">(\w+)<', out)
    assert order == ["C", "B", "A", "D"]
    assert out.index("Deep discount") < out.index(">Discount") < out.index("Fair price")


@needs_node
def test_row_says_no_warning_signs_when_clean_and_lists_chips_when_not():
    clean = _run("console.log(JSON.stringify(saleRowHtml(input, false)))", row("OK"))
    assert "No warning signs found" in clean and "is-warn" not in clean
    bad = _run("console.log(JSON.stringify(saleRowHtml(input, true)))", row("RSI", dilution_warning=True, share_cagr_3y=15, loss_years_4y=2))
    assert "Shares diluting" in bad and "Lost money 2 of 4 yrs" in bad and 'aria-pressed="true"' in bad
    assert 'class="c-earn">20% below usual<' in clean and "Priced on earnings" in _run("console.log(JSON.stringify(saleTableHtml([], new Set())))", None)


def test_footer_disclaimer_exists_and_there_are_no_tabs():
    foot = HTML[HTML.index('<footer class="foot">') : HTML.index("</footer>")]
    assert "Research, not advice." in foot and "Full disclaimer" in foot
    assert 'class="tabbar"' not in HTML and 'class="main-nav"' not in HTML  # no tabs (17 Dec)


def test_stock_page_is_separate_with_a_back_link_and_has_no_advanced_section():
    assert 'id="btnBackList"' in HTML
    assert "advDetails" not in HTML and "Advanced: quality details" not in HTML
    assert 'id="btnCandles"' in HTML and "let chartCandles = false;" in HTML
