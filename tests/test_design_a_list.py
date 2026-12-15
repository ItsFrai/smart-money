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
    parts.append(HTML[e0 : HTML.index("\n}\n", e0) + 3])
    a = HTML.index("const ZONE_DEPTH = ")
    parts.append(HTML[a : HTML.index("function renderTop10Setups() {", a)])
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
    rows = [row("A", "3X DCA", vs=-50), row("B", "4X DCA", vs=-10), row("C", "4X DCA", vs=-30), row("D", "1X DCA", vs=0)]
    out = _run("const r = onSaleRows(input, 10); console.log(JSON.stringify(saleGroupsHtml(r, true, new Set())))", rows)
    order = re.findall(r'class="co-tk">(\w+)<', out)
    assert order == ["C", "B", "A", "D"]
    assert out.index("Deep discount") < out.index(">Discount") < out.index("Fair price")


@needs_node
def test_row_says_no_warning_signs_when_clean_and_lists_chips_when_not():
    clean = _run("console.log(JSON.stringify(saleRowHtml(input, false)))", row("OK"))
    assert "No warning signs found" in clean and "is-warn" not in clean
    bad = _run("console.log(JSON.stringify(saleRowHtml(input, true)))", row("RSI", dilution_warning=True, share_cagr_3y=15, loss_years_4y=2))
    assert "Shares diluting" in bad and "Lost money 2 of 4 yrs" in bad and 'aria-pressed="true"' in bad
    assert "20% below its 4-yr usual" in clean


def test_footer_disclaimer_and_phone_tab_bar_exist_on_every_view():
    foot = HTML[HTML.index('<footer class="foot">') : HTML.index("</footer>")]
    assert "Research, not advice." in foot and "Full disclaimer" in foot
    assert "Research, not advice." in HTML[HTML.index('class="wiki-foot"') :][:300]  # also inside the Wiki overlay
    tab = HTML[HTML.index('<nav class="tabbar"') : HTML.index("</nav>", HTML.index('<nav class="tabbar"'))]
    assert [m for m in re.findall(r'data-nav="(\w+)"', tab)] == ["sale", "watch", "market", "how"]
    assert "min-height: 52px" in HTML  # touch targets over 44px


def test_stock_page_is_separate_with_a_back_link_and_advanced_is_closed():
    assert 'id="btnBackList"' in HTML
    assert re.search(r'<details class="adv-card" id="advDetails">', HTML)  # no `open` attribute
    assert "Advanced: scores and timing" in HTML
    assert 'id="btnCandles"' in HTML and "let chartCandles = false;" in HTML
