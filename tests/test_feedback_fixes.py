"""Dec 15 phone feedback: help lives on the How to use it page, one disclaimer, chart overlays in Chart options,
price line coloured by zone, no summary line or VIX box on the Market page."""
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


def test_wiki_pop_up_is_gone_and_help_buttons_point_at_how_cards():
    assert "WIKI_SECTIONS" not in HTML and 'id="wikiOverlay"' not in HTML and "wiki-" not in HTML
    keys = set(re.findall(r'data-wiki="(\w+)"', HTML))
    m = re.search(r"const HOW_CARD_FOR = (\{.*?\});", HTML)
    mapping = dict(re.findall(r"(\w+): '([\w-]+)'", m.group(1)))
    for k in keys - {"playbook"}:  # playbook opens the top of the page
        assert k in mapping, k
        assert f'id="{mapping[k]}"' in HTML, mapping[k]


def test_page_is_called_how_to_use_it_everywhere():
    assert "How I use it" not in HTML
    tab = HTML[HTML.index('<nav class="tabbar"') : HTML.index("</nav>", HTML.index('<nav class="tabbar"'))]
    assert "How to use it" in tab
    page = HTML[HTML.index('id="view-how"') : HTML.index("</main>")]
    assert page.count('class="how-card"') == 6 and "how-link" not in page


def test_research_not_advice_sits_in_the_footer_not_in_the_page_body():
    main = HTML[HTML.index("<main") : HTML.index("</main>")]
    assert "not advice" not in main.replace("SHOW_RECORD", "").split('id="view-record"')[0]
    assert "Research, not advice" not in HTML[HTML.index('id="advDetails"') : HTML.index("</details>", HTML.index('id="advDetails"'))]


def test_market_has_no_summary_line_or_vix_box():
    assert "buildPulseSummaryCard" not in HTML and "pulse-summary" not in HTML.split("<body")[1]
    assert 'class="vix-box"' not in HTML and "th pct (1Y)" not in HTML


def test_chart_overlays_live_in_chart_options_not_in_advanced():
    opts = HTML[HTML.index('id="chartOpts"') : HTML.index("</details>", HTML.index('id="chartOpts"'))]
    for i in ("showVol", "showFib", "showAplus"):
        assert f'id="{i}"' in opts, i
    adv = HTML[HTML.index('id="advDetails"') : HTML.index("</details>", HTML.index('id="advDetails"'))]
    assert "showVol" not in adv and "Chart overlays" not in adv


@needs_node
def test_price_line_changes_colour_with_the_zone():
    js = (
        "const ZONE_LINE={'4X DCA':'var(--zl-deep)','1X DCA':'var(--zl-fair)'};"
        + _fn("zoneLineSvg")
        + "const cs=[{z:'1X DCA',c:10},{z:'1X DCA',c:9},{z:'4X DCA',c:6},{z:'4X DCA',c:5},{z:'1X DCA',c:8}];"
        "const out=zoneLineSvg(cs, i=>i*10, v=>100-v);"
        "console.log(JSON.stringify(out.match(/stroke=\"[^\"]+\"/g)));"
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    strokes = json.loads(r.stdout)
    assert strokes == ['stroke="var(--zl-fair)"', 'stroke="var(--zl-deep)"', 'stroke="var(--zl-fair)"']


def test_zone_line_tokens_exist_in_both_themes():
    light = HTML[HTML.index(":root {") : HTML.index('[data-theme="dark"] {')]
    dark = HTML[HTML.index('[data-theme="dark"] {') :]
    for slug in ("deep", "disc", "mild", "fair", "above", "far"):
        assert f"--zl-{slug}:" in light and f"--zl-{slug}:" in dark[:4000], slug
