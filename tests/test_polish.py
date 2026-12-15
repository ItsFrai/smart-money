"""Polish pass in web_ui.html: How I use it page, 4-year bars that scale, calmer Market page, Wiki scrim."""
import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()


def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i : HTML.index("\n}\n", i) + 3]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_revenue_bars_get_different_heights_when_values_are_close():
    # AAPL-like revenue: the old bars clipped everything over ~74% to one height.
    js = _fn("finBarShares") + "console.log(JSON.stringify([finBarShares([383,391,416,479]), finBarShares([null,-5,10,20]), finBarShares([null,null])]));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    close, mixed, empty = json.loads(r.stdout)
    assert len(set(round(x, 3) for x in close)) == 4 and close[-1] == 1
    assert close == sorted(close)
    assert mixed[0] == 0 and mixed[1] == 0.25 and mixed[3] == 1  # negative years use their size, colour marks the loss
    assert empty == [0, 0]


def test_how_i_use_it_is_a_page_with_its_own_hash():
    assert 'id="view-how"' in HTML
    assert re.search(r"normH === '#how'\)\s*\{", HTML)
    assert "else if (tab === 'how') target = '#how';" in HTML
    assert "else if (k === 'how') { switchTab('how');" in HTML
    page = HTML[HTML.index('id="view-how"') : HTML.index("</main>")]
    assert "Research, not advice" not in page  # the footer carries the disclaimer once
    assert not re.search(r"\d+(\.\d+)?%\s*(return|a year better|outperform)", page)  # no return numbers


def test_old_wiki_sections_still_open_from_help_buttons():
    for sec in ("guide3x4x", "fundamentals", "conviction", "dca", "pulse", "glossary"):
        assert f'data-wiki="{sec}"' in HTML


def test_wiki_backdrop_is_a_dim_scrim_not_the_link_colour():
    assert "--scrim: var(--border-accent)" not in HTML
    assert HTML.count("--scrim: color-mix(") == 2


def test_market_boxes_use_short_plain_labels():
    for old in ("Off H)", "R2K · info", "Click any card", "Completed month-end", "Above 200d SMA ("):
        assert old not in HTML, old
    assert "Stocks above 200-day avg" in HTML


def test_four_year_financials_live_in_one_card_only():
    assert "renderFinancials4yCard" not in HTML and "4-Year Financials</div>" not in HTML
