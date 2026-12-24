"""The site opens on the On sale list: tab order, router default, keys, one intro merged with the disclaimer."""

import os
import re

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()





def test_stocks_view_starts_active_in_list_mode_and_market_view_does_not():
    assert re.search(r'<section class="view active" id="view-stocks"', HTML)
    assert 'id="view-pulse"' not in HTML and 'id="marketStrip"' in HTML
    assert "let activeTab = 'stocks';" in HTML and "let stocksMode = 'table';" in HTML
    assert 'id="stocksChartView" class="stock-page" style="display:none;"' in HTML


def test_bare_url_routes_to_the_list_and_pulse_still_works():
    assert "const normH = rawH || '#stocks';" in HTML
    assert "normH === '#pulse' || normH === '#how'" in HTML  # old Market and How links land on the Stocks list
    assert "history.replaceState({ tab: 'stocks', tk: null }, '', '#stocks')" in HTML





def test_intro_is_merged_into_the_one_disclaimer_banner():
    assert HTML.count('id="discBanner"') == 1
    banner = HTML[HTML.index('id="discBanner"') : HTML.index('id="btnDiscOk"')]
    assert "You pick the companies. Stocks on Sale shows when one is below its usual price and what could be wrong with it." in banner
    assert "Research, not advice." in banner
    assert 'id="btnIntroHow"' not in banner and 'id="view-how"' not in HTML


def test_there_are_no_tabs_and_no_how_page():
    # 17 Dec, Fraidoon: "I honestly don't think we need tabs." The How to use it page is gone, with no footer link.
    for gone in ('class="main-nav"', 'class="tabbar"', 'id="view-how"', 'HOW_CARD_FOR', 'openWiki', 'data-wiki=', 'id="listTitle"', 'class="list-hero"', 'class="ladder-key"'):
        assert gone not in HTML, gone
    assert "How to use it" not in HTML.split("<body")[1].split("<script")[0]
