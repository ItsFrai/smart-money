"""The site opens on the On sale list: tab order, router default, keys, one intro merged with the disclaimer."""

import os
import re

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()


def test_nav_order_is_stocks_how_to_use_it():
    nav = HTML[HTML.index('<nav class="main-nav"') : HTML.index("</nav>")]
    labels = re.findall(r'data-nav="(\w+)"[^>]*>([A-Za-z ]+)', nav)
    assert [k for k, _ in labels][:2] == ["sale", "how"]
    assert labels[0][1] == "Stocks" and labels[1][1] == "How to use it"
    assert 'data-nav="market"' not in HTML


def test_stocks_view_starts_active_in_list_mode_and_market_view_does_not():
    assert re.search(r'<section class="view active" id="view-stocks"', HTML)
    assert 'id="view-pulse"' not in HTML and 'id="marketStrip"' in HTML
    assert "let activeTab = 'stocks';" in HTML and "let stocksMode = 'table';" in HTML
    assert 'id="stocksChartView" class="stock-page" style="display:none;"' in HTML


def test_bare_url_routes_to_the_list_and_pulse_still_works():
    assert "const normH = rawH || '#stocks';" in HTML
    assert "if (normH === '#pulse') {" in HTML  # old Market links land on the Stocks list
    assert "history.replaceState({ tab: 'stocks', tk: null }, '', '#stocks')" in HTML


def test_keys_one_and_two_match_the_tab_order():
    assert re.search(r"e\.key === '1'\) \{\s*switchTab\('stocks'\);", HTML)
    assert re.search(r"e\.key === '2'\) \{\s*goNav\('how'\);", HTML)
    assert "Keys: 1/2 tabs" in HTML


def test_intro_is_merged_into_the_one_disclaimer_banner():
    assert HTML.count('id="discBanner"') == 1
    banner = HTML[HTML.index('id="discBanner"') : HTML.index('id="btnDiscOk"')]
    assert "You pick the companies. SmartMoney shows when one is below its usual price and what could be wrong with it." in banner
    assert "Research, not advice." in banner
    assert 'id="btnIntroHow"' in banner
