"""23 Dec, for first-time visitors: the list opens on large companies, similar companies on a stock page, wrong tickers."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_deep_review_23dec import HTML, _fn, _js, needs_node  # noqa: E402

TERMS = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "legal", "terms.html"), encoding="utf-8").read()


def test_the_list_opens_on_large_companies_and_every_other_list_covers_all_sizes():
    assert "let activeFilter = 'LARGE';" in HTML and 'class="filter-pill active" data-f="LARGE"' in HTML
    # Leaving Large clears the size it set, so a small company on the watchlist is never hidden by it.
    assert "if (activeFilter === 'LARGE' && f !== 'LARGE') document.getElementById('sizeSel').value = 'ALL';" in _fn("setFilter")
    # Site data without company sizes must not open an empty page.
    assert "if (noSizes && activeFilter === 'LARGE') activeFilter = 'ALL';" in HTML


@needs_node
def test_similar_companies_are_the_largest_others_in_the_same_industry():
    uni = """[{ticker:'ME',industry:'Shoes',mcap_b:5},{ticker:'S',industry:'Shoes',mcap_b:1},{ticker:'L',industry:'Shoes',mcap_b:9},
      {ticker:'M',industry:'Shoes',mcap_b:4},{ticker:'X',industry:'Banks',mcap_b:99},{ticker:'NOCAP',industry:'Shoes'},{ticker:'SPY',industry:'ETF'}]"""
    assert _js(f"industryPeers('ME', {uni}, 2).map(u => u.ticker)", "industryPeers") == ["L", "M"]
    assert _js(f"[industryPeers('X', {uni}), industryPeers('SPY', {uni}), industryPeers('ZZZZ', {uni})]", "industryPeers") == [[], [], []]


def test_no_advice_wording_and_the_terms_match_the_site():
    assert "a reason to look closer, not a reason to buy" in HTML
    assert "cryptocurrenc" not in TERMS and "public log" not in TERMS and "signal ledger" not in TERMS
