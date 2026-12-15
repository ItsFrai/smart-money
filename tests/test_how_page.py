"""How to use it page: worked examples and definitions (text pinned so a later cleanup can't quietly drop them)."""
import re
import pathlib

HTML = (pathlib.Path(__file__).resolve().parent.parent / "web_ui.html").read_text()
PAGE = HTML[HTML.index('id="view-how"') : HTML.index("</main>")]


def test_buy_and_trim_examples_exist_and_are_labelled_made_up():
    assert 'id="how-ex-buy"' in PAGE and 'id="how-ex-sell"' in PAGE
    assert PAGE.count("a made-up company") == 2
    assert "Checking a possible buy" in PAGE and "Checking a possible trim" in PAGE
    assert "Far above usual" in PAGE.split('id="how-ex-sell"')[1].split("</section>")[0]


def test_every_warning_chip_and_new_tag_is_defined():
    warn = PAGE.split('id="howWarnH"')[1].split("</section>")[0]
    for chip in ("Weak-business flag", "Cyclical peak", "Shares diluting", "Lost money", "Burning cash",
                 "Low quality score", "Estimates cut", "Earnings soon"):
        assert chip in warn, chip
    for word in ("Strong setup", "Steady, Normal swings, Volatile", "Free cash flow", "Dilution", "Value trap", "Vs SPY"):
        assert word in PAGE.split('id="how-terms"')[1], word


def test_each_score_card_has_an_example_and_the_six_cards_remain():
    assert PAGE.count('class="how-card"') == 6
    assert PAGE.count('<details class="how-more">') >= 5
    for part in ("Growth (up to 30)", "Value (up to 30)", "Business health (up to 25)", "Analyst outlook (up to 15)"):
        assert part in PAGE


def test_jump_buttons_point_at_real_ids_and_do_not_use_hash_links():
    for t in re.findall(r'data-jump-to="([^"]+)"', PAGE):
        assert f'id="{t}"' in PAGE, t
    assert 'href="#how-' not in PAGE


def test_no_removed_words_on_the_page():
    for word in ("Exhaustion", "Selling slowing", "Still falling", "Meets all checks", "not advice"):
        assert word not in PAGE, word


def test_glossary_covers_market_and_chip_terms_in_alphabetical_order():
    g = PAGE.split('id="how-glossary"')[1].split("</section>")[0]
    for term in ("Climate (Calm, Chop, Storm)", "Bearish, Bullish, Neutral (one index)", "Bearish, Bullish, Neutral (Trend pill)",
                 "Highs vs washout", "Long-term trend (Clear, Warning, Bear)", "Fear and swings (0 to 100)", "VIX and its percentile",
                 "Breadth", "Burning cash", "Low quality score", "Strong setup", "Usual price", "Vs SPY"):
        assert f"<dt>{term}</dt>" in g, term
    # the two rules Fraidoon asked to see spelled out
    assert "below it and 10% or more under its 1-year high" in g
    assert "50 plus 115 times the gap" in g
    terms = [t.lower() for t in re.findall(r"<dt>(.*?)</dt>", g)]
    assert terms == sorted(terms)
