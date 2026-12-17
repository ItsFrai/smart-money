"""How to use it page: short (17 Dec cut, about 700 words), one made-up example, every warning chip defined."""
import re
import pathlib

HTML = (pathlib.Path(__file__).resolve().parent.parent / "web_ui.html").read_text()
PAGE = HTML[HTML.index('id="view-how"') : HTML.index("</main>")]


def _words(fragment: str) -> int:
    text = re.sub(r"<[^>]+>", " ", fragment)
    return len(re.findall(r"[A-Za-z0-9$%&;'’.,-]+", text))


def test_page_stays_short():
    assert _words(PAGE) < 900, _words(PAGE)


def test_one_made_up_buy_example_and_no_trim_example():
    assert 'id="how-ex-buy"' in PAGE and "a made-up company" in PAGE and "The names and figures are invented" in PAGE
    assert "Checking a possible buy" in PAGE and "how-ex-sell" not in PAGE and "Sample Inc" not in PAGE


def test_every_warning_chip_is_defined():
    warn = PAGE.split('id="howWarnH"')[1].split("</section>")[0]
    for chip in ("Weak-business flag", "Cyclical peak", "Cheap price, not cheap earnings", "Shares diluting", "Lost money",
                 "Burning cash", "Low quality score", "Estimates cut", "Earnings soon"):
        assert chip in warn, chip


def test_three_cards_and_four_steps():
    assert PAGE.count('class="how-card"') == 3
    for i in ("how-discount", "how-checks", "how-market"):
        assert f'id="{i}"' in PAGE
    assert PAGE.count("<li><h2>") == 4


def test_every_question_mark_key_lands_on_an_existing_id():
    m = re.search(r"const HOW_CARD_FOR = \{(.*?)\};", HTML, re.S)
    mapping = dict(re.findall(r"(\w+): '([\w-]+)'", m.group(1)))
    keys = set(re.findall(r'data-wiki="([a-z0-9]+)"', HTML))
    for k in keys - {"playbook"}:
        assert k in mapping, k
    for k, i in mapping.items():
        assert f'id="{i}"' in PAGE, (k, i)


def test_no_removed_words_on_the_page():
    for word in ("Exhaustion", "Selling slowing", "Still falling", "Meets all checks", "not advice", "Vs SPY", "data-jump-to"):
        assert word not in PAGE, word


def test_glossary_is_short_and_alphabetical():
    g = PAGE.split('id="how-glossary"')[1].split("</section>")[0]
    terms = [t.lower() for t in re.findall(r"<dt>(.*?)</dt>", g)]
    assert 8 <= len(terms) <= 14 and terms == sorted(terms)
    for term in ("Conviction", "Usual price", "Strong setup", "Fear and swings", "Market mood"):
        assert f"<dt>{term}</dt>" in g, term
