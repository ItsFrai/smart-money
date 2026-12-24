"""23 Dec, second review: search finds what people type, Back goes where the reader was, one set of warnings,
explanations that open on a tap. (List and page warnings are compared word for word in test_list_truth.py.)"""
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "web_ui.html"), encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")

COMPANIES = {
    "GOOGL": "Alphabet Inc.", "META": "Meta Platforms, Inc.", "BRK-B": "Berkshire Hathaway Inc. New", "KO": "Coca-Cola Company (The)",
    "MCD": "McDonald's Corporation", "T": "AT&T Inc.", "ORLY": "O'Reilly Automotive, Inc.", "SPY": "SPDR S&P 500 ETF", "QQQ": "Invesco QQQ Trust",
    "NDAQ": "Nasdaq, Inc.", "XYZ": "Block, Inc.", "AAPL": "Apple Inc.", "APLE": "Apple Hospitality REIT, Inc.", "MAT": "Mattel, Inc.",
    "DIA": "SPDR Dow Jones Industrial Average ETF", "CMC": "Commercial Metals Company", "F": "Ford Motor Company", "WFRD": "Weatherford International",
}


def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i : HTML.index("\n}\n", i) + 3]


def _first(*queries):
    js = "\n".join([
        re.search(r"^const searchKey = .*$", HTML, re.M).group(0), re.search(r"^const ALSO_KNOWN = .*$", HTML, re.M).group(0), _fn("rankGlobalMatches"),
        "const input = JSON.parse(require('fs').readFileSync(0, 'utf8')), watchlistTickers = [];",
        "const UNIVERSE = Object.entries(input.c).map(([ticker, short_name]) => ({ ticker, short_name })), UNIVERSE_BY_TK = new Map();",
        "console.log(JSON.stringify(input.q.map(q => (rankGlobalMatches(q)[0] || {}).ticker || null)));"])
    r = subprocess.run(["node", "-e", js], input=json.dumps({"c": COMPANIES, "q": queries}), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_search_ignores_punctuation_and_knows_everyday_names():
    want = {"brk.b": "BRK-B", "BRKB": "BRK-B", "coca cola": "KO", "mcdonalds": "MCD", "at&t": "T", "o reilly": "ORLY", "s&p 500": "SPY", "sp500": "SPY",
            "google": "GOOGL", "facebook": "META", "square": "XYZ", "nasdaq": "QQQ", "dow jones": "DIA", "apple": "AAPL", "meta": "META", "ford": "F",
            "zzzz": None}
    assert dict(zip(want, _first(*want))) == want


def test_back_restores_the_readers_place_and_follows_only_previous_and_next():
    mode = _fn("setStocksMode")
    assert "const at = stepped ? " in mode and "window.scrollTo(0, y)" in mode
    jump = _fn("jumpToTicker")
    assert "stepped = false;" in jump and jump.index("listScrollY = window.scrollY") < jump.index("setStocksMode('chart'")
    assert "stepped = true;" in _fn("goStep")


def test_all_companies_really_shows_all():
    assert "activeZone = 'ALL';" in _fn("setFilter") and "clearSelects();" in _fn("setFilter")
    assert "for (const id of ['sectorSel', 'sizeSel'])" in HTML[HTML.index("function clearSelects()") :][:80]


def test_there_is_one_copy_of_the_warning_rules():
    assert "rowWarnChips(warnFacts(d), 99)" in HTML and HTML.count("'Losing money now'") == 1 and HTML.count("'Estimates cut'") == 1


def test_explanations_open_on_a_tap_where_there_is_no_hover():
    assert 'id="tapTip" role="status" hidden' in HTML
    tap = HTML[HTML.index("/* Phones and tablets have no hover") :][:1200]
    assert "(hover: none)" in tap and "tip.textContent = el.title;" in tap  # text only, never HTML


def test_legal_pages_open_their_noscript_tag():
    for name in ("terms.html", "privacy.html"):
        text = open(os.path.join(ROOT, "legal", name), encoding="utf-8").read()
        assert text.count("<noscript>") == text.count("</noscript>") == 1, name


def test_chart_options_close_on_an_outside_tap_and_never_cover_their_button():
    assert "if (!e.target.closest('#chartOpts')) document.getElementById('chartOpts').open = false;" in HTML
    assert re.search(r"\.chart-opts-pop \{ position: absolute; right: 0; top: calc\(100% \+ 6px\);", HTML)
