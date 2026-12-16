"""One meaning of "usual" on the stock page: the zone is the past year, the 4-year number is earnings-based.

Runs the pure builders from web_ui.html in Node on fixture data (skipped without Node).
"""

import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _slice(start: str, end: str) -> str:
    a = HTML.index(start)
    return HTML[a : HTML.index(end, a)]


def _js(expr: str) -> str:
    parts = [re.search(pat, HTML, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$")]
    parts.append(_slice("const ZONE_SENTENCE = {", "function verdictHtml("))
    parts.append(_slice("// \"34% below\"", "// Up to two plain-words warnings"))
    parts.append(_slice("// List-row caption.", "// The price ladder"))
    parts.append(_slice("function closeDdAt(", "function renderSyncedCharts("))
    parts.append(_slice("function valTableHtml(", "function renderAnalysisGrid("))
    parts.append("const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));")
    parts.append(f"console.log(JSON.stringify({expr}));")
    return "\n".join(parts)


def _run(expr: str, data) -> object:
    r = subprocess.run(["node", "-e", _js(expr)], input=json.dumps(data), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_deep_zone_line_is_about_the_past_year_never_the_four_year_number():
    # ICHR-like: Deep discount while the earnings-based number says +1495% above its usual.
    line = _run("verdictLine(input.m, input.z)", {"m": {"off_52wh": -49.1, "vs_self_val": 1495}, "z": "4X DCA"})
    assert "49% under its 1-year high" in line and "Far below its usual range for the past year." in line
    assert "above its own usual" not in line and "1495" not in line


def test_every_zone_has_a_sentence():
    for z in ("4X DCA", "3X DCA", "2X DCA", "1X DCA", "Light Trim", "Strong Trim"):
        assert _run("verdictLine({}, input)", z).endswith(".")


def test_valuation_table_first_row_is_the_earnings_number():
    bands = [{"name": "Forward P/E", "val": 20, "unit": "x"}]
    html = _run("valTableHtml(input.m, input.b)", {"m": {"vs_self_val": -34.2}, "b": bands})
    assert html.index("Earnings-based price vs its 4-year usual") < html.index("Forward P/E")
    assert "34% below" in html
    assert "Earnings-based" not in _run("valTableHtml(input.m, input.b)", {"m": {}, "b": bands})


def test_list_caption_says_earnings():
    assert _run("vsOwnPlain(input)", -74) == "Earnings: 74% below 4-yr usual"
    assert _run("vsOwnPlain(input)", 20) == "Earnings: 20% above 4-yr usual"
    assert _run("vsOwnPlain(input)", None).startswith("Earnings:")


def test_cheap_price_not_cheap_earnings_rule():
    f = "cheapNotEarnings(input[0], input[1])"
    assert _run(f, ["4X DCA", 10]) is True
    assert _run(f, ["3X DCA", 250]) is True
    assert _run(f, ["4X DCA", 9]) is False
    assert _run(f, ["1X DCA", 500]) is False
    assert _run(f, ["4X DCA", None]) is False


def test_chart_header_matches_the_card():
    import datetime as dt

    day0 = dt.date(2025, 1, 3)
    closes = [100.0 + i for i in range(40)] + [140.0 - i for i in range(30)]  # peak 140 at bar 40, then falls
    cs = [{"d": str(day0 + dt.timedelta(weeks=i)), "c": c, "dd": -1.0} for i, c in enumerate(closes)]
    # Latest bar: the card's own number wins, so header and card cannot differ.
    assert _run("closeDdAt(input.cs, input.cs.length - 1, -48)", {"cs": cs}) == -48
    # Earlier bar: highest close of the 52 weeks before it, not the candle's own figure.
    assert _run("closeDdAt(input.cs, 40, null)", {"cs": cs}) == 0.0
    assert _run("closeDdAt(input.cs, 60, null)", {"cs": cs}) == round((cs[60]["c"] / 140 - 1) * 100, 1)
    # Too little history: fall back to the candle's own value.
    assert _run("closeDdAt(input.cs, 2, null)", {"cs": cs[:3]}) == -1.0


def test_how_page_never_ties_usual_price_to_four_years():
    body = HTML[HTML.index('id="view-how"') :]
    for sentence in re.split(r"(?<=[.!?])\s", re.sub(r"<[^>]+>", " ", body)):
        if re.search(r"usual price", sentence, re.I):
            assert not re.search(r"four years|4 years|4-year", sentence, re.I), sentence
