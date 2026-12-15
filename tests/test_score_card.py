"""Scores and price card: sits right under the price chart (not inside Advanced) and draws the share price
on its own scale next to the scores, on weekly, monthly and daily."""
import json
import os
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i : HTML.index("\n}\n", i) + 3]


def test_score_card_sits_under_the_price_chart_not_in_advanced():
    chart = HTML.index('aria-labelledby="chartHeading"')
    card = HTML.index('id="scoreCard"')
    adv = HTML.index('id="advDetails"')
    assert chart < card < adv
    adv_end = HTML.index("</details>", adv)
    assert 'id="scoreSvgWrap"' not in HTML[adv:adv_end]
    assert ".chart-main > .score-card { order: 5; }" in HTML


def test_price_tile_and_token_exist():
    assert 'id="showPrice" type="checkbox" checked' in HTML
    assert 'id="svPrice"' in HTML
    assert HTML.count("--series-price:") == 2  # light and dark


@needs_node
def test_score_prices_match_candles_by_date_and_use_daily_close():
    js = (
        "const isNum=v=>v!==null&&v!==undefined&&v!==''&&isFinite(Number(v));"
        + _fn("scorePrices")
        + "const s=[{d:'a'},{d:'b'},{d:'c'}];"
        "const cs=[{d:'b',c:12},{d:'a',c:10}];"
        "const daily=[{d:'x',c:5},{d:'y'}];"
        "console.log(JSON.stringify([scorePrices(s,cs,false), scorePrices(daily,[],true)]));"
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [[10, 12, None], [5, None]]


def test_exhaustion_tile_label_and_vs_spy_tag():
    import pathlib
    html = (pathlib.Path(__file__).resolve().parent.parent / "web_ui.html").read_text()
    assert "</span>Exhaustion</span>" in html
    assert "</span>Selling</span>" not in html
    assert 'id="svRsTag"' in html
    for word in ("Beating SPY lately", "Lagging lately", "Catching up lately"):
        assert word in html
