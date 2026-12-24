"""Price chart layout in web_ui.html: RSI has its own band and hover text never moves the page."""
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
@pytest.mark.parametrize("H", [180, 292, 400, 640])
def test_price_band_ends_above_rsi_band(H):
    js = _fn("chartBands") + f"console.log(JSON.stringify(chartBands({H}, 16, 24)));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    import json

    b = json.loads(r.stdout)
    assert b["priceTop"] == 16 and b["priceBottom"] < b["rsiTop"] < b["rsiBottom"] == H - 24


def test_zone_legend_and_footnote_removed():
    assert "W+M aligned" not in HTML
    assert 'class="sw zf-deep"' not in HTML


def test_candle_readout_has_fixed_height_and_no_wrapping_zone_label():
    """Hovering changes the readout text; its box must not change size or the chart jumps."""
    m = re.search(r"#candleReadout \{[^}]*\}", HTML)
    assert m and "height:" in m.group(0) and "flex-wrap: nowrap" in m.group(0)
    assert "#candleReadout > span { flex: none; white-space: nowrap; }" in HTML
