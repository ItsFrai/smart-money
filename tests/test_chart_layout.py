"""Price chart layout in web_ui.html: RSI has its own band, candles take the zone colour, overlays are lines, not fills."""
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


def test_candles_take_the_zone_colour_and_show_direction_by_fill():
    assert "col = ZONE_LINE[c.z] || 'var(--ink-2)', isUp = c.c >= c.o;" in HTML
    assert "fill=\"${isUp ? 'var(--card)' : col}\"" in HTML  # hollow = up, filled = down
    assert "'var(--up)' : 'var(--down)'" not in HTML


def test_overlays_are_edge_lines_with_gutter_tags_not_filled_rectangles():
    assert "const edgeLines" in HTML and "gutterTag(" in HTML
    assert "var(--ov-fib)" in HTML and "var(--ov-shelf)" in HTML
    # the old full-width tinted rectangles (and labels inside the plot) are gone
    assert not re.search(r'<rect x="\$\{padL\}" y="\$\{yT', HTML)


def test_weekly_and_monthly_mean_what_they_say_at_every_range():
    js = (
        "let chartCandles=true, chartTf='W', chartYears=5;" + _fn("effectiveTf") +
        "const a=effectiveTf(); chartYears=10; const b=effectiveTf(); chartTf='M'; const c=effectiveTf();"
        "console.log([a,b,c].join(','));"
    )
    if shutil.which("node") is None:
        pytest.skip("needs Node.js")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.stdout.strip() == "W,W,M", r.stderr
    assert "const thinBars = slotW < 4;" in HTML  # long weekly views draw thin bars instead


def test_zone_legend_and_footnote_removed():
    assert "W+M aligned" not in HTML
    assert 'class="sw zf-deep"' not in HTML


def test_candle_readout_has_fixed_height_and_no_wrapping_zone_label():
    """Hovering changes the readout text; its box must not change size or the chart jumps."""
    m = re.search(r"#candleReadout \{[^}]*\}", HTML)
    assert m and "height:" in m.group(0) and "flex-wrap: nowrap" in m.group(0)
    assert "#candleReadout > span { flex: none; white-space: nowrap; }" in HTML
