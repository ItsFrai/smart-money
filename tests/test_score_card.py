"""Conviction vs price card: sits right under the price chart (not inside Advanced), weekly only, draws the Buy gap line."""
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


def test_score_card_sits_under_the_price_chart():
    chart = HTML.index('aria-labelledby="chartHeading"')
    card = HTML.index('id="scoreCard"')
    assert chart < card and "advDetails" not in HTML
    assert ".chart-main > .score-card { order: 5; }" in HTML


def test_tiles_and_tokens_exist():
    assert 'id="svPrice"' not in HTML  # the second price was removed (22 Dec)
    for tid in ("svGap",):
        assert f'id="{tid}"' in HTML
    assert 'id="svConv"' not in HTML  # no Conviction tile (Fraidoon, 17 Dec)
    assert "--series-price" not in HTML and HTML.count("--series-gap:") == 1
    assert 'id="scoreHeading">Conviction vs price<' in HTML
    assert "Compares where Conviction and price sit within their own past year. Above 75: Conviction is well ahead of price." in HTML
    assert "History scores only approximate today's live score." in HTML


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


# ---- Buy gap formula (pure functions run in Node) ----
def _gap_js():
    return "const BUY_GAP_LINE = 75;" + _fn("buyGapSeries") + _fn("buyGapCrossings")


def _node(expr):
    r = subprocess.run(["node", "-e", _gap_js() + f"console.log(JSON.stringify({expr}));"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_gap_needs_26_earlier_weeks_and_is_0_to_100():
    conv = [50 + (i % 7) for i in range(80)]
    px = [100 + i for i in range(80)]
    g = _node(f"buyGapSeries({conv}, {px})")
    assert all(v is None for v in g[:26]) and all(v is not None and 0 <= v <= 100 for v in g[26:])


@needs_node
def test_gap_formula_by_hand():
    # Conviction rises every week (rank 1.0) while price falls every week (rank 0.0): gap = 50 + 50*(1-0) = 100
    n = 40
    conv = list(range(n)); px = [200 - i for i in range(n)]
    assert _node(f"buyGapSeries({conv}, {px})")[30] == 100
    # the reverse: gap 0
    assert _node(f"buyGapSeries({px}, {conv})")[30] == 0
    # both flat: nothing is strictly below, ranks 0 and 0: gap 50
    assert _node(f"buyGapSeries({[5]*n}, {[9]*n})")[30] == 50


@needs_node
def test_gap_uses_only_the_last_51_weeks_and_never_looks_ahead():
    n = 120
    conv = [(i * 37) % 91 for i in range(n)]; px = [100 + (i * 53) % 77 for i in range(n)]
    full = _node(f"buyGapSeries({conv}, {px})")
    cut = _node(f"buyGapSeries({conv[:80]}, {px[:80]})")
    assert full[:80] == cut  # later weeks never change earlier ones
    # a spike 60 weeks back is outside the window: changing it does not move week 70
    conv2 = list(conv); conv2[5] = 999
    assert _node(f"buyGapSeries({conv2}, {px})")[70] == full[70]


@needs_node
def test_gap_skips_missing_values():
    n = 60
    conv = [None] * 20 + [40 + (i % 9) for i in range(n - 20)]
    px = [100 + i for i in range(n)]
    g = _node(f"buyGapSeries({json.dumps(conv)}, {px})")
    assert all(v is None for v in g[:46])  # 20 missing + 26 needed


@needs_node
def test_crossings_only_on_first_week_up_through_75():
    gap = [None, 60, 74, 75, 80, 70, 76, 76, None, 50, 90]
    assert _node(f"buyGapCrossings({json.dumps(gap)})") == [False, False, False, True, False, False, True, False, False, False, True]


def test_card_is_weekly_only_and_uses_tokens():
    card = HTML[HTML.index("function renderScoreChart("):HTML.index("/* ==================== AT A GLANCE")]
    assert "daily_score_series" not in card and "isDaily" not in card
    assert not __import__("re").search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(", card)


def test_live_conviction_point_is_left_out_of_the_gap():
    card = HTML[HTML.index("function renderScoreChart("):HTML.index("/* ==================== AT A GLANCE")]
    assert "buyGapSeries(gapConvs(full)" in card and 'id="svGapAsOf"' in HTML


@needs_node
def test_finished_week_uses_its_history_conviction():
    js = _fn("gapConvs") + (
        "const h={conv:40,fund_mode:'pit'};"
        "console.log(JSON.stringify([gapConvs([h,{conv:90,fund_mode:'live'}]),"
        " gapConvs([h,{conv:90,conv_hist:55,fund_mode:'live'}]), gapConvs([h,{conv:90,fund_mode:'pit'}])]));"
    )
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    # live week, unfinished: left out; finished week: its history value; never the live 90
    assert json.loads(r.stdout) == [[40, None], [40, 55], [40, 90]]
