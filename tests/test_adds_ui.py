"""PR 2 "adds" in web_ui.html, run in Node on fixture rows: Burning cash, Off 1Y high, Low quality flag, trim note,
Strong setup tag and volatility label."""
import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
HTML = open(UI, encoding="utf-8").read()
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js(call):
    parts = [re.search(p, HTML, re.M).group(0) for p in (r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPrice = .*$",
                                                          r"^const ZONE_KEYS = .*$", r"^const ZONE_SLUG = .*$", r"^const fmtPct = .*$")]
    z0 = HTML.index("const ZONE_LABEL = {")
    parts.append(HTML[z0 : HTML.index("const zoneShort", z0)])
    e0 = HTML.index("function isErSoon(e) {")
    parts.append(HTML[e0 : HTML.index("/* ---------- Data freshness", e0)])
    parts.append('const nyNowParts = () => ({ iso: "2026-12-14" });')  # "today" for the earnings countdown
    parts.append(HTML[HTML.index("function fmtDollarShort(v) {") : HTML.index("// One A+ rule everywhere")])
    a = HTML.index("const ZONE_DEPTH = ")
    parts.append(HTML[a : HTML.index("/* ==================== TAB 2: STOCKS FILTERING", a)])  # includes the adds helpers, rowWarnChips, saleRowHtml
    parts.append("let UNIVERSE_BY_TK = new Map(), UNIVERSE = [], BOOT = null;")
    g0 = HTML.index("function glanceIsFund(d) {")
    parts.append(HTML[g0 : HTML.index("function renderGlance(d) {", g0)])
    parts.append('const input = JSON.parse(require("fs").readFileSync(0, "utf8"));' + call)
    return "\n".join(parts)


def _run(call, payload=None):
    r = subprocess.run(["node", "-e", _js(call)], input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _fin(fcf_last):
    return [{"year": 2022 + i, "rev": 1000, "ni": 50, "fcf": f, "margin_pct": 15.0} for i, f in enumerate([20, 30, 40, fcf_last])]


def _stock(zone="3X DCA", **meta):
    return {"ticker": "TST", "zone": zone, "scores": {"fundamental": 60},
            "meta": {"sector": "Industrials", "score": 60, "vs_self_val": -20.0, **meta}}


# ---- Burning cash: the JS rule equals dca_engine.fcf_negative_last -----------------------------------------
def test_burning_cash_rule_matches_python():
    from dca_engine import fcf_negative_last
    cases = [(_fin(-5), False), (_fin(5), False), (_fin(None), False), (_fin(-5), True), ([], False)]
    cases = [(r, f, None) for r, f in cases] + [
        (_fin(5), False, {"fcf": -1}), (_fin(-5), False, {"fcf": 1}), (_fin(-5), False, {"fcf": None}),
        ([], False, {"fcf": -1}), (_fin(5), True, {"fcf": -1}),
    ]
    for rows, is_fin, ttm in cases:
        js = _run("console.log(JSON.stringify(fcfNegLast(input)))", {"is_fin": is_fin, "financials_4y": rows, "financials_ttm": ttm})
        assert js == fcf_negative_last(rows, is_fin, ttm), (rows, is_fin, ttm)


def test_burning_cash_chip_on_row_and_stock_page():
    row = _run("console.log(JSON.stringify(rowWarnChips(input, 9)))", {"ticker": "A", "fcf_neg_last": 1})
    assert row == [{"t": "Burning cash", "tip": "after all spending"}]
    assert _run("console.log(JSON.stringify(rowWarnChips(input, 9)))", {"ticker": "A"}) == []
    w = _run("console.log(JSON.stringify(glanceWarnings(input)))", _stock(financials_4y=_fin(-3)))
    assert w == row  # the same words in both places
    assert not any("Burning" in x["t"] for x in _run("console.log(JSON.stringify(glanceWarnings(input)))", _stock(financials_4y=_fin(3))))


# ---- Off 1Y high on every list row --------------------------------------------------------------------------
def test_list_row_shows_off_1y_high_and_a_dash_when_missing():
    base = {"ticker": "A", "dca_zone": "3X DCA", "price": 10, "short_name": "A Inc", "vs_self_val": -20}
    out = _run("console.log(JSON.stringify(saleRowHtml(input, false)))", {**base, "dd52": -32.4})
    assert 'class="c-off"><b>−32%<' in out
    out = _run("console.log(JSON.stringify(saleRowHtml(input, false)))", base)
    assert 'class="c-off"><b>—<' in out


# ---- Quality as a flag only ---------------------------------------------------------------------------------
def test_low_quality_cut_is_the_bottom_fifth():
    cut = _run("console.log(JSON.stringify(lowQualityCut(input)))", list(range(1, 101)))
    assert cut == 21  # scores 1..20 are the bottom fifth
    assert _run("console.log(JSON.stringify(lowQualityCut(input)))", [50] * 10) is None  # too few to judge


def test_low_quality_chip_only_in_the_bottom_fifth_and_no_score_outside_advanced():
    call = ("LOWQ_CUT = lowQualityCut(input.all); const r = n => rowWarnChips({ticker: 'A', score: n}, 9).map(c => c.t);"
            "console.log(JSON.stringify([r(10), r(21), r(90), r(null)]))")
    out = _run(call, {"all": list(range(1, 101))})
    assert out == [["Low quality score"], [], [], []]
    call = ("LOWQ_CUT = 40; UNIVERSE_BY_TK = new Map([['TST', {score: input.q}]]);"
            "console.log(JSON.stringify({w: glanceWarnings(input.d), h: glanceHtml(input.d, '3X DCA')}))")
    low = _run(call, {"q": 20, "d": _stock()})
    assert any(x["t"] == "Low quality score" for x in low["w"])
    for q in (60, 95):
        ok = _run(call, {"q": q, "d": _stock()})
        assert not any("Low quality" in x["t"] for x in ok["w"])
        assert "/99" not in ok["h"] and "Quality" not in ok["h"]
    assert "/99" not in low["h"]


# ---- Trim note ---------------------------------------------------------------------------------------------
def test_trim_note_only_for_far_above_usual():
    note = "think about trimming part into an index fund"
    for z in ("4X DCA", "3X DCA", "2X DCA", "1X DCA", "Light Trim"):
        assert note not in _run("console.log(JSON.stringify(glanceHtml(input, input.zone)))", _stock(z))
    assert note in _run("console.log(JSON.stringify(glanceHtml(input, input.zone)))", _stock("Strong Trim"))


# ---- Strong setup tag and volatility label ------------------------------------------------------------------
def test_strong_setup_tag_and_volatility_word():
    call = "UNIVERSE_BY_TK = new Map([['TST', input.u]]); console.log(JSON.stringify(glanceHtml(input.d, '4X DCA')))"
    on = _run(call, {"u": {"strong_setup": 1, "vol_lbl": "v"}, "d": _stock("4X DCA")})
    assert 'class="setup-tag"' in on and "Strong setup" in on and "Volatile" in on
    assert "Deep discount, well under its earlier low, with scores rising." in on
    assert "How much this stock usually moves." in on
    off = _run(call, {"u": {"vol_lbl": "s"}, "d": _stock("4X DCA")})
    assert "Strong setup" not in off and "Steady" in off
    assert "verdict-vol" not in _run(call, {"u": {"vol_lbl": "n"}, "d": _stock("4X DCA")})
    none = _run(call, {"u": {}, "d": _stock("4X DCA")})
    assert "verdict-vol" not in none and "Strong setup" not in none
    row = _run("console.log(JSON.stringify(saleRowHtml(input, false)))", {"ticker": "A", "dca_zone": "4X DCA", "strong_setup": 1})
    assert "Strong setup" in row


def test_quality_tile_is_gone_so_no_quality_number_is_printed():
    html = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html"), encoding="utf-8").read()
    assert "svFund" not in html and "lblShowFund" not in html
