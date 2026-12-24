"""The stock list tells the truth (22 Dec): no hidden stocks, same warnings as the stock page, whole-zone counts."""

import json
import os
import re
import shutil
import subprocess

import pytest

from build_static_site import row_warning_fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "web_ui.html"), encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _fin(ni=(5, 6, 7, 8), fcf=10, margin=15.0):
    return [{"year": 2022 + i, "rev": 100, "ni": n, "fcf": fcf, "margin_pct": margin} for i, n in enumerate(ni)]


def _node(expr, payload):
    def block(start, end):
        a = HTML.index(start)
        return HTML[a : HTML.index(end, a)]

    js = []
    for p in (r"^const escHtml = .*$", r"^const isNum = .*$"):
        line = re.search(p, HTML, re.M).group(0)
        if line not in HTML[HTML.index("const ZONE_KEYS = ") : HTML.index("const fmtPct = ")]:
            js.append(line)
    js.append("const UNIVERSE_BY_TK = new Map(), UNIVERSE = [], BOOT = null;")
    js.append(block("function isErSoon(e) {", "/* ---------- Data freshness"))
    js.append('const nyNowParts = () => ({ iso: "2026-12-14" });')
    js.append(block("const ZONE_KEYS = ", "const fmtPct = "))
    js.append(HTML[HTML.index("const fmtPct = ") :].split("\n", 1)[0])
    js.append(block("function fmtDollarShort(v) {", "// One A+ rule everywhere"))
    js.append(block("function shareCountInfo(m) {", "function glanceFin"))
    js.append(re.search(r"^const ZONE_LEGEND = .*$", HTML, re.M).group(0))
    js.append("const fmtPrice = v => `$${v}`;")
    js.append(block("const ZONE_DEPTH = ", "/* ==================== TAB 2: STOCKS FILTERING"))
    js.append(block("function glanceIsFund(d) {", "const BS_PLAIN"))
    js.append(block("function finBarShares(vals) {", "function priceCardHtml"))
    js.append(block("function marketSummaryHtml(p) {", "// The largest companies in Discount"))
    js.append(f'const input = JSON.parse(require("fs").readFileSync(0, "utf8")); console.log(JSON.stringify({expr}));')
    r = subprocess.run(["node", "-e", "\n".join(js)], input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_row_warning_fields_thresholds():
    f = lambda **m: row_warning_fields({"financials_4y": _fin(), **m})
    assert f() == {}
    assert f(financials_4y=_fin((-1, 5, -2, 3)))["loss_years_4y"] == 2
    assert f(financials_4y=_fin((-1, 5, 6))) == {"loss_years_4y": 1, "loss_years_n": 3}
    assert f(financials_4y=_fin(fcf=-1))["fcf_neg_last"] == 1
    assert f(financials_4y=_fin(margin=4.9))["thin_margin"] == 4.9
    assert f(financials_4y=_fin(margin=0.0))["thin_margin"] == 0.0
    assert "thin_margin" not in f(financials_4y=_fin(margin=5.0))
    assert "thin_margin" not in f(financials_4y=_fin(margin=-2.0))  # a loss, not a thin margin
    assert f(financials_4y=_fin(fcf=-1, margin=1.0), is_fin=True) == {}
    assert f(financials_ttm={"ni": -1})["lose_now"] == 1
    assert f(financials_ttm={"ni": -1}, is_fin=True) == {"lose_now": 1}
    for ttm in ({"ni": 0}, {"ni": None}, {}):
        assert "lose_now" not in f(financials_ttm=ttm)
    assert f(eps_rev_down_30d=3, eps_rev_up_30d=1) == {"eps_rev_down_30d": 3, "eps_rev_up_30d": 1}
    assert f(eps_rev_down_30d=2, eps_rev_up_30d=2) == {}
    assert f(sh_yoy=3.1) == {"sh_yoy": 3.1} and f(sh_yoy=3) == {}
    assert f(val_reason="", cyc_reason="Extended price (x)") == {"cyc_reason": "Extended price (x)"}
    warn = "Failed quality check: Shrinking revenue (-2.0% YoY)"
    assert row_warning_fields({}, warn) == {"trap_warn": "Shrinking revenue (-2.0% YoY)"}
    assert row_warning_fields({"value_trap": True}, "Fundamental warning: x") == {}


CASES = {
    "clean": ({}, ""),
    "losses": ({"financials_4y": _fin((-1, 5, 6, 7))}, ""),
    "losses_3_years": ({"financials_4y": _fin((-1, 5, 6))}, ""),
    "cash": ({"financials_4y": _fin(fcf=-5)}, ""),
    "losing_now": ({"financials_ttm": {"ni": -5}}, ""),
    "cash_now": ({"financials_ttm": {"fcf": -5}}, ""),
    "cash_fixed": ({"value_trap": True, "val_reason": "Negative FCF (x)", "financials_4y": _fin(fcf=-5), "financials_ttm": {"fcf": 5}}, ""),
    "cash_fixed_outside_screener": ({"financials_4y": _fin(fcf=-5), "financials_ttm": {"fcf": 5}}, "Failed quality check: Negative FCF (-1%)"),
    "thin": ({"financials_4y": _fin(margin=2.0)}, ""),
    "cuts": ({"eps_rev_down_30d": 15, "eps_rev_up_30d": 1}, ""),
    "diluting": ({"sh_yoy": 9.0}, ""),
    "value_trap": ({"value_trap": True, "val_reason": "Sharp revenue deceleration (x)"}, ""),
    "cash_only_trap": ({"value_trap": True, "val_reason": "Negative FCF (x)", "financials_4y": _fin(fcf=-5)}, ""),
    "cyclical": ({"cyclical_trap": True, "cyc_reason": "Extended price (x)"}, ""),
    "outside_screener": ({}, "Failed quality check: Falling forward EPS (-20%); Thin operating margin (3.0%)"),
    "bank": ({"is_fin": True, "sector": "Financials", "financials_4y": _fin(fcf=-5, margin=1.0)}, ""),
}


@needs_node
@pytest.mark.parametrize("name", CASES)
def test_list_and_stock_page_agree_on_whether_there_is_a_warning(name):
    extra, trap_warn = CASES[name]
    meta = {"sector": "Technology", "financials_4y": _fin(), **extra}
    row = {"ticker": "X", "value_trap": meta.get("value_trap", False), "cyclical_trap": meta.get("cyclical_trap", False),
           **row_warning_fields(meta, trap_warn)}
    out = _node("[rowWarnChips(input.row, 99), glanceWarnings({ticker: 'X', scores: {}, meta: input.meta, trap_warn: input.tw})]",
                {"row": row, "meta": meta, "tw": trap_warn})
    assert out[0] == out[1]  # word for word, in the same order
    assert bool(out[0]) == (name not in ("clean", "bank", "cash_fixed", "cash_fixed_outside_screener")), out


@needs_node
def test_chip_names_the_problem():
    chips = lambda s: [c["t"] for c in _node("rowWarnChips(input, 99)", s)]
    assert chips({"value_trap": True, "val_reason": "Sharp revenue deceleration (x); High leverage (y)"}) == ["Sales slowing", "High debt"]
    assert chips({"value_trap": True, "val_reason": "Brand new text (1x)"}) == ["Weak-business flag"]
    assert chips({"value_trap": True}) == ["Weak-business flag"]
    assert chips({"value_trap": True, "val_reason": "Negative FCF (x)", "fcf_neg_last": 1}) == ["Burning cash"]
    assert chips({"value_trap": True, "val_reason": "Negative FCF (x); High leverage (y)"}) == ["High debt"]
    assert chips({"trap_warn": "Negative FCF (x); High leverage (y)"}) == ["High debt"]
    assert chips({"lose_now": 1, "loss_years_4y": 2}) == ["Losing money now"]
    assert chips({"cyclical_trap": True}) == ["Cyclical peak"]
    assert chips({"fcf_neg_last": 1, "thin_margin": 2.0}) == ["Burning cash", "Thin margin"]
    rules = _node("TRAP_PLAIN", None)
    assert all(len(r) == 3 and r[2] for r in rules)


@needs_node
def test_zone_bar_counts_whole_zones_and_keeps_the_picked_one():
    rows = [{"ticker": f"T{i}", "dca_zone": "4X DCA"} for i in range(45)] + [{"ticker": "F", "dca_zone": "1X DCA"}]
    html = _node("zoneBarHtml(input, '3X DCA')", rows)
    assert re.findall(r'data-z="([^"]+)" aria-pressed="(\w+)"[^>]*><b>(\d+)<', html) == [
        ("4X DCA", "false", "45"), ("3X DCA", "true", "0"), ("1X DCA", "false", "1")]  # the empty pick stays, so it can be undone
    assert "zoneBarHtml(UNIVERSE.filter(inList), activeZone)" in HTML  # the whole list, not the page


def test_deep_discount_filter_no_longer_hides_warned_stocks():
    assert "showTraps" not in HTML and "lastTrapCount" not in HTML and "ignoreTrap" not in HTML
    body = HTML[HTML.index("const inList") : HTML.index("filteredStocks = UNIVERSE.filter(matchesCore)")]
    assert "value_trap" not in body and "cyclical_trap" not in body


@needs_node
def test_phone_market_line_handles_missing_data():
    p = {"temperature": {"status": "Bearish"}, "sentiment": {"now": {"score": 43.2, "label": "Fear"}},
         "index_zones": {"SPY": {"dd52": -6.3}}}
    text = lambda x: re.sub(r"<[^>]+>", " ", _node("marketSummaryHtml(input)", x))
    assert "Bearish" in text(p) and "S&amp;P 500 is 6% off its high" in text(p)
    assert "S&amp;P 500 is at its high" in text({"index_zones": {"SPY": {"dd52": -0.2}}})
    assert "S&amp;P" not in text(None) and "Today" in text(None)
    assert 'aria-controls="marketStrip"' in HTML and 'aria-expanded="false"' in HTML


@needs_node
def test_financials_have_no_free_cash_flow_chart():
    html = lambda fin: _node("bizCardHtml({meta: input})", {"is_fin": fin, "financials_4y": _fin()})
    assert "Free cash flow" not in html(True) and "is-two" in html(True)
    assert "Free cash flow" in html(False) and "is-two" not in html(False)


def test_legal_pages_drop_the_removed_calculator():
    for name in ("terms.html", "privacy.html"):
        text = open(os.path.join(ROOT, "legal", name), encoding="utf-8").read()
        assert not any(w in text for w in ("Calculator", "sm_acct_size", "sm_risk_pct")), name
