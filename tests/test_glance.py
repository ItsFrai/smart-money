"""'At a glance' card on the stock page: the pure builders in web_ui.html, run in Node on fixture data."""

import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js() -> str:
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(pat, html, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$")]
    e0 = html.index("function isErSoon(e) {")
    parts.append(html[e0 : html.index("\n}\n", e0) + 3])
    for pat in (r"^const ZONE_KEYS = .*$", r"^const ZONE_SLUG = .*$"):
        parts.append(re.search(pat, html, re.M).group(0))
    z0 = html.index("const ZONE_LABEL = {")
    parts.append(html[z0 : html.index("const zoneShort", z0)])
    parts.append(html[html.index("const fmtPct = ") :].split("\n", 1)[0])
    parts.append(html[html.index("function fmtDollarShort(v) {") : html.index("function fmtVolShort")])
    l0 = html.index("function ladderHtml(")
    parts.append(html[l0 : html.index("function saleRowHtml", l0)])
    g0 = html.index("function glanceIsFund(d) {")
    parts.append(html[g0 : html.index("function renderGlance(d) {", g0)])
    parts.append(
        'const input = JSON.parse(require("fs").readFileSync(0, "utf8"));'
        "console.log(JSON.stringify({ warnings: glanceWarnings(input), html: glanceHtml(input, input.zone || '') }));"
    )
    return "\n".join(parts)


def _run(d: dict) -> dict:
    r = subprocess.run(["node", "-e", _js()], input=json.dumps(d), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _fin(ni, margin=15.0):
    return [{"year": 2020 + i, "rev": 1000, "ni": n, "fcf": 10, "margin_pct": margin} for i, n in enumerate(ni)]


def test_losses_and_dilution_give_two_warnings_even_with_a_strong_grade():
    # An RSI-like name: scores fine but loses money and issues shares.
    d = {
        "ticker": "RSI", "zone": "3X DCA",
        "scores": {"fundamental": 82},
        "meta": {"sector": "Communication Services", "quality_grade": "Strong", "score": 82, "dilution_warning": True,
                 "share_cagr_3y": 15.2, "financials_4y": _fin([-5, -3, 4, 6]), "vs_self_val": -41.0},
    }
    out = _run(d)
    assert out["warnings"] == ["Shares up 15% a year (your slice shrinks)", "Lost money 2 of the last 4 years"]
    assert "Strong" not in out["html"]
    assert "Priced 41% below its own usual over the last 4 years." in out["html"]
    assert "41% cheaper" in out["html"]
    assert "Quality score" not in out["html"]  # scores live in Advanced, never on the main cards
    assert out["html"].count("<li>") == 2 and "is-warn" in out["html"]
    assert out["html"].count('class="lc lz-') == 6 and out["html"].count(" on\"") == 1 and "Discount" in out["html"]


def test_clean_stock_says_no_warning_signs_found():
    d = {"ticker": "INTU", "scores": {"fundamental": 90},
         "meta": {"sector": "Technology", "financials_4y": _fin([5, 6, 7, 8]), "share_cagr_3y": -1.0,
                  "eps_rev_up_30d": 5, "eps_rev_down_30d": 1, "balance_sheet": {"status": "Net Cash"}}}
    out = _run(d)
    assert out["warnings"] == []
    assert "No warning signs found" in out["html"]
    assert "is-warn" not in out["html"]  # only a card with warnings is tinted
    assert "4 of the last 4 years" in out["html"]
    assert "More cash than debt" in out["html"]


def test_each_warning_source_fires():
    d = {"ticker": "X", "scores": {}, "meta": {
        "value_trap": True, "val_reason": "shrinking forward EPS", "cyclical_trap": True, "cyc_reason": "peak margins",
        "financials_4y": _fin([1, 1, 1, 1], margin=3.2), "eps_rev_up_30d": 1, "eps_rev_down_30d": 4,
        "earnings": {"date": "2026-12-16", "days": 2, "soon": True}}}
    w = _run(d)["warnings"]
    assert w[0].startswith("Business warning: shrinking forward EPS")
    assert w[1].startswith("Cyclical peak: peak margins")
    assert any(x.startswith("Thin margin: 3.2%") for x in w)
    assert any("cutting estimates (4 down, 1 up" in x for x in w)
    assert any(x == "Earnings in 2 days: big moves are common" for x in w)


def test_equal_estimate_moves_and_far_earnings_do_not_warn():
    d = {"ticker": "X", "scores": {}, "meta": {"financials_4y": _fin([1, 1, 1, 1]), "eps_rev_up_30d": 3,
                                                 "eps_rev_down_30d": 3, "earnings": {"date": "2027-02-01", "days": 40}}}
    assert _run(d)["warnings"] == []


def test_etf_shows_no_business_score():
    d = {"ticker": "SPY", "zone": "1X DCA", "scores": {"mode": "technical_only"}, "meta": {"sector": "Index ETF"}}
    out = _run(d)
    assert out["warnings"] == []
    assert "Index fund: no business score" in out["html"]
    assert "No warning signs" not in out["html"]
