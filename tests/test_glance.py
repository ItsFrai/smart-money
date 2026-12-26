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
    parts = [re.search(pat, html, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPrice = .*$", r"^const fmtDay = .*$", r"^const fmtMonthYear = .*$")]
    e0 = html.index("function isErSoon(e) {")
    parts.append(html[e0 : html.index("/* ---------- Data freshness", e0)])
    parts.append('const nyNowParts = () => ({ iso: "2026-12-14" });')  # "today" for the earnings countdown
    for pat in (r"^const ZONE_KEYS = .*$", r"^const ZONE_SLUG = .*$"):
        parts.append(re.search(pat, html, re.M).group(0))
    z0 = html.index("const ZONE_LABEL = {")
    parts.append(html[z0 : html.index("const zoneShort", z0)])
    parts.append(html[html.index("const fmtPct = ") :].split("\n", 1)[0])
    parts.append(html[html.index("function fmtDollarShort(v) {") : html.index("// One A+ rule everywhere")])
    l0 = html.index("function ladderHtml(")
    parts.append(html[l0 : html.index("function saleRowHtml", l0)])
    h0 = html.index("// Quality is shown as a warning flag only")
    parts.append(html[h0 : html.index("// List-row caption.", h0)])
    parts.append("const UNIVERSE_BY_TK = new Map(), UNIVERSE = [], BOOT = null;")
    parts.append("const ZONE_LINE = {};")
    g0 = html.index("function glanceIsFund(d) {")
    parts.append(html[g0 : html.index("function renderGlance(d) {", g0)])
    parts.append(
        'const input = JSON.parse(require("fs").readFileSync(0, "utf8"));'
        "console.log(JSON.stringify({ warnings: glanceWarnings(input).map(w => (w.t + ' ' + w.tip).trim()), html: glanceHtml(input, input.zone || '') }));"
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
    assert out["warnings"] == ["Shares diluting up 15% a year", "Lost money 2 of 4 yrs"]
    assert "Strong" not in out["html"]
    assert "Well below its usual range." not in out["html"] and "own usual" not in out["html"]  # verdict sentence removed 17 Dec; The price card carries the number
    assert "41% cheaper" not in out["html"]  # the verdict already says it; The price card no longer repeats it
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
    assert "Profitable years" in out["html"] and "4 of 4" in out["html"]
    assert "More cash than debt" in out["html"]


def test_each_warning_source_fires():
    d = {"ticker": "X", "scores": {}, "meta": {
        "value_trap": True, "val_reason": "Shrinking forward EPS (-30% vs trailing)", "cyclical_trap": True, "cyc_reason": "Extended price (+130% vs 3Y med) with expanded multiple",
        "financials_4y": _fin([1, 1, 1, 1], margin=3.2), "eps_rev_up_30d": 1, "eps_rev_down_30d": 4,
        "earnings": {"date": "2026-12-16", "days": 2, "soon": True}}}
    w = _run(d)["warnings"]
    assert w[0] == "Profits shrinking in analyst forecasts"
    assert w[1] == "Price stretched far above its 3-year norm"
    assert "Thin margin 3.2% of sales" in w
    assert "Estimates cut 4 down, 1 up in 30 days" in w
    assert "Earnings soon in 2 days, big moves are common" in w


def test_equal_estimate_moves_and_far_earnings_do_not_warn():
    d = {"ticker": "X", "scores": {}, "meta": {"financials_4y": _fin([1, 1, 1, 1]), "eps_rev_up_30d": 3,
                                                 "eps_rev_down_30d": 3, "earnings": {"date": "2027-02-01", "days": 40}}}
    assert _run(d)["warnings"] == []


def test_etf_shows_no_business_score():
    d = {"ticker": "SPY", "zone": "1X DCA", "scores": {"mode": "technical_only"}, "meta": {"sector": "Index ETF"}}
    out = _run(d)
    assert out["warnings"] == []
    assert "It holds many companies, so there are no company warnings or valuation here." in out["html"]
    assert "No warning signs" not in out["html"]


def test_card_wording_follows_the_kind_of_fund():
    def html(sector):
        return _run({"ticker": "X", "zone": "1X DCA", "scores": {"mode": "technical_only"}, "meta": {"sector": sector}})["html"]

    btc = html("Crypto")
    assert "About this coin" in btc and "Cryptocurrency: no business score" in btc and "It holds many" not in btc
    xlk = html("Sector ETF")
    spy = html("Index ETF")
    for fund in (xlk, spy):
        assert "About this fund" in fund and "It holds many companies, so there are no company warnings or valuation here." in fund


# ---- peer averages are gone from the stock page ----
def _price_val_js(d):
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(pat, html, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPrice = .*$", r"^const fmtDay = .*$", r"^const fmtMonthYear = .*$")]
    for name in ("offHighText", "yearRange", "worstDay", "offHighOf", "whereBars", "whereHtml", "priceCardHtml", "vsOwnWord", "cheapForSales", "vsOwnPlain", "valTableHtml"):
        i = html.index(f"function {name}(")
        parts.append(html[i : html.index("\n}\n", i) + 3])
    parts.append(
        'const d = JSON.parse(require("fs").readFileSync(0, "utf8")), UNIVERSE_BY_TK = new Map(), UNIVERSE = [], BOOT = null;'
        "console.log(JSON.stringify({ price: priceCardHtml(d, true), val: valTableHtml(d.meta, d.meta.val_bands) }));"
    )
    r = subprocess.run(["node", "-e", "\n".join(parts)], input=json.dumps(d), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_no_peer_text_in_price_card_or_valuation_table():
    bands = [
        {"name": "Annual P/E", "basis": "4Y history", "unit": "x", "val": 30, "low": 20, "high": 40, "med": 28, "peer": 25, "cheap": False},
        {"name": "Forward P/E", "basis": "vs 12 peers", "unit": "x", "val": 22, "peer": 24},
        {"name": "PEG ratio", "basis": "vs 12 peers", "unit": "x", "val": 1.5, "peer": 1.7},
        {"name": "Price/Book", "basis": "vs 12 peers", "unit": "x", "val": 5, "peer": 6},
        {"name": "EV/EBITDA", "basis": "vs 12 peers", "unit": "x", "val": 15, "peer": 16},
        {"name": "Price/Sales", "basis": "4Y history", "unit": "x", "val": 6, "low": 4, "high": 9, "med": 6.5},
    ]
    d = {"ticker": "X", "meta": {"vs_peers_pe": -20, "vs_self_val": -10, "trail_pe": 31, "val_bands": bands}, "current": {}}
    out = _price_val_js(d)
    blob = (out["price"] + out["val"]).lower()
    assert "similar companies" not in blob and "peer" not in blob
    for gone in ("PEG", "Price/Book", "EV/EBITDA"):
        assert gone not in out["val"]
    assert ">P/E</th>" in out["val"] and "Trailing P/E" not in out["val"] and "Forward P/E" in out["val"] and "Price/Sales" in out["val"]
    assert out["val"].count("<th scope=\"col\">") == 3
    # Like with like (18 Dec): "Now" is the band's own P/E (30), never Yahoo's trail_pe (31).
    assert '<td class="now">30×</td>' in out["val"] and "31×" not in out["val"]
    assert "Versus its own 4-year usual" not in out["price"]


# ---- fresh share-count numbers ----
def test_warning_uses_the_12_month_number_when_present_and_falls_back():
    base = {"ticker": "X", "zone": "3X DCA", "scores": {"fundamental": 70}}
    fresh = _run({**base, "meta": {"sector": "Industrials", "dilution_warning": True, "share_cagr_3y": 7.0, "sh_yoy": 25.4}})
    assert fresh["warnings"] == ["Shares diluting up 25% in 12 months"]
    old = _run({**base, "meta": {"sector": "Industrials", "dilution_warning": True, "share_cagr_3y": 7.0, "sh_yoy": 1.0}})
    assert old["warnings"] == ["Shares diluting up 7% a year"]
    none = _run({**base, "meta": {"sector": "Industrials", "share_cagr_3y": 1.0, "sh_yoy": 1.0}})
    assert none["warnings"] == []


def _biz_html(meta):
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(pat, html, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPrice = .*$", r"^const fmtDay = .*$", r"^const fmtMonthYear = .*$")]
    parts.append(html[html.index("const fmtPct = ") :].split("\n", 1)[0])
    parts.append(html[html.index("function fmtDollarShort(v) {") : html.index("// One A+ rule everywhere")])
    for name in ("shareCountInfo", "glanceFin", "finBarShares", "finMetricHtml", "bizCardHtml"):
        i = html.index(f"function {name}(")
        parts.append(html[i : html.index("\n}\n", i) + 3])
    parts.append(re.search(r"^const BS_PLAIN = .*$", html, re.M).group(0))
    parts.append('const d = JSON.parse(require("fs").readFileSync(0, "utf8")); console.log(JSON.stringify(bizCardHtml(d)));')
    r = subprocess.run(["node", "-e", "\n".join(parts)], input=json.dumps({"meta": meta}), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_business_card_shows_a_share_count_row_with_all_four_numbers_in_the_tooltip():
    meta = {"financials_4y": _fin([5, 6, 7, 8]), "share_cagr_3y": 7.4, "sh_qoq": 6.4, "sh_yoy": 25.4, "sh_fytd": 15.4,
            "sh_fytd_q": 3, "sh_last_fy": 16.8, "sh_last_fy_label": "FY2025", "sh_asof": "2026-09-30"}
    html = _biz_html(meta)
    assert "Shares, last 12 months" in html and "+25.4%" in html
    assert "Shares, last fiscal year" in html and "+16.8%" in html
    for bit in ("Last quarter +6.4%", "Last 12 months +25%", "This fiscal year so far (3 quarters) +15%", "(FY2025) +17%", "Past 3 years +7.4% a year", "Sep 30, 2026"):
        assert bit in html, bit


def test_business_card_falls_back_to_the_three_year_rate_without_fresh_data():
    html = _biz_html({"financials_4y": _fin([5, 6, 7, 8]), "share_cagr_3y": -2.0})
    assert "−2.0% a year (3 years)" in html


# ---- Plain trap reasons (B2.1) ---------------------------------------------------------------------------------
RAW = ("Negative FCF (-0.7% vs Information Technology med 3.5%); Wide Trailing/Fwd P/E gap (367.4x vs 7.4x with thin margin/slow growth); "
       "High leverage (5.1x vs Utilities med 3.2x); Shrinking forward EPS (-40% vs trailing)")
JARGON = ("x vs", " med ", "FCF", "Fwd", "EPS", "Trailing", "YoY", "FY+1", "%)")


def test_trap_reasons_are_plain_words_and_drop_burning_cash_duplicate():
    base = {"ticker": "ICHR", "scores": {"fundamental": 40},
            "meta": {"sector": "Technology", "value_trap": True, "val_reason": RAW, "financials_4y": _fin([5, 6, 7, 8])}}
    plain = "; ".join(_run(base)["warnings"])
    for bad in JARGON:
        assert bad not in plain, plain
    assert plain == "Big rebound assumed in profit forecasts; High debt for its industry; Profits shrinking in analyst forecasts"
    assert "Burning cash" not in plain  # the model's cash reason is never shown
    base["meta"]["financials_4y"] = [{"year": 2023, "rev": 1000, "ni": 5, "fcf": -20, "margin_pct": 15.0}]
    out = _run(base)["warnings"]
    assert sum(w.startswith("Burning cash") for w in out) == 1
    assert _run({**base, "meta": {**base["meta"], "financials_4y": _fin([5, 6, 7, 8])}})["html"].count("x vs") == 0


def test_unknown_trap_text_never_leaks():
    d = {"ticker": "X", "scores": {"fundamental": 50},
         "meta": {"sector": "Technology", "cyclical_trap": True, "cyc_reason": "Brand new model text (12.3x vs 4.5x)",
                  "financials_4y": _fin([5, 6, 7, 8])}}
    w = _run(d)["warnings"][0]
    assert "12.3x" not in w and w.startswith("Cyclical peak")


def test_every_python_trap_prefix_has_a_plain_sentence():
    src = open(os.path.join(os.path.dirname(UI), "smart_money_sniper.py"), encoding="utf-8").read()
    html = open(UI, encoding="utf-8").read()
    prefixes = set(re.findall(r'(?:val|cyc)_reasons\.append\(f"([A-Za-z/+ \-&]+?) \(', src))
    assert prefixes
    for p in prefixes:
        assert f"['{p}'," in html, p


def test_business_card_last_12_months_bar():
    base = {"financials_4y": _fin([5, 6, 7, 8]), "share_cagr_3y": -2.0}
    ttm = {"end": "2026-09-30", "rev": 2000, "ni": 300, "fcf": 100}
    html = _biz_html({**base, "financials_ttm": ttm})
    assert html.count(">Last 12 mo<") == 3 and html.count("run to Sep 2026") == 1
    assert '<div title="Last 12 months."><dt>Profit margin</dt><dd>15.0%</dd>' in html and "is-five" in html
    html = _biz_html({**base, "financials_ttm": {**ttm, "ni": None}})
    assert html.count(">Last 12 mo<") == 2 and 'title="Last 12 months."' not in html
    assert "Last 12" not in _biz_html(base)
    html = _biz_html({**base, "financials_ttm": ttm, "is_fin": True})
    assert html.count(">Last 12 mo<") == 2 and "Free cash flow" not in html
    assert "is-five" not in _biz_html({"financials_4y": _fin([5, 6, 7]), "financials_ttm": ttm})


def test_losing_money_now_and_the_yearly_losses_are_one_line():
    meta = {"sector": "Technology", "financials_4y": _fin([-1, 6, 7, 8]), "financials_ttm": {"ni": -5}}
    w = _run({"ticker": "X", "scores": {}, "meta": meta})["warnings"]
    assert w == ["Losing money now and 1 of the last 4 years"]
