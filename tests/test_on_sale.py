"""'On sale' list in web_ui.html: sort order, exclusions and warning chips, run in Node on fixture rows."""

import json
import os
import re
import shutil
import subprocess

import pytest

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js(call: str) -> str:
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(pat, html, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$")]
    e0 = html.index("function isErSoon(e) {")
    parts.append(html[e0 : html.index("\n}\n", e0) + 3])
    a = html.index("const ZONE_DEPTH = ")
    parts.append(html[a : html.index("/* ==================== TAB 2: STOCKS FILTERING", a)])
    parts.append('const input = JSON.parse(require("fs").readFileSync(0, "utf8"));' + call)
    return "\n".join(parts)


def _run(call: str, payload):
    r = subprocess.run(["node", "-e", _js(call)], input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def row(t, zone="3X DCA", vs=-20.0, dd=-30.0, **kw):
    d = {"ticker": t, "dca_zone": zone, "vs_self_val": vs, "dd52": dd, "qualified_setup": True, "sector": "Technology"}
    d.update(kw)
    return d


def test_sorted_by_zone_then_off_one_year_high_not_earnings_or_conviction():
    # 18 Dec (Fraidoon OK): inside a zone the deepest drop from the 1-year high comes first.
    rows = [
        row("C3", zone="3X DCA", vs=-50, dd=-20, conviction=99),
        row("B4", zone="4X DCA", vs=-10, dd=-35, conviction=10),
        row("A4", zone="4X DCA", vs=-30, dd=-40, conviction=10),
        row("D4", zone="4X DCA", vs=-5, dd=-60, conviction=10),   # barely below its own usual, but the deepest drop
        row("E3", zone="3X DCA", vs=None, dd=-45),                # missing vs_self_val no longer matters
        row("F3", zone="3X DCA", vs=-1, dd=-45),                  # tie on drop: ticker order
    ]
    out = _run("console.log(JSON.stringify(onSaleRows(input, 10).map(r => r.ticker)))", rows)
    assert out == ["D4", "A4", "B4", "E3", "F3", "C3"]


def test_excludes_traps_crypto_and_unqualified_and_caps_at_n():
    rows = [row("OK1"), row("TRAP", value_trap=True), row("CYC", cyclical_trap=True), row("BTC", sector="Crypto"),
            row("NOQ", qualified_setup=False)] + [row(f"X{i}", vs=-i) for i in range(1, 12)]
    out = _run("console.log(JSON.stringify(onSaleRows(input, 10).map(r => r.ticker)))", rows)
    assert len(out) == 10
    assert not {"TRAP", "CYC", "BTC", "NOQ"} & set(out)


def test_warning_chips_are_plain_words_capped_at_two_and_ordered_by_seriousness():
    s = row("RSI", dilution_warning=True, share_cagr_3y=15, loss_years_4y=2, eps_rev_down_30d=4, eps_rev_up_30d=1,
            earnings={"date": "2026-12-16", "days": 2, "soon": True})
    out = _run("console.log(JSON.stringify([rowWarnChips(input).map(c => c.t), rowWarnChips(input, 9).map(c => c.t)]))", s)
    assert out[0] == ["Shares diluting", "Lost money 2 of 4 yrs"]
    assert out[1] == ["Shares diluting", "Lost money 2 of 4 yrs", "Estimates cut", "Earnings soon"]


def test_clean_row_has_no_chips_and_equal_estimate_moves_do_not_warn():
    s = row("INTU", eps_rev_down_30d=2, eps_rev_up_30d=2, loss_years_4y=0)
    assert _run("console.log(JSON.stringify(rowWarnChips(input)))", s) == []
    assert "—" in _run("console.log(JSON.stringify(warnChipsHtml(input)))", s)


def test_vs_own_wording():
    out = _run("console.log(JSON.stringify([-41, 20, 0.2, null].map(vsOwnHtml)))", {})
    assert "41% below" in out[0] and "c-good" in out[0]
    assert "20% above" in out[1] and "c-bad" in out[1]
    assert "in line" in out[2]
    assert "—" in out[3]


def test_row_chip_fires_on_the_12_month_share_change_alone():
    s = row("RKLB", sh_yoy=25.4, share_cagr_3y=1)
    out = _run("console.log(JSON.stringify(rowWarnChips(input)))", s)
    assert [c["t"] for c in out] == ["Shares diluting"]
    assert out[0]["tip"] == "Share count up 25% in the last 12 months"
    # 3-year number alone still works, with the old wording
    out = _run("console.log(JSON.stringify(rowWarnChips(input)))", row("OLD", share_cagr_3y=9))
    assert out[0]["tip"] == "Share count up 9% a year"
