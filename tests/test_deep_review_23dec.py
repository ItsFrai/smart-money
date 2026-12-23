"""Third review, 23 Dec: honest earnings warning, fear gauge, size filter, share pages, S&P 500 list, full names."""

import json
import os
import re
import shutil
import subprocess
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import build_static_site as bss  # noqa: E402
import expand_universe as eu  # noqa: E402
import share_pages  # noqa: E402
import site_freshness  # noqa: E402

HTML = open(os.path.join(ROOT, "web_ui.html"), encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _fn(name):
    i = HTML.index(f"function {name}(")
    line_end = HTML.index("\n", i)
    return HTML[i:line_end] if HTML[i:line_end].endswith("}") else HTML[i : HTML.index("\n}\n", i) + 2]


def _js(expr, *names):
    js = "const isNum = " + re.search(r"^const isNum = (.*)$", HTML, re.M).group(1) + "\n" + "\n".join(map(_fn, names))
    r = subprocess.run(["node", "-e", f"{js}\nconsole.log(JSON.stringify({expr}));"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ---- the page ----
def test_not_cheap_warning_gives_the_number_not_a_cause():
    assert "profits fell faster" not in HTML  # false for 67 of 94 stocks on 22 Dec: their 12-month profit had risen
    assert "its 4-year usual, on the last fiscal year" in _fn("rowWarnChips")


@needs_node
def test_fear_box_uses_the_labels_own_cut_offs():
    # macro_pulse: <25 Extreme Fear, <45 Fear, <=55 Neutral, <=75 Greed, else Extreme Greed
    assert _js("[0, 24, 25, 43, 44, 45, 55, 56, 75, 76, 100].map(fearBox)", "fearBox") == [0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4]


@needs_node
def test_earnings_days_count_from_today_not_from_the_build():
    e = '{date: "2027-01-04", days: 5}'
    assert _js(f'["2026-12-28", "2027-01-04", "2027-01-05"].map(t => erDays({e}, t))', "erDays") == [7, 0, -1]
    assert _js("[erDays(null, '2026-12-28'), erDays({}, '2026-12-28')]", "erDays") == [None, None]  # NaN: never "soon"


@needs_node
def test_company_size_lines_and_worst_day():
    assert _js("[10, 9.99, 2, 1.99, null].map(sizeOf)", "sizeOf") == ["L", "M", "M", "S", ""]
    out = _js("worstDay([{d:'a',c:100},{d:'b',c:29},{d:'c',c:30},{d:'e',c:null},{d:'f',c:28}])", "worstDay")
    assert out["d"] == "b" and round(out["v"]) == -71
    assert _js("[worstDay([]), worstDay(null)]", "worstDay") == [None, None]


@needs_node
def test_share_link_points_at_the_small_page():
    assert _js("shareUrl('BRK-B', 'https://itsfrai.github.io/smart-money/#t=BRK-B')", "shareUrl") == "https://itsfrai.github.io/smart-money/s/BRK-B/"


def test_new_visitors_start_with_an_empty_watchlist():
    assert "watchlistTickers = Array.isArray(saved) ? saved : [];" in HTML


# ---- the build ----
def test_rows_keep_an_earnings_date_a_long_weekend_ahead():
    keep = lambda days: "earnings" in bss._lean_dir_item({"ticker": "A", "earnings": {"date": "2027-01-04", "days": days, "soon": days <= 7}})
    assert [keep(d) for d in (0, 7, 12, 13)] == [True, True, True, False]


def test_full_name_replaces_only_names_yahoo_cut_off():
    assert bss.full_name("Capital One Financial Corporati", "Capital One") == "Capital One"
    assert bss.full_name("Estee Lauder Companies, Inc. (T", "Estée Lauder Companies (The)") == "Estée Lauder Companies"
    assert bss.full_name("Texas Capital Bancshares, Inc. x", "Texas Capital Bancshares[35]") == "Texas Capital Bancshares"
    assert bss.full_name("Amphastar Pharmaceuticals, Inc.", "Amphstar") == "Amphastar Pharmaceuticals, Inc."  # not cut
    assert bss.full_name("Apple Inc.", "Apple") == "Apple Inc."
    assert bss.full_name("Some Very Long Company Name Hol", None) == "Some Very Long Company Name Hol"


def _sp(symbols):
    return pd.DataFrame({"Symbol": symbols, "Security": symbols, "GICS Sector": ["Energy"] * len(symbols)})


def test_sp500_list_is_live_but_a_broken_page_is_refused():
    base = [f"A{i}" for i in range(503)]
    saved = _sp(base)
    assert list(eu._checked_sp500(_sp(base[2:] + ["LNG", "ROIV"]), saved)["Symbol"])[-1] == "ROIV"
    for bad in (_sp(base[:300]), _sp(base[:-1] + ["<b>X"]), _sp([f"B{i}" for i in range(503)]), pd.DataFrame()):
        with pytest.raises(ValueError):
            eu._checked_sp500(bad, saved)


def test_a_company_that_leaves_the_sp500_stays_on_the_site(tmp_path, monkeypatch):
    base = [f"A{i}" for i in range(503)]
    _sp(base).to_csv(tmp_path / "sp500_meta.csv", index=False)
    for name, path in (("DATA_DIR", tmp_path), ("UNIVERSE_META_PATH", tmp_path / "u.csv"), ("CUSTOM_TICKERS_PATH", tmp_path / "c.txt")):
        monkeypatch.setattr(eu, name, str(path))
    monkeypatch.setattr(eu, "load_custom_tickers", lambda: [])
    monkeypatch.setattr(eu, "fetch_wiki_table", lambda url, hints: _sp(base[1:] + ["LNG"]) if "500" in url else pd.DataFrame())
    out = eu.build_universe_meta().set_index("Symbol")["Source"]
    assert out["LNG"] == "SP500" and out["A0"] == "Former SP500" and out["A1"] == "SP500"


# ---- share pages ----
def test_share_pages(tmp_path):
    boot = tmp_path / "bootstrap.json"
    boot.write_text(json.dumps({"directory": [
        {"ticker": "T", "short_name": 'AT&T "x"', "sector": "Communication Services"}, {"ticker": "BTC-USD", "sector": "Crypto"},
        {"ticker": "../X", "sector": "Energy"}, {"ticker": "BRK-B", "short_name": None, "sector": "Financials"}]}))
    assert share_pages.write_pages(str(boot), str(tmp_path / "s")) == 2
    page = (tmp_path / "s" / "T" / "index.html").read_text(encoding="utf-8")
    assert 'og:title" content="AT&amp;T &quot;x&quot; (T): is it below its usual price?"' in page
    assert "location.replace('../../#t=T')" in page and "Research, not advice" in page
    assert sorted(os.listdir(tmp_path / "s")) == ["BRK-B", "T"]


def test_share_pages_are_written_in_both_deploy_modes_before_the_upload():
    wf = open(os.path.join(ROOT, ".github", "workflows", "update_site.yml"), encoding="utf-8").read()
    i = wf.index("python3 share_pages.py")
    step = wf[wf.rindex("- name:", 0, i) : i]
    assert "steps.mode.outputs.page" not in step and i < wf.index("actions/upload-pages-artifact")


# ---- the nightly must not skip a merge that never went out ----
def test_same_page_check(tmp_path):
    a, b = tmp_path / "a.html", tmp_path / "b.html"
    a.write_text("<p>one</p>\n")
    b.write_text("<p>two</p>\n")
    assert site_freshness.check_same_page(str(a), str(a)) == site_freshness.EXIT_FRESH
    assert site_freshness.check_same_page(str(a), str(b)) != 0
    assert site_freshness.check_same_page(str(a), str(tmp_path / "gone.html")) != 0
    wf = open(os.path.join(ROOT, ".github", "workflows", "update_site.yml"), encoding="utf-8").read()
    assert "python3 site_freshness.py && python3 site_freshness.py --same-page web_ui.html || code=$?" in wf
