""""Did the business fall too?": one verdict made in Python (`business_code`), worded by the page, filtered by the list."""
import inspect
import json
import math
import re
import shutil
import subprocess

import pytest

import build_static_site as bss
from build_static_site import _lean_stock_item, business_basis, business_code
from tests.test_browser_smoke import _play, site  # noqa: F401 (fixture)
from tests.test_where_it_stands import HTML, _fn

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _meta(s=10.0, p=10.0, e=5.0, ni=None, was_ni=100, ttm=True):
    """Sales change `s` %, profit change `p` %, analysts' `e` %, from a base of 1000 sales / `was_ni` profit."""
    base = {"rev": 1000, "ni": was_ni, "fcf": 1}
    now = {"rev": 1000 * (1 + s / 100), "ni": was_ni * (1 + p / 100) if ni is None else ni, "fcf": 1}
    m = {"financials_4y": [dict(base, year=2024), dict(base if ttm else now, year=2025)], "fwd_eps_g_y0": e}
    if ttm:
        m["financials_ttm"] = now
    return m


@pytest.mark.parametrize("kw,code", [
    ({}, "grow"), ({"e": None}, "grow"), ({"e": math.nan}, "grow"),
    ({"ni": -1}, "loss"), ({"ni": -1, "was_ni": -5}, "loss"),
    ({"was_ni": 0, "ni": 5}, "back"), ({"was_ni": -5, "ni": 0}, "back"),
    ({"e": -11}, "exp"), ({"e": -10}, "mixed"), ({"s": -2.9, "p": -2.9, "e": -11}, "exp"), ({"s": -3.1, "e": -11}, "shrink"),
    ({"s": -3.1}, "shrink"), ({"s": -2.9}, "mixed"), ({"p": -10.1}, "shrink"), ({"p": -9.9}, "mixed"),
    ({"s": 3.1, "p": 3.1, "e": 0.1}, "grow"), ({"s": 2.9}, "mixed"), ({"p": 2.9}, "mixed"), ({"e": 0}, "mixed"),
])
def test_every_code_and_both_sides_of_each_limit(kw, code):
    assert business_code(_meta(**kw)) == code
    assert business_code(_meta(**kw, ttm=False)) == code  # last fiscal year against the one before


def test_missing_numbers_give_no_code():
    assert business_code({}) is None
    assert business_code({"financials_4y": _meta(ttm=False)["financials_4y"][-1:]}) is None
    for part, key, v in (("financials_ttm", "rev", None), ("financials_ttm", "ni", None), ("financials_ttm", "rev", 0)):
        m = _meta()
        m[part][key] = v
        assert business_code(m) is None


def test_the_list_row_carries_the_same_code_as_the_page():
    build = inspect.getsource(bss.build_static_site)
    assert 'warns[tkr]["biz"] = w_pay["meta"]["biz"] = biz' in build
    assert build.index('w_pay["meta"]["biz"]') < build.index("_write_json(os.path.join(OUT_DCA")
    assert _lean_stock_item({"ticker": "X", "biz": "grow"})["biz"] == "grow"


def _did(meta, off=-40):
    lines = [re.search(p, HTML, re.M).group(0) for p in (r"^const escHtml = .*$", r"^const isNum = .*$")]
    js = "\n".join(lines) + f"const offHighOf=()=>{json.dumps(off)}, ZONE_LINE={{}};" + _fn("didHtml")
    js += f"\nconsole.log(JSON.stringify(didHtml({{meta:{json.dumps(meta)}}}, '4X DCA')));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _say(html):
    m = re.search(r'<p class="did-say">([^<]*)</p>', html)
    return m.group(1) if m else ""


def _values(html):
    return re.findall(r"<b>([^<]+)</b>", html)


@needs_node
@pytest.mark.parametrize("kw,fallen,calm", [
    ({}, "No. Sales and profit have grown.", "Sales and profit have grown."),
    ({"e": -20}, "Not so far. Sales and profit held up, but analysts expect profit to fall this year.",
     "Sales and profit held up, but analysts expect profit to fall this year."),
    ({"s": -8}, "Yes. Sales are down.", "Sales are down."),
    ({"p": -20}, "Yes. Profit is down.", "Profit is down."),
    ({"s": -8, "p": -20}, "Yes. Sales and profit are both down.", "Sales and profit are both down."),
    ({"ni": -1}, "The business is losing money.", "The business is losing money."),
    ({"was_ni": -5, "ni": 5}, "The business is back to making a profit.", "The business is back to making a profit."),
    ({"s": 1}, "No. Sales and profit held up.", "Sales and profit held up."),
    ({"s": 0.5, "p": -5}, "Mixed. Some numbers are up and some are down.", "Mixed. Some numbers are up and some are down."),
    ({"s": 0.2, "p": -3.4, "e": -42}, "Mixed. Analysts expect profit to fall this year.", "Analysts expect profit to fall this year."),
    ({"s": -2, "p": -5, "e": -4}, "A little. The numbers slipped.", "The numbers slipped."),
])
def test_the_sentence_and_the_two_headings(kw, fallen, calm):
    meta = _meta(**kw)
    meta["biz"] = business_code(meta)
    down, up = _did(meta, -10), _did(meta, -9)
    assert "Did the business fall too?" in down and _say(down).replace("&#39;", "'") == fallen
    assert "How is the business doing?" in up and _say(up).replace("&#39;", "'") == calm


@needs_node
def test_the_four_rows_and_the_words_at_the_limits():
    assert _values(_did(_meta(s=68, p=0.5, e=200), -41)) == ["−41%", "+68%", "Flat", "+150% or more"]
    assert _values(_did(_meta(ni=-1, e=-60), -77))[2:] == ["Losing money", "−60% or worse"]
    assert _values(_did(_meta(was_ni=-5, ni=5, e=None))) == ["−40%", "+10%", "Back to a profit"]
    assert "Last 12 months against the last full year" in _did(_meta())
    assert "Last full year against the year before" in _did(_meta(ttm=False))


def _early(ttm_rev, ttm_ni):
    """A year that ended a quarter ago: 8% more sales and 10% more profit than the year before."""
    return {"financials_4y": [{"rev": 1000, "ni": 100}, {"rev": 1080, "ni": 110}], "fwd_eps_g_y0": 9,
            "financials_ttm": {"end": "2026-08-31", "rev": ttm_rev, "ni": ttm_ni, "early": True}}


@needs_node
def test_a_year_that_just_ended_is_compared_with_the_year_before():
    steady = _early(1102, 113)  # the 12 months are only 2% up on a year they mostly repeat
    assert business_code(steady) == "grow" and business_basis(steady)[2] is True
    html = _did({**steady, "biz": "grow", "biz_by_year": True})
    assert _values(html) == ["−40%", "+8%", "+10%", "+9%"] and "Last full year against the year before" in html
    late = {**steady, "financials_ttm": {**steady["financials_ttm"], "early": False}}
    assert business_code(late) == "mixed" and business_basis(late)[2] is False
    # a fall or a loss in the newest numbers is never hidden behind the older year
    assert business_code(_early(1030, 113)) == "shrink" and business_code(_early(1102, 90)) == "shrink"
    assert business_code(_early(1102, -1)) == "loss"
    # a recovery after a bad year isn't called a fall
    bad = _early(1150, 130)
    bad["financials_4y"][0]["ni"] = 400
    assert business_code(bad) == "grow" and business_basis(bad)[2] is False


@needs_node
def test_a_huge_change_from_almost_no_profit_is_capped():
    assert _values(_did(_meta(p=85624)))[2] == "+500% or more"


@needs_node
def test_old_data_without_a_code_shows_no_sentence_and_no_numbers_shows_nothing():
    assert "did-say" not in _did(_meta()) and "Sales" in _did(_meta())
    assert _did({}) == ""


def test_funds_get_nothing_and_the_toggle_is_wired():
    glance = _fn("glanceHtml")
    assert "? entryHtml(d) + didHtml(d, zoneKey) + warnCardHtml" in glance and glance.count("didHtml") == 1  # the company branch only
    assert "growOnly && u.biz !== 'grow'" in HTML and "growOnly = false;" in _fn("clearSelects")
    assert "up more than 3% and analysts don't expect profit to fall" in HTML


def test_toggle_combines_with_zone_watchlist_and_see_all(site, tmp_path):
    got = _play(site, tmp_path, """
      at(1500, () => {
        const old = [!!$('growBtn').hidden, !!$('btnSeeGrow'), document.querySelectorAll('.mk-card').length > 0];
        UNIVERSE.forEach((u, i) => { u.dca_zone = i % 2 ? '4X DCA' : '1X DCA'; if (i % 4 !== 0) u.biz = 'grow'; u.mcap_b = 50; });
        $('growBtn').hidden = false; renderMarketStrip(); out(old);
        const want = f => UNIVERSE.filter(f).length;
        $('growBtn').click(); out([filteredStocks.length, want(u => u.biz === 'grow')]);
        setZone('4X DCA'); out([filteredStocks.length, want(u => u.biz === 'grow' && u.dca_zone === '4X DCA')]);
        watchlistTickers = []; document.querySelector('#filterPills [data-f="WL"]').click(); out([growOnly, $('growBtn').getAttribute('aria-pressed')]);
        watchlistTickers = [UNIVERSE[0].ticker]; $('growBtn').click(); out([filteredStocks.length, $('btnClearGrow').textContent]);
        $('btnClearGrow').click(); out([filteredStocks.length, growOnly]);
        $('btnSeeGrow').click(); out([filteredStocks.length, want(u => u.biz === 'grow' && u.dca_zone === '4X DCA'),
          $('btnSeeGrow').textContent, $('sizeSel').value, activeFilter]);
      });""")
    old, on, zoned, wl, empty, cleared, see = got
    assert old == [True, False, True]  # no `biz` in the data: no button, the old cards
    assert on[0] == on[1] > 0 and zoned[0] == zoned[1]
    assert wl == [False, "false"]
    assert empty == [0, "Show all of them"] and cleared == [1, False]
    assert see[0] == see[1] >= 4 and see[2] == f"See all {see[0]}" and see[3:] == ["ALL", "ALL"]
