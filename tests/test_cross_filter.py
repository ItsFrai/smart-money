"""The "Crossed 75, past 4 weeks" list filter: Python finds the same crosses as the stock page's dot."""
import json
import os
import random
import shutil
import subprocess

import pytest

from dca_engine import buy_gap_series, weeks_since_gap_cross

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "web_ui.html"), encoding="utf-8").read()


def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i : HTML.index("\n}\n", i) + 3]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_python_matches_the_page_gap_and_crosses():
    rng = random.Random(7)
    cases = []
    for n in (10, 27, 60, 200):  # short history up to several years
        for _ in range(8):
            val = lambda hi: None if rng.random() < 0.05 else rng.randint(0, hi)  # ties and holes
            series = [{"d": f"d{i:03}", "conv": val(12), "fund_mode": "pit"} for i in range(n)]
            series[-1]["fund_mode"] = "live"
            if rng.random() < 0.5:
                series[-1]["conv_hist"] = rng.randint(0, 12)  # else: unfinished week
            cases.append({"series": series, "candles": [{"d": p["d"], "c": val(20)} for p in series]})
    js = ("const isNum=v=>v!==null&&v!==undefined&&v!==''&&isFinite(Number(v));const BUY_GAP_LINE=75;"
          + _fn("scorePrices") + _fn("gapConvs") + _fn("buyGapSeries") + _fn("buyGapCrossings")
          + 'console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0,"utf8")).map(c=>{'
          "const g=buyGapSeries(gapConvs(c.series),scorePrices(c.series,c.candles,false));"
          "return [g,buyGapCrossings(g)];})))")
    r = subprocess.run(["node", "-e", js], input=json.dumps(cases), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    found = 0
    for case, (gap, cross) in zip(cases, json.loads(r.stdout)):
        series, candles = case["series"], case["candles"]
        conv = [p["conv"] for p in series]
        conv[-1] = series[-1].get("conv_hist")
        assert buy_gap_series(conv, [c["c"] for c in candles]) == gap
        have = [i for i, g in enumerate(gap) if g is not None]
        ages = [have[-1] - i for i, x in enumerate(cross) if x and have[-1] - i < 4] if have else []
        want = min(ages) if ages else None
        assert weeks_since_gap_cross(series, candles) == want
        found += want is not None
    assert found > 3  # the fixtures really exercise crosses


def _one_cross(weeks_ago):
    """Price falls and Conviction is flat-low, then Conviction jumps once: a single cross `weeks_ago` weeks back."""
    n, at = 60, 59 - weeks_ago
    series = [{"d": i, "conv": 90 if i >= at else 50 - i * 0.1, "fund_mode": "pit"} for i in range(n)]
    return series, [{"d": i, "c": 200 - i} for i in range(n)]


def test_a_cross_counts_for_four_weeks():
    assert [weeks_since_gap_cross(*_one_cross(w)) for w in (0, 3, 4)] == [0, 3, None]


def test_unfinished_week_is_left_out_and_weeks_count_from_the_last_finished_one():
    series, candles = _one_cross(3)
    series.append({"d": 60, "conv": 1, "fund_mode": "live"})
    candles.append({"d": 60, "c": 1})
    assert weeks_since_gap_cross(series, candles) == 3


def test_page_has_the_filter_and_no_sort_dropdown():
    assert 'data-f="CROSS"' in HTML and ">New signals<" in HTML and "crossed 75 in the past 4 weeks" in HTML
    assert "No new signals in the past 4 weeks" in HTML
    assert not any(x in HTML for x in ("sortSel", "sortKey", "sortDir", "syncSortUI", "Volatile only"))
    body = HTML[HTML.index("const matchesCore") : HTML.index("filteredStocks = UNIVERSE.filter(matchesCore)")]
    line = next(x for x in body.splitlines() if "'CROSS'" in x)
    assert "!isNum(u.gap_x)" in line and "dca_zone" not in line  # any zone, warned stocks included
    assert "filteredStocks.sort(discountCmp)" in HTML
