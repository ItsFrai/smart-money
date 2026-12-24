"""The New signals list: Python finds the same signal weeks as the stock page's dot."""
import json
import os
import random
import shutil
import subprocess

import pytest

from dca_engine import buy_gap_series, buy_gap_signals, weeks_since_gap_cross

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
            zone = lambda: "4X DCA" if rng.random() < 0.3 else "3X DCA"
            cases.append({"series": series, "candles": [{"d": p["d"], "c": val(20), "z": zone()} for p in series]})
    for k in range(8):  # one cross, then Deep discount from k weeks later: pins the 4-week wait on both sides
        series, candles = _one_cross(10, z="2X DCA")
        for c in candles[49 + k :]:
            c["z"] = "4X DCA"
        cases.append({"series": series, "candles": candles})
    js = ("const isNum=v=>v!==null&&v!==undefined&&v!==''&&isFinite(Number(v));const BUY_GAP_LINE=75;"
          + _fn("scorePrices") + _fn("gapConvs") + _fn("buyGapSeries") + _fn("buyGapCrossings") + _fn("buyGapSignals")
          + 'console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0,"utf8")).map(c=>{'
          "const g=buyGapSeries(gapConvs(c.series),scorePrices(c.series,c.candles,false));"
          "const z=new Map(c.candles.map(x=>[x.d,x.z]));return [g,buyGapSignals(g,c.series.map(p=>z.get(p.d)))];})))")
    r = subprocess.run(["node", "-e", js], input=json.dumps(cases), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    found, same_week, later = 0, 0, 0
    for case, (gap, dots) in zip(cases, json.loads(r.stdout)):
        series, candles = case["series"], case["candles"]
        conv = [p["conv"] for p in series]
        if series[-1]["fund_mode"] == "live":
            conv[-1] = series[-1].get("conv_hist")
        zones = [c["z"] for c in candles]
        assert buy_gap_series(conv, [c["c"] for c in candles]) == gap
        assert buy_gap_signals(gap, zones) == dots
        for i, x in enumerate(dots):
            if x:
                crossed_here = i and gap[i - 1] is not None and gap[i - 1] < 75 <= gap[i]
                same_week += bool(crossed_here)
                later += not crossed_here
        have = [i for i, g in enumerate(gap) if g is not None]
        ages = [have[-1] - i for i, x in enumerate(dots) if x and have[-1] - i < 4] if have else []
        want = min(ages) if ages else None
        assert weeks_since_gap_cross(series, candles) == want
        found += want is not None
    assert found > 3 and same_week > 3 and later > 3  # the fixtures really exercise both kinds of dot


def _dots(gap, deep):
    return [i for i, x in enumerate(buy_gap_signals(gap, ["4X DCA" if i in deep else "2X DCA" for i in range(len(gap))])) if x]


def test_signal_needs_deep_discount_within_four_weeks_of_the_cross():
    gap = [50] + [80] * 9  # crosses in week 1
    assert _dots(gap, {1}) == [1]
    assert _dots(gap, {2}) == [2] and _dots(gap, {5}) == [5]
    assert _dots(gap, {6}) == []  # 5 weeks later: too late
    assert _dots(gap, {3, 4}) == [3]  # only the first Deep week
    assert _dots(gap, {1, 2}) == [1]
    assert _dots([50, 80, 74, 80, 80], {4}) == [4]  # its own second cross, in week 3
    assert _dots([50, 80, 74, 70, 70], {4}) == []  # gap under 75 before Deep
    assert _dots([50, 80, None, 80, 80], {3}) == []  # a week with no gap ends the wait
    assert _dots([50, 80, 70, 80, 80], {3}) == [3]  # two crosses, one dot


def _one_cross(weeks_ago, z="4X DCA"):
    """Price falls and Conviction is flat-low, then Conviction jumps once: a single cross `weeks_ago` weeks back."""
    n, at = 60, 59 - weeks_ago
    series = [{"d": i, "conv": 90 if i >= at else 50 - i * 0.1, "fund_mode": "pit"} for i in range(n)]
    return series, [{"d": i, "c": 200 - i, "z": z} for i in range(n)]


def test_a_cross_counts_for_four_weeks():
    assert [weeks_since_gap_cross(*_one_cross(w)) for w in (0, 3, 4)] == [0, 3, None]
    assert weeks_since_gap_cross(*_one_cross(0, z="2X DCA")) is None
    assert weeks_since_gap_cross([], []) is None  # a file with no score history must not stop the build


def test_unfinished_week_is_left_out_and_weeks_count_from_the_last_finished_one():
    series, candles = _one_cross(3)
    series.append({"d": 60, "conv": 1, "fund_mode": "live"})
    candles.append({"d": 60, "c": 1, "z": "4X DCA"})
    assert weeks_since_gap_cross(series, candles) == 3


def test_page_has_the_filter_and_no_sort_dropdown():
    assert 'data-f="CROSS"' in HTML and ">New signals<" in HTML and "reached Deep discount in the past 4 weeks".lower() in HTML.lower()
    assert "No new signals in the past 4 weeks" in HTML
    assert not any(x in HTML for x in ("sortSel", "sortKey", "sortDir", "syncSortUI", "Volatile only"))
    body = HTML[HTML.index("const inList") : HTML.index("filteredStocks = UNIVERSE.filter(matchesCore)")]
    line = next(x for x in body.splitlines() if "'CROSS'" in x)
    assert "!isNum(u.gap_x)" in line and "dca_zone" not in line  # warned stocks included; Deep discount is decided by gap_x itself
    assert "filteredStocks.sort(discountCmp)" in HTML
