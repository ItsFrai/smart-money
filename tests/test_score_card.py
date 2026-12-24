"""Buy gap and weekly RSI on the price chart: formulas and where each week lands on the bars."""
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


def test_old_card_is_gone_and_explanation_moved_to_the_readout():
    for gone in ("scoreCard", "scoreSvg", "scoreReadout", "zoneStripWrap", "sma-swatch", "fmtVolShort"):
        assert gone not in HTML, gone
    assert "--series-price" not in HTML and HTML.count("--series-gap:") == 1
    assert 'id="candleReadout" aria-live="off" title="Score gap, 0 to 100' in HTML
    assert "Rebuilt from history, so it only approximates the live score." in HTML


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


# ---- Weekly RSI and placing weeks on price bars ----
def _run(js):
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_weekly_rsi_by_hand_and_unrounded():
    js = _fn("weeklyRsi") + (
        "const up=Array.from({length:20},(_, i)=>100+i);"
        "const zig=[10]; for(let i=1;i<16;i++) zig.push(zig[i-1]+(i%2?2:-1));"
        "console.log(JSON.stringify([weeklyRsi(up), weeklyRsi(zig)]));"
    )
    up, zig = _run(js)
    assert up[:14] == [None] * 14 and up[14] == 100  # needs 14 changes; no down weeks = 100
    g = l = None
    px = [10]
    for i in range(1, 16):
        px.append(px[-1] + (2 if i % 2 else -1))
    for a, b in zip(px, px[1:]):
        u, d = max(b - a, 0), max(a - b, 0)
        g = u if g is None else g + (u - g) / 14
        l = d if l is None else l + (d - l) / 14
    assert zig[-1] == pytest.approx(100 - 100 / (1 + g / l))
    assert "v < RSI_LOW" in HTML and "rsi: cs.map" in HTML  # compared unrounded: 29.97 is under 30


def _gap_on_bars(bars, tf, rsi, gap, live_last=False, deep=None):
    """gapOnBars with the two formulas stubbed, so the test controls which week crosses and dips."""
    weeks = [f"2026-{m:02d}-{d:02d}" for m in (1, 2, 3) for d in (5, 12, 19, 26)][: len(rsi)]
    series = [{"d": w, "conv": 50, "c": 1} for w in weeks]
    if live_last:
        series[-1]["fund_mode"] = "live"
    zoned = [{"d": w, "z": "4X DCA" if deep is None or i in deep else "2X DCA"} for i, w in enumerate(weeks)]
    js = (
        "const BUY_GAP_LINE=75, RSI_LOW=30, RSI_QUIET=4;"
        + _fn("gapConvs") + _fn("buyGapCrossings") + _fn("buyGapSignals") + _fn("firstIdxOnOrAfter") + _fn("gapOnBars")
        + f"const gapSource=d=>d.gap_weekly; const scorePrices=()=>[]; const buyGapSeries=()=>{json.dumps(gap)};"
        + f"const weeklyRsi=()=>{json.dumps(rsi)};"
        + f"const d={{tf:'{tf}', candles:{json.dumps([{'d': b} for b in bars])}, gap_weekly:{{score_series:{json.dumps(series)}, candles:{json.dumps(zoned)}}}}};"
        + "console.log(JSON.stringify(gapOnBars(d)));"
    )
    return _run(js), weeks


@needs_node
def test_one_rsi_dot_per_dip_and_ring_only_for_the_same_week():
    rsi = [40, 29.97, 31, 28, 40, 40, 40, 40, 40, 25, 40, 40]
    gap = [50, 80, 50, 50, 50, 50, 50, 50, 80, 50, 50, 50]
    weeks = [f"2026-{m:02d}-{d:02d}" for m in (1, 2, 3) for d in (5, 12, 19, 26)]
    out, _ = _gap_on_bars(weeks, "W", rsi, gap)
    assert [i for i, v in enumerate(out["dip"]) if v] == [1, 9]  # week 3 is the same dip as week 1
    assert [i for i, v in enumerate(out["cross"]) if v] == [1, 8]
    assert [i for i, v in enumerate(out["both"]) if v] == [1]
    # Monthly: the March bar holds the cross (week 8) and the dip (week 9), different weeks: no ring
    month, _ = _gap_on_bars(["2026-01-31", "2026-02-28", "2026-03-31"], "M", rsi, gap)
    assert month["cross"] == [True, False, True] and month["dip"] == [True, False, True]
    assert month["both"] == [True, False, False] and month["rsi"] == [28, 40, 25]
    # a shorter range shows the same week the same way
    short, _ = _gap_on_bars(weeks[8:], "W", rsi, gap)
    assert short["cross"] == [True, False, False, False] and short["gap"][0] == 80


@needs_node
def test_dot_and_ring_sit_on_the_deep_week_not_the_cross():
    rsi = [40, 40, 40, 29, 40, 40, 40, 40]
    gap = [50, 80, 80, 80, 80, 80, 80, 80]  # crosses in week 1, Deep from week 3
    weeks = [f"2026-{m:02d}-{d:02d}" for m in (1, 2) for d in (5, 12, 19, 26)]
    out, _ = _gap_on_bars(weeks, "W", rsi, gap, deep={3, 4})
    assert [i for i, v in enumerate(out["cross"]) if v] == [3] == [i for i, v in enumerate(out["both"]) if v]
    month, _ = _gap_on_bars(["2026-01-31", "2026-02-28"], "M", rsi, gap, deep={4})
    assert month["cross"] == [False, True] and month["both"] == [False, False]  # dip in January, dot in February


@needs_node
def test_unfinished_week_and_empty_history_are_left_out():
    bars = ["2026-01-05", "2026-01-12"]
    out, _ = _gap_on_bars(bars, "W", [40, 20], [50, None], live_last=True)
    assert out["rsi"] == [40, None] and out["dip"] == [False, False]
    empty, _ = _gap_on_bars(bars, "W", [], [])
    assert empty["last"] is None and not any(empty["cross"])
