"""Weekly RSI under the price chart: the formula, the pink dot and the unfinished week."""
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


def _run(js):
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_removed_chart_pieces_stay_removed():
    for gone in ("buyGap", "gapOnBars", "gapConvs", "gap-dot", "both-dot", "computeFibZoneJS", "computeVolDemandZoneJS",
                 "chartOpts", "btnCandles", "data-tf=", "chkLogScale", "--series-gap", "--ov-", "conv_hist", "gap_x", "gap_bar"):
        assert gone not in HTML, gone
    assert "Heavy selling (RSI under 30)" in HTML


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
    assert "v < RSI_LOW" in HTML  # compared unrounded: 29.97 is under 30


def _on_bars(rsi, shown=None, last_close="2026-03-27", holidays=()):
    """rsiOnBars with the formula stubbed, so the test controls which week dips."""
    weeks = [f"2026-{m:02d}-{d:02d}" for m in (1, 2, 3) for d in (6, 13, 20, 27)][: len(rsi)]
    full = [{"d": w, "c": 1} for w in weeks]
    d = {"weekly_candles": full, "candles": full[-(shown or len(full)):], "daily_score_series": [{"d": last_close, "c": 1}]}
    return _run("const RSI_LOW=30, RSI_QUIET=4; const isNum=v=>v!==null&&isFinite(Number(v));" + "".join(map(_fn, ("isoShiftDays", "isTradingDayIso", "sessionsBehind", "rsiOnBars")))
                + f"const BOOT={json.dumps({'market_holidays': list(holidays)})};const weeklyRsi=()=>{json.dumps(rsi)};"
                + f"console.log(JSON.stringify(rsiOnBars({json.dumps(d)})));")


@needs_node
def test_one_dot_per_dip_and_the_range_never_changes_it():
    rsi = [40, 29.97, 31, 28, 40, 40, 40, 40, 40, 25, 40, 40]
    out = _on_bars(rsi)
    assert [i for i, v in enumerate(out["dip"]) if v] == [1, 9]  # week 3 is the same dip as week 1
    assert out["last"] == {"d": "2026-03-27", "v": 40}
    short = _on_bars(rsi, shown=9)  # the dip just before the range still counts
    assert short["dip"] == [False] * 6 + [True, False, False] and short["rsi"][0] == 28


@needs_node
def test_unfinished_week_and_empty_history_are_left_out():
    out = _on_bars([40, 20], last_close="2026-01-08")  # Thursday of the week labelled Fri 13
    assert out["rsi"] == [40, None] and out["dip"] == [False, False] and out["last"]["v"] == 40
    # The Friday is a market holiday: Thursday's close ends the week.
    assert _on_bars([40, 20], last_close="2026-01-12", holidays=["2026-01-13"])["rsi"] == [40, 20]
    assert _on_bars([])["last"] is None
