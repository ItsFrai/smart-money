"""23 Dec: mini chart on list rows, zone dropdown, previous/next, day move, 1-year range, losses under the zero line."""
import json
import os
import re
import shutil
import subprocess

import pytest

from build_static_site import SPARK_CHARS, gap_bars_back, spark_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML = open(os.path.join(ROOT, "web_ui.html"), encoding="utf-8").read()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _fn(name):
    i = HTML.index(f"function {name}(")
    return HTML[i : HTML.index("\n}\n", i) + 3]


def _run(expr, data, *names):
    parts = [re.search(p, HTML, re.M).group(0) for p in (
        r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPrice = .*$", r"^const fmtDay = .*$",
        r"^const SPARK_CHARS = .*$", r"^function sparkPoints.*$")]
    parts += [_fn(n) for n in names]
    js = "\n".join(parts) + f"\nconst UNIVERSE_BY_TK = new Map(); const input = JSON.parse(require('fs').readFileSync(0, 'utf8')); console.log(JSON.stringify({expr}));"
    r = subprocess.run(["node", "-e", js], input=json.dumps(data), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


# ---- mini chart ----
def test_spark_text_starts_at_zero_dollars_and_tops_at_the_year_high():
    txt = spark_text([{"c": 999}] * 10 + [{"c": 50}] * 26 + [{"c": 100}] + [{"c": 25}] * 26)
    assert len(txt) == 53  # one year only: the older 999 is out
    assert txt[26] == SPARK_CHARS[63] and txt[-1] == SPARK_CHARS[round(0.25 * 63)]


def test_spark_text_is_empty_for_short_or_broken_history():
    assert spark_text([{"c": 5}] * 12) == ""
    assert spark_text([{"c": 5}] * 20 + [{"c": None}]) == ""
    assert spark_text([{"c": 5}] * 20 + [{"c": float("nan")}]) == ""
    assert spark_text([]) == ""


def test_the_dot_skips_the_unfinished_week():
    assert gap_bars_back([{"fund_mode": "live"}], 2) == 3
    assert gap_bars_back([{"fund_mode": "live", "conv_hist": 50}], 2) == 2  # finished week
    assert gap_bars_back([{"fund_mode": "tech_only"}], 0) == 0  # ETFs: the newest bar counts


@needs_node
def test_page_reads_the_same_alphabet_and_puts_the_dot_on_the_right_week():
    assert _run("sparkPoints(input)", SPARK_CHARS) == list(range(64))
    out = _run("[sparkHtml(input, 2), sparkHtml(input), sparkHtml('', 1), sparkHtml('!!!!!!!!!!!!!!!!', 1)]",
               spark_text([{"c": 100 - i} for i in range(53)]), "sparkHtml")
    x_of = [seg.split(",")[0] for seg in re.search(r'spark-line" d="M([^"]+)"', out[0]).group(1).split("L")]
    assert f'cx="{x_of[-3]}"' in out[0] and "<circle" not in out[1]
    assert out[2] == out[3] == '<span class="spark"></span>'  # nothing to draw, but it keeps its place in the row  # no history or an unknown character: an empty cell, never a wrong chart


# ---- stock page header and price card ----
@needs_node
def test_day_move_text():
    f = "input.map(dayMoveText)"
    out = _run(f, [[{"d": "2026-12-21", "c": 100}, {"d": "2026-12-22", "c": 95.4}], [{"d": "2026-12-21", "c": 100}, {"d": "2026-12-22", "c": 100.01}],
                   [{"d": "2026-12-22", "c": 5}], None, [{"d": "a", "c": 0}, {"d": "b", "c": 1}]], "dayMoveText", "fmtSessionDate")
    assert out == ["−4.6% on Tue, Dec 22", "No change on Tue, Dec 22", "", "", ""]


@needs_node
def test_year_range_and_next_earnings():
    d = {"current": {"price": 60}, "daily_score_series": [{"c": 50 + i % 51} for i in range(252)], "meta": {"off_52wh": -40.4, "earnings": {"date": "2027-02-24"}}}
    names = ("offHighText", "yearRange", "worstDay", "fmtMonthDay", "offHighOf", "priceCardHtml")
    assert _run("yearRange(input)", d, *names) == {"lo": 50, "hi": 100, "at": 0.2}
    html = _run("priceCardHtml(input, true)", d, *names)
    assert "left:20.0%" in html and "Feb 24, 2027" in html and "−40%" in html
    d["daily_score_series"] = d["daily_score_series"][:100]  # a recent listing has no full year: no range bar
    d["meta"]["earnings"] = None
    html = _run("priceCardHtml(input, true)", d, *names)
    assert "yr-bar" not in html and "Date not announced" in html
    assert "Next earnings" not in _run("priceCardHtml(input, false)", d, *names)  # funds


@needs_node
def test_losses_hang_under_the_zero_line_on_the_same_scale():
    years = [{"year": 2022, "ni": -50}, {"year": 2023, "ni": 100}]
    html = _run("finMetricHtml(input, null, 'ni', 'Profit')", years, "finBarShares", "finMetricHtml", "fmtDollarShort")
    up, dn = (float(re.search(p, html).group(1)) for p in (r"--up:([\d.]+)", r"--dn:([\d.]+)"))
    assert up == pytest.approx(2 / 3, abs=0.002) and dn == pytest.approx(1 / 3, abs=0.002)
    loss = html[html.index('class="fb neg"') : html.index("2022</span>")]
    assert "<i" not in loss[: loss.index('class="fd"')] and "--h:0.333" in loss[loss.index('class="fd"') :]


# ---- list behaviour ----
def test_a_star_keeps_the_page_and_a_search_keeps_the_filter():
    assert "applyStocksFilter(true)" in _fn("toggleWatchlist") and "if (!keepPage) tablePage = 0;" in _fn("applyStocksFilter")
    assert "activeFilter" not in _fn("jumpToTicker")


def test_the_zone_bar_narrows_any_list():
    fn = _fn("applyStocksFilter")
    assert 'id="zoneBar"' in HTML and "(activeZone === 'ALL' || u.dca_zone === activeZone) && inList(u)" in fn
    assert "zoneBarHtml(UNIVERSE.filter(inList), activeZone)" in fn  # its counts ignore the zone that is picked


def test_left_and_right_step_and_up_and_down_scroll():
    keys = HTML[HTML.index("(e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k'") :][:1500]
    assert "'ArrowLeft'" in keys and "'ArrowRight'" in keys and "'ArrowDown'" not in keys
    assert "syncHash('stocks', u.ticker, false)" in _fn("goStep")  # Back returns to the list in one step


def test_loading_a_stock_clears_the_last_one_first():
    load = HTML[HTML.index("async function loadTicker(") :]
    assert load.index("renderStockShell(tk)") < load.index("await fetch(")
    shell = _fn("renderStockShell")
    assert "lastChartData = null;" in shell and "'candleSvgWrap'" in shell and "getElementById('valSection').hidden = true" in shell
