"""The Share picture says exactly what the stock page says (23 Dec)."""

import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_deep_review_23dec import HTML, _fn, needs_node  # noqa: E402

STUBS = """
const isNum = v => v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v));
const fmtPrice = v => '$' + Number(v).toFixed(2);
const UNIVERSE_BY_TK = new Map([['NKE', { dd52: -48.9 }]]);
const WARNS = [{ t: 'Slow growth', tip: 'and a falling price' }];
const glanceIsFund = d => !d.etf, glanceWarnings = d => d.etf ? [] : WARNS;
const D = (x = {}) => ({ ticker: 'NKE', meta: { short_name: 'Nike, Inc.', off_52wh: -48.4 }, current: { price: 32.62, zone: '4X DCA' },
  daily_score_series: Array.from({ length: 30 }, (_, i) => ({ d: '2026-11-' + String(i + 1).padStart(2, '0'), c: 60 - i })), ...x });
"""


def _run(expr, extra=""):
    js = STUBS + "\n".join(_fn(n) for n in ("offHighOf", "shareCardFacts")) + "\n" + extra
    r = subprocess.run(["node", "-e", f"{js}\nconsole.log(JSON.stringify({expr}));"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@needs_node
def test_the_picture_uses_the_page_numbers_and_warnings():
    f = _run("shareCardFacts(D())")
    assert (f["big"], f["sub"], f["price"], f["day"]) == ("49%", "below its 1-year high", "$32.62", "2026-11-30")  # the list's -48.9
    assert f["warns"] == [{"t": "Slow growth", "tip": "and a falling price"}] and not f["fund"]
    f = _run("shareCardFacts(D({ ticker: 'NEW', meta: { off_52wh: 0 } }))")
    assert f["big"] == "At its high" and f["name"] == "NEW"
    # A fund is never told "No warning signs found": it wasn't checked for any.
    assert _run("shareCardFacts(D({ etf: true })).fund") is True and "if (f.fund) return;" in _fn("drawShareCard")


@needs_node
def test_no_picture_until_the_stock_has_loaded():
    assert _run("shareCardFacts({ ticker: 'NKE', meta: {}, current: { price: 5 } })") is None


@needs_node
def test_candles_come_from_the_full_weekly_history_and_the_high_is_the_highest_close():
    weeks = "Array.from({ length: 60 }, (_, i) => ({ d: 'w' + i }))"
    f = _run(f"shareCardFacts(D({{ weekly_candles: {weeks}, candles: [{{ d: 'cut' }}] }}))")  # `candles` is cut by the range buttons
    assert len(f["weeks"]) == 53 and f["weeks"][-1]["d"] == "w59"
    f = _run("shareCardFacts(D({ daily_score_series: D().daily_score_series.map((p, i) => ({ ...p, c: i === 7 || i === 3 ? 99 : p.c })) }))")
    assert (f["high"], f["highDay"]) == (99, "2026-11-08")  # the last day at that close


@needs_node
def test_each_zone_draws_the_number_in_its_own_colour_and_fair_price_in_white():
    canvas = """
const used = new Set(), g = new Proxy({ measureText: t => ({ width: t.length * 10 }), createLinearGradient: () => ({ addColorStop() {} }),
  fillText(t) { if (t === '49%') used.add(this.fillStyle); } }, { get: (o, k) => k in o ? o[k] : () => {} });
const document = { createElement: () => ({ getContext: () => g }), documentElement: {} };
const getComputedStyle = () => ({ getPropertyValue: n => n.startsWith('--z-') || n === '--paper' || n === '--ink-2' ? '#000000' : n });
const location = { host: 'x', pathname: '/' }, zoneLabel = z => z, fmtDay = x => x, fmtMonthYear = x => x;
"""
    consts = "".join(re.search(rf"^const {n} = .*$", HTML, re.M).group(0) + "\n" for n in ("ZONE_KEYS", "ZONE_SLUG"))
    out = _run("ZONE_KEYS.map(z => { used.clear(); drawShareCard({ ...shareCardFacts(D()), zone: z }, 'line'); return [...used][0]; })",
               canvas + consts + _fn("drawShareCard"))
    assert out == ["--zt-deep", "--zt-disc", "--zt-mild", "--ink", "--zt-above", "--zt-far"]


def test_the_picture_carries_the_disclaimer_and_only_token_colours():
    fn = _fn("drawShareCard")
    assert "Research, not advice." in fn and "'Past year'" in fn and "f.closes.length >= 240" in fn
    assert "getPropertyValue" in fn and "rgb" not in fn and not re.search(r"'#[0-9A-Fa-f]{3,8}'", fn.replace("return '#'", ""))
    assert 'id="shareDialog"' in HTML and "shareCardFacts(d)" in HTML


@needs_node
def test_weekly_candles_stay_weekly_and_months_use_the_real_monthly_prices():
    rows = [{"d": f"2026-{m:02d}-{day:02d}", "o": m * 10 + day, "h": m * 10 + day + 5, "l": m * 10 + day - 5, "c": m * 10 + day + 1, "z": f"z{m}-{day}"}
            for m in range(1, 7) for day in (2, 9, 16)]
    feb = {"d": "2026-02-28", "o": 1, "h": 99, "l": 0.5, "c": 50, "z": "other"}
    week, month = _run(f"['week', 'month'].map(s => candleBars({json.dumps(rows)}, s, {json.dumps([feb])}))", _fn("candleBars") + "const displayDate = d => d;")
    assert [(b["o"], b["h"], b["l"], b["c"], b["z"]) for b in week] == [(r["o"], r["h"], r["l"], r["c"], r["z"]) for r in rows]
    assert len(month) == 6
    assert [month[0][k] for k in "ohlcz"] == [12, 31, 7, 27, "z1-16"]  # no monthly bar in the file: joined from the weeks
    assert [month[1][k] for k in "ohlcz"] == [1, 99, 0.5, 50, "z2-16"]  # the file's own prices, the weeks' zone
    for bars in (week, month):  # no week lost or counted twice
        assert [i for b in bars for i in range(b["from"], b["to"] + 1)] == list(range(18))


@needs_node
def test_a_week_under_way_counts_in_the_month_it_is_in():
    weeks = [{"d": d, "o": 1, "h": 1, "l": 1, "c": 1, "z": "z"} for d in ("2026-12-18", "2026-12-25", "2027-01-01")]
    got = _run(f"candleBars({json.dumps(weeks)}, 'month')", _fn("candleBars") + "const displayDate = d => d > '2026-12-28' ? '2026-12-28' : d;")
    assert [b["key"] for b in got] == ["2026-12"]  # Monday 28 Dec: no January candle yet


def test_copy_link_copies_on_every_device():
    assert "navigator.share" not in _fn("copyStockLink") and "clipboard.writeText" in _fn("copyStockLink")


def test_companies_opens_a_clean_list():  # the logo leads to Companies: a sector picked earlier must not stay on
    assert "activeZone = 'ALL';" in _fn("setFilter") and "clearSelects();" in _fn("setFilter")
