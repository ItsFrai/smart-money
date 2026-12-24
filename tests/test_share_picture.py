"""The Share picture says exactly what the stock page says (23 Dec)."""

import json
import os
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


def _run(expr):
    js = STUBS + "\n".join(_fn(n) for n in ("offHighOf", "shareCardFacts", "wrapWarn"))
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
    assert _run("shareCardFacts(D({ etf: true })).fund") is True and "if (!f.fund) {" in _fn("drawShareCard")


@needs_node
def test_no_picture_until_the_stock_has_loaded():
    assert _run("shareCardFacts({ ticker: 'NKE', meta: {}, current: { price: 5 } })") is None


@needs_node
def test_long_warnings_wrap_without_losing_words():
    lines = _run("wrapWarn({ t: 'Not cheap on earnings', tip: 'up 56% on its usual' }, 20, x => x.length + 1)")
    assert [w for ln in lines for w, _ in ln] == "Not cheap on earnings up 56% on its usual".split()
    assert len(lines) > 1 and all(sum(len(w) + 1 for w, _ in ln) <= 20 for ln in lines)
    assert [w for ln in lines for w, bold in ln if bold] == ["Not", "cheap", "on", "earnings"]


def test_the_picture_carries_the_disclaimer_and_only_token_colours():
    fn = _fn("drawShareCard")
    assert "Research, not advice." in fn and "'Past year'" in fn and "f.closes.length >= 240" in fn
    assert "getPropertyValue" in fn and "rgb" not in fn
    assert 'id="shareDialog"' in HTML and "shareCardFacts(d)" in HTML


def test_copy_link_copies_on_every_device():
    assert "navigator.share" not in _fn("copyStockLink") and "clipboard.writeText" in _fn("copyStockLink")


def test_companies_opens_a_clean_list():  # the logo leads to Companies: a sector picked earlier must not stay on
    assert "activeZone = 'ALL';" in _fn("setFilter") and "clearSelects();" in _fn("setFilter")
