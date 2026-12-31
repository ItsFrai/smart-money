"""The Deep discount price and "Past buys at a discount"."""

import json
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import dca_engine as de

HTML = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html"), encoding="utf-8").read()


def _ohlcv(close):
    c = pd.Series(close, index=pd.bdate_range("2021-01-04", periods=len(close)), dtype=float)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6})


def _zone_at(df, price):
    w = de.resample_ohlcv(df.open, df.high, df.low, df.close, df.volume, "W")
    w.iloc[-1, w.columns.get_loc("close")] = price
    return de.compute_candle_zones(w, "W")["zone"].iloc[-1]


def _check(df):
    at = de.entry_price(df)
    assert at is not None and at <= df.close.iloc[-1] + 1e-9
    assert _zone_at(df, at) == "4X DCA" and _zone_at(df, np.floor(at * 100) / 100) == "4X DCA"
    if at < df.close.iloc[-1]:
        assert _zone_at(df, at * 1.0015) != "4X DCA"  # just above it


def test_the_price_is_the_highest_deep_discount_one_for_calm_and_wild_stocks():
    for vol in (0.012, 0.03):
        rng = np.random.default_rng(3)
        _check(_ohlcv(100 * np.exp(np.cumsum(rng.normal(0.0004, vol, 700)))))


def test_no_price_when_it_is_too_far_or_history_is_short():
    assert de.entry_price(_ohlcv(np.concatenate([np.full(600, 10.0), np.linspace(10, 200, 60)]))) is None
    assert de.entry_price(_ohlcv(np.linspace(20, 100, 50))) is None  # under 14 weeks


def _js(expr, universe="[]", spy="-5", behind=0):
    if shutil.which("node") is None:
        pytest.skip("needs Node")
    block = HTML[HTML.index('// "Past buys at a discount"') : HTML.index("function verdictHtml")]
    stubs = (f"const UNIVERSE_BY_TK=new Map({universe}.map(u=>[u.ticker,u])), BOOT={{pulse:{{index_zones:{{SPY:{{dd52:{spy}}}}}}}}};"
             "const glanceIsFund=d=>!d.fund, fmtPrice=v=>'$'+v.toFixed(2), escHtml=s=>String(s), zoneLabel=z=>({'4X DCA':'Deep discount','3X DCA':'Discount'})[z]||z, sessionsBehind=()=>" + str(behind) + ","
             " fmtDay=d=>d, fmtMonthYear=d=>new Date(d+'T12:00:00Z').toLocaleDateString('en-US',{month:'short',year:'numeric'});")
    r = subprocess.run(["node", "-e", stubs + block + f"console.log(JSON.stringify({expr}))"], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_the_states():
    got = _js("[entryState({dca_zone:'4X DCA'}, undefined), entryState({dca_zone:'1X DCA'}, 50),"
              " entryState({dca_zone:'1X DCA'}, null), entryState({dca_zone:'1X DCA'}, undefined)]")
    assert got == ["in", "wait", "far", "unknown"]


ROWS = json.dumps([{"ticker": "W", "dca_zone": "3X DCA"}, {"ticker": "D", "dca_zone": "4X DCA", "vol_lbl": "s"}])


def _d(t, meta="{}"):
    return f"{{ticker:'{t}',current:{{price:141.83}},meta:{meta}}}"


def _weeks(deep, n=80):
    """n finished Friday weeks priced 100, 101, ...; the listed ones are Deep discount."""
    days = pd.date_range("2024-01-05", periods=n, freq="W-FRI")
    return json.dumps([{"d": str(d.date()), "c": 100 + i, "z": "4X DCA" if i in deep else "1X DCA"} for i, d in enumerate(days)])


def test_each_stretch_counts_every_deep_week_and_dashes_what_has_not_happened():
    got = _js(f"entryHistory({_weeks({2, 3, 16, 30, 75})})")
    assert [p["n"] for p in got] == [1, 1, 3]  # 16 is 13 weeks after 3, so same stretch; 30 is 14 after 16
    assert got[0]["r"] == [None, None, None]
    first = got[2]
    buys = [102, 103, 116]
    assert first["c"] == pytest.approx(3 / sum(1 / c for c in buys))  # equal dollars
    assert first["r"] == pytest.approx([sum((c + k) / c * 100 - 100 for c in buys) / 3 for k in (13, 26, 52)])
    late = _js(f"entryHistory({_weeks({20, 30})})")[0]  # week 20 has a 1-year result, week 30 not yet
    assert late["n"] == 2 and late["r"][1] is not None and late["r"][2] is None


def test_discount_weeks_count_apart_from_deep_ones():
    cs = _weeks({20, 23}).replace('"z": "1X DCA"', '"z": "3X DCA"', 22)  # weeks 0-19, 21, 22 Discount
    deep, disc = _js(f"[entryHistory({cs}), entryHistory({cs}, '3X DCA')]")
    assert [(p["n"], p["span"]) for p in deep] == [(2, 4)] and [(p["n"], p["span"]) for p in disc] == [(22, 23)]
    html = _js(f"entryHtml({{ticker:'D',current:{{price:141}},meta:{{}},candles:{cs}}})", ROWS)
    assert 'id="ez-deep" checked' in html and "2 of 4 weeks" in html and "22 of 23 weeks" in html
    assert "every week it was in Discount" in html and "A smaller dip than Deep discount." in html


def test_the_running_week_never_contradicts_the_line_above():
    # Deep for the first time, week not over: no rows, and no "has not been in Deep discount".
    html = _js(f"entryHtml({{ticker:'D',current:{{price:179}},meta:{{}},candles:{_weeks({79})},daily_score_series:[{{d:'2025-07-09'}}]}})", ROWS, behind=2)
    assert "first week in Deep discount since Jan 2024" in html and "has not been in Deep discount" not in html
    assert "has not been in Discount at any time" in html and "<li>" not in html


def test_a_redraw_keeps_the_discount_choice():
    if shutil.which("node") is None:
        pytest.skip("needs Node")
    fn = HTML[HTML.index("function renderGlance(d)") : HTML.index("/* ==================== 2x2 ANALYSIS GRID")]
    js = """const radio = {checked: false}; let has = true, picked = true;
const el = {querySelector: s => !has ? null : s.endsWith(':checked') ? (picked ? radio : null) : radio, set innerHTML(v) {}};
const document = {getElementById: () => el}, glanceHtml = () => '';""" + fn + """
const run = () => { radio.checked = false; renderGlance({}); return radio.checked; };
const kept = run(); picked = false; const deep = run(); has = false; const fresh = run();
console.log(JSON.stringify([kept, deep, fresh]));"""
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout) == [True, False, False]


def test_the_section_is_about_this_stock_only():
    hit, none, wait, far, unknown, fund, tag, tag_in = _js(
        f"[entryHtml({{ticker:'D',current:{{price:141}},meta:{{}},candles:{_weeks({20})}}}), entryHtml({{ticker:'W',current:{{}},meta:{{}},candles:{_weeks(set())}}}),"
        f" entryHtml({_d('W', '{entry_at:135.9}')}), entryHtml({_d('W', '{entry_at:null}')}), entryHtml({_d('W')}),"
        f" entryHtml({{ticker:'W',fund:1,meta:{{}}}}), entryTagHtml({_d('W', '{entry_at:135.9}')}), entryTagHtml({_d('D')})]", ROWS)
    assert "If you bought every week it was in Deep discount" in hit and "1 week · avg $120.00" in hit
    assert "<dt>Now</dt><dd class=\"gain\">+18%</dd>" in hit
    assert "It's in Deep discount now." in hit and "+11%" in hit and "not odds" in hit and "Research, not advice." in hit
    assert "has not been in Deep discount at any time since Jan 2024" in none and "a dash means" not in none  # no rows, no footnote
    assert "Deep discount starts near $135, about 4% lower" in wait and "far below today's price" in far and "entry-say" not in unknown
    assert "Deep discount under $135" in tag and tag_in == "" and fund == ""
    for html in (hit, none, wait, far, tag):
        assert "entry zone" not in html.lower()
        assert "S&P" not in html and "out of 100" not in html
        assert not re.search(r"\b(buy|you should|put in)\b", html, re.I)


def test_the_fast_search_agrees_with_the_zone_formula_from_the_first_zoned_week():
    """`entry_price` uses the one-week shortcut; this holds it to `compute_candle_zones`, new listings included."""
    found = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        days = int(rng.integers(66, 130)) if seed % 2 else 700  # 14 to 26 weeks, or years
        df = _ohlcv(100 * np.exp(np.cumsum(rng.normal(-0.002, 0.04, days))))
        if de.entry_price(df) is not None:
            _check(df)
            found += 1
    assert found > 10


def test_the_monthly_shortcut_gives_the_same_candles():
    rng = np.random.default_rng(5)
    df = _ohlcv(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, 900))))
    full = de.build_dca_chart_payload(df, "T", tf="M", years=10.0, stock_meta={})
    short = de.build_dca_chart_payload(df, "T", tf="M", years=10.0, candles_only=True)
    assert short == {"candles": full["candles"]}
