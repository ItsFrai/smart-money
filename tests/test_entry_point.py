"""The entry zone price and "Is this an entry point?"."""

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


def _js(expr, universe="[]", spy="-5"):
    if shutil.which("node") is None:
        pytest.skip("needs Node")
    block = HTML[HTML.index('// "Is this an entry point?"') : HTML.index("function verdictHtml")]
    stubs = (f"const UNIVERSE_BY_TK=new Map({universe}.map(u=>[u.ticker,u])), BOOT={{pulse:{{index_zones:{{SPY:{{dd52:{spy}}}}}}}}};"
             "const glanceIsFund=d=>!d.fund, fmtPrice=v=>'$'+v.toFixed(2), escHtml=s=>String(s), zoneLabel=z=>z;")
    r = subprocess.run(["node", "-e", stubs + block + f"console.log(JSON.stringify({expr}))"], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_the_states():
    got = _js("[entryState({dca_zone:'4X DCA'}, undefined), entryState({dca_zone:'1X DCA'}, 50),"
              " entryState({dca_zone:'1X DCA'}, null), entryState({dca_zone:'1X DCA'}, undefined)]")
    assert got == ["in", "wait", "far", "unknown"]


ROWS = json.dumps([{"ticker": "W", "dca_zone": "3X DCA"}, {"ticker": "D", "dca_zone": "4X DCA", "vol_lbl": "s"}])


def _d(t, meta="{}"):
    return f"{{ticker:'{t}',current:{{price:141.83}},meta:{meta}}}"


def test_the_section_and_the_numbers_never_show_without_the_note():
    wait, far, unknown, inside, fund, stranger, tag, tag_in = _js(
        f"[entryHtml({_d('W', '{entry_at:135.9}')}), entryHtml({_d('W', '{entry_at:null}')}), entryHtml({_d('W')}),"
        f" entryHtml({_d('D')}), entryHtml({{ticker:'W',fund:1,meta:{{}}}}), entryHtml({_d('ZZ')}),"
        f" entryTagHtml({_d('W', '{entry_at:135.9}')}), entryTagHtml({_d('D')})]", ROWS, "-4.99")
    assert "starts near $135, about 4% lower" in wait and "Entry zone under $135" in tag
    assert "far above its entry zone" in far and "far above" not in unknown and "Not yet." in unknown
    assert "Yes, it's in the entry zone." in inside and "In the entry zone" in tag_in
    assert "4.9% down" in wait and fund == "" and stranger == ""
    for html in (wait, far, unknown, inside):
        assert "out of 100 past weeks" in html and "Weaker since 2021" in html and "Research, not advice." in html
        assert "Good entry" not in html and "Great" not in html
        assert not re.search(r"\b(buy|you should|put in)\b", html, re.I)


@pytest.mark.parametrize("spy,lit", [("-4.99", 35), ("-5", 49), ("-9.99", 49), ("-10", 68), ("undefined", None)])
def test_the_lit_column_follows_the_sp500(spy, lit):
    html = _js(f"entryHtml({_d('W')})", ROWS, spy)
    got = re.findall(r'<td class="me">(\d+)</td>', html)
    assert (int(got[0]) if got else None) == lit
