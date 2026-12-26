"""The "good entry" price and the four states of "Is this a great entry point?"."""

import json
import os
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


def test_the_price_is_deep_discount_and_40_off_and_nothing_higher_is():
    rng = np.random.default_rng(3)
    df = _ohlcv(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.03, 700))))
    at = de.entry_price(df)
    cap = 0.6 * df.close.iloc[-252:].max()
    assert at is not None and at <= min(cap, df.close.iloc[-1]) + 1e-9
    assert _zone_at(df, at) == "4X DCA"
    higher = at * 1.0015  # just above it
    assert higher > min(cap, df.close.iloc[-1]) or _zone_at(df, higher) != "4X DCA"


def test_no_price_when_it_is_too_far_or_history_is_short():
    steady = _ohlcv(np.linspace(20, 100, 700))
    assert de.entry_price(steady) is None or de.entry_price(steady) >= 40  # never below 40% of today
    assert de.entry_price(_ohlcv(np.linspace(20, 100, 100))) is None


def _js(expr, universe="[]", spy="-5"):
    if shutil.which("node") is None:
        pytest.skip("needs Node")
    block = HTML[HTML.index('// "Is this a great entry point?"') : HTML.index("function verdictHtml")]
    stubs = (f"const UNIVERSE_BY_TK=new Map({universe}.map(u=>[u.ticker,u])), BOOT={{pulse:{{index_zones:{{SPY:{{dd52:{spy}}}}}}}}};"
             "const glanceIsFund=d=>!d.fund, fmtPrice=v=>'$'+v.toFixed(2), escHtml=s=>String(s), zoneLabel=z=>z, VOL_WORD={s:'Steady',n:'Normal',v:'Volatile'};")
    r = subprocess.run(["node", "-e", stubs + block + f"console.log(JSON.stringify({expr}))"], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def test_the_states_and_their_exact_edges():
    good = "{dca_zone:'4X DCA',dd52:-40,vol_lbl:'v'}"
    got = _js(f"[entryState({good},-10), entryState({good},-9.9), entryState({good},undefined),"
              f"entryState({{...{good},dd52:-39.9}},-20,50), entryState({{...{good},dca_zone:'3X DCA'}},-20,50),"
              f"entryState({{...{good},dd52:-39.9}},-20,null), entryState({{...{good},vol_lbl:'n'}},-20,50), entryState(undefined,-20,50)]")
    assert got == ["great", "good", "good", "wait", "wait", "no", "no", "no"]


def test_the_section_says_what_it_should_and_never_shows_odds_without_the_note():
    rows = json.dumps([{"ticker": "W", "dca_zone": "3X DCA", "dd52": -39.6, "vol_lbl": "v"},
                       {"ticker": "S", "dca_zone": "4X DCA", "dd52": -60, "vol_lbl": "s"},
                       {"ticker": "OLD", "dca_zone": "4X DCA", "dd52": -60}])
    d = lambda t, m: f"{{ticker:'{t}',current:{{price:141.83}},meta:{m}}}"
    wait, far, unknown, steady, old, fund, tag = _js(
        f"[entryHtml({d('W', '{entry_at:135.9}')}), entryHtml({d('W', '{entry_at:null}')}), entryHtml({d('W', '{}')}),"
        f" entryHtml({d('S', '{}')}), entryHtml({d('OLD', '{}')}), entryHtml({{ticker:'W',fund:1,meta:{{}}}}), entryTagHtml({d('W', '{entry_at:135.9}')})]", rows, "-9.96")
    assert "near $135, about 4% lower" in wait and "Good entry under $135" in tag
    assert "39.6% below" in wait and "9.9% down" in wait  # an unmet line never rounds up to its limit
    assert "far from the prices" in far and "far from the prices" not in unknown and "Not yet." in unknown
    assert "only counts volatile" in steady and old == "" and fund == ""
    for html in (wait, far, unknown, steady):
        assert "not just this one: out of 100 past buys" in html and "Weaker since 2021" in html and "Research, not advice." in html
