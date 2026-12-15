"""The Market tab leads with plain sentences (design A, R5)."""
import json, re, shutil, subprocess
from pathlib import Path
import pytest

UI = Path(__file__).resolve().parent.parent / "web_ui.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _run(expr: str):
    html = UI.read_text(encoding="utf-8")
    a = html.index("function regimeSentence(")
    b = html.index("/* One plain-language line that reconciles")
    pre = "\n".join(re.search(p, html, re.M).group(0) for p in (r"^const isNum = .*$", r"^const fmtNum = .*$"))
    out = subprocess.run(["node", "-e", pre + "\n" + html[a:b] + f"\nconsole.log(JSON.stringify({expr}))"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_clear_bear_signal_reads_as_no_warning():
    s = _run("bearSentence({SPY:{state:'CLEAR'},QQQ:{state:'CLEAR'},IWM:{state:'CLEAR'},DIA:{state:'CLEAR'}})")
    assert "No warning" in s


def test_warning_names_the_index_and_is_not_a_trade_signal():
    s = _run("bearSentence({SPY:{state:'WARNING'},QQQ:{state:'CLEAR'},IWM:{state:'BEAR'}})")
    assert s.startswith("SPY is under") and "not a trade signal" in s


def test_regime_and_fear_sentences_use_plain_words():
    r = _run("regimeSentence({state:'Chop'},{},{SPY:{status:'Bullish'},IWM:{status:'Bearish'}})")
    assert "choppy" in r and "the S&P 500 above" in r and "small companies below" in r
    f = _run("fearSentence({score:62,label:'Greed'},{level:15,band:'Calm'})")
    assert "greed (62 out of 100)" in f and "calm" in f


def test_missing_data_does_not_crash():
    assert _run("regimeSentence({},{},{})")
    assert _run("fearSentence({},{})")


def test_iwm_is_information_only():
    s = _run("bearSentence({SPY:{state:'CLEAR'},QQQ:{state:'CLEAR'},DIA:{state:'CLEAR'},IWM:{state:'BEAR'}})")
    assert "No warning" in s
