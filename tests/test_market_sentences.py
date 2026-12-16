"""The Market tab leads with plain sentences (design A, R5)."""
import json, re, shutil, subprocess
from pathlib import Path
import pytest

UI = Path(__file__).resolve().parent.parent / "web_ui.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _run(expr: str):
    html = UI.read_text(encoding="utf-8")
    a = html.index("function pctYearText(")
    b = html.index("function renderPulseSectors(")
    pre = "\n".join(re.search(p, html, re.M).group(0) for p in (r"^const isNum = .*$", r"^const fmtNum = .*$"))
    out = subprocess.run(["node", "-e", pre + "\n" + html[a:b] + f"\nconsole.log(JSON.stringify({expr}))"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_missing_data_does_not_crash():
    assert _run("compDetail({})") == ""


def test_fear_readings_show_what_drove_them_in_plain_words():
    m = _run("compDetail({detail:'-7.3% avg vs 50d SMA'})")
    assert m == "-7.3% vs 50-day average"
    b = _run("compDetail({detail:'SPY -8.2% vs Treasuries (20d)'})")
    assert b == "SPY -8.2% vs Treasuries over 20 days"
    assert "of stocks above 50-day average" in _run("compDetail({detail:'32% of equities above 50d avg'})")


def test_vix_and_breadth_show_one_year_percentile_in_plain_words():
    hi = _run("compDetail({detail:'VIX 22.0 (50d avg 18.0)', pct_1y: 85})")
    assert hi.endswith("Higher than 85% of the past year")
    lo = _run("compDetail({detail:'VIX 12.0', pct_1y: 10})")
    assert lo.endswith("Lower than 90% of the past year")
    assert "past year" not in _run("compDetail({detail:'SPY -1% vs Treasuries (20d)'})")  # other readings unchanged
    assert _run("compDetail({})") == ""


def test_year_percentile_is_display_only_and_correct():
    import pandas as pd
    from macro_pulse import _year_percentile
    ser = pd.Series(range(1, 301), dtype=float)  # rising: today is the highest of the year
    assert _year_percentile(ser, 299) == 100
    assert _year_percentile(ser, 299 - 252 + 100) is not None
    assert _year_percentile(pd.Series([1.0, 2.0, 3.0]), 2) is None  # too little history
    flat_then_low = pd.Series([10.0] * 299 + [1.0])
    assert _year_percentile(flat_then_low, 299) == 0 or _year_percentile(flat_then_low, 299) <= 1


def test_fear_score_uses_only_vix_breadth_and_highs_vs_washout():
    import numpy as np, pandas as pd
    import macro_pulse as mp
    assert abs(mp.SENT_W_VIX + mp.SENT_W_BREADTH + mp.SENT_W_HL - 1.0) < 1e-9
    idx = pd.bdate_range("2025-01-01", periods=320)
    df = pd.DataFrame({f"S{i}": np.linspace(50, 100, 320) * (1 + i / 10) for i in range(6)}, index=idx)
    bench = {"close": pd.DataFrame({"SPY": np.linspace(300, 400, 320), "QQQ": np.linspace(200, 300, 320)}, index=idx)}
    sent, _, _ = mp._eval_sentiment_and_breadth(df, bench, pd.Series(15.0, index=idx))
    now = sent["now"]
    names = [c["name"] for c in now["components"]]
    assert names == ["VIX volatility", "50-day breadth", "Highs vs washout"]
    expect = sum(w * c["score"] for w, c in zip((mp.SENT_W_VIX, mp.SENT_W_BREADTH, mp.SENT_W_HL), now["components"]))
    assert abs(now["score"] - expect) <= 1.0  # components are rounded for display


def test_market_page_has_no_summary_sentences_or_month_end_text():
    html = UI.read_text(encoding="utf-8")
    for gone in ("regimeSentence", "bearSentence", "Could change at month-end", "10-month average at the last month-end", "bearPaceLine"):
        assert gone not in html
    a = html.index("const regimeCard")
    b = html.index("const sectorsCard")
    assert "card-says" not in html[a:b]
    assert "vs_20w_pct" not in html[a:b] and "vs_sma10_pct" not in html[a:b]


def test_vix_row_is_a_green_to_red_scale_with_the_number_and_no_highs_row():
    html = UI.read_text(encoding="utf-8")
    assert "vixScaleHtml(sNow.vix)" in html
    assert "c.name !== 'Highs vs washout'" in html          # hidden, still in the score (macro_pulse unchanged)
    assert "linear-gradient(90deg, var(--vix-calm), var(--z-above), var(--warn))" in html
    a = html.index("function vixScaleHtml(")
    b = html.index("function pctYearText(")
    out = subprocess.run(["node", "-e", html[a:b] + "\nconsole.log(vixScaleHtml(25.4)+'|'+vixScaleHtml(5)+'|'+vixScaleHtml(99))"],
                         capture_output=True, text=True, check=True).stdout
    hi, lo, top = out.split("|")
    assert "left:51" in hi and "25.4" in hi and "Calm" in hi and "Nervous" in hi   # (25.4-10)/30 = 51.3%
    assert "left:0%" in lo and "left:100%" in top                                    # clamped


def test_vix_detail_does_not_repeat_the_level():
    assert _run("compDetail({detail:'VIX 25.4 (50d avg 20.8)', pct_1y: 92})") == "50-day average 20.8 · Higher than 92% of the past year"
