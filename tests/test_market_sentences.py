"""The Market tab is gone; the market sits beside the list until a company is opened (23 Dec). Python sentiment tests stay."""
import json, re, shutil, subprocess
from pathlib import Path
import pytest

UI = Path(__file__).resolve().parent.parent / "web_ui.html"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _run(expr: str):
    html = UI.read_text(encoding="utf-8")
    a = html.index("const MK_IDX")
    b = html.index("function renderMarketStrip(")
    pre = "\n".join(re.search(p, html, re.M).group(0) for p in (r"^const isNum = .*$",))
    pre += "\nconst escHtml = s => String(s); const zoneLabel = z => z; const ZONE_SLUG = {}; const fmtPrice = v => '$' + v;"
    out = subprocess.run(["node", "-e", pre + "\n" + html[a:b] + f"\nconsole.log(JSON.stringify({expr}))"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_market_page_shows_the_index_and_plain_readings():
    p = {"temperature": {"status": "Bearish", "since": "Oct 30, 2026", "indices": {"SPY": {"status": "Bearish"}}},
         "sentiment": {"now": {"score": 19, "label": "Extreme Fear", "vix": 23.8}}, "breadth": {"above_200d_pct": 37.2, "above_50d_pct": 26.0},
         "index_zones": {"SPY": {"zone": "2X DCA", "dd52": -10.6, "price": 728.7}, "QQQ": {"zone": "2X DCA", "dd52": -15.0}},
         "sectors": {"all": [{"label": f"S{i}", "ret_1m": i - 4.0} for i in range(8)]}}
    h = _run("marketStripHtml(input)".replace("input", json.dumps(p)))
    assert "Market mood" in h and "since Oct 30<" in h and "Bearish" in h  # the year is dropped
    assert "<b>19</b><span>out of 100, extreme fear<" in h and "<b>−11%</b> from its 1-year high" in h and "S&P 500" in h
    assert "<b>23.8</b><span>uneasy<" in h and "VIX" in h and "<b>26%</b>" in h and "Nasdaq-100" in h and "Small caps" not in h
    q = _run("marketStripHtml(input, 'QQQ')".replace("input", json.dumps(p)))
    assert "<b>−15%</b>" in q and "−11%" not in q and 'data-idx="QQQ" aria-pressed="true"' in q
    assert "Leading:" not in h and "Sectors" not in h  # sector lead/lag cell removed on request


def test_market_strip_is_empty_without_data():
    assert _run("marketStripHtml(null)") == "" and _run("marketStripHtml({})") == ""


def test_market_tab_and_old_boxes_are_gone():
    html = UI.read_text(encoding="utf-8")
    for gone in ("renderMarketPulse", "vixScaleHtml", "renderPulseSectors", "view-pulse", "Long-term trend", 'data-nav="market"'):
        assert gone not in html, gone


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
