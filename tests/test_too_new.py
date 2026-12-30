"""A stock with under a year of prices shows "Too new to judge" instead of a zone. Its scores don't change."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dca_engine import build_dca_chart_payload, build_universe_directory

HTML = (Path(__file__).resolve().parents[1] / "web_ui.html").read_text(encoding="utf-8")
DATES = pd.bdate_range(end="2030-06-07", periods=600)


def _close():
    c = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, len(DATES)))), index=DATES)
    six_months = c.where(c.index >= DATES[-126])
    return pd.DataFrame({"OLD": c, "NEWCO": six_months})


def test_engine_marks_only_the_young_stock():
    close = _close()
    bench = {k: pd.DataFrame({"SPY": close["OLD"]}) for k in ("open", "high", "low", "close")}
    rows = {r["ticker"]: r for r in build_universe_directory(
        close, close, close, close, bench, pd.DataFrame(), {}, {}, s_vol=close * 0 + 1e6, crypto_ohlcv={})}
    assert rows["NEWCO"]["young"] == 1 and "young" not in rows["OLD"]
    for t, young in (("OLD", None), ("NEWCO", 1)):
        c = close[t].dropna()
        ohlcv = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6})
        meta = build_dca_chart_payload(ohlcv, ticker=t, stock_meta={"ticker": t, "sector": "Energy"})["meta"]
        assert meta.get("young") == young


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_page_says_too_new_and_hides_the_zone():
    def fn(name):
        return re.search(rf"^function {name}\(.*?^}}", HTML, re.M | re.S).group(0)
    start = HTML.index("const ZONE_KEYS = ")
    js = HTML[start:HTML.index("const WIN_RESERVED", start)] + fn("markYoung") + fn("verdictHtml") + """
const UNIVERSE_BY_TK = new Map(), VOL_WORD = {}, WARN_ICON = '', TIP_USUAL = '';
const glanceWarnings = () => [], offHighOf = () => -34, isNum = v => v !== null && v !== undefined;
const d = markYoung({meta: {young: 1, dca_zone: '1X DCA'}, current: {zone: '1X DCA'}, candles: [{z: '1X DCA'}]});
console.log(JSON.stringify([d.current.zone, d.candles[0].z, verdictHtml(d, d.current.zone)]));
"""
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    zone, bar, html = json.loads(r.stdout)
    assert (zone, bar) == ("NEW", "NEW")
    assert "Too new to judge" in html and "Fair price" not in html and "34% below its high so far" in html
