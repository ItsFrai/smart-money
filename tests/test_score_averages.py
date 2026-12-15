"""Score averages table: the payload fields (Python) and the pure builders in web_ui.html (Node, skipped without Node)."""

import json
import os
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

import dca_engine as de  # noqa: E402

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")


def _payload(etf=False):
    from tests.synthetic import daily_universe, fundamentals, screener_rows

    tickers, f, _bench = daily_universe(8)
    tk = tickers[1]
    ohlcv = pd.DataFrame({k: f[k][tk] for k in ("open", "high", "low", "close", "volume")}).dropna(subset=["close"])
    meta = dict(screener_rows(tickers)[tk], sector="Index ETF" if etf else "Information Technology",
                qualified_setup=False, cyclical_trap=False, value_trap=False)
    val_df = pd.DataFrame({"sector_yf": ["Technology"], "fcf_yield": [0.04], "net_debt_ebitda": [1.0],
                           "rev_growth_live": [0.1], "fwd_eps_growth": [0.1], "op_margin_live": [0.2],
                           "trail_pe": [25.0], "fwd_pe": [20.0]}, index=[tk])
    fund = fundamentals([tk])
    p = de.build_dca_chart_payload(ohlcv, tk, tf="W", years=5, stock_meta=meta, fund_df=fund, val_df=val_df)
    return p, tk, fund


def test_last_daily_point_carries_history_scores_and_matches_the_chart_path():
    p, tk, fund = _payload()
    ds = p["daily_score_series"]
    assert p["quality_grade"] not in ("ETF / Custom", "Crypto")
    last = ds[-1]
    assert "fund_hist" in last and "conv_hist" in last
    assert all("fund_hist" not in r and "conv_hist" not in r for r in ds[:-1])
    # fund_hist is the same number compute_pit_fund_for_dates gives for that date
    from tests.synthetic import daily_universe
    _t, f, _b = daily_universe(8)
    d_idx = pd.DatetimeIndex(pd.to_datetime([r["d"] for r in ds]))
    wk = pd.DataFrame({"c": f["close"][tk].dropna()}).resample("W-FRI").last().dropna()
    pit_f, _tr = de.compute_pit_fund_for_dates(ticker=tk, target_dates=d_idx[-1:], w_dates=wk.index,
                                               w_close=wk["c"].values, sector=p["meta"].get("sector", "Information Technology"),
                                               fund_df=fund)
    if np.isfinite(pit_f[0]):
        assert last["fund_hist"] == int(pit_f[0])
    # live fields are still the live scores
    assert last["fund_mode"] == "live"
    assert last["conv"] is not None


def test_etf_payload_has_neither_field():
    p, _tk, _f = _payload(etf=True)
    last = p["daily_score_series"][-1]
    assert "fund_hist" not in last and "conv_hist" not in last
    assert last["fund_mode"] == "tech_only"


# ---------------- Node: scoreAverages / scoreAvgHtml ----------------
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js_prefix() -> str:
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(pat, html, re.M).group(0) for pat in (r"^const escHtml = .*$", r"^const isNum = .*$")]
    parts.append(re.search(r"^const SCORE_AVG_WINDOWS = .*$", html, re.M).group(0))
    for name in ("scoreAverages", "scoreAvgHtml"):
        i = html.index(f"function {name}(")
        parts.append(html[i : html.index("\n}\n", i) + 3])
    return "\n".join(parts)


def _run(expr: str, payload):
    js = _js_prefix() + f'\nconst input = JSON.parse(require("fs").readFileSync(0, "utf8"));\nconsole.log(JSON.stringify({expr}));'
    r = subprocess.run(["node", "-e", js], input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _series(n=252, conv=None, fund=None, tech=None, exh=None, last_hist=None):
    out = []
    for i in range(n):
        out.append({"d": f"2026-01-{i:03d}", "conv": conv(i) if conv else 50, "fund": fund(i) if fund else 50,
                    "tech": tech(i) if tech else 40, "exh": exh(i) if exh else 10, "fund_mode": "pit"})
    if last_hist:
        out[-1].update(last_hist)
    return out


@needs_node
def test_window_means_and_last_bar_uses_history_version():
    s = _series(conv=lambda i: i % 100, last_hist={"conv_hist": 77, "fund_hist": 61})
    s[-1]["conv"], s[-1]["fund"] = 5, 5  # live values must be ignored for the last bar
    a = _run("scoreAverages(input)", s)
    vals = [(i % 100) for i in range(252)]
    vals[-1] = 77
    assert a["conv"]["now"] == 77
    assert a["conv"]["w5"] == round(sum(vals[-5:]) / 5)
    assert a["conv"]["w21"] == round(sum(vals[-21:]) / 21)
    assert a["conv"]["w126"] == round(sum(vals[-126:]) / 126)
    assert a["conv"]["w252"] == round(sum(vals) / 252)
    assert a["fund"]["now"] == 61


@needs_node
def test_mostly_null_window_gives_null():
    s = _series(conv=lambda i: None if i < 240 else 50)
    a = _run("scoreAverages(input)", s)
    assert a["conv"]["w5"] == 50 and a["conv"]["w252"] is None


@needs_node
def test_etf_gives_only_timing_and_selling_rows():
    s = _series()  # an ETF still has a Conviction number (tech only), but no Quality: it must not be shown
    for r in s:
        r["fund_mode"] = "tech_only"
    html = _run("scoreAvgHtml(scoreAverages(input))", s)
    assert "Timing" in html and "Seller exhaustion" in html
    assert "Conviction" not in html and "Quality" not in html


@needs_node
def test_arrows_only_at_the_gap_and_no_hex_colours():
    # now = 50 everywhere, except tech: now 40 vs avg 40+3 -> arrow; selling gap of 1 -> arrow
    s = _series(tech=lambda i: 43 if i < 251 else 40, exh=lambda i: 10 if i < 251 else 9,
                last_hist={"conv_hist": 52, "fund_hist": 50})
    a = _run("scoreAverages(input)", s)
    html = _run("scoreAvgHtml(scoreAverages(input))", s)
    assert a["tech"]["w252"] == 43
    assert "▼" in html and "▲" not in html.split("Timing")[0]
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", html)
    assert "tabular-nums" not in html
    # conv now 52 vs avg 50 -> gap 2 < 3 -> no arrow in the Conviction row
    conv_row = html.split("Conviction")[1].split("</tr>")[0]
    assert "▲" not in conv_row and "▼" not in conv_row


@needs_node
def test_column_headings_say_average():
    html = _run("scoreAvgHtml(scoreAverages(input))", _series())
    for label in ("Past week average", "Past month average", "6-month average", "1-year average"):
        assert label in html
    assert ">Past week<" not in html
