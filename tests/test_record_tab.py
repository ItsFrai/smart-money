"""A+ Record tab in web_ui.html: the pure HTML builders, run in Node on fixture data."""

import json
import os
import re
import shutil
import subprocess

import pandas as pd
import pytest

import signal_ledger as sl

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js() -> str:
    html = open(UI, encoding="utf-8").read()
    parts = []
    for pat in (r"^const escHtml = .*$", r"^const isNum = .*$", r"^const fmtPct = .*$", r"^const fmtPrice = .*$"):
        parts.append(re.search(pat, html, re.M).group(0))
    z0 = html.index("const ZONE_COLOR = {")
    parts.append(html[z0 : html.index("};", z0) + 3])
    parts.append("const ZONE_TEXT = {};")
    l0 = html.index("const ZONE_LABEL = {")
    parts.append(html[l0 : html.index("const zoneShort", l0)])
    a = html.index("const REC_HORIZONS")
    parts.append(html[a : html.index("function renderRecordTab()", a)])
    r0 = html.index("function ringBarIndexes(")
    parts.append(html[r0 : html.index("\n}\n", r0) + 3])
    parts.append(
        'const input = JSON.parse(require("fs").readFileSync(0, "utf8"));'
        "const out = {};"
        "out.html = recordTabHtml(input.lg, input.sort || { k: 'signal_date', dir: -1 });"
        "out.rings = input.rings ? [...ringBarIndexes(input.rings.cs, input.rings.signals, input.rings.tf).entries()].map(([i, v]) => [i, v.length]) : null;"
        "out.order = input.lg ? recSortedSignals(input.lg.signals || [], input.sort || { k: 'signal_date', dir: -1 }).map(s => s.ticker) : null;"
        "console.log(JSON.stringify(out));"
    )
    return "\n".join(parts)


def _run(payload: dict) -> dict:
    out = subprocess.run(["node", "-e", _js()], input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def _record(tmp_path, picks_by_day, days_logged=None):
    cal = pd.bdate_range("2026-12-01", "2027-02-26")
    rec = {"ledger": [], "outcomes": [], "days": [], "migrated": False,
           "paths": sl.sibling_paths(str(tmp_path / "signal_ledger.csv")), "held": {"ledger": 0, "outcomes": 0, "days": 0}}
    for d, picks in picks_by_day:
        sl.append_day(rec, d, "x", picks, [p["ticker"] for p in picks] or ["AAA"], "CLEAR", 700.0, cal)
    sl.save_record(rec)
    return str(tmp_path / "signal_ledger.csv")


def _pick(t, zone="4X DCA", conv=80):
    return {"ticker": t, "signal_close": 10, "conviction": conv, "fund_score": 70, "tech_score": 70, "exh_score": 20, "dca_zone": zone}


def _text(html: str) -> str:
    return re.sub(r"<[^>]+>", " ", html)


def test_empty_record_still_shows_the_disclaimer_and_a_clear_empty_state(tmp_path):
    lg = sl.summarize_ledger(str(tmp_path / "signal_ledger.csv"))
    html = _run({"lg": lg})["html"]
    assert "Research, not advice" in html and "Past signals don't predict future results" in html
    assert "No A+ signals logged yet" in html and "Nothing logged yet" in html


def test_missing_ledger_payload_does_not_crash():
    html = _run({"lg": None})["html"]
    assert "Research, not advice" in html and "not available" in html


def test_too_early_state_shows_progress_and_no_results(tmp_path):
    path = _record(tmp_path, [("2026-12-10", [_pick("AAA"), _pick("BBB", "3X DCA")]), ("2026-12-14", [])])
    lg = sl.summarize_ledger(path)
    html = _run({"lg": lg})["html"]
    assert html.count("Too early") >= 4                      # one per horizon card
    assert 'role="progressbar"' in html and "0 of 30" in html and "0 of 10" in html
    assert "Earliest possible first result" in html
    assert "Median excess vs SPY" not in html              # no results before the bar is met
    assert "2 signals logged" in _text(html).replace("  ", " ") or "<strong style=\"color:var(--fg);\">2</strong> signals logged" in html


def test_reportable_state_shows_excess_not_raw_win_rates(tmp_path):
    path = _record(tmp_path, [("2026-12-10", [_pick("AAA")])])
    lg = sl.summarize_ledger(path)
    lg.update({"reportable_90d": True, "n_90d": 41, "dates_90d": 12, "med_excess_90d": 2.5, "med_excess_univ_90d": 1.1,
               "n_univ_90d": 41, "dates_beat_spy_pct_90d": 58.0, "dates_beat_univ_pct_90d": 50.0, "med_excess_ex_top3_90d": -0.4})
    html = _run({"lg": lg})["html"]
    assert "Median excess vs SPY" in html and "+2.5%" in html
    assert "Without the 3 best signals" in html and "-0.4%" in html
    text = _text(html).lower()
    assert "win rate" not in text and "% positive" not in text and "average return" not in text


def test_every_table_cell_has_a_data_label_for_phones(tmp_path):
    path = _record(tmp_path, [("2026-12-10", [_pick("AAA"), _pick("BBB", "2X DCA")])])
    lg = sl.summarize_ledger(path)
    lg.update({"reportable_30d": True, "n_30d": 31, "dates_30d": 11})
    html = _run({"lg": lg})["html"]
    tds = re.findall(r"<td\b[^>]*>", html)
    assert len(tds) > 10
    assert [t for t in tds if "data-label=" not in t] == []


def test_zone_table_lists_the_three_groups(tmp_path):
    path = _record(tmp_path, [("2026-12-10", [_pick("AAA"), _pick("BBB", "3X DCA"), _pick("CCC", "1X DCA")])])
    html = _run({"lg": sl.summarize_ledger(path)})["html"]
    zone_tbl = html[html.index('id="recZoneTable"'):]
    zone_tbl = zone_tbl[: zone_tbl.index("</table>")]
    for label in ("4X DCA", "3X DCA", "2X DCA or lower"):
        assert label in zone_tbl


def test_missed_trading_day_is_listed(tmp_path):
    # 2026-12-11 (Friday) has no check on record
    path = _record(tmp_path, [("2026-12-10", [_pick("AAA")]), ("2026-12-14", [])])
    lg = sl.summarize_ledger(path)
    assert lg["days_missed"] == ["2026-12-11"]
    html = _run({"lg": lg})["html"]
    assert "Missed days:</strong> 2026-12-11" in html


def test_tickers_and_hostile_text_are_escaped(tmp_path):
    path = _record(tmp_path, [("2026-12-10", [_pick("AAA")])])
    lg = sl.summarize_ledger(path)
    lg["signals"][0]["ticker"] = "<img src=x onerror=alert(1)>"
    lg["signals"][0]["dca_zone"] = "<b>4X</b>"
    lg["latest_row_hash"] = "<script>alert(1)</script>"
    lg["repo_url"] = "javascript:alert(1)"
    html = _run({"lg": lg})["html"]
    assert "<img" not in html and "<script" not in html and "<b>4X" not in html
    assert "javascript:" not in html


def test_verify_links_point_at_the_public_repo(tmp_path):
    lg = sl.summarize_ledger(_record(tmp_path, [("2026-12-10", [_pick("AAA")])]))
    html = _run({"lg": lg})["html"]
    for f in ("signal_ledger.csv", "signal_outcomes.csv", "signal_days.csv"):
        assert f"https://github.com/ItsFrai/smart-money/blob/main/data/{f}" in html
        assert f"https://github.com/ItsFrai/smart-money/commits/main/data/{f}" in html
    assert "ledger_verify.py --history" in html


def test_signals_sort_with_blank_values_last():
    sigs = [{"ticker": "A", "signal_date": "2026-12-10", "conviction": 71, "zone_group": "3X", "since_entry": None},
            {"ticker": "B", "signal_date": "2026-12-11", "conviction": 90, "zone_group": "4X", "since_entry": 5.0, "spy_since_entry": 1.0},
            {"ticker": "C", "signal_date": "2026-12-12", "conviction": 80, "zone_group": "2X_or_lower", "since_entry": -3.0, "spy_since_entry": 1.0}]
    lg = {"signals": sigs}
    assert _run({"lg": lg, "sort": {"k": "since_entry", "dir": -1}})["order"] == ["B", "C", "A"]
    assert _run({"lg": lg, "sort": {"k": "since_entry", "dir": 1}})["order"] == ["C", "B", "A"]   # blank stays last
    assert _run({"lg": lg, "sort": {"k": "zone", "dir": -1}})["order"] == ["B", "A", "C"]
    assert _run({"lg": lg, "sort": {"k": "signal_date", "dir": -1}})["order"] == ["C", "B", "A"]


def _weekly(dates):
    return [{"d": d} for d in dates]


def test_ring_goes_on_the_weekly_bar_that_contains_the_signal_date():
    cs = _weekly(["2026-12-04", "2026-12-11", "2026-12-18", "2026-12-25"])
    sigs = [{"signal_date": "2026-12-11"}, {"signal_date": "2026-12-14"}]   # Fri bar itself, and a Monday
    out = _run({"lg": None, "rings": {"cs": cs, "signals": sigs, "tf": "W"}})["rings"]
    assert out == [[1, 1], [2, 1]]


def test_ring_is_skipped_when_the_signal_is_before_the_chart_or_after_it():
    cs = _weekly(["2026-12-04", "2026-12-11"])
    far_before = {"signal_date": "2026-09-01"}
    after = {"signal_date": "2026-12-14"}
    assert _run({"lg": None, "rings": {"cs": cs, "signals": [far_before, after], "tf": "W"}})["rings"] == []


def test_two_signals_on_one_monthly_bar_share_one_ring():
    cs = _weekly(["2026-10-30", "2026-11-30", "2026-12-31"])
    sigs = [{"signal_date": "2026-12-02"}, {"signal_date": "2026-12-20"}]
    assert _run({"lg": None, "rings": {"cs": cs, "signals": sigs, "tf": "M"}})["rings"] == [[2, 2]]


def test_week_comparison_card_shows_three_groups_with_the_caution(tmp_path):
    lg = sl.summarize_ledger(_record(tmp_path, [("2026-12-10", [_pick("AAA"), _pick("BBB")])]))
    lg["signals"][0]["aplus5"] = "yes"
    lg["signals"][1]["aplus5"] = "no"
    html = _run({"lg": lg})["html"]
    tbl = html[html.index('id="recConfirmTable"'):]
    tbl = tbl[: tbl.index("</table>")]
    for label in ("Day one (every signal)", "Still A+ a week later", "Dropped out within a week"):
        assert label in tbl
    assert "not a rule you could have traded" in html
    sig = html[html.index('id="recSignalsTable"'):]
    cells = re.findall(r'data-label="Still A\+ a week later" class="muted">([^<]*)<', sig)
    assert sorted(cells) == ["No", "Yes"]


def test_record_tab_is_hidden_while_show_record_is_off():
    """The tab is switched off in the page (button hidden, route and key ignored) but the builders stay."""
    html = open(UI, encoding="utf-8").read()
    assert re.search(r"^const SHOW_RECORD = false;", html, re.M)
    btn = re.search(r'<button[^>]*data-nav="record"[^>]*>', html).group(0)
    assert " hidden" in btn
    assert "if (tab === 'record' && !SHOW_RECORD) tab = 'pulse';" in html
    assert "normH === '#record' && SHOW_RECORD" in html
    assert "e.key === '3' && SHOW_RECORD" in html
    assert "if (!lg || !SHOW_RECORD)" in html  # status pill
    assert "if (!SHOW_RECORD) return '';" in html  # wiki card
