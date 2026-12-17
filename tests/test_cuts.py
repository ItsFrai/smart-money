"""PR "cuts": display-only items removed from web_ui.html. Scoring is untouched (golden test covers that)."""
import pathlib

HTML = (pathlib.Path(__file__).resolve().parent.parent / "web_ui.html").read_text()


def test_removed_items_are_gone():
    for word in ("svExh", "showExh", "lblShowExh", "Daily RSI ${", "Daily 14-day RSI", "Still falling", "${ex.short} ${sc.exhaustion", "Seller exhaustion",
                 "Selling slowing", "<dt>Selling status", "Timing & Exhaustion", "exh-pills mono"):
        assert word not in HTML, word


def test_kept_items_remain():
    # Vs SPY tile is hidden (16 Dec, Fraidoon); its ids stay so the chart code still runs. Bullish divergence note stays
    for word in ("svRs", "svRsTag"):
        assert word in HTML, word


def test_advanced_section_and_quality_timing_lines_are_gone():
    # 17 Dec (Fraidoon): chart is Price + Conviction only; the Advanced section is deleted, not moved.
    for word in ("lblShowFund", "lblShowTech", "advDetails", "Advanced:", 'value="tech_score"', 'value="score"', "btnCopyTickers", "Copy tickers", "scoreAverages", "scoreAvgHtml", "score-avg", "Averages table"):
        assert word not in HTML, word


def test_how_cards_still_have_wiki_entries():
    import re
    keys = set(re.findall(r'data-wiki="([a-z0-9]+)"', HTML))
    m = re.search(r"const HOW_CARD_FOR = \{(.*?)\};", HTML, re.S)
    mapped = set(re.findall(r"(\w+):", m.group(1)))
    assert keys - {"playbook"} <= mapped, keys - mapped  # playbook scrolls to the page top on purpose


def test_meets_all_checks_badge_is_hidden():
    # Display only: the A+ rule, ledger and chart dots are untouched; the words no longer show anywhere.
    for word in ("Meets all checks", "Newly meets all checks", 'data-f="APLUS"'):
        assert word not in HTML, word
    assert "function isFullAplus" in HTML  # the rule itself stays


def test_list_has_no_new_triggers_or_selling_filters_or_selling_sort():
    for word in ('data-f="TRIG"', 'data-f="EXH"', "New triggers (5d)", "Selling exhausted", 'value="exhaustion_score"',
                 "btnMoreFilters", "New Selling Exhausted"):
        assert word not in HTML, word
    # no "New ..." trigger badges anywhere (Fraidoon, 16 Dec); the trigger data stays in the payload
    for word in ("trigBadgeHtml", "TRIG_LABEL", "New Deep discount", "New Discount", "New 5-day signal crossing"):
        assert word not in HTML, word
