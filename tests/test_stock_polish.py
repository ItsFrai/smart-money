"""16 Dec polish pass: removed bits stay removed, list pages in 300s, How page cards do not stretch."""
import pathlib

HTML = (pathlib.Path(__file__).resolve().parent.parent / "web_ui.html").read_text(encoding="utf-8")


def test_removed_items_stay_removed():
    for gone in ('id="btnToggleTraps"', 'data-nav="watch"', 'id="btnViewAllSetups"', "4Y Margin Trend",
                 "Buybacks / Dilution", "Conviction cap active", "Profitable, growing companies",
                 "Stocks above 50-day avg", "<dt>All-checks dots</dt>"):
        assert gone not in HTML, gone
    assert 'id="lblShowAplus" hidden' in HTML


def test_list_pages_in_chunks_instead_of_a_hard_cap():
    assert "TABLE_PAGE = 300" in HTML and "btnShowMore" in HTML and "tableLimit += TABLE_PAGE" in HTML
    assert "TABLE_LIMIT" not in HTML


def test_how_cards_are_columns_not_stretched_grid_rows():
    assert ".how-cards { columns: 2 340px;" in HTML


def test_labels_on_market_and_vs_spy():
    assert "(20-week)" not in HTML and "(10-month)" not in HTML  # Market boxes removed 17 Dec
    assert "over ${chartYears}Y" in HTML


def test_no_leftover_reference_to_removed_dilution_chip():
    assert "hasHighDil" not in HTML


def test_no_quality_or_timing_cards_on_the_stock_page():
    assert "qualityCard" not in HTML and "timingCard" not in HTML and "fvPanel" not in HTML


def test_live_review_fixes():
    assert ".chk-pill[hidden] { display: none; }" in HTML
    assert "Advanced: scores and timing" not in HTML
    assert "view-pulse" not in HTML
    assert 'id="lblShowRsSpy" hidden' in HTML and ".sp-stat[hidden] { display: none; }" in HTML
    assert "<dt>Vs SPY</dt>" not in HTML
