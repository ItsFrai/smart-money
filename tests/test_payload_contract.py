"""
The live site gets a slimmed payload (build_static_site.py), the local app gets everything.
A field the UI reads must survive the slimming, or it works locally and vanishes online.
"""

import json
import math
import os
import re

import pandas as pd

import build_static_site as bss
import dca_engine as de
from synthetic import daily_universe, screener_rows

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")


def _row_fields_read_by_ui() -> set[str]:
    """Fields the stock table, filters and rail read from a row (`u.x` / `s.x` in web_ui.html)."""
    html = open(UI, encoding="utf-8").read()
    return set(re.findall(r"\b[us]\.([a-z_][a-z0-9_]*)", html))


def _directory(tmp_path, monkeypatch) -> list[dict]:
    monkeypatch.setattr(de, "DATA_DIR", str(tmp_path))
    tickers, f, bench = daily_universe(12)
    return de.build_universe_directory(
        f["open"], f["high"], f["low"], f["close"], bench, pd.DataFrame(),
        {t: "Information Technology" for t in tickers}, screener_rows(tickers),
        s_vol=f["volume"], crypto_ohlcv={},
    )


def test_ui_row_fields_are_not_omitted_from_the_directory():
    assert _row_fields_read_by_ui() & set(bss.DIR_OMIT_KEYS) == set()


def test_ui_row_fields_survive_the_lean_directory(tmp_path, monkeypatch):
    reads = _row_fields_read_by_ui()
    for d in _directory(tmp_path, monkeypatch):
        lean = bss._lean_dir_item(d)
        lost = {k for k in reads & set(d) if k not in lean and d[k] not in (None, "", [], False)}
        lost.discard("earnings")  # dropped on purpose unless the report is within 12 days
        assert lost == set(), (d["ticker"], lost)


def test_static_json_is_strict(tmp_path):
    path = tmp_path / "out.json"
    bss._write_json(str(path), {"a": math.nan, "b": [math.inf, -math.inf, 1.5], "c": {"d": math.nan}})
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert data == {"a": None, "b": [None, None, 1.5], "c": {"d": None}}


def test_lean_stock_keeps_listed_keys_and_drops_empties():
    item = {"ticker": "AAA", "score": 71, "roic": None, "value_trap": False, "not_listed": 1, "exhaustion_signals": []}
    assert bss._lean_stock_item(item) == {"ticker": "AAA", "score": 71}


def test_directory_row_carries_vs_self_val_and_it_survives_slimming(tmp_path, monkeypatch):
    monkeypatch.setattr(de, "DATA_DIR", str(tmp_path))
    tickers, f, bench = daily_universe(6)
    rows = screener_rows(tickers)
    rows[tickers[0]]["vs_self_val"] = -41.234
    rows[tickers[1]]["vs_self_val"] = float("nan")
    d = {e["ticker"]: e for e in de.build_universe_directory(
        f["open"], f["high"], f["low"], f["close"], bench, pd.DataFrame(),
        {t: "Information Technology" for t in tickers}, rows, s_vol=f["volume"], crypto_ohlcv={})}
    assert d[tickers[0]]["vs_self_val"] == -41.2
    assert d[tickers[1]]["vs_self_val"] is None  # NaN never reaches the JSON
    assert d[tickers[2]]["vs_self_val"] is None
    assert bss._lean_dir_item(d[tickers[0]])["vs_self_val"] == -41.2
    assert "vs_self_val" not in bss._lean_dir_item(d[tickers[2]])


def test_loss_years_4y_counts_negative_net_income_in_the_last_four_years():
    rows = [{"ni": -5}, {"ni": -1}, {"ni": 3}, {"ni": -2}, {"ni": 7}]
    assert de.loss_years_4y(rows) == 2  # only the last four periods count
    assert de.loss_years_4y([{"ni": None}, {"ni": 5}]) == 0
    assert de.loss_years_4y(None) == 0


def test_lean_stock_keeps_loss_years_only_when_set():
    assert bss._lean_stock_item({"ticker": "A", "loss_years_4y": 2})["loss_years_4y"] == 2
    assert "loss_years_4y" not in bss._lean_stock_item({"ticker": "A"})


def test_new_row_fields_stay_inside_the_bootstrap_size_budget():
    """bootstrap.json was ~1.34 MB with a 1.5 MB ceiling. Two small numbers per row must stay far below the headroom."""
    per_row = len(json.dumps({"vs_self_val": -41.2, "loss_years_4y": 2}, separators=(",", ":")))
    rows_upper_bound = 3000  # the universe is well under this
    assert per_row * rows_upper_bound < 150_000  # headroom is about 160 KB


# Fields the page never reads, dropped from bootstrap.json in the 17 Dec cleanup. They stay in screener_data.json.
UNUSED_STOCK_FIELDS = (
    "score_parts", "exhaustion_parts", "exhaustion_signals", "exhaustion_capped", "rev_trend_90d_y1",
    "fwd_eps_growth", "fwd_eps_g_y1", "dca_zone_m", "dca_mult_m", "location_score", "net_debt_ebitda",
    "op_mgn_trend", "op_mgn", "fcf_yield", "fcf_to_ni", "roic_4y_med", "roe", "pb_ratio", "supp_6m",
    "tech_score", "daily_rsi", "eps_beat_4q", "eps_beat_n", "conviction_cap_reason", "score_cap_reason",
    "new_trigger", "trigger_reason",
)
UNUSED_DIR_FIELDS = ("daily_rsi", "tech_score", "w_rsi", "exhaustion_capped", "trigger_reason", "new_trigger",
                     "conviction_cap_reason")


def test_unused_fields_are_not_read_by_the_page_and_not_shipped():
    html = open(UI, encoding="utf-8").read()
    for k in set(UNUSED_STOCK_FIELDS) | set(UNUSED_DIR_FIELDS):
        assert not re.search(rf"\b{k}\b", html), f"web_ui.html reads {k}: keep it in the payload"
    assert set(UNUSED_STOCK_FIELDS) & set(bss.LEAN_STOCK_KEYS) == set()
    assert set(UNUSED_DIR_FIELDS) <= set(bss.DIR_OMIT_KEYS)
    item = _lean_stock_row()
    lean = bss._lean_stock_item(item)
    assert set(lean) & set(UNUSED_STOCK_FIELDS) == set()
    assert {"ticker", "roic", "fwd_pe", "conviction", "qualified_setup", "price"} <= set(lean)  # the quality gate reads these


def test_peer_fields_are_kept_on_purpose():
    # The Value score uses peers, so the numbers stay in the payload even though the page hides them.
    assert {"peer_group", "vs_peers_pe"} <= set(bss.LEAN_STOCK_KEYS)


def test_valuation_table_is_sent_once():
    # The page reads it from the stock's own file (`meta`), so the list copy would only add weight.
    assert "val_bands" not in bss._lean_stock_item({"ticker": "A", "val_bands": [{"name": "P/E", "val": 20}]})
    html = open(UI, encoding="utf-8").read()
    assert set(re.findall(r"(\w+)\.val_bands", html)) | set(re.findall(r"\((\w+) \|\| \{\}\)\.val_bands", html)) == {"m"}


def _lean_stock_row() -> dict:
    row = {k: 1 for k in bss.LEAN_STOCK_KEYS if k != "earnings"}
    row.update({k: 1 for k in UNUSED_STOCK_FIELDS})
    return row


def test_stock_row_fields_the_list_reads_stay_in_the_lean_stock():
    for k in ("fcf_neg_last", "sh_yoy", "strong_setup", "vol_lbl", "loss_years_4y", "dilution_warning", "vs_self_val"):
        assert k in bss.LEAN_STOCK_KEYS, k
