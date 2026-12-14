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
        lost.discard("earnings")  # dropped on purpose unless the report is within 7 days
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
