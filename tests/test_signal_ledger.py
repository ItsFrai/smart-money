"""The signal ledger is an append-only record: these tests make sure nothing can silently erase it."""

import os

import pandas as pd
import pytest

import signal_ledger as sl

HEADER = ",".join(sl.LEDGER_COLUMNS)
ROW_A = "2026-12-11,AAA,12.8,79,77,82,24,4X DCA,CLEAR,705.29,,,,,,,,,,open"
ROW_B = "2026-12-11,BBB,57.86,78,85,70,24,3X DCA,CLEAR,705.29,,,,,,,,,,open"


def _write(path, *lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_missing_or_empty_file_is_a_new_empty_ledger(tmp_path):
    assert sl._load_ledger_df(str(tmp_path / "none.csv")).empty
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert sl._load_ledger_df(str(empty)).empty


def test_unreadable_ledger_raises_and_is_left_untouched(tmp_path):
    # One half-written line (an unclosed quote) used to make the loader return an empty
    # table, which the next save then wrote over the whole history.
    path = _write(tmp_path / "ledger.csv", HEADER, ROW_A, ROW_B, '2026-12-12,"BROKEN,1,2')
    before = path.read_bytes()
    with pytest.raises(sl.LedgerReadError):
        sl._load_ledger_df(str(path))
    assert path.read_bytes() == before


def test_ledger_without_key_columns_raises(tmp_path):
    path = _write(tmp_path / "ledger.csv", "foo,bar", "1,2")
    with pytest.raises(sl.LedgerReadError):
        sl._load_ledger_df(str(path))


def test_old_ledger_gets_new_columns_as_blank(tmp_path):
    path = _write(tmp_path / "ledger.csv", "entry_date,ticker,entry_price", "2026-12-11,AAA,12.8")
    df = sl._load_ledger_df(str(path))
    assert list(df.columns) == sl.LEDGER_COLUMNS
    assert df.loc[0, "ticker"] == "AAA"


def test_save_refuses_to_drop_rows(tmp_path):
    path = _write(tmp_path / "ledger.csv", HEADER, ROW_A, ROW_B)
    before = path.read_bytes()
    df = sl._load_ledger_df(str(path))
    with pytest.raises(sl.LedgerShrinkError):
        sl._save_ledger_df(df.iloc[:1], str(path), min_rows=len(df))
    assert path.read_bytes() == before


def test_save_round_trip_keeps_every_row_and_leaves_no_temp_file(tmp_path):
    path = _write(tmp_path / "ledger.csv", HEADER, ROW_A, ROW_B)
    df = sl._load_ledger_df(str(path))
    new_row = df.iloc[[0]].assign(entry_date="2026-12-12", ticker="CCC")
    sl._save_ledger_df(pd.concat([df, new_row], ignore_index=True), str(path), min_rows=len(df))
    again = sl._load_ledger_df(str(path))
    assert sorted(again["ticker"]) == ["AAA", "BBB", "CCC"]
    assert not os.path.exists(f"{path}.tmp")


def test_missing_from_ledger_names_lost_signals(tmp_path):
    committed = "\n".join([HEADER, ROW_A, ROW_B]) + "\n"
    path = _write(tmp_path / "ledger.csv", HEADER, ROW_A, ROW_B)
    assert sl.missing_from_ledger(committed, str(path)) == []
    _write(path, HEADER, ROW_A)
    assert sl.missing_from_ledger(committed, str(path)) == ["2026-12-11 BBB"]


def test_missing_from_ledger_with_no_committed_ledger(tmp_path):
    assert sl.missing_from_ledger("", str(tmp_path / "ledger.csv")) == []
