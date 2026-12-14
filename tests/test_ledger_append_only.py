"""verify_append_only: every way of editing the record must fail; every legitimate write must pass."""

import ledger_verify as lv
import signal_ledger as sl
from tests.test_signal_ledger import _day, _pick, _rec  # noqa: F401


def _text(kind, rows):
    return lv.rows_to_text(lv.SPECS[kind]["columns"], rows)


def _record():
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA", 80), _pick("BBB", 71)])
    _day(rec, "2026-12-11", [])
    return rec


def _copy(rows):
    return [dict(r) for r in rows]


def _check(kind, prev_rows, cur_rows):
    return lv.verify_append_only(_text(kind, prev_rows), _text(kind, cur_rows), kind)


def test_unchanged_files_pass():
    rec = _record()
    for kind, key in (("ledger", "ledger"), ("outcomes", "outcomes"), ("days", "days")):
        assert _check(kind, rec[key], _copy(rec[key])) == []


def test_new_rows_pass():
    rec = _record()
    prev = _copy(rec["ledger"])
    _day(rec, "2026-12-14", [_pick("CCC")])
    assert _check("ledger", prev, rec["ledger"]) == []


def test_first_fill_of_blank_entry_and_matured_result_pass():
    rec = _record()
    prev_l, prev_o = _copy(rec["ledger"]), _copy(rec["outcomes"])
    rec["ledger"][0].update(entry_date="2026-12-11", entry_open="12.0000", spy_entry_open="500.0000")
    rec["outcomes"][0].update(r30="3.10", spy30="1.00", univ30="0.50")
    rec["outcomes"][0]["status"] = "delisted"  # status is the one cell allowed to move
    assert _check("ledger", prev_l, rec["ledger"]) == []
    assert _check("outcomes", prev_o, rec["outcomes"]) == []


def test_removed_row_fails():
    rec = _record()
    cur = _copy(rec["ledger"])[1:]
    assert any("row removed" in p for p in _check("ledger", rec["ledger"], cur))


def test_changed_entry_price_fails():
    rec = _record()
    cur = _copy(rec["ledger"])
    cur[0]["signal_close"] = "9.99"
    assert any("signal_close changed" in p for p in _check("ledger", rec["ledger"], cur))


def test_changed_score_fails():
    rec = _record()
    cur = _copy(rec["ledger"])
    cur[1]["conviction"] = "99"
    assert any("conviction changed" in p for p in _check("ledger", rec["ledger"], cur))


def test_refilled_result_cell_fails():
    rec = _record()
    rec["outcomes"][0].update(r30="3.10")
    cur = _copy(rec["outcomes"])
    cur[0]["r30"] = "9.00"
    assert any("r30 changed" in p for p in _check("outcomes", rec["outcomes"], cur))


def test_filling_a_cell_that_is_not_write_once_fails():
    rec = _record()
    cur = _copy(rec["ledger"])
    cur[0]["dca_zone"] = ""  # blank is never a legitimate committed state, so test a blank score
    prev = _copy(rec["ledger"])
    prev[0]["fund_score"] = ""
    cur2 = _copy(prev)
    cur2[0]["fund_score"] = "77"
    assert any("fund_score was blank" in p for p in _check("ledger", prev, cur2))


def test_entry_cell_cannot_be_changed_after_it_was_filled():
    rec = _record()
    rec["ledger"][0].update(entry_date="2026-12-11", entry_open="12.0000")
    cur = _copy(rec["ledger"])
    cur[0]["entry_open"] = "8.0000"
    assert any("entry_open changed" in p for p in _check("ledger", rec["ledger"], cur))


def test_removed_column_fails():
    rec = _record()
    cols = [c for c in lv.LEDGER_COLUMNS if c != "exh_score"]
    cur = lv.rows_to_text(cols, rec["ledger"])
    assert any("columns removed" in p for p in lv.verify_append_only(_text("ledger", rec["ledger"]), cur, "ledger"))


def test_back_dated_new_row_fails():
    rec = _record()
    prev = _copy(rec["ledger"])
    cur = _copy(rec["ledger"])
    extra = dict(cur[0])
    extra.update(signal_date="2026-12-01", ticker="ZZZ")
    cur.append(extra)
    assert any("before the last committed date" in p for p in _check("ledger", prev, cur))


def test_row_inserted_in_the_middle_fails():
    rec = _record()
    cur = _copy(rec["ledger"])
    extra = dict(cur[0])
    extra.update(ticker="MID")
    cur.insert(1, extra)
    assert any("reordered or a row was inserted" in p for p in _check("ledger", rec["ledger"], cur))


def test_broken_hash_chain_fails():
    rec = _record()
    assert lv.verify_chain(rec["ledger"], rec["days"]) == []
    rec["ledger"][0]["conviction"] = "99"  # edit a past fact without fixing the hashes
    assert any("hash chain breaks" in p for p in lv.verify_chain(rec["ledger"], rec["days"]))


def test_edited_row_cannot_be_hidden_by_recomputing_its_own_hash():
    rec = _record()
    prev = _copy(rec["ledger"])
    rec["ledger"][0]["conviction"] = "99"
    rec["ledger"][0]["row_hash"] = lv.compute_row_hash(lv.GENESIS_HASH, rec["ledger"][0])
    assert lv.verify_chain(rec["ledger"], rec["days"])  # the next row no longer chains
    assert any("conviction changed" in p for p in _check("ledger", prev, rec["ledger"]))


def test_day_log_cannot_lose_or_change_a_zero_pick_day():
    rec = _record()
    assert any("row removed" in p for p in _check("days", rec["days"], _copy(rec["days"])[:1]))
    cur = _copy(rec["days"])
    cur[1]["n_universe"] = "5"
    assert any("n_universe" in p for p in _check("days", rec["days"], cur))


def test_consistency_catches_a_signal_without_an_outcome_row():
    rec = _record()
    assert lv.verify_consistency(rec["ledger"], rec["outcomes"][:1], rec["days"])


def test_old_format_is_accepted_as_the_previous_version_once():
    v1 = ",".join(lv.LEDGER_COLUMNS_V1) + "\n2026-12-11,AAA,12.8,79,77,82,24,4X DCA,CLEAR,705.29,,,,,,,,,,open\n"
    header, rows = lv.parse_csv(v1)
    ledger, _, _ = lv.migrate_v1(header, rows)
    assert lv.verify_append_only(v1, lv.rows_to_text(lv.LEDGER_COLUMNS, ledger), "ledger") == []
    # the entry fields may be filled in the same run
    ledger[0].update(entry_date="2026-12-14", entry_open="12.5000")
    assert lv.verify_append_only(v1, lv.rows_to_text(lv.LEDGER_COLUMNS, ledger), "ledger") == []


def test_old_format_migration_that_drops_a_signal_fails():
    v1 = (",".join(lv.LEDGER_COLUMNS_V1) + "\n"
          "2026-12-11,AAA,12.8,79,77,82,24,4X DCA,CLEAR,705.29,,,,,,,,,,open\n"
          "2026-12-11,BBB,57.86,78,85,70,24,3X DCA,CLEAR,705.29,,,,,,,,,,open\n")
    header, rows = lv.parse_csv(v1)
    ledger, _, _ = lv.migrate_v1(header, rows)
    assert any("row removed" in p for p in lv.verify_append_only(v1, lv.rows_to_text(lv.LEDGER_COLUMNS, ledger[:1]), "ledger"))


def test_checks_do_not_crash_on_a_repo_that_still_has_the_old_format_ledger(tmp_path):
    (tmp_path / "signal_ledger.csv").write_text(",".join(lv.LEDGER_COLUMNS_V1) + "\n2026-12-11,AAA,12.8,79,77,82,24,4X DCA,CLEAR,705.29,,,,,,,,,,open\n")
    assert lv.check_files(str(tmp_path)) == []
