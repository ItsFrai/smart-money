"""'Still A+ a week later': the day-one vs confirmed comparison (synthetic data only)."""

import hashlib

import ledger_verify as lv
import signal_ledger as sl
from tests.test_signal_ledger import DAYS, _day, _pick, _rec


def _record_with_week():
    """AAA and BBB signal on Mon 2026-12-07. Five trading days later is Mon 2026-12-14."""
    rec = _rec()
    _day(rec, "2026-12-07", [_pick("AAA"), _pick("BBB")])
    for d in ("2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"):
        _day(rec, d, [])
    return rec


def _flags(rec):
    return {o["ticker"]: o["aplus5"] for o in rec["outcomes"]}


def test_each_day_records_every_stock_that_was_a_plus_including_cooldown_blocked_ones():
    rec = _rec()
    _day(rec, "2026-12-07", [_pick("AAA")])
    _day(rec, "2026-12-08", [_pick("AAA"), _pick("CCC")])  # AAA is in its cooldown: not logged, but still A+
    assert [r["ticker"] for r in rec["ledger"]] == ["AAA", "CCC"]
    assert rec["days"][1]["aplus"] == "AAA CCC"
    _day(rec, "2026-12-09", [])
    assert rec["days"][2]["aplus"] == "none"  # a recorded "nobody", distinct from an unrecorded blank


def test_flag_stays_blank_until_the_fifth_trading_day_has_been_checked():
    rec = _record_with_week()
    assert sl.fill_week_flags(rec, DAYS) == 0 and set(_flags(rec).values()) == {""}


def test_flag_is_yes_if_still_a_plus_and_no_if_not():
    rec = _record_with_week()
    _day(rec, "2026-12-14", [_pick("AAA")])  # AAA is A+ again on day 5; BBB is not
    assert sl.fill_week_flags(rec, DAYS) == 2
    assert _flags(rec) == {"AAA": "yes", "BBB": "no"}


def test_flag_is_written_once_and_never_changes():
    rec = _record_with_week()
    _day(rec, "2026-12-14", [_pick("AAA")])
    sl.fill_week_flags(rec, DAYS)
    rec["days"][-1]["aplus"] = "BBB"  # even if the day row were different later, the cell is frozen
    assert sl.fill_week_flags(rec, DAYS) == 0
    assert _flags(rec) == {"AAA": "yes", "BBB": "no"}


def test_missed_check_day_settles_as_na_once_a_later_day_is_checked():
    rec = _record_with_week()
    _day(rec, "2026-12-15", [])  # the job never ran on 2026-12-14
    sl.fill_week_flags(rec, DAYS)
    assert set(_flags(rec).values()) == {lv.NA}


def test_day_logged_before_the_list_was_recorded_is_na_not_no():
    rec = _record_with_week()
    _day(rec, "2026-12-14", [_pick("AAA")])
    rec["days"][-1]["aplus"] = ""  # old-format day row
    sl.fill_week_flags(rec, DAYS)
    assert set(_flags(rec).values()) == {lv.NA}


def test_fact_rows_are_untouched_by_the_flag():
    rec = _record_with_week()
    before = [dict(r) for r in rec["ledger"]]
    _day(rec, "2026-12-14", [_pick("AAA")])
    sl.fill_week_flags(rec, DAYS)
    assert rec["ledger"][:2] == before


def test_old_day_rows_without_the_column_hash_exactly_as_before():
    row = {"signal_date": "2026-12-10", "rule_version": "aplus-v1", "n_universe": "5", "n_picks": "1", "universe": "A B"}
    legacy = hashlib.sha256((lv.GENESIS_HASH + "\n" + "|".join(["2026-12-10", "aplus-v1", "5", "1", "A B", "h1"])).encode()).hexdigest()
    assert lv.compute_day_hash(lv.GENESIS_HASH, row, ["h1"]) == legacy
    assert lv.compute_day_hash(lv.GENESIS_HASH, dict(row, aplus="AAA"), ["h1"]) != legacy  # the new list is covered


def test_chain_still_verifies_with_the_new_list():
    rec = _record_with_week()
    _day(rec, "2026-12-14", [_pick("AAA")])
    assert lv.verify_chain(rec["ledger"], rec["days"]) == []
    rec["days"][-1]["aplus"] = "AAA BBB"  # editing the recorded list breaks the chain
    assert lv.verify_chain(rec["ledger"], rec["days"]) != []


# ---- the guard: the new columns may be appended once, nothing else

def _old_text(kind, rows, drop):
    cols = [c for c in lv.SPECS[kind]["columns"] if c not in drop]
    return lv.rows_to_text(cols, rows)


def _new_text(kind, rows):
    return lv.rows_to_text(lv.SPECS[kind]["columns"], rows)


def test_committed_files_without_the_new_columns_accept_them_once():
    rec = _record_with_week()
    out_old = [dict(o) for o in rec["outcomes"]]
    day_old = [dict(d, aplus="") for d in rec["days"]]
    assert lv.verify_append_only(_old_text("outcomes", out_old, {"aplus5"}), _new_text("outcomes", rec["outcomes"]), "outcomes") == []
    assert lv.verify_append_only(_old_text("days", day_old, {"aplus"}), _new_text("days", day_old), "days") == []


def test_first_fill_of_the_new_outcome_cell_on_an_old_row_is_allowed():
    rec = _record_with_week()
    prev = _old_text("outcomes", rec["outcomes"], {"aplus5"})
    rec["outcomes"][0]["aplus5"] = "yes"
    assert lv.verify_append_only(prev, _new_text("outcomes", rec["outcomes"]), "outcomes") == []


def test_filling_the_list_on_an_old_day_row_is_refused():
    rec = _record_with_week()
    prev_rows = [dict(d, aplus="") for d in rec["days"]]
    prev = _old_text("days", prev_rows, {"aplus"})
    problems = lv.verify_append_only(prev, _new_text("days", rec["days"]), "days")
    assert any("aplus was blank and has been filled in" in p for p in problems)


def test_changing_a_written_flag_is_refused():
    rec = _record_with_week()
    rec["outcomes"][0]["aplus5"] = "yes"
    prev = [dict(o) for o in rec["outcomes"]]
    rec["outcomes"][0]["aplus5"] = "no"
    assert any("aplus5 changed" in p for p in lv.verify_append_only(_new_text("outcomes", prev), _new_text("outcomes", rec["outcomes"]), "outcomes"))


def test_any_other_added_or_misplaced_column_is_still_tampering():
    rec = _record_with_week()
    prev = _new_text("outcomes", rec["outcomes"])
    extra = lv.rows_to_text(lv.OUTCOME_COLUMNS + ["bonus"], [dict(o, bonus="1") for o in rec["outcomes"]])
    assert any("columns added" in p for p in lv.verify_append_only(prev, extra, "outcomes"))
    prev_old = _old_text("outcomes", rec["outcomes"], {"aplus5"})
    cols = ["aplus5"] + [c for c in lv.OUTCOME_COLUMNS if c != "aplus5"]  # not at the end
    front = lv.rows_to_text(cols, rec["outcomes"])
    assert lv.verify_append_only(prev_old, front, "outcomes") != []


def test_removing_the_new_column_again_is_refused():
    rec = _record_with_week()
    prev = _new_text("outcomes", rec["outcomes"])
    assert any("columns removed" in p for p in lv.verify_append_only(prev, _old_text("outcomes", rec["outcomes"], {"aplus5"}), "outcomes"))


# ---- the page's comparison

def _j(sig, conf, r, spy=0.0, h=90):
    return {"signal_date": sig, "ticker": f"{sig}{conf}{r}", "aplus5": conf, f"r{h}": str(r), f"spy{h}": str(spy)}


def test_confirm_view_splits_day_one_confirmed_dropped_and_pending():
    dates = [f"2027-01-{d:02d}" for d in range(1, 13)]
    joined = [_j(dates[i % 12], "yes", 10.0 + i * 0.01) for i in range(35)]
    joined += [_j(dates[i % 12], "no", -2.0 + i * 0.01) for i in range(31)]
    joined += [_j(dates[0], "n/a", 0.0), _j(dates[0], "", 0.0)]
    out = sl._confirm_view(joined)
    assert (out["n_yes"], out["n_no"], out["n_unknown"], out["n_pending"]) == (35, 31, 1, 1)
    g = {x["key"]: x for x in out["groups"]}
    assert g["all"]["n_logged"] == 68 and g["yes"]["n_logged"] == 35 and g["no"]["n_logged"] == 31
    assert g["yes"]["reportable_90d"] is True and g["no"]["reportable_90d"] is True
    assert g["yes"]["med_excess_90d"] > 9 and g["no"]["med_excess_90d"] < 0


def test_confirmed_group_needs_its_own_30_signals_and_10_dates():
    joined = [_j("2027-01-04", "yes", 5.0 + i * 0.01) for i in range(40)]  # plenty of signals, one date
    g = {x["key"]: x for x in sl._confirm_view(joined)["groups"]}
    assert g["yes"]["reportable_90d"] is False
