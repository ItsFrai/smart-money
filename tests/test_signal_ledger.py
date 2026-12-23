"""A+ Signal Record engine: entry price, comparisons, write-once results, daily log (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

import ledger_verify as lv
import signal_ledger as sl

DAYS = pd.bdate_range("2026-12-01", "2027-06-30")


def _frame(cols: dict[str, float | list], index=DAYS) -> pd.DataFrame:
    data = {}
    for k, v in cols.items():
        data[k] = np.full(len(index), float(v)) if np.isscalar(v) else np.asarray(v, dtype=float)
    return pd.DataFrame(data, index=index)


def _rec():
    return {"ledger": [], "outcomes": [], "days": [], "migrated": False,
            "paths": {}, "held": {"ledger": 0, "outcomes": 0, "days": 0}}


def _pick(t, conv=75):
    return {"ticker": t, "signal_close": 10.0, "conviction": conv, "fund_score": 80, "tech_score": 70, "exh_score": 20, "dca_zone": "3X DCA"}


def _day(rec, date, picks, universe=("AAA", "BBB")):
    return sl.append_day(rec, date, "2026-12-11T22:40Z", picks, list(universe), "CLEAR", 700.0, DAYS)


# ---- entry is the next trading day's open

def test_entry_is_next_trading_day_open_not_signal_close():
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA")])  # a Thursday
    opens = _frame({"AAA": 10.0})
    opens.loc["2026-12-11", "AAA"] = 12.34
    sl.fill_entries(rec, opens, None)
    row = rec["ledger"][0]
    assert row["entry_date"] == "2026-12-11"
    assert row["entry_open"] == "12.3400"
    assert row["signal_close"] == "10.00"


def test_friday_signal_enters_monday():
    rec = _rec()
    _day(rec, "2026-12-11", [_pick("AAA")])  # a Friday
    opens = _frame({"AAA": 10.0})
    opens.loc["2026-12-14", "AAA"] = 11.0
    sl.fill_entries(rec, opens, None)
    assert rec["ledger"][0]["entry_date"] == "2026-12-14"
    assert rec["ledger"][0]["entry_open"] == "11.0000"


def test_signal_on_the_last_bar_stays_blank_until_next_run():
    rec = _rec()
    _day(rec, "2026-12-11", [_pick("AAA")])
    opens = _frame({"AAA": 10.0}, index=pd.bdate_range("2026-12-01", "2026-12-11"))
    assert sl.fill_entries(rec, opens, None) == 0
    assert rec["ledger"][0]["entry_date"] == ""


def test_entry_is_written_once_and_never_refilled():
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA")])
    opens = _frame({"AAA": 10.0})
    sl.fill_entries(rec, opens, None)
    first = dict(rec["ledger"][0])
    opens["AAA"] = 99.0
    assert sl.fill_entries(rec, opens, None) == 0
    assert rec["ledger"][0] == first


def test_entry_with_no_usable_open_is_settled_as_na_after_a_few_bars():
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA")])
    opens = _frame({"AAA": 10.0})
    opens.loc["2026-12-11":, "AAA"] = np.nan
    sl.fill_entries(rec, opens, None)
    assert rec["ledger"][0]["entry_open"] == lv.NA


# ---- results

def _matured(rec_picks=("AAA",), pick_path=None, universe=("AAA", "BBB")):
    """Pick enters at 100 on 2026-12-11; returns the record plus price frames."""
    rec = _rec()
    _day(rec, "2026-12-10", [_pick(t) for t in rec_picks], universe)
    opens = _frame({t: 100.0 for t in set(rec_picks) | set(universe)})
    close = opens.copy()
    spy = pd.Series(500.0, index=DAYS)
    if pick_path is not None:
        close["AAA"] = pick_path
    sl.fill_entries(rec, opens, spy)
    return rec, opens, close, spy


def test_cost_is_taken_off_the_pick_only():
    rec, opens, close, spy = _matured()  # everything flat
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    o = rec["outcomes"][0]
    assert sl.COST_PP == 0.2
    assert float(o["r30"]) == pytest.approx(-0.2)
    assert float(o["spy30"]) == 0.0
    assert float(o["univ30"]) == 0.0


def test_horizons_are_30_90_180_365_calendar_days_from_entry():
    assert sl.HORIZONS == (30, 90, 180, 365)
    rec, opens, close, spy = _matured()
    shortened = close.loc[:"2027-01-08"]  # entry 2026-12-11 + 30d = 2027-01-10 -> not yet matured
    sl.backfill_outcomes(rec, opens.loc[shortened.index], shortened, spy, spy)
    assert rec["outcomes"][0]["r30"] == ""
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    assert rec["outcomes"][0]["r30"] != ""
    assert rec["outcomes"][0]["r365"] == ""  # 365 days after entry is past the synthetic data


def test_matured_cells_are_frozen_even_if_prices_change_later():
    rec, opens, close, spy = _matured()
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    before = dict(rec["outcomes"][0])
    close["AAA"] = 1.0
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    for k, v in before.items():
        if k != "status":
            assert rec["outcomes"][0][k] == v, k


def test_universe_average_uses_stored_list_and_delisted_keeps_last_price():
    # BBB flat, GONE stops trading at 50 (a -50% loser), OTHER is not in the stored list and soars.
    idx = DAYS
    gone = np.full(len(idx), 100.0)
    gone[idx >= "2026-12-20"] = np.nan
    close_gone = gone.copy()
    close_gone[(idx >= "2026-12-14") & (idx < "2026-12-20")] = 50.0
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA")], universe=("AAA", "BBB", "GONE"))
    opens = _frame({"AAA": 100.0, "BBB": 100.0, "GONE": gone.copy(), "OTHER": 100.0})
    close = _frame({"AAA": 100.0, "BBB": 100.0, "GONE": close_gone, "OTHER": 1000.0})
    spy = pd.Series(500.0, index=idx)
    sl.fill_entries(rec, opens, spy)
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    # mean of AAA 0, BBB 0, GONE -50 (last price carried forward); OTHER is ignored
    assert float(rec["outcomes"][0]["univ30"]) == pytest.approx(-50.0 / 3, abs=0.01)


def test_pick_that_delists_keeps_its_loss_and_status():
    close_path = np.full(len(DAYS), 100.0)
    close_path[DAYS >= "2026-12-14"] = 40.0
    close_path[DAYS >= "2027-01-05"] = np.nan  # stopped trading, well before the data ends
    rec, opens, close, spy = _matured(pick_path=close_path)
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    o = rec["outcomes"][0]
    assert float(o["r30"]) == pytest.approx(-60.2)
    assert o["status"] == "delisted"


def test_status_becomes_matured_after_a_year():
    long_days = pd.bdate_range("2026-12-01", "2028-02-28")
    rec = _rec()
    sl.append_day(rec, "2026-12-10", "x", [_pick("AAA")], ["AAA"], "CLEAR", 700.0, long_days)
    opens = _frame({"AAA": 100.0}, index=long_days)
    spy = pd.Series(500.0, index=long_days)
    sl.fill_entries(rec, opens, spy)
    sl.backfill_outcomes(rec, opens, opens.copy(), spy, spy)
    assert rec["outcomes"][0]["status"] == "matured"
    assert rec["outcomes"][0]["r365"] != ""


def test_migrated_day_without_universe_settles_universe_as_na():
    rec, opens, close, spy = _matured()
    rec["days"][0]["universe"] = ""
    sl.backfill_outcomes(rec, opens, close, spy, spy)
    assert rec["outcomes"][0]["univ30"] == lv.NA


# ---- daily log

def test_zero_pick_day_still_adds_a_day_row():
    rec = _rec()
    added = _day(rec, "2026-12-10", [], universe=("AAA", "BBB", "CCC"))
    assert added == []
    assert len(rec["ledger"]) == 0
    assert len(rec["days"]) == 1
    d = rec["days"][0]
    assert (d["n_picks"], d["n_universe"], d["universe"]) == ("0", "3", "AAA BBB CCC")
    assert d["day_hash"]


def test_second_run_on_the_same_day_adds_nothing():
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA")])
    snap = (list(map(dict, rec["ledger"])), list(map(dict, rec["days"])), list(map(dict, rec["outcomes"])))
    assert _day(rec, "2026-12-10", [_pick("AAA"), _pick("BBB")]) == []
    assert (rec["ledger"], rec["days"], rec["outcomes"]) == snap


def test_never_back_fills_an_earlier_date():
    rec = _rec()
    _day(rec, "2026-12-10", [])
    assert _day(rec, "2026-12-09", [_pick("AAA")]) == []
    assert len(rec["days"]) == 1


def test_cooldown_blocks_a_repeat_within_20_trading_days_only():
    rec = _rec()
    assert _day(rec, "2026-12-01", [_pick("AAA")]) == ["AAA"]
    assert _day(rec, "2026-12-15", [_pick("AAA")]) == []      # 10 trading days later
    assert _day(rec, "2027-01-04", [_pick("AAA")]) == ["AAA"]  # 23 trading days after the first


def test_chain_and_consistency_hold_after_several_days():
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA", 80), _pick("BBB", 71)])
    _day(rec, "2026-12-11", [])
    _day(rec, "2026-12-14", [_pick("CCC")])
    assert lv.verify_chain(rec["ledger"], rec["days"]) == []
    assert lv.verify_consistency(rec["ledger"], rec["outcomes"], rec["days"]) == []
    assert [r["ticker"] for r in rec["ledger"]] == ["AAA", "BBB", "CCC"]  # best conviction first, in append order


# ---- files

def test_save_and_load_round_trip_and_leave_no_temp_file(tmp_path):
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA")])
    path = str(tmp_path / "signal_ledger.csv")
    rec["paths"] = sl.sibling_paths(path)
    sl.save_record(rec)
    again = sl.load_record(path)
    assert again["ledger"] == rec["ledger"] and again["days"] == rec["days"] and again["outcomes"] == rec["outcomes"]
    assert not list(tmp_path.glob("*.tmp"))


def test_unreadable_file_raises_and_is_left_untouched(tmp_path):
    path = tmp_path / "signal_ledger.csv"
    path.write_text(",".join(lv.LEDGER_COLUMNS) + '\n2026-12-11,"BROKEN,1,2\n', encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(sl.LedgerReadError):
        sl.load_record(str(path))
    assert path.read_bytes() == before


def test_file_without_key_columns_raises(tmp_path):
    path = tmp_path / "signal_ledger.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(sl.LedgerReadError):
        sl.load_record(str(path))


def test_save_refuses_to_drop_rows(tmp_path):
    rec = _rec()
    _day(rec, "2026-12-10", [_pick("AAA"), _pick("BBB")])
    path = str(tmp_path / "signal_ledger.csv")
    rec["paths"] = sl.sibling_paths(path)
    sl.save_record(rec)
    before = (tmp_path / "signal_ledger.csv").read_bytes()
    loaded = sl.load_record(path)
    loaded["ledger"] = loaded["ledger"][:1]
    with pytest.raises(sl.LedgerShrinkError):
        sl.save_record(loaded)
    assert (tmp_path / "signal_ledger.csv").read_bytes() == before


def test_missing_files_are_a_new_empty_record(tmp_path):
    rec = sl.load_record(str(tmp_path / "signal_ledger.csv"))
    assert rec["ledger"] == [] and rec["days"] == [] and rec["outcomes"] == []


V1_HEADER = ",".join(lv.LEDGER_COLUMNS_V1)
V1_ROW = "2026-12-11,AAA,12.8,79,77,82,24,4X DCA,CLEAR,705.29,,,,,,,,,,open"


def test_old_format_ledger_is_converted_once_and_keeps_every_signal(tmp_path):
    path = tmp_path / "signal_ledger.csv"
    path.write_text(V1_HEADER + "\n" + V1_ROW + "\n", encoding="utf-8")
    rec = sl.load_record(str(path))
    assert rec["migrated"] is True
    row = rec["ledger"][0]
    assert (row["signal_date"], row["ticker"], row["signal_close"], row["conviction"]) == ("2026-12-11", "AAA", "12.8", "79")
    assert row["entry_date"] == "" and row["rule_version"] == "aplus-v1"  # the rule of that day, whatever the rule is now
    assert rec["days"][0]["n_picks"] == "1" and "migrated" in rec["days"][0]["note"]
    assert lv.verify_chain(rec["ledger"], rec["days"]) == []
    # nothing was written by loading
    assert path.read_text(encoding="utf-8").startswith("entry_date,")


def test_old_format_with_matured_results_is_refused(tmp_path):
    path = tmp_path / "signal_ledger.csv"
    path.write_text(V1_HEADER + "\n" + V1_ROW.replace(",,,,,,,,,,open", ",5.0,,,,,,,,,open", 1) + "\n", encoding="utf-8")
    with pytest.raises(sl.LedgerReadError):
        sl.load_record(str(path))
