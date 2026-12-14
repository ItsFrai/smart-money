"""The nightly job end to end on synthetic files: three runs, no real data, no network."""

import json

import pandas as pd
import pytest

import dca_engine as de
import ledger_verify as lv
import signal_ledger as sl
from synthetic import daily_universe, screener_rows


@pytest.fixture
def world(tmp_path, monkeypatch):
    tickers, f, bench = daily_universe(12)
    data, results = tmp_path / "data", tmp_path / "results"
    data.mkdir(), results.mkdir()
    monkeypatch.setattr(sl, "DATA_DIR", str(data))
    monkeypatch.setattr(sl, "RESULTS_DIR", str(results))
    monkeypatch.setattr(de, "DATA_DIR", str(data))
    (results / "screener_data.json").write_text(json.dumps({"stocks": list(screener_rows(tickers).values())}))
    pd.DataFrame({"Symbol": tickers, "GICS Sector": ["Information Technology"] * len(tickers)}).to_csv(data / "sp500_meta.csv", index=False)

    def write(upto):
        for name, key in (("open", "open"), ("close", "close"), ("volume", "volume"), ("high", "high"), ("low", "low")):
            f[key].loc[:upto].to_pickle(data / f"sniper_{name}.pkl")
        pd.to_pickle({k: v.loc[:upto] for k, v in bench.items()}, data / "benchmarks.pkl")

    return {"write": write, "tickers": tickers, "path": str(data / "signal_ledger.csv"), "monkeypatch": monkeypatch}


def test_real_pick_logic_runs_on_synthetic_universe(world):
    world["write"]("2026-12-10")
    out = sl.update_signal_ledger(world["path"])
    assert out["checked_new_day"] is True
    days = sl.load_record(world["path"])["days"]
    assert days[0]["signal_date"] == "2026-12-10" and int(days[0]["n_universe"]) == 12


def test_three_nightly_runs_log_fill_and_stay_append_only(world):
    mp = world["monkeypatch"]
    mp.setattr(sl, "_todays_picks", lambda s_close, b: (
        [{"ticker": world["tickers"][1], "signal_close": 30.0, "conviction": 75, "fund_score": 80,
          "tech_score": 70, "exh_score": 20, "dca_zone": "3X DCA"}], world["tickers"], "CLEAR"))
    world["write"]("2026-12-10")
    r1 = sl.update_signal_ledger(world["path"])
    snap1 = open(world["path"]).read()
    assert r1["added"] == 1 and r1["entries_filled"] == 0

    again = sl.update_signal_ledger(world["path"])  # second run, same data: nothing changes
    assert again["checked_new_day"] is False and again["added"] == 0 and again["entries_filled"] == 0
    assert open(world["path"]).read() == snap1

    world["write"]("2026-12-11")  # next day: new check row, yesterday's signal gets its entry
    mp.setattr(sl, "_todays_picks", lambda s_close, b: ([], world["tickers"], "CLEAR"))
    r3 = sl.update_signal_ledger(world["path"])
    assert r3["checked_new_day"] is True and r3["added"] == 0 and r3["entries_filled"] == 1
    rec = sl.load_record(world["path"])
    assert rec["ledger"][0]["entry_date"] == "2026-12-11"
    assert [d["n_picks"] for d in rec["days"]] == ["1", "0"]
    # the whole three-file record verifies, and the day-1 text is a valid previous version
    assert lv.check_files(str(world["path"]).rsplit("/", 1)[0]) == []
    assert lv.verify_append_only(snap1, open(world["path"]).read(), "ledger") == []
