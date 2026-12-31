"""Reported numbers are only fetched after a report; analyst numbers rotate without touching them."""
import json

import numpy as np
import pandas as pd
import pytest

import refresh_incremental as ri
import sec_reports

TODAY = pd.Timestamp("2030-02-20")


def _hist(**asof):
    return pd.DataFrame([{"ticker": t, "sh_asof": a, "fetched_date": "2030-01-05"} for t, a in asof.items()])


def test_a_report_stays_queued_until_yahoo_shows_that_quarter():
    reports = {"OLD": ("2030-02-18", "2029-12-31"), "NEW": ("2030-02-18", "2029-12-31"), "OTHER": ("2030-02-18", "2029-12-31")}
    q = ri.update_queue({}, reports, {}, _hist(OLD="2029-09-30", NEW="2029-12-28"), ["OLD", "NEW", "QUIET"], TODAY)
    assert list(q) == ["OLD"]  # NEW already has the quarter (52-week calendar), OTHER is not ours, QUIET did not report
    assert ri.update_queue(q, {}, {}, _hist(OLD="2029-09-30"), ["OLD"], TODAY) == q
    assert ri.update_queue(q, {}, {}, _hist(OLD="2029-12-31"), ["OLD"], TODAY) == {}
    assert ri.update_queue(q, {}, {}, _hist(OLD="2029-09-30"), ["OLD"], TODAY + pd.Timedelta(days=30)) == {}


def test_a_passed_earnings_date_queues_without_the_sec():
    earn = {"A": {"date": "2030-05-01", "last_date": "2030-02-15"}, "B": {"date": "2030-02-20"}, "C": {"date": "2030-02-19"}}
    hist = _hist(A="2029-09-30", B="2029-09-30", C="2029-12-31")
    assert list(ri.update_queue({}, {}, earn, hist, ["A", "B", "C"], TODAY)) == ["A"]  # B reports today, C is done


def test_new_shares_with_an_old_12_month_total_stays_queued():
    reports = {"A": ("2030-02-18", "2029-12-31")}
    hist = pd.DataFrame([{"ticker": "A", "sh_asof": "2029-12-31", "ttm_end": "2029-09-30", "fetched_date": "2030-02-19"}])
    assert list(ri.update_queue({}, reports, {}, hist, ["A"], TODAY)) == ["A"]
    assert ri.update_queue({}, reports, {}, hist.assign(ttm_end="2029-12-31"), ["A"], TODAY) == {}


def test_a_refused_statement_keeps_its_old_numbers_and_date():
    old = {"roic": 0.1, "share_cagr_3y": 0.02, "sh_asof": "2029-09-30", "sh_yoy": 0.01, "ttm_end": "2029-09-30",
           "ttm_ni": 5.0, "eps_rev_up_30d": 1.0, "fetched_date": "2030-01-05"}
    blocked = {c: np.nan for c in old} | {"eps_rev_up_30d": 7.0}
    assert ri.merge_full_row(old, blocked, "2030-02-20") == old | {"eps_rev_up_30d": 7.0}
    some = blocked | {"sh_asof": "2029-12-31", "sh_yoy": np.nan}  # new quarter, a number it honestly lacks
    row = ri.merge_full_row(old, some, "2030-02-20")
    assert row["sh_asof"] == "2029-12-31" and np.isnan(row["sh_yoy"]) and row["ttm_ni"] == 5.0
    assert ri.merge_full_row({}, blocked, "2030-02-20")["fetched_date"] == "2030-02-20"


def test_without_quarterly_numbers_one_full_lookup_is_enough():
    reports = {"A": ("2030-02-18", "2029-12-31")}
    q = ri.update_queue({}, reports, {}, _hist(A=None), ["A"], TODAY)
    assert list(q) == ["A"]
    done = pd.DataFrame([{"ticker": "A", "sh_asof": None, "fetched_date": "2030-02-20"}])
    assert ri.update_queue(q, reports, {}, done, ["A"], TODAY) == {}


def test_over_the_cap_full_lookups_wait_and_estimates_still_run():
    batch, full = ri._pick_full(["Q1", "Q2", "E1", "N1"], {"Q1", "Q2", "N1"}, 2)
    assert batch == ["Q1", "Q2", "E1"] and full == {"Q1", "Q2"}
    assert ri._pick_full(["Q1", "N1"], {"Q1", "N1"}, None) == (["Q1", "N1"], {"Q1", "N1"})


def test_sec_answer_becomes_tickers_and_quarters():
    def hit(names, form="10-Q", period="2029-12-31"):
        return {"_source": {"display_names": names, "form": form, "file_date": "2030-02-18", "period_ending": period}}

    hits = [hit(["Alpha Inc  (GOOGL, GOOG)  (CIK 0001)"]), hit(["Berk  (BRK-B)  (CIK 0002)"], form="10-Q/A"),
            hit(["No Ticker Trust  (CIK 0003)"])]
    get = lambda p: {"hits": {"total": {"value": 3}, "hits": hits[p["from"]:p["from"] + 2]}}
    want = ("2030-02-18", "2029-12-31")
    assert sec_reports.recent_reports("2030-02-18", "2030-02-18", get=get) == {"GOOGL": want, "GOOG": want}


@pytest.mark.parametrize("sec_down", [False, True])
def test_a_night_refreshes_in_full_only_what_reported(tmp_path, monkeypatch, sec_down):
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"Symbol": ["REP", "QUIET"], "AssetType": "equity"}).to_csv(meta, index=False)
    for name, value in (("UNIVERSE_PATH", meta), ("VAL_FULL_PATH", tmp_path / "v.parquet"),
                        ("HIST_METRICS_PATH", tmp_path / "h.parquet"), ("FUND_PATH", tmp_path / "f.parquet"),
                        ("EARN_PATH", tmp_path / "e.json"), ("QUEUE_PATH", tmp_path / "q.json")):
        monkeypatch.setattr(ri, name, str(value))
    ri.write_table(pd.DataFrame([{"ticker": t, "roic": 0.1, "eps_rev_up_30d": 1.0, "sh_asof": "2000-01-01",
                                  "fetched_date": "2001-01-01"} for t in ("REP", "QUIET")]), ri.HIST_METRICS_PATH)
    ri.write_table(pd.DataFrame({"ticker": ["REP", "QUIET"], "fye": pd.Timestamp("2000-01-01")}), ri.FUND_PATH)
    today = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")

    def reports(start, end):
        if sec_down:
            raise OSError("down")
        return {"REP": (today, today)}

    asked = {}

    def history(ticker, reported=True):
        asked[ticker] = reported
        row = {c: np.nan for c in ri.REQUIRED_COLS} | {"ticker": ticker, "eps_rev_up_30d": 7.0}
        return row | ({"roic": 0.2, "sh_asof": today} if reported else {})

    monkeypatch.setattr(ri, "recent_reports", reports)
    monkeypatch.setattr(ri, "fetch_one_history", history)
    monkeypatch.setattr(ri, "fetch_one_valuation", lambda t: {"ticker": t, "fwd_pe": 1.0})
    monkeypatch.setattr(ri, "_fetch_one_fundamentals", lambda t: [])
    monkeypatch.setattr(ri, "get_earnings", lambda t: None)
    monkeypatch.setattr(ri.time, "sleep", lambda s: None)
    ri.main(backfill_earnings_n=0)

    assert asked == {"REP": not sec_down, "QUIET": False}
    hist = ri.read_table(ri.HIST_METRICS_PATH).set_index("ticker")
    quiet = hist.loc["QUIET"]
    assert (quiet.roic, quiet.eps_rev_up_30d, quiet.fetched_date) == (0.1, 7.0, "2001-01-01")
    saved = json.loads((tmp_path / "q.json").read_text())
    assert list(saved["queue"]) == ([] if sec_down else ["REP"])
    assert saved["sec_checked"] == (None if sec_down else today)


@pytest.mark.parametrize("stored", [{"roic": 0.1, "sh_asof": "2000-01-01"}, {}])
def test_a_blocked_full_lookup_is_tried_again(tmp_path, monkeypatch, stored):
    """`{}` is a new stock whose first statements were refused."""
    meta = tmp_path / "meta.csv"
    pd.DataFrame({"Symbol": ["REP"], "AssetType": "equity"}).to_csv(meta, index=False)
    for name, value in (("UNIVERSE_PATH", meta), ("VAL_FULL_PATH", tmp_path / "v.parquet"),
                        ("HIST_METRICS_PATH", tmp_path / "h.parquet"), ("FUND_PATH", tmp_path / "f.parquet"),
                        ("EARN_PATH", tmp_path / "e.json"), ("QUEUE_PATH", tmp_path / "q.json")):
        monkeypatch.setattr(ri, name, str(value))
    if stored:
        ri.write_table(pd.DataFrame([{"ticker": "REP", "eps_rev_up_30d": 1.0, "fetched_date": "2001-01-01", **stored}]),
                       ri.HIST_METRICS_PATH)
    ri.write_table(pd.DataFrame({"ticker": ["REP"], "fye": pd.Timestamp("2000-01-01")}), ri.FUND_PATH)
    filed = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    asked = []

    def history(ticker, reported=True):  # statements refused, estimates answered
        asked.append(reported)
        return {c: np.nan for c in ri.REQUIRED_COLS} | {"ticker": ticker, "eps_rev_up_30d": 7.0}

    monkeypatch.setattr(ri, "recent_reports", lambda start, end: {"REP": (filed, filed)} if stored else {})
    monkeypatch.setattr(ri, "fetch_one_history", history)
    monkeypatch.setattr(ri, "fetch_one_valuation", lambda t: {"ticker": t, "fwd_pe": 1.0})
    monkeypatch.setattr(ri, "_fetch_one_fundamentals", lambda t: [])
    monkeypatch.setattr(ri, "get_earnings", lambda t: None)
    monkeypatch.setattr(ri.time, "sleep", lambda s: None)
    for _ in range(3):
        ri.main(backfill_earnings_n=0)

    assert asked == [True, True, True]
    if stored:
        assert ri.read_table(ri.HIST_METRICS_PATH).iloc[0].roic == 0.1


def test_an_analyst_only_lookup_asks_for_no_statements(monkeypatch):
    import fetch_history_metrics as fh

    asked = []

    class Fake:
        def __init__(self, ticker): pass

        def __getattr__(self, name):
            asked.append(name)
            return None

    monkeypatch.setattr(fh.yf, "Ticker", Fake)
    fh.fetch_one_history("A", reported=False)
    assert sorted(asked) == ["earnings_estimate", "earnings_history", "eps_revisions", "eps_trend", "revenue_estimate"]
