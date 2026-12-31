"""Which Yahoo screener rows become extra stocks, and how they join the universe."""
import pandas as pd
import pytest

import expand_universe as eu
import make_extra_tickers as mx
from make_extra_tickers import select

NOW = 2_000_000_000.0


def q(symbol, name, volume=1e6, exchange="NYQ", listed_days=1000):
    return {"symbol": symbol, "longName": name, "averageDailyVolume3Month": volume, "regularMarketPrice": 20.0,
            "exchange": exchange, "firstTradeDateMilliseconds": (NOW - listed_days * 86400) * 1000}


def test_funds_preferreds_duplicates_and_thin_names_are_left_out():
    found = {
        "Technology": [q("TSM", "Taiwan Semi"), q("OLD", "Already Here"), q("OLD-B", "Already Here"),
                       q("TWOA", "Two Class", 1e6), q("TWOB", "Two Class", 2e6), q("THIN", "Thin", 1e3),
                       q("OTC", "Over Counter", exchange="PNK"), q("NEWB", "Just Listed", listed_days=30)],
        "Financial Services": [q("BAC-PB", "Bank Pref"), q("FUND", "Muni Fund"), q("GOLD", "Gold Trust"),
                               q("SHEL", "Blank Check"), q("BLK", "Asset Manager")],
    }
    info = {"FUND": {"industry": "Asset Management"}, "GOLD": {}, "SHEL": {"industry": "Shell Companies"},
            "BLK": {"industry": "Asset Management", "fullTimeEmployees": 26000}}
    assert select(found, {"OLD"}, info.__getitem__, NOW) == [
        ("BLK", "Asset Manager", "Financials"), ("TSM", "Taiwan Semi", "Information Technology"),
        ("TWOB", "Two Class", "Information Technology")]


def test_a_refused_lookup_is_retried_and_never_read_as_a_fund(monkeypatch):
    answers = [{"trailingPegRatio": None}, {}, {"quoteType": "EQUITY", "industry": "Asset Management"}]

    class Ticker:
        def __init__(self, symbol):
            pass

        @property
        def info(self):
            return answers.pop(0) if answers else {}

    monkeypatch.setattr(mx.yf, "Ticker", Ticker)
    assert mx._info("BN", pause=0)["industry"] == "Asset Management"
    with pytest.raises(SystemExit):
        mx._info("BN", pause=0)


def test_extras_join_as_extra_and_never_hide_a_failed_index_scrape(tmp_path, monkeypatch):
    extra = tmp_path / "extra.csv"
    extra.write_text("Symbol,Security,GICS Sector\n" + "".join(f"Z{i},Z{i},Energy\n" for i in range(1500))
                     + "MMM,Dup,Energy\n")
    meta = tmp_path / "universe_meta.csv"
    monkeypatch.setattr(eu, "EXTRA_TICKERS_PATH", str(extra))
    monkeypatch.setattr(eu, "UNIVERSE_META_PATH", str(meta))
    monkeypatch.setattr(eu, "CUSTOM_TICKERS_PATH", str(tmp_path / "custom.txt"))

    def down(*a, **k):
        raise OSError("Wikipedia is down")

    monkeypatch.setattr(eu, "fetch_wiki_table", down)
    saved = pd.read_csv(eu.os.path.join(eu.DATA_DIR, "sp500_meta.csv"))
    monkeypatch.setattr(eu.pd, "read_csv", lambda p, *a, _real=pd.read_csv, **k: saved if str(p).endswith("sp500_meta.csv") else _real(p, *a, **k))

    out = eu.build_universe_meta().set_index("Symbol")
    assert out.at["Z0", "Source"] == "Extra" and out.at["MMM", "Source"] == "SP500"

    meta.write_text("Symbol,Security,GICS Sector,Source,AssetType\n" + "".join(f"S{i},S,Energy,SP400,equity\n" for i in range(1300)))
    assert len(eu.build_universe_meta()) == 1300  # under 1200 index rows: the saved list is kept
