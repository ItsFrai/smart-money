"""Checks added by the data-pipeline hardening: freshness, coverage and price sanity."""

import json
import os
import sys
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quality_gate import check_bootstrap  # noqa: E402

NOW = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)  # Sunday -> expects Fri 11 Dec


def make_boot(n_equities=1500):
    directory = [
        {"ticker": f"T{i}", "sector": "Industrials", "price": 100.0, "conviction": 50}
        for i in range(n_equities)
    ]
    directory += [{"ticker": t, "sector": "Crypto", "price": 1000.0, "conviction": 40} for t in ("BTC-USD", "ETH-USD", "SOL-USD")]
    directory += [{"ticker": t, "sector": "Index ETF", "price": 500.0, "conviction": 40} for t in ("SPY", "QQQ", "IWM", "DIA")]
    stocks = [{"ticker": f"T{i}", "qualified_setup": True, "fwd_pe": 20.0, "roic": 0.2} for i in range(60)]
    return {
        "loaded_at": "2026-12-13 20:00:00",
        "macro": {"as_of": "2026-12-11", "spy_px": 700.0, "breadth_200": 42.0},
        "pulse": {
            "as_of": "2026-12-11",
            "vix": {"level": 20.0, "pct_1y": 50.0, "band": "Elevated"},
            "bear_signal": {k: {"state": "CLEAR"} for k in ("SPY", "QQQ", "IWM", "DIA")},
            "cross_assets": {k: {"price": 1.5} for k in ("^TNX", "^IRX", "DX-Y.NYB", "GLD", "CL=F")},
        },
        "sectors": [{"name": f"S{i}"} for i in range(11)],
        "stocks": stocks,
        "directory": directory,
    }


def closes(boot):
    return {x["ticker"]: x["price"] for x in boot["directory"] if x["sector"] == "Industrials"}


def run(boot, raw_text=None, size_bytes=None, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("universe_count", 1510)
    kw.setdefault("last_close", closes(boot))
    kw.setdefault("spy_prev_close", 690.0)
    raw = raw_text if raw_text is not None else json.dumps(boot)
    reasons, _ = check_bootstrap(raw, len(raw) if size_bytes is None else size_bytes, **kw)
    return SimpleNamespace(ok=not reasons, failures=reasons)


class GateTests(unittest.TestCase):
    def assertBlocked(self, result, fragment):
        self.assertFalse(result.ok, "expected the gate to block this build")
        self.assertTrue(any(fragment in f for f in result.failures), result.failures)

    def test_good_build_passes(self):
        r = run(make_boot())
        self.assertTrue(r.ok, r.failures)

    def test_stale_prices_blocked(self):
        b = make_boot()
        b["macro"]["as_of"] = b["pulse"]["as_of"] = "2026-12-04"
        self.assertBlocked(run(b), "data is stale")

    def test_one_session_stale_allowed_with_override(self):
        b = make_boot()
        b["macro"]["as_of"] = b["pulse"]["as_of"] = "2026-12-10"
        self.assertBlocked(run(b), "data is stale")
        self.assertTrue(run(b, max_stale_sessions=1).ok)

    def test_dropped_batch_blocked(self):
        b = make_boot(1500 - 75)
        self.assertBlocked(run(b, last_close=None), "universe tickers")

    def test_missing_last_bars_blocked(self):
        b = make_boot()
        lc = closes(b)
        for i in range(0, 150):
            lc[f"T{i}"] = None
        self.assertBlocked(run(b, last_close=lc), "have a close on")

    def test_missing_vix_blocked(self):
        b = make_boot()
        b["pulse"]["vix"] = {"level": None, "pct_1y": None, "band": "Unavailable"}
        self.assertBlocked(run(b), "VIX")

    def test_missing_crypto_blocked(self):
        b = make_boot()
        b["directory"] = [x for x in b["directory"] if x["ticker"] != "SOL-USD"]
        self.assertBlocked(run(b), "SOL-USD")

    def test_missing_sectors_blocked(self):
        b = make_boot()
        b["sectors"] = []
        self.assertBlocked(run(b), "sector table")

    def test_missing_breadth_blocked(self):
        b = make_boot()
        b["macro"]["breadth_200"] = None
        self.assertBlocked(run(b), "breadth")

    def test_spy_jump_blocked(self):
        self.assertBlocked(run(make_boot(), spy_prev_close=500.0), "SPY moved")

    def test_prices_disagree_with_cache_blocked(self):
        b = make_boot()
        lc = {t: p / 100 for t, p in closes(b).items()}
        self.assertBlocked(run(b, last_close=lc), "differ from the price cache")

    def test_zero_prices_blocked(self):
        b = make_boot()
        for x in b["directory"]:
            x["price"] = 0
        self.assertBlocked(run(b, last_close=None), "no positive price")

    def test_original_checks_kept(self):
        b = make_boot()
        b["stocks"] = b["stocks"][:10]
        self.assertBlocked(run(b), "qualified setups")
        b = make_boot()
        self.assertBlocked(run(b, raw_text=json.dumps(b).replace('"stocks"', '"score_series": [], "stocks"', 1)), "score_series")
        self.assertBlocked(run(make_boot(), size_bytes=3 * 1024 * 1024), "2.2 MB")
        b = make_boot()
        b["pulse"]["bear_signal"]["QQQ"] = {"state": "?"}
        self.assertBlocked(run(b), "bear signal")

    def test_cache_inputs_optional(self):
        r = run(make_boot(), universe_count=None, last_close=None, spy_prev_close=None)
        self.assertTrue(r.ok, r.failures)


if __name__ == "__main__":
    unittest.main()
