"""The CI quality gate is the only thing standing between a broken build and the live site."""

import json
from datetime import datetime, timezone

import pytest

from quality_gate import check_bootstrap


def _good_bootstrap() -> dict:
    stocks = [{"ticker": f"Q{i}", "qualified_setup": True, "fwd_pe": 20.0, "roic": 0.2} for i in range(45)]
    directory = [{"ticker": f"D{i}", "sector": "Industrials", "conviction": 60, "price": 50.0} for i in range(1500)]
    directory += [{"ticker": t, "sector": "Crypto", "conviction": 40, "price": 100.0} for t in ("BTC-USD", "ETH-USD", "SOL-USD")]
    return {
        "loaded_at": "2026-12-11 22:30",
        "macro": {"as_of": "2026-12-11", "spy_px": 700.0, "breadth_200": 42.0},
        "stocks": stocks,
        "directory": directory,
        "sectors": [{"name": f"S{i}"} for i in range(11)],
        "pulse": {
            "as_of": "2026-12-11",
            "vix": {"level": 20.0, "pct_1y": 50.0, "band": "Elevated"},
            "bear_signal": {k: {"state": "CLEAR"} for k in ("SPY", "QQQ", "IWM", "DIA")},
            "cross_assets": {k: {"price": 1.0} for k in ("^TNX", "^IRX", "DX-Y.NYB", "GLD", "CL=F")},
        },
    }


# Freshness is judged against a fixed clock: Sunday 13 Dec 2026, so Fri 11 Dec is current.
NOW = datetime(2026, 12, 13, 20, 0, tzinfo=timezone.utc)


def _check(d: dict, size: int | None = None):
    raw = json.dumps(d)
    return check_bootstrap(raw, len(raw) if size is None else size, now=NOW)


def test_good_build_passes():
    reasons, summary = _check(_good_bootstrap())
    assert reasons == [], reasons
    assert "dir: 1503" in summary  # 1,500 equities + 3 cryptos


def test_nan_is_rejected():
    raw = json.dumps(_good_bootstrap()).replace('"conviction": 60', '"conviction": NaN', 1)
    with pytest.raises(ValueError):
        check_bootstrap(raw, len(raw), now=NOW)


def test_oversize_is_rejected():
    reasons, _ = _check(_good_bootstrap(), size=int(2.2 * 1024 * 1024) + 1)
    assert any("2.2 MB" in r for r in reasons)


def test_score_series_is_rejected():
    d = _good_bootstrap()
    d["directory"][0]["score_series"] = []
    reasons, _ = _check(d)
    assert reasons and "score_series" in reasons[0]


@pytest.mark.parametrize("breaker, needle", [
    (lambda d: d.update(directory=d["directory"][:1000]), "fewer than 1450"),
    (lambda d: d.update(stocks=d["stocks"][:10]), "qualified setups"),
    (lambda d: [s.update(fwd_pe=None) for s in d["stocks"][:20]], "forward P/E"),
    (lambda d: [s.update(roic=None) for s in d["stocks"][:30]], "ROIC"),
    (lambda d: [x.update(conviction=None) for x in d["directory"][:100]], "conviction coverage"),
    (lambda d: d["pulse"]["bear_signal"].pop("QQQ"), "bear signal"),
    (lambda d: d["pulse"]["cross_assets"]["GLD"].update(price=None), "cross-asset"),
])
def test_each_degradation_is_rejected(breaker, needle):
    d = _good_bootstrap()
    breaker(d)
    reasons, _ = _check(d)
    assert any(needle in r for r in reasons), reasons
