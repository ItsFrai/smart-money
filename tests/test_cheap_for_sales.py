"""'Cheap for its sales' row: 25%+ under the stock's own 4-year price/sales, shown only when the build sent the number."""
import json
import shutil
import subprocess

import pytest

import build_static_site as bss
import smart_money_sniper as sms
from test_glance import UI, _price_val_js
from test_twelve_month_bands import screener  # noqa: F401  (fixture)


def _d(vs_med, **meta):
    band = {"name": "Price / Sales", "val": 5, "med": 8, **({} if vs_med is None else {"vs_med": vs_med})}
    return {"ticker": "X", "current": {}, "meta": {"val_bands": [band], **meta}}


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
@pytest.mark.parametrize("vs_med,want", [
    (-25, "Yes, 25% below its 4-year usual"), (-24.6, "Yes, 25% below its 4-year usual"),
    (-24.4, "No, 24% below its 4-year usual"), (14, "No, 14% above its 4-year usual"),
    (0.2, "No, in line with its 4-year usual"), (None, None),
])
def test_row_text(vs_med, want):
    out = _price_val_js(_d(vs_med))["price"]
    if want is None:
        assert "Cheap for its sales" not in out
    else:
        assert want in out and 'class="tt" title="' in out


def test_funds_get_no_row_and_the_list_data_does_not_grow():
    html = open(UI, encoding="utf-8").read()
    assert "if (fund) {\n    const cheap = cheapForSales(m);" in html  # "fund" = a company with fundamentals
    assert "vs_med" not in json.dumps(bss._lean_stock_item({"ticker": "A", "val_bands": _d(-30)["meta"]["val_bands"]}))


def _ps(stock):
    return next(b for b in stock["val_bands"] if b["name"] == "Price / Sales")


def test_the_build_sends_the_comparison(screener):  # noqa: F811
    assert isinstance(_ps(screener["T003"])["vs_med"], float)


def test_no_comparison_on_the_fallback_basis(request, monkeypatch):
    real = sms.compute_historical_self_bands

    def no_current(*a, **k):
        out = real(*a, **k)
        out["T003"].pop("ps_cur")
        return out

    monkeypatch.setattr(sms, "compute_historical_self_bands", no_current)
    assert "vs_med" not in _ps(request.getfixturevalue("screener")["T003"])
