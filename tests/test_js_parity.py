"""computeFibZoneJS / computeVolDemandZoneJS in web_ui.html must match their Python twins."""

import json
import math
import os
import re
import shutil
import subprocess

import pytest

import dca_engine as de
from synthetic import weekly_ohlcv

UI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web_ui.html")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def _js_source() -> str:
    html = open(UI, encoding="utf-8").read()
    parts = [re.search(r"^const isNum = .*$", html, re.M).group(0)]
    for name in ("computeFibZoneJS", "computeVolDemandZoneJS"):
        start = html.index(f"function {name}(")
        end = html.index("\n}\n", start) + 3
        parts.append(html[start:end])
    parts.append(
        'const data = JSON.parse(require("fs").readFileSync(0, "utf8"));'
        "console.log(JSON.stringify(data.map(c => ({fib: computeFibZoneJS(c.full, c.view, c.tf), vd: computeVolDemandZoneJS(c.view)}))));"
    )
    return "\n".join(parts)


def _candles(z):
    return [{"d": str(i.date()), "o": float(r.open), "h": float(r.high), "l": float(r.low), "c": float(r.close),
             "v": float(r.volume) if math.isfinite(r.volume) else None, "z": str(r.zone)} for i, r in z.iterrows()]


def _run(volume: str, n_cases: int = 40):
    py, cases = [], []
    for seed in range(n_cases):
        z = de.compute_candle_zones(weekly_ohlcv(100 + seed, 60 + 7 * seed, volume=volume), "W")
        view = z.iloc[-(14 + 5 * seed % (len(z) - 14)):]
        py.append((de.detect_fib_smart_money_zone(z, view, "W"), de.detect_smart_money_zone(view)))
        cases.append({"full": _candles(z), "view": _candles(view), "tf": "W"})
    out = subprocess.run(["node", "-e", _js_source()], input=json.dumps(cases), capture_output=True, text=True, check=True)
    return py, json.loads(out.stdout)


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return all(abs(a[k] - b[k]) <= 0.011 if isinstance(a[k], float) else a[k] == b[k] for k in a)


@pytest.mark.parametrize("volume", ["normal", "zero", "gaps"])
def test_fib_zone_matches(volume):
    py, js = _run(volume)
    assert [i for i, ((pf, _), j) in enumerate(zip(py, js)) if not _same(pf, j["fib"])] == []


def test_volume_shelf_matches_with_normal_volume():
    py, js = _run("normal")
    assert [i for i, ((_, pv), j) in enumerate(zip(py, js)) if not _same(pv, j["vd"])] == []


@pytest.mark.xfail(strict=True, reason="Known drift: with no volume Python still draws a shelf, JS draws none")
def test_volume_shelf_matches_with_zero_volume():
    py, js = _run("zero")
    assert [i for i, ((_, pv), j) in enumerate(zip(py, js)) if not _same(pv, j["vd"])] == []


@pytest.mark.xfail(strict=True, reason="Known drift: a missing volume value turns the Python weights into NaN")
def test_volume_shelf_matches_with_missing_volume():
    py, js = _run("gaps")
    assert [i for i, ((_, pv), j) in enumerate(zip(py, js)) if not _same(pv, j["vd"])] == []
