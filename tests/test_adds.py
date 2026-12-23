"""PR 2 "adds": data helpers for the Burning cash chip, Strong setup tag and volatility label (synthetic data only)."""
import math

import pytest

from dca_engine import annualised_vol, fcf_negative_last, strong_setup_flag, volatility_thirds


# ---- Burning cash -------------------------------------------------------------------------------------------
def test_fcf_negative_last_cases():
    assert fcf_negative_last([{"year": 2024, "fcf": 5}, {"year": 2025, "fcf": -1.0}]) is True
    assert fcf_negative_last([{"year": 2024, "fcf": -5}, {"year": 2025, "fcf": 2.0}]) is False  # only the latest year counts
    assert fcf_negative_last([{"year": 2025, "fcf": None}]) is False
    assert fcf_negative_last([{"year": 2025, "fcf": float("nan")}]) is False
    assert fcf_negative_last([]) is False and fcf_negative_last(None) is False
    assert fcf_negative_last([{"year": 2025, "fcf": -9}], is_fin=True) is False  # banks and insurers are skipped


def test_fcf_negative_last_12_months_decides_first():
    up, down = [{"year": 2025, "fcf": 5}], [{"year": 2025, "fcf": -5}]
    assert fcf_negative_last(up, ttm={"fcf": -1}) is True
    assert fcf_negative_last(down, ttm={"fcf": 1}) is False
    assert fcf_negative_last(down, ttm={"fcf": None}) is True  # missing: the fiscal year decides
    assert fcf_negative_last([], ttm={"fcf": -1}) is True
    assert fcf_negative_last(up, is_fin=True, ttm={"fcf": -1}) is False


# ---- Strong setup -------------------------------------------------------------------------------------------
def _series(n=40):
    """Prices flat at 100 for 30 weeks (earlier low 80 at week 20), then a drop to 60; Conviction 40 -> 50."""
    close = [100.0] * n
    conv = [45] * n
    k = min(20, n - 10)
    close[k] = 80.0
    conv[k] = 40
    close[-1] = 60.0
    conv[-1] = 50
    return close, conv


def test_strong_setup_all_three_pass():
    c, v = _series()
    assert strong_setup_flag(c, v, "4X DCA") is True


def test_strong_setup_each_condition_fails_alone():
    c, v = _series()
    assert strong_setup_flag(c, v, "3X DCA") is False  # (a) zone
    c2 = list(c); c2[-1] = 65.0                         # 65 is only 18.75% under 80
    assert strong_setup_flag(c2, v, "4X DCA") is False  # (b) not deep enough
    v2 = list(v); v2[-1] = 44                           # +4 points only
    assert strong_setup_flag(c, v2, "4X DCA") is False  # (c) Conviction not rising enough


def test_strong_setup_boundaries():
    c, v = _series()
    c[-1] = 64.0  # exactly 20% under 80
    v[-1] = 45    # exactly +5
    assert strong_setup_flag(c, v, "4X DCA") is True


def test_strong_setup_low_is_taken_from_weeks_t26_to_t4_only():
    c, v = _series()
    c[-3] = 10.0  # a lower close inside the last 3 weeks must not count as "the earlier low"
    assert strong_setup_flag(c, v, "4X DCA") is True
    c3, v3 = _series()
    c3[-28] = 1.0  # week t-27 is outside the window
    assert strong_setup_flag(c3, v3, "4X DCA") is True


def test_strong_setup_short_or_missing_history():
    c, v = _series(20)
    assert strong_setup_flag(c, v, "4X DCA") is False
    c, v = _series()
    v[20] = None  # Conviction missing at the earlier low
    assert strong_setup_flag(c, v, "4X DCA") is False
    assert strong_setup_flag([], [], "4X DCA") is False


# ---- Volatility label ---------------------------------------------------------------------------------------
def test_volatility_thirds_split():
    vols = {f"T{i}": 0.1 + i * 0.01 for i in range(9)}
    lab = volatility_thirds(vols)
    assert [lab[f"T{i}"] for i in range(9)] == ["s"] * 3 + ["n"] * 3 + ["v"] * 3
    assert volatility_thirds({}) == {}
    assert volatility_thirds({"A": None, "B": 0.2}) == {"B": "s"}


def test_annualised_vol():
    flat = [100.0] * 300
    assert annualised_vol(flat) == pytest.approx(0.0, abs=1e-12)
    assert annualised_vol([100.0] * 50) is None  # too short
    zig = [100.0 if i % 2 == 0 else 101.0 for i in range(300)]
    v = annualised_vol(zig)
    assert v is not None and 0.1 < v < 0.25 and math.isfinite(v)
