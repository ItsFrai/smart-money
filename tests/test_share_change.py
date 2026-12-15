"""Fresh share-count (dilution) numbers: pure function, warning rule. Synthetic data, no network."""

import math

import numpy as np
import pandas as pd

from dca_engine import compute_dilution_warning
from fetch_history_metrics import SH_NEW_COLS, share_change_metrics


def _q(vals, end="2026-09-30"):
    idx = pd.date_range(end=end, periods=len(vals), freq="QE")
    return pd.Series(vals, index=idx, dtype=float)


def _a(vals, end="2025-12-31"):
    idx = pd.date_range(end=end, periods=len(vals), freq="YE")
    return pd.Series(vals, index=idx, dtype=float)


def test_four_numbers_on_a_five_quarter_series():
    # quarters: 2025-09, 2025-12, 2026-03, 2026-06, 2026-09
    q = _q([100, 102, 104, 106, 110])
    a = _a([90, 102])  # FY2024 90, FY2025 102 (= the 2025-12 quarter)
    m = share_change_metrics(q, a)
    assert math.isclose(m["sh_qoq"], 110 / 106 - 1)
    assert math.isclose(m["sh_yoy"], 110 / 100 - 1)
    assert math.isclose(m["sh_fytd"], 110 / 102 - 1)
    assert m["sh_fytd_q"] == 3
    assert math.isclose(m["sh_last_fy"], 102 / 90 - 1)
    assert m["sh_last_fy_label"] == "FY2025"
    assert m["sh_asof"] == "2026-09-30"


def test_latest_quarter_is_the_year_end_gives_no_fytd():
    q = _q([100, 101, 102, 103, 104], end="2025-12-31")
    m = share_change_metrics(q, _a([95, 104], end="2025-12-31"))
    assert np.isnan(m["sh_fytd"]) and np.isnan(m["sh_fytd_q"])
    assert not np.isnan(m["sh_qoq"]) and not np.isnan(m["sh_yoy"])


def test_split_sized_jump_is_dropped():
    q = _q([100, 100, 100, 100, 200])
    m = share_change_metrics(q, _a([100, 100]))
    assert np.isnan(m["sh_qoq"]) and np.isnan(m["sh_yoy"])


def test_three_quarters_give_qoq_but_not_yoy():
    m = share_change_metrics(_q([100, 101, 103]), None)
    assert math.isclose(m["sh_qoq"], 103 / 101 - 1)
    assert np.isnan(m["sh_yoy"])
    assert np.isnan(m["sh_last_fy"])


def test_yoy_needs_the_quarter_four_back_to_be_about_a_year_earlier():
    q = _q([100, 101, 102, 103, 104]).copy()
    q.index = pd.to_datetime(["2024-03-31", "2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])  # 4 back is ~21 months
    assert np.isnan(share_change_metrics(q, None)["sh_yoy"])


def test_empty_input_is_all_nan_with_every_key_present():
    for args in ((None, None), (pd.Series(dtype=float), pd.Series(dtype=float))):
        m = share_change_metrics(*args)
        assert set(m) == set(SH_NEW_COLS)
        assert all(isinstance(v, float) and np.isnan(v) for v in m.values())


def test_dilution_warning_fires_on_either_number_not_when_both_low():
    assert compute_dilution_warning(1.0, is_pct=True, sh_yoy=5.0)       # fresh number alone
    assert compute_dilution_warning(5.0, is_pct=True, sh_yoy=0.5)       # 3-year alone
    assert compute_dilution_warning(None, is_pct=True, sh_yoy=4.0)
    assert not compute_dilution_warning(2.0, is_pct=True, sh_yoy=2.5)
    assert not compute_dilution_warning(None, is_pct=True, sh_yoy=None)
    assert not compute_dilution_warning(float("nan"), is_pct=True, sh_yoy=float("nan"))
    assert compute_dilution_warning(0.01, is_pct=False, sh_yoy=0.05)    # fractions
    assert compute_dilution_warning(5.0) and not compute_dilution_warning(2.0)  # old one-argument calls unchanged
