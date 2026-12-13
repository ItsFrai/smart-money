"""Conviction caps decide what counts as A+, so their edges are pinned here."""

import pytest

from dca_engine import compute_falling_knife_cap, compute_technical_and_conviction

# Location 63 (deepest dip), so the dip gate keeps the full exhaustion score.
DEEP = dict(w_tension=5.0, m_tension=3.0, w_rsi=20.0, aligned=True)


def _conv(exh: float, fund: float, zone: str = "3X DCA", trap: bool = False) -> dict:
    return compute_technical_and_conviction(
        cur_zone=zone, exhaustion={"raw_score": exh}, fund_score=fund, is_trap=trap, **DEEP
    )


@pytest.mark.parametrize("exh, in_zone, cap", [
    (0, True, 64), (5, True, 66), (9, True, 68), (10, True, 70), (11, True, 75), (15, True, 94),
    (16, True, 99), (36, True, 99), (0, False, 99), (9, False, 99),
])
def test_falling_knife_cap_table(exh, in_zone, cap):
    assert compute_falling_knife_cap(exh, in_zone) == cap


def test_location_is_maxed_for_these_inputs():
    assert _conv(20, 99)["location"] == 63


def test_exhaustion_9_in_buy_zone_can_never_be_a_plus():
    r = _conv(9, 99)
    assert r["exhaustion"] == 9
    assert r["conviction"] == 68 < 70
    assert r["conviction_cap_reason"].startswith("Falling knife cap")


def test_exhaustion_10_in_buy_zone_reaches_exactly_70():
    assert _conv(10, 99)["conviction"] == 70


def test_exhaustion_11_is_held_on_the_ramp_and_16_uncapped():
    r11 = _conv(11, 99)
    assert r11["conviction"] == 75  # cap = round(70 + 29 / 6)
    assert r11["conviction_cap_reason"].startswith("Stabilizing ramp cap")
    r16 = _conv(16, 99)
    assert r16["conviction_cap_reason"] is None
    assert r16["conviction"] == round(99 ** 0.55 * (63 + 16) ** 0.45)


def test_trap_is_hard_capped_at_42():
    r = _conv(30, 99, trap=True)
    assert r["conviction"] == 42
    assert r["conviction_cap_reason"] == "Trap hard cap (<=42)"


def test_quality_floor_below_55_and_lifted_at_55():
    low = _conv(30, 46)
    assert low["conviction"] == 54  # cap = round(49 + 50 * (46 - 45) / 10)
    assert low["conviction_cap_reason"].startswith("Quality floor")
    assert _conv(30, 55)["conviction_cap_reason"] is None


def test_outside_buy_zone_low_exhaustion_is_not_knife_capped():
    # Documents current behaviour: in 1X DCA a stock can reach 70+ with exhaustion under 10,
    # which is why "New A+" triggers and the A+ filter can disagree (see the code health review).
    r = _conv(5, 99, zone="1X DCA")
    assert r["conviction"] >= 70
    assert r["conviction_cap_reason"] is None
