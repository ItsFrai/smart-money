"""The signal weeks Python writes to the data (`gap_x`, `gap_bar`)."""
from dca_engine import buy_gap_series, buy_gap_signals, weeks_since_gap_cross


# The page no longer draws the signal (kept in the data, not shown), so these pin the Python with fixed values.
def test_gap_formula_by_hand():
    up, down = list(range(40)), [200 - i for i in range(40)]
    assert buy_gap_series(up, down)[30] == 100 and buy_gap_series(down, up)[30] == 0
    assert buy_gap_series([5] * 40, [9] * 40)[30] == 50


def test_gap_needs_26_earlier_weeks_and_skips_missing_values():
    conv, px = [50 + i % 7 for i in range(80)], [100 + i for i in range(80)]
    g = buy_gap_series(conv, px)
    assert g[:26] == [None] * 26 and all(0 <= v <= 100 for v in g[26:])
    assert buy_gap_series([None] * 20 + conv[20:], px)[:46] == [None] * 46  # 20 missing + 26 needed


def test_gap_uses_only_the_last_51_weeks_and_never_looks_ahead():
    conv, px = [(i * 37) % 91 for i in range(120)], [100 + (i * 53) % 77 for i in range(120)]
    full = buy_gap_series(conv, px)
    assert buy_gap_series(conv[:80], px[:80]) == full[:80]
    assert buy_gap_series(conv[:5] + [999] + conv[6:], px)[70] == full[70]  # 60 weeks back is outside the window


def _dots(gap, deep):
    return [i for i, x in enumerate(buy_gap_signals(gap, ["4X DCA" if i in deep else "2X DCA" for i in range(len(gap))])) if x]


def test_signal_needs_deep_discount_within_four_weeks_of_the_cross():
    gap = [50] + [80] * 9  # crosses in week 1
    assert _dots(gap, {1}) == [1]
    assert _dots(gap, {2}) == [2] and _dots(gap, {5}) == [5]
    assert _dots(gap, {6}) == []  # 5 weeks later: too late
    assert _dots(gap, {3, 4}) == [3]  # only the first Deep week
    assert _dots(gap, {1, 2}) == [1]
    assert _dots([50, 80, 74, 80, 80], {4}) == [4]  # its own second cross, in week 3
    assert _dots([50, 80, 74, 70, 70], {4}) == []  # gap under 75 before Deep
    assert _dots([50, 80, None, 80, 80], {3}) == []  # a week with no gap ends the wait
    assert _dots([50, 80, 70, 80, 80], {3}) == [3]  # two crosses, one dot


def _one_cross(weeks_ago, z="4X DCA"):
    """Price falls and Conviction is flat-low, then Conviction jumps once: a single cross `weeks_ago` weeks back."""
    n, at = 60, 59 - weeks_ago
    series = [{"d": i, "conv": 90 if i >= at else 50 - i * 0.1, "fund_mode": "pit"} for i in range(n)]
    return series, [{"d": i, "c": 200 - i, "z": z} for i in range(n)]


def test_a_cross_counts_for_four_weeks():
    assert [weeks_since_gap_cross(*_one_cross(w)) for w in (0, 3, 4)] == [0, 3, None]
    assert weeks_since_gap_cross(*_one_cross(0, z="2X DCA")) is None
    assert weeks_since_gap_cross([], []) is None  # a file with no score history must not stop the build


def test_unfinished_week_is_left_out_and_weeks_count_from_the_last_finished_one():
    series, candles = _one_cross(3)
    series.append({"d": 60, "conv": 1, "fund_mode": "live"})
    candles.append({"d": 60, "c": 1, "z": "4X DCA"})
    assert weeks_since_gap_cross(series, candles) == 3
