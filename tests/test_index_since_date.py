"""The Index DCA Zones card must never say a zone began on a day that hasn't happened yet."""

import numpy as np
import pandas as pd

import macro_pulse as mp


def _benchmarks(last="2026-12-14", n=400, seed=3):
    idx = pd.bdate_range(end=last, periods=n)
    rng = np.random.default_rng(seed)
    out = {k: pd.DataFrame(index=idx) for k in ("open", "high", "low", "close", "volume")}
    for sym in ("SPY", "QQQ", "IWM", "DIA"):
        c = 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
        out["close"][sym] = c
        out["open"][sym] = c * 0.999
        out["high"][sym] = c * 1.005
        out["low"][sym] = c * 0.995
        out["volume"][sym] = 1e6
    return out


def test_monday_run_does_not_date_the_week_to_friday():
    bench = _benchmarks("2026-12-14")  # a Monday; the week's Friday label would be 2026-12-18
    w_close, z_df, _ = mp._eval_index_weekly_status("SPY", bench, None)
    assert pd.Timestamp(w_close.index[-1]) == pd.Timestamp("2026-12-14")
    assert pd.Timestamp(z_df.index[-1]) == pd.Timestamp("2026-12-14")
    zones = mp._eval_index_zones(bench, None)
    for sym, z in zones.items():
        assert z["since"] <= "2026-12-14", (sym, z["since"])


def test_friday_run_keeps_its_own_label_and_earlier_bars_are_untouched():
    bench = _benchmarks("2026-12-11")
    w_close, _, _ = mp._eval_index_weekly_status("SPY", bench, None)
    assert pd.Timestamp(w_close.index[-1]) == pd.Timestamp("2026-12-11")
    assert all(pd.Timestamp(d).weekday() == 4 for d in w_close.index[:-1])
