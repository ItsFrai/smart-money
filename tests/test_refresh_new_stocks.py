"""A stock with no history row is fetched first, even though its valuation row is new."""
import pandas as pd

import refresh_incremental as ri


def test_no_history_row_counts_as_never_fetched():
    val = pd.DataFrame({"ticker": ["OLD", "NEW"], "fetched_date": ["2030-01-01", "2030-02-01"]})

    def trickle(hist_tickers):
        return ri._select_targets(
            ["OLD", "NEW"], val, {}, pd.Timestamp("2030-02-01"), deep_dca_set=set(), top150_conv_set=set(),
            conv_map={}, scr_set=set(), hist_tickers=hist_tickers)[3]

    assert trickle({"OLD"}) == ["NEW", "OLD"]
    assert trickle({"OLD", "NEW"}) == ["OLD", "NEW"]  # with a history row it keeps its place
    assert trickle(None) == ["OLD", "NEW"]
    assert val["fetched_date"].tolist() == ["2030-01-01", "2030-02-01"]  # nothing written back
