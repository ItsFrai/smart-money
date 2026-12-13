"""
Golden-file test for build_universe_directory: any change to zones, location, exhaustion,
tech or conviction for a fixed synthetic universe shows up here.

When a scoring change is intended, regenerate the file in the same pull request:
    UPDATE_GOLDEN=1 pytest tests/test_directory_golden.py
and explain the diff in the PR.
"""

import json
import os

import pandas as pd

import dca_engine as de
from synthetic import daily_universe, screener_rows

GOLDEN = os.path.join(os.path.dirname(__file__), "golden", "directory.json")
FIELDS = ("dca_zone", "dca_zone_m", "location_score", "exhaustion_score", "exhaustion_state",
          "tech_score", "conviction", "conviction_cap_reason", "new_trigger")


def _snapshot(tmp_path, monkeypatch) -> dict:
    monkeypatch.setattr(de, "DATA_DIR", str(tmp_path))  # never read the real data/ folder
    tickers, f, bench = daily_universe(30)
    dirs = de.build_universe_directory(
        f["open"], f["high"], f["low"], f["close"], bench, pd.DataFrame(),
        {t: "Information Technology" for t in tickers}, screener_rows(tickers),
        s_vol=f["volume"], crypto_ohlcv={},
    )
    return {d["ticker"]: {k: d.get(k) for k in FIELDS} for d in sorted(dirs, key=lambda d: d["ticker"])}


def test_directory_matches_golden(tmp_path, monkeypatch):
    snap = json.loads(json.dumps(_snapshot(tmp_path, monkeypatch)))
    if os.environ.get("UPDATE_GOLDEN") == "1":
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        with open(GOLDEN, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, indent=1, sort_keys=True)
            fh.write("\n")
    with open(GOLDEN, encoding="utf-8") as fh:
        golden = json.load(fh)
    changed = {t: (golden.get(t), snap.get(t)) for t in set(golden) | set(snap) if golden.get(t) != snap.get(t)}
    assert changed == {}, f"{len(changed)} tickers changed, e.g. {list(changed.items())[:3]}"
