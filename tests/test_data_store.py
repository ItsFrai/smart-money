"""The tracked metadata tables must load as Parquet, never as pickles."""

import os
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import data_store  # noqa: E402


class DataStoreTests(unittest.TestCase):
    def test_round_trip_keeps_values_and_index(self):
        df = pd.DataFrame({
            "ticker": ["AAPL", "MSFT", None],
            "roic": [0.31, float("nan"), 0.12],
            "fye": pd.to_datetime(["2025-09-30", "2025-06-30", "2024-12-31"]),
            "flag": [True, False, True],
        })
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.parquet")
            data_store.write_table(df, path)
            back = data_store.read_table(path)
            self.assertFalse(os.path.exists(path + ".tmp"))
        self.assertEqual(list(back.columns), list(df.columns))
        self.assertEqual(back["ticker"].tolist()[:2], ["AAPL", "MSFT"])
        self.assertTrue(pd.isna(back["ticker"].iloc[2]))
        self.assertAlmostEqual(back["roic"].iloc[0], 0.31)
        self.assertTrue(back["fye"].equals(df["fye"]))

    def test_missing_file_is_empty_frame(self):
        self.assertTrue(data_store.read_table("/nonexistent/x.parquet").empty)

    def test_mixed_type_column_is_written(self):
        df = pd.DataFrame({"ticker": ["A", "B", "C"], "odd": ["x", 3, None]})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.parquet")
            data_store.write_table(df, path)
            back = data_store.read_table(path)
        self.assertEqual(back["odd"].tolist()[:2], ["x", "3"])

    def test_tracked_tables_load(self):
        for path, cols in [
            (data_store.FUNDAMENTALS_PATH, {"ticker", "fye"}),
            (data_store.VALUATIONS_PATH, {"ticker"}),
            (data_store.HISTORY_METRICS_PATH, {"ticker"}),
        ]:
            with self.subTest(path=os.path.basename(path)):
                df = data_store.read_table(path)
                self.assertFalse(df.empty)
                self.assertTrue(cols.issubset(df.columns))

    def test_no_pickles_are_tracked_in_git(self):
        try:
            out = subprocess.run(["git", "ls-files", "*.pkl"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git not available")
        self.assertEqual(out.strip(), "", "pickle files are tracked in git; use data_store (Parquet) instead")


if __name__ == "__main__":
    unittest.main()
