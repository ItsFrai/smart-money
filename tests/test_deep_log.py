"""The Deep discount forward record: one entry per stretch, append-only, a missed night stays missed."""
import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

from deep_log import update_deep_log
from ledger_verify import DEEP_DAYS_FILE, DEEP_FILE, DEEP_RULE_VERSION, check_files, main, parse_csv, verify_append_only

DATES = pd.to_datetime(["2030-01-02", "2030-01-03", "2030-01-04", "2030-01-07", "2030-05-01"])


def boot(day, deep):
    row = lambda t, sector: {"ticker": t, "sector": sector, "price": 10.0, "dca_zone": "4X DCA" if t in deep else "1X DCA"}
    return {"macro": {"as_of": day}, "pulse": {"index_zones": {"SPY": {"dd52": -6.5}}},
            "directory": [row("AAA", "Energy"), row("BBB", "Energy"), row("ETF", "Sector ETF")]}


class DeepLog(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.opens = pd.DataFrame({"AAA": 11.0, "BBB": 12.0}, index=DATES)
        self.bench = {k: pd.DataFrame({"SPY": 500.0}, index=DATES) for k in ("open", "close")}

    def run_day(self, day, deep):
        upto = self.opens.loc[:day]
        return update_deep_log(boot(day, deep), upto, {k: v.loc[:day] for k, v in self.bench.items()}, self.dir)

    def read(self, name):
        with open(os.path.join(self.dir, name), encoding="utf-8") as f:
            return f.read()

    def test_record(self):
        self.assertEqual(self.run_day("2030-01-02", {"AAA", "ETF"})["added"], ["AAA"])
        before = self.read(DEEP_FILE), self.read(DEEP_DAYS_FILE)
        self.assertEqual(self.run_day("2030-01-02", {"AAA", "BBB"})["added"], [])  # same day twice
        self.assertEqual(self.read(DEEP_DAYS_FILE), before[1])
        self.assertEqual(self.run_day("2030-01-04", {"BBB"})["added"], ["BBB"])    # 3 Jan stays missed
        self.assertEqual(self.run_day("2030-01-07", {"AAA", "BBB"})["added"], [])  # same stretch
        self.assertEqual(self.run_day("2030-05-01", {"AAA"})["added"], ["AAA"])    # 13+ weeks later

        rows = parse_csv(self.read(DEEP_FILE))[1]
        self.assertEqual([(r["ticker"], r["kind"], r["entry_date"]) for r in rows],
                         [("AAA", "start", "2030-01-03"), ("BBB", "entry", "2030-01-07"), ("AAA", "entry", "")])
        self.assertEqual((rows[0]["entry_open"], rows[0]["spy_off_high"]), ("11.0000", "-6.50"))
        days = parse_csv(self.read(DEEP_DAYS_FILE))[1]
        self.assertEqual([d["signal_date"] for d in days], ["2030-01-02", "2030-01-04", "2030-01-07", "2030-05-01"])
        self.assertEqual((days[0]["deep"], days[0]["n_stocks"]), ("AAA=10.00", "2"))

        self.assertEqual(check_files(self.dir), [])
        self.assertEqual(verify_append_only(before[0], self.read(DEEP_FILE), "deep"), [])
        self.assertEqual(verify_append_only(before[1], self.read(DEEP_DAYS_FILE), "deep_days"), [])
        self.assertEqual(main(["--logged", "--data-dir", self.dir]), 0)  # 2030 is past any real "today"
        with open(os.path.join(self.dir, DEEP_DAYS_FILE), "w", encoding="utf-8") as f:
            f.write(self.read(DEEP_DAYS_FILE).replace("AAA=10.00", "AAA=9.00", 1))
        self.assertTrue(check_files(self.dir))

    def test_added_stock_is_not_logged(self):
        b = boot("2030-01-02", {"AAA", "BBB"})
        b["directory"][1]["extra"] = 1
        res = update_deep_log(b, self.opens.loc[:"2030-01-02"], self.bench, self.dir)
        self.assertEqual(res["added"], ["AAA"])
        self.assertEqual(parse_csv(self.read(DEEP_DAYS_FILE))[1][0]["n_stocks"], "1")

    def test_both_rule_versions_in_one_file(self):
        with mock.patch("deep_log.DEEP_RULE_VERSION", "deep-v1"):
            self.run_day("2030-01-02", {"AAA"})
        before = self.read(DEEP_FILE), self.read(DEEP_DAYS_FILE)
        self.run_day("2030-01-04", {"AAA", "BBB"})
        self.assertEqual([r["rule_version"] for r in parse_csv(self.read(DEEP_FILE))[1]], ["deep-v1", DEEP_RULE_VERSION])
        self.assertEqual(check_files(self.dir), [])
        self.assertEqual(verify_append_only(before[0], self.read(DEEP_FILE), "deep"), [])
        self.assertEqual(verify_append_only(before[1], self.read(DEEP_DAYS_FILE), "deep_days"), [])

    def test_not_logged_when_empty(self):
        self.assertEqual(main(["--logged", "--data-dir", self.dir]), 1)


if __name__ == "__main__":
    unittest.main()
