"""
Nightly forward record of the Deep discount rule (frozen 26 Dec 2026). Same promises as the A+ record
(`signal_ledger.py`): append-only, hash-chained, never back-filled; `ledger_verify.py` checks both.

  data/deep_days.csv     one row per checked day: every stock in Deep discount with its close, and how far
                         the S&P 500 is off its high. Enough to replay "a little each Deep week, sized by the S&P".
  data/deep_entries.csv  one row per stock moving into Deep discount, with the next day's open filled once.

It reads the built `bootstrap.json`, so it logs exactly what the site publishes. Run it after the quality gate.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from ledger_verify import (
    DEEP_COLUMNS, DEEP_DAYS_COLUMNS, DEEP_DAYS_FIELDS, DEEP_DAYS_FILE, DEEP_FILE, DEEP_HASH_FIELDS,
    DEEP_RULE_VERSION, GENESIS_HASH, chain_hash,
)
from signal_ledger import DATA_DIR, _read_rows, _spy_series, _write_rows, fill_entries

BOOT_PATH = os.path.join(os.path.dirname(DATA_DIR), "docs", "data", "bootstrap.json")
NEW_STRETCH_DAYS = 91  # 13 weeks out of Deep discount starts a new entry, as `entryHistory` in web_ui.html does


def update_deep_log(boot: dict, s_open: pd.DataFrame, benchmarks: dict, data_dir: str = DATA_DIR) -> dict:
    """Log the published day (once), fill yesterday's entry opens, save both files."""
    paths = os.path.join(data_dir, DEEP_FILE), os.path.join(data_dir, DEEP_DAYS_FILE)
    entries = _read_rows(paths[0], DEEP_COLUMNS, ("signal_date", "ticker"))
    days = _read_rows(paths[1], DEEP_DAYS_COLUMNS, ("signal_date",))
    held = len(entries), len(days)

    as_of = str(boot["macro"]["as_of"])[:10]
    added: list[str] = []
    if not days or as_of > days[-1]["signal_date"]:  # a logged or earlier date is never touched
        stocks = [d for d in boot["directory"]
                  if d.get("sector") not in ("Crypto", "Index ETF", "Sector ETF", "", None) and d.get("price") and not d.get("extra")]  # the record stays on the original group
        if not stocks:
            raise ValueError("bootstrap.json has no stocks; nothing was logged")
        deep = {d["ticker"]: f"{d['price']:.2f}" for d in stocks if d.get("dca_zone") == "4X DCA" and not d.get("young")}  # the page shows no zone for these
        since = (date.fromisoformat(as_of) - timedelta(days=NEW_STRETCH_DAYS)).isoformat()
        recent = {p.split("=")[0] for day in days if day["signal_date"] >= since for p in day["deep"].split()}
        dd = boot["pulse"]["index_zones"]["SPY"]["dd52"]
        spy_off = "" if dd is None else f"{dd:.2f}"
        spy = _spy_series(benchmarks, "close")
        spy_close = "" if spy is None else f"{float(spy.loc[:as_of].iloc[-1]):.2f}"

        prev = entries[-1]["row_hash"] if entries else GENESIS_HASH
        new_hashes = []
        for t in sorted(set(deep) - recent):
            row = {"signal_date": as_of, "ticker": t, "signal_close": deep[t],
                   # "start" = already Deep when the log began, so not a move into the zone
                   "kind": "entry" if days else "start",
                   "spy_off_high": spy_off, "spy_signal_close": spy_close, "rule_version": DEEP_RULE_VERSION,
                   "entry_date": "", "entry_open": "", "spy_entry_open": ""}
            row["row_hash"] = prev = chain_hash(prev, row, DEEP_HASH_FIELDS)
            entries.append(row)
            new_hashes.append(row["row_hash"])
            added.append(t)

        day = {"signal_date": as_of, "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
               "rule_version": DEEP_RULE_VERSION, "spy_off_high": spy_off, "n_stocks": str(len(stocks)),
               "n_new": str(len(new_hashes)), "deep": " ".join(f"{t}={deep[t]}" for t in sorted(deep))}
        day["day_hash"] = chain_hash(days[-1]["day_hash"] if days else GENESIS_HASH, day, DEEP_DAYS_FIELDS)
        days.append(day)

    filled = fill_entries({"ledger": entries}, s_open, _spy_series(benchmarks, "open"))
    _write_rows(paths[0], DEEP_COLUMNS, entries, held[0])
    _write_rows(paths[1], DEEP_DAYS_COLUMNS, days, held[1])
    return {"date": as_of, "added": added, "entries_filled": filled, "total": len(entries), "days": len(days)}


if __name__ == "__main__":
    with open(BOOT_PATH, encoding="utf-8") as f:
        res = update_deep_log(
            json.load(f),
            pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl")),
            pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl")),
        )
    print(f"[Deep discount log | {res['date']}] added={len(res['added'])} entries_filled={res['entries_filled']} "
          f"total={res['total']} days={res['days']}")
