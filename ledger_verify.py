r"""
Tamper checks for the A+ Signal Record (stdlib only, so CI can run it with no `pip install`).

The record is three CSV files under `data/`:
  - signal_ledger.csv    facts: one row per logged A+ signal (signal-time fields are hash-chained;
                         the three entry fields are filled once, the next morning)
  - signal_outcomes.csv  results: one row per signal; each result cell is filled once, when
                         its horizon matures, and never changed (only `status` may change)
  - signal_days.csv      one row for every day the job checked, including days with zero signals

What this module can tell you:
  - `verify_append_only(previous_text, current_text, kind)`: did anything that was already
    committed change, disappear, move, or get back-dated?
  - `verify_chain`: do the SHA-256 hash chains still add up?
  - `verify_history`: the same, for every commit in git history.

Run `python ledger_verify.py --help`. Exit code 1 means the record was edited.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import subprocess
import sys
from datetime import date, timedelta
from typing import Iterable

RULE_VERSION = "aplus-v2"  # v2 (23 Dec 2026): price vs own 4 years reads the last 12 months, not the last fiscal year
MIGRATED_RULE_VERSION = "aplus-v1"  # the rule the first-format rows were logged under; never bump it, their hashes contain it
GENESIS_HASH = "0" * 64
NA = "n/a"  # a result cell that was settled but cannot be computed (kept so it is never refilled)

HORIZONS = (30, 90, 180, 365)

LEDGER_COLUMNS_V1 = [
    "entry_date", "ticker", "entry_price", "conviction", "fund_score", "tech_score", "exh_score",
    "dca_zone", "bear_state", "spy_entry", "r60", "r90", "r180", "r365",
    "spy60", "spy90", "spy180", "spy365", "mae90", "status",
]

# Fields covered by the hash chain: everything known at signal time, in this fixed order.
LEDGER_HASH_FIELDS = [
    "signal_date", "ticker", "signal_close", "conviction", "fund_score", "tech_score",
    "exh_score", "dca_zone", "bear_state", "spy_signal_close", "rule_version",
]
LEDGER_ENTRY_FIELDS = ["entry_date", "entry_open", "spy_entry_open"]
LEDGER_COLUMNS = LEDGER_HASH_FIELDS + ["row_hash"] + LEDGER_ENTRY_FIELDS

OUTCOME_COLUMNS = (
    ["signal_date", "ticker"]
    + [f"{k}{h}" for h in HORIZONS for k in ("r", "spy", "univ")]
    + ["mae90", "status"]
    + ["aplus5"]  # added later, at the end: was the stock still A+ 5 trading days after the signal? (yes / no / n/a)
)
DAYS_COLUMNS = ["signal_date", "run_utc", "rule_version", "n_universe", "n_picks", "universe", "day_hash", "note"]
DAYS_COLUMNS += ["aplus"]  # added later, at the end: every ticker that met the A+ rule that day ("none" if nobody did)

# Columns that may be appended to the END of a file that was committed without them. Adding any other
# column, or one anywhere else, is still treated as tampering. A deliberate change to this list is a
# deliberate change to the record's rules.
ADDED_LATER = {"ledger": [], "outcomes": ["aplus5"], "days": ["aplus"]}
WEEK_CHECK_BARS = 5  # trading days after the signal date on which "still A+?" is recorded

LEDGER_FILE = "signal_ledger.csv"
OUTCOMES_FILE = "signal_outcomes.csv"
DAYS_FILE = "signal_days.csv"

# The Deep discount record (`deep_log.py`), held to the same rules.
DEEP_RULE_VERSION = "deep-v2"  # v2: stocks under a year of prices are no longer counted (v1 rows stay as written)
DEEP_FILE = "deep_entries.csv"
DEEP_DAYS_FILE = "deep_days.csv"
DEEP_HASH_FIELDS = ["signal_date", "ticker", "signal_close", "kind", "spy_off_high", "spy_signal_close", "rule_version"]
DEEP_COLUMNS = DEEP_HASH_FIELDS + ["row_hash"] + LEDGER_ENTRY_FIELDS
DEEP_DAYS_FIELDS = ["signal_date", "run_utc", "rule_version", "spy_off_high", "n_stocks", "n_new", "deep"]
DEEP_DAYS_COLUMNS = DEEP_DAYS_FIELDS + ["day_hash"]

SPECS: dict[str, dict] = {
    "ledger": {
        "file": LEDGER_FILE,
        "columns": LEDGER_COLUMNS,
        "keys": ("signal_date", "ticker"),
        "write_once": set(LEDGER_ENTRY_FIELDS),
        "mutable": set(),
    },
    "outcomes": {
        "file": OUTCOMES_FILE,
        "columns": OUTCOME_COLUMNS,
        "keys": ("signal_date", "ticker"),
        "write_once": set(OUTCOME_COLUMNS) - {"signal_date", "ticker", "status"},
        "mutable": {"status"},
    },
    "days": {
        "file": DAYS_FILE,
        "columns": DAYS_COLUMNS,
        "keys": ("signal_date",),
        "write_once": set(),
        "mutable": set(),
    },
    "deep": {
        "file": DEEP_FILE,
        "columns": DEEP_COLUMNS,
        "keys": ("signal_date", "ticker"),
        "write_once": set(LEDGER_ENTRY_FIELDS),
        "mutable": set(),
    },
    "deep_days": {
        "file": DEEP_DAYS_FILE,
        "columns": DEEP_DAYS_COLUMNS,
        "keys": ("signal_date",),
        "write_once": set(),
        "mutable": set(),
    },
}


# ---------------------------------------------------------------- hashing

def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_row_hash(prev_hash: str, row: dict) -> str:
    """SHA-256 of the previous row's hash plus this row's signal-time fields, joined by '|'."""
    return _sha(prev_hash + "\n" + "|".join(str(row.get(c, "")) for c in LEDGER_HASH_FIELDS))


def compute_day_hash(prev_hash: str, row: dict, pick_hashes: Iterable[str]) -> str:
    """Chain hash for one checked day. Includes the hashes of that day's picks, sorted."""
    parts = [row.get(c, "") for c in ("signal_date", "rule_version", "n_universe", "n_picks", "universe")]
    parts.append(",".join(sorted(pick_hashes)))
    if row.get("aplus", ""):  # rows written before this column existed hash exactly as they always did
        parts.append(row["aplus"])
    return _sha(prev_hash + "\n" + "|".join(str(p) for p in parts))


def chain_hash(prev_hash: str, row: dict, fields: list[str]) -> str:
    return _sha(prev_hash + "\n" + "|".join(str(row.get(c, "")) for c in fields))


# ---------------------------------------------------------------- reading

def parse_csv(text: str) -> tuple[list[str], list[dict]]:
    """Parse CSV text into (header, rows). Every cell stays a string, exactly as written."""
    if not text.strip():
        return [], []
    reader = csv.reader(io.StringIO(text))
    header = next(reader)
    rows = []
    for rec in reader:
        if not rec:
            continue
        rows.append({h: (rec[i] if i < len(rec) else "") for i, h in enumerate(header)})
    return header, rows


def is_v1_header(header: list[str]) -> bool:
    return "entry_date" in header and "entry_price" in header and "signal_date" not in header


def migrate_v1(header: list[str], rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Convert an old-format ledger into (ledger, outcomes, days) rows.

    Only a ledger with no matured results can be migrated (the old 60-day horizon does not map
    onto the new 30-day one). Signal-time cells are copied as the exact text they had. The
    entry fields start blank and are filled once, from the next trading day's open.
    """
    for r in rows:
        for c in ("r60", "r90", "r180", "r365", "spy60", "spy90", "spy180", "spy365", "mae90"):
            if (r.get(c) or "").strip():
                raise ValueError("old ledger already has matured results; migrate by hand")
    ordered = sorted(
        rows,
        key=lambda r: (r["entry_date"], -float(r.get("conviction") or 0), r["ticker"]),
    )
    ledger: list[dict] = []
    prev = GENESIS_HASH
    for r in ordered:
        row = {
            "signal_date": r["entry_date"], "ticker": r["ticker"], "signal_close": r.get("entry_price", ""),
            "conviction": r.get("conviction", ""), "fund_score": r.get("fund_score", ""),
            "tech_score": r.get("tech_score", ""), "exh_score": r.get("exh_score", ""),
            "dca_zone": r.get("dca_zone", ""), "bear_state": r.get("bear_state", ""),
            "spy_signal_close": r.get("spy_entry", ""), "rule_version": MIGRATED_RULE_VERSION,
            "entry_date": "", "entry_open": "", "spy_entry_open": "",
        }
        row["row_hash"] = compute_row_hash(prev, row)
        prev = row["row_hash"]
        ledger.append(row)
    outcomes = []
    for row, r in zip(ledger, ordered):
        o = {c: "" for c in OUTCOME_COLUMNS}
        o["signal_date"], o["ticker"] = row["signal_date"], row["ticker"]
        o["status"] = "delisted" if (r.get("status") or "").strip().lower() == "delisted" else "open"
        outcomes.append(o)
    days: list[dict] = []
    prev = GENESIS_HASH
    for d in sorted({r["signal_date"] for r in ledger}):
        picks = [r for r in ledger if r["signal_date"] == d]
        day = {
            "signal_date": d, "run_utc": "", "rule_version": MIGRATED_RULE_VERSION, "n_universe": "",
            "n_picks": str(len(picks)), "universe": "",
            "aplus": " ".join(sorted(p["ticker"] for p in picks)),
            "note": "migrated from the first ledger format; the scored universe was not recorded",
        }
        day["day_hash"] = compute_day_hash(prev, day, [p["row_hash"] for p in picks])
        prev = day["day_hash"]
        days.append(day)
    return ledger, outcomes, days


def rows_to_text(columns: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([r.get(c, "") for c in columns])
    return buf.getvalue()


def previous_as_current_format(kind: str, previous_text: str) -> str:
    """If `previous_text` is the old ledger format, return it converted (once) to the new one."""
    header, rows = parse_csv(previous_text)
    if kind == "ledger" and is_v1_header(header):
        ledger, _, _ = migrate_v1(header, rows)
        return rows_to_text(LEDGER_COLUMNS, ledger)
    return previous_text


# ---------------------------------------------------------------- checks

def verify_append_only(previous_text: str, current_text: str, kind: str) -> list[str]:
    """
    Compare the committed version of a file with the new one. Returns a list of problems;
    an empty list means the new file only adds rows and fills write-once cells.

    Fails on: a removed row or column, a changed non-blank cell, a blank cell filled when it is
    not a write-once cell, rows reordered or inserted, or a new row dated before the last
    committed date.
    """
    spec = SPECS[kind]
    try:
        previous_text = previous_as_current_format(kind, previous_text)
    except ValueError as e:
        return [f"{spec['file']}: the committed old-format ledger cannot be converted: {e}"]
    if not previous_text.strip():
        return []
    p_head, p_rows = parse_csv(previous_text)
    c_head, c_rows = parse_csv(current_text)
    problems: list[str] = []
    if not c_head:
        return [f"{spec['file']}: file is empty but {len(p_rows)} rows were committed"]
    if p_head != c_head:
        removed = [c for c in p_head if c not in c_head]
        added = [c for c in c_head if c not in p_head]
        allowed = ADDED_LATER.get(kind, [])
        if not removed and added and c_head == p_head + added and all(c in allowed for c in added):
            added = []  # the columns this file is expected to grow, appended at the end: fine
        if removed:
            problems.append(f"{spec['file']}: columns removed: {removed}")
        if added:
            problems.append(f"{spec['file']}: columns added: {added}")
        if not removed and not added and c_head != p_head and set(c_head) == set(p_head):
            problems.append(f"{spec['file']}: columns reordered")
        if problems:
            return problems

    keys = spec["keys"]
    key_of = lambda r: tuple(r.get(k, "") for k in keys)  # noqa: E731
    cur_keys = [key_of(r) for r in c_rows]
    if len(set(cur_keys)) != len(cur_keys):
        problems.append(f"{spec['file']}: duplicate rows for the same {'+'.join(keys)}")
    cur_by_key = {key_of(r): r for r in c_rows}
    prev_keys = [key_of(r) for r in p_rows]

    for k, prow in zip(prev_keys, p_rows):
        crow = cur_by_key.get(k)
        label = " ".join(k)
        if crow is None:
            problems.append(f"{spec['file']}: row removed: {label}")
            continue
        for col in c_head:
            p, c = prow.get(col, ""), crow.get(col, "")
            if p == c or col in spec["mutable"]:
                continue
            if p != "":
                problems.append(f"{spec['file']}: {label} {col} changed from {p!r} to {c!r}")
            elif col not in spec["write_once"]:
                problems.append(f"{spec['file']}: {label} {col} was blank and has been filled in")

    if not problems:
        if cur_keys[: len(prev_keys)] != prev_keys:
            problems.append(f"{spec['file']}: committed rows were reordered or a row was inserted in the middle")
        else:
            date_col = keys[0]
            last_date = max((r.get(date_col, "") for r in p_rows), default="")
            for r in c_rows[len(p_rows):]:
                if r.get(date_col, "") < last_date:
                    problems.append(
                        f"{spec['file']}: new row {' '.join(key_of(r))} is dated before the last committed date {last_date}"
                    )
    return problems


def verify_chain(ledger_rows: list[dict], days_rows: list[dict]) -> list[str]:
    """Recompute both hash chains from the first row and report the first break in each."""
    problems: list[str] = []
    prev = GENESIS_HASH
    for r in ledger_rows:
        if compute_row_hash(prev, r) != r.get("row_hash"):
            problems.append(f"{LEDGER_FILE}: hash chain breaks at {r.get('signal_date')} {r.get('ticker')}")
            break
        prev = r["row_hash"]
    hashes_by_day: dict[str, list[str]] = {}
    for r in ledger_rows:
        hashes_by_day.setdefault(r.get("signal_date", ""), []).append(r.get("row_hash", ""))
    prev = GENESIS_HASH
    for d in days_rows:
        if compute_day_hash(prev, d, hashes_by_day.get(d.get("signal_date", ""), [])) != d.get("day_hash"):
            problems.append(f"{DAYS_FILE}: hash chain breaks at {d.get('signal_date')}")
            break
        prev = d["day_hash"]
    return problems


def verify_consistency(ledger_rows: list[dict], outcomes_rows: list[dict], days_rows: list[dict]) -> list[str]:
    """Every signal has exactly one outcome row and one checked day; counts match."""
    problems: list[str] = []
    lk = [(r["signal_date"], r["ticker"]) for r in ledger_rows]
    ok = [(r["signal_date"], r["ticker"]) for r in outcomes_rows]
    if lk != ok:
        problems.append(f"{OUTCOMES_FILE}: rows do not match {LEDGER_FILE} one-to-one, in the same order")
    day_picks = {d["signal_date"]: d.get("n_picks", "") for d in days_rows}
    counts: dict[str, int] = {}
    for d, _ in lk:
        counts[d] = counts.get(d, 0) + 1
    for d, n in counts.items():
        if d not in day_picks:
            problems.append(f"{DAYS_FILE}: no checked-day row for {d}, which has {n} signals")
        elif day_picks[d] != str(n):
            problems.append(f"{DAYS_FILE}: {d} says {day_picks[d]} picks but {n} are logged")
    for d, n in day_picks.items():
        if n not in ("", "0") and d not in counts:
            problems.append(f"{DAYS_FILE}: {d} says {n} picks but none are logged")
    return problems


def verify_deep(entry_rows: list[dict], day_rows: list[dict]) -> list[str]:
    """Both Deep discount chains add up, and each day has as many entry rows as it says."""
    problems: list[str] = []
    for name, rows, fields, key in ((DEEP_FILE, entry_rows, DEEP_HASH_FIELDS, "row_hash"),
                                    (DEEP_DAYS_FILE, day_rows, DEEP_DAYS_FIELDS, "day_hash")):
        prev = GENESIS_HASH
        for r in rows:
            if chain_hash(prev, r, fields) != r.get(key):
                problems.append(f"{name}: hash chain breaks at {r.get('signal_date')} {r.get('ticker', '')}".rstrip())
                break
            prev = r[key]
    counts: dict[str, int] = {}
    for r in entry_rows:
        counts[r.get("signal_date", "")] = counts.get(r.get("signal_date", ""), 0) + 1
    said = {d.get("signal_date", ""): d.get("n_new", "") for d in day_rows}
    for d in sorted(set(counts) | set(said)):
        if said.get(d) != str(counts.get(d, 0)):
            problems.append(f"{DEEP_DAYS_FILE}: {d} says {said.get(d)} new but {counts.get(d, 0)} are logged")
    return problems


def missed_days(days_rows: list[dict], as_of: date | None = None) -> list[str]:
    """
    Trading days (per market_calendar) between the first checked day and the last checked day
    that have no row. Missed days are listed and never filled in afterwards.
    """
    from market_calendar import is_trading_day

    if not days_rows:
        return []
    have = {d["signal_date"] for d in days_rows}
    start = date.fromisoformat(min(have))
    end = as_of or date.fromisoformat(max(have))
    out = []
    d = start
    while d <= end:
        if is_trading_day(d) and d.isoformat() not in have:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _read(path: str) -> str:
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


def _git_show(ref: str, path: str, cwd: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True, cwd=cwd)
    return r.stdout if r.returncode == 0 else None


def check_files(data_dir: str) -> list[str]:
    """Chain and consistency checks on the files as they are now."""
    deep = verify_deep(parse_csv(_read(os.path.join(data_dir, DEEP_FILE)))[1],
                       parse_csv(_read(os.path.join(data_dir, DEEP_DAYS_FILE)))[1])
    lhead, lrows = parse_csv(_read(os.path.join(data_dir, LEDGER_FILE)))
    if is_v1_header(lhead):
        return deep  # still the first format; the nightly job converts it once, then these checks apply
    _, orows = parse_csv(_read(os.path.join(data_dir, OUTCOMES_FILE)))
    _, drows = parse_csv(_read(os.path.join(data_dir, DAYS_FILE)))
    if not lrows and not orows and not drows:
        return deep
    return deep + verify_chain(lrows, drows) + verify_consistency(lrows, orows, drows)


def check_against_ref(data_dir: str, ref: str = "HEAD", repo_dir: str | None = None) -> list[str]:
    """Compare the working-tree files with the versions committed at `ref`."""
    repo_dir = repo_dir or os.path.dirname(os.path.abspath(data_dir))
    rel = os.path.relpath(data_dir, repo_dir).replace(os.sep, "/")
    problems: list[str] = []
    for kind, spec in SPECS.items():
        prev = _git_show(ref, f"{rel}/{spec['file']}", repo_dir)
        if prev is None:
            continue
        problems += verify_append_only(prev, _read(os.path.join(data_dir, spec["file"])), kind)
    return problems


def check_history(data_dir: str, repo_dir: str | None = None) -> list[str]:
    """
    Walk every commit that touched one of the files and check each step is append-only.
    Steps where the earlier version is the old ledger format are checked through migration.
    Needs full history (`fetch-depth: 0`).
    """
    repo_dir = repo_dir or os.path.dirname(os.path.abspath(data_dir))
    rel = os.path.relpath(data_dir, repo_dir).replace(os.sep, "/")
    problems: list[str] = []
    for kind, spec in SPECS.items():
        path = f"{rel}/{spec['file']}"
        log = subprocess.run(
            ["git", "log", "--reverse", "--format=%H", "--", path], capture_output=True, text=True, cwd=repo_dir
        )
        shas = log.stdout.split()
        versions = [(s, _git_show(s, path, repo_dir)) for s in shas]
        versions = [(s, t) for s, t in versions if t is not None]
        for (a, ta), (b, tb) in zip(versions, versions[1:]):
            head_a, _ = parse_csv(ta)
            if head_a and head_a != spec["columns"] and not (kind == "ledger" and is_v1_header(head_a)):
                continue  # a version from before the record had a fixed format
            if kind == "ledger" and is_v1_header(head_a) and is_v1_header(parse_csv(tb)[0]):
                continue  # old-format commits are not covered; the record starts at the migration
            for p in verify_append_only(ta, tb, kind):
                problems.append(f"commit {b[:10]}: {p}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the A+ Signal Record has not been edited.")
    ap.add_argument("--data-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--against", metavar="REF", help="compare working files with this git ref (e.g. HEAD)")
    ap.add_argument("--history", action="store_true", help="check every commit in git history")
    ap.add_argument("--logged", action="store_true", help="exit 0 only if the last completed session is in the Deep log")
    args = ap.parse_args(argv)

    if args.logged:
        from market_calendar import last_completed_session

        rows = parse_csv(_read(os.path.join(args.data_dir, DEEP_DAYS_FILE)))[1]
        return 0 if rows and rows[-1]["signal_date"] >= last_completed_session().isoformat() else 1

    problems = check_files(args.data_dir)
    if args.against:
        problems += check_against_ref(args.data_dir, args.against)
    if args.history:
        problems += check_history(args.data_dir)

    _, drows = parse_csv(_read(os.path.join(args.data_dir, DAYS_FILE)))
    try:
        from market_calendar import last_completed_session

        miss = missed_days(drows, last_completed_session())
    except Exception:
        miss = []
    if miss:
        print(f"WARNING: {len(miss)} trading day(s) have no check on record: {miss[:10]}")
    if problems:
        print(f"RECORD CHECK FAILED: {len(problems)} problem(s)")
        for p in problems[:50]:
            print(f"  - {p}")
        return 1
    print("Record check passed: nothing committed has been changed or removed, and the hash chains verify.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
