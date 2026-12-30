r"""
The A+ Signal Record (ledger v2): a public, tamper-evident, forward-only log of every A+ signal.

Three files under `data/` (all written only by the nightly job; see `ledger_verify.py`):
  - `signal_ledger.csv`   FACTS. One row per signal: what the screener said at the close of
                          `signal_date`, a row hash chained to the previous row, and the entry
                          fields, filled exactly once on the next trading day.
  - `signal_outcomes.csv` RESULTS. One row per signal. Each horizon (30/90/180/365 calendar days)
                          is filled exactly once when it matures, then frozen, so a stock that
                          later vanishes from the price files cannot vanish from the record.
  - `signal_days.csv`     One row for every day the job ran, including days with zero signals,
                          with the list of tickers it scored that day.

Rules baked in here (each one has a test):
  - A+ = qualified setup, no trap, Conviction >= 70, Exhaustion >= 10 (the one A+ rule).
  - Entry is the NEXT trading day's open, never the close the signal was computed from.
  - Returns come from the same adjusted price series at calculation time, minus a fixed
    round-trip cost (COST_PP) that is charged to the picks only, not to SPY or the universe.
  - Each pick is compared with SPY and with the equal-weighted average of that day's scored
    universe over the same window (same next-open entry). A ticker that stops trading keeps
    its last price, so dropped losers cannot flatter the comparison.
  - At most one entry per ticker per 20 trading days.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from ledger_verify import (
    DAYS_COLUMNS,
    DAYS_FILE,
    GENESIS_HASH,
    HORIZONS,
    LEDGER_COLUMNS,
    LEDGER_FILE,
    NA,
    OUTCOME_COLUMNS,
    OUTCOMES_FILE,
    RULE_VERSION,
    WEEK_CHECK_BARS,
    compute_day_hash,
    compute_row_hash,
    is_v1_header,
    migrate_v1,
    missed_days,
    parse_csv,
    rows_to_text,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LEDGER_PATH = os.path.join(DATA_DIR, LEDGER_FILE)

COOLDOWN_TRADING_DAYS = 20
COST_PP = 0.2  # round-trip cost in percentage points, taken off every pick's return only
GIVE_UP_ENTRY_BARS = 5  # no usable open this many bars after the signal: entry is settled as n/a
DELIST_AFTER_TRADING_DAYS = 10

# A ledger result is only reported once it has this many matured entries from this many
# different signal dates. Entries logged on the same day share one market move, so 10 entries
# from one day are closer to 1 observation than to 10 (see review 9, signal backtest).
MIN_REPORT_N = 30
MIN_REPORT_DATES = 10

REPO_URL = "https://github.com/ItsFrai/smart-money"  # where the public record and its history live


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        if pd.isna(val):
            return None
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def _num(cell: Any) -> float | None:
    """A CSV cell as a number; blank and 'n/a' are None."""
    if cell is None:
        return None
    s = str(cell).strip()
    if not s or s == NA:
        return None
    return _safe_float(s)


def _fmt(x: float | None, nd: int) -> str:
    return "" if x is None else f"{x:.{nd}f}"


class LedgerReadError(RuntimeError):
    """A record file exists but cannot be read safely. Never treat this as an empty record."""


class LedgerShrinkError(RuntimeError):
    """A save would leave fewer rows than the file already holds."""


# ---------------------------------------------------------------- file I/O

def sibling_paths(ledger_path: str = LEDGER_PATH) -> dict[str, str]:
    d = os.path.dirname(ledger_path) or "."
    return {"ledger": ledger_path, "outcomes": os.path.join(d, OUTCOMES_FILE), "days": os.path.join(d, DAYS_FILE)}


def _read_rows(path: str, columns: list[str], keys: tuple[str, ...]) -> list[dict]:
    """Rows as dicts of exact text. Missing/empty file = empty. Any unreadable file raises."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    try:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        header, rows = parse_csv(text)
        if text.count('"') % 2 == 1:
            raise ValueError("unbalanced quote")
        for r in rows:
            if None in r:
                raise ValueError("row with extra cells")
    except Exception as e:
        raise LedgerReadError(f"Cannot read {path}: {e}. Fix the file by hand; it was not changed.") from e
    missing = [k for k in keys if k not in header]
    if missing:
        raise LedgerReadError(f"{path} is missing columns {missing}; it was not changed.")
    return [{c: r.get(c, "") for c in columns} for r in rows]


def _write_rows(path: str, columns: list[str], rows: list[dict], min_rows: int = 0) -> None:
    """Write atomically (temp file, then rename), refusing to drop rows."""
    if len(rows) < min_rows:
        raise LedgerShrinkError(f"Refusing to save {path} with {len(rows)} rows; it held {min_rows}.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(rows_to_text(columns, rows))
    os.replace(tmp, path)


def load_record(ledger_path: str = LEDGER_PATH) -> dict[str, Any]:
    """
    Load the three files. An old-format ledger (first version of the file) is converted in
    memory, once; nothing is written until the caller saves.
    """
    paths = sibling_paths(ledger_path)
    migrated = False
    if os.path.exists(ledger_path) and os.path.getsize(ledger_path) > 0:
        try:
            with open(ledger_path, encoding="utf-8", newline="") as f:
                text = f.read()
            header, rows = parse_csv(text)
        except Exception as e:
            raise LedgerReadError(f"Cannot read {ledger_path}: {e}. Fix the file by hand; it was not changed.") from e
        if is_v1_header(header):
            try:
                ledger, outcomes, days = migrate_v1(header, rows)
            except ValueError as e:
                raise LedgerReadError(f"Cannot convert the old ledger: {e}") from e
            return {"ledger": ledger, "outcomes": outcomes, "days": days, "migrated": True, "paths": paths,
                    "held": {"ledger": 0, "outcomes": 0, "days": 0}}
    ledger = _read_rows(paths["ledger"], LEDGER_COLUMNS, ("signal_date", "ticker"))
    outcomes = _read_rows(paths["outcomes"], OUTCOME_COLUMNS, ("signal_date", "ticker"))
    days = _read_rows(paths["days"], DAYS_COLUMNS, ("signal_date",))
    return {"ledger": ledger, "outcomes": outcomes, "days": days, "migrated": migrated, "paths": paths,
            "held": {"ledger": len(ledger), "outcomes": len(outcomes), "days": len(days)}}


def save_record(rec: dict[str, Any]) -> None:
    p, h = rec["paths"], rec["held"]
    _write_rows(p["ledger"], LEDGER_COLUMNS, rec["ledger"], h["ledger"])
    _write_rows(p["outcomes"], OUTCOME_COLUMNS, rec["outcomes"], h["outcomes"])
    _write_rows(p["days"], DAYS_COLUMNS, rec["days"], h["days"])


# ---------------------------------------------------------------- price helpers

def _norm_index(frame: pd.DataFrame | pd.Series) -> pd.DatetimeIndex:
    idx = pd.to_datetime(frame.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def _aligned(series: pd.Series | None, index: pd.DatetimeIndex, ffill: bool) -> np.ndarray:
    """A series on `index` as floats (NaN where unknown). `ffill` carries the last value forward."""
    if series is None or len(series) == 0:
        return np.full(len(index), np.nan)
    s = series.copy()
    s.index = _norm_index(s)
    s = s[~s.index.duplicated(keep="last")]
    s = s.reindex(index)
    if ffill:
        s = s.ffill()
    return s.values.astype(float)


def _spy_series(benchmarks: Any, field: str) -> pd.Series | None:
    try:
        frame = benchmarks[field]
        return frame["SPY"].dropna() if "SPY" in frame.columns else None
    except Exception:
        return None


# ---------------------------------------------------------------- appending a day

def append_day(
    rec: dict[str, Any],
    signal_date: str,
    run_utc: str,
    picks: list[dict[str, Any]],
    universe: list[str],
    bear_state: str,
    spy_signal_close: float | None,
    cal_dates: pd.DatetimeIndex,
) -> list[str]:
    """
    Log one checked day (even with zero picks) and its new signals. Idempotent: a date that
    already has a row is never touched, so a second run on the same data adds nothing.
    Returns the tickers added.
    """
    days, ledger, outcomes = rec["days"], rec["ledger"], rec["outcomes"]
    if any(d["signal_date"] == signal_date for d in days):
        return []
    if days and signal_date < max(d["signal_date"] for d in days):
        return []  # never back-fill an earlier date

    cal_ns = cal_dates.values.astype("datetime64[ns]")
    cur_pos = int(np.searchsorted(cal_ns, np.datetime64(pd.Timestamp(signal_date), "ns"), side="right")) - 1
    last_logged_pos: dict[str, int] = {}
    for r in ledger:
        t_prev = r["ticker"].strip().upper()
        dt_prev = pd.to_datetime(r["signal_date"], errors="coerce")
        if pd.notna(dt_prev):
            p_prev = int(np.searchsorted(cal_ns, np.datetime64(dt_prev.normalize(), "ns"), side="right")) - 1
            if p_prev > last_logged_pos.get(t_prev, -10**9):
                last_logged_pos[t_prev] = p_prev

    prev_hash = ledger[-1]["row_hash"] if ledger else GENESIS_HASH
    new_rows: list[dict] = []
    seen: set[str] = set()
    for pk in sorted(picks, key=lambda p: (-(p.get("conviction") or 0), str(p["ticker"]))):
        tkr = str(pk["ticker"]).strip().upper()
        if tkr in seen:
            continue
        prev_pos = last_logged_pos.get(tkr)
        if prev_pos is not None and 0 <= (cur_pos - prev_pos) <= COOLDOWN_TRADING_DAYS:
            continue
        row = {
            "signal_date": signal_date,
            "ticker": tkr,
            "signal_close": _fmt(_safe_float(pk.get("signal_close")), 2),
            "conviction": str(_safe_int(pk.get("conviction")) if pk.get("conviction") is not None else ""),
            "fund_score": str(_safe_int(pk.get("fund_score")) if pk.get("fund_score") is not None else ""),
            "tech_score": str(_safe_int(pk.get("tech_score")) if pk.get("tech_score") is not None else ""),
            "exh_score": str(_safe_int(pk.get("exh_score")) if pk.get("exh_score") is not None else ""),
            "dca_zone": str(pk.get("dca_zone") or ""),
            "bear_state": bear_state,
            "spy_signal_close": _fmt(spy_signal_close, 2),
            "rule_version": RULE_VERSION,
            "entry_date": "", "entry_open": "", "spy_entry_open": "",
        }
        row["row_hash"] = compute_row_hash(prev_hash, row)
        prev_hash = row["row_hash"]
        new_rows.append(row)
        seen.add(tkr)
        last_logged_pos[tkr] = cur_pos

    ledger.extend(new_rows)
    for r in new_rows:
        o = {c: "" for c in OUTCOME_COLUMNS}
        o["signal_date"], o["ticker"], o["status"] = r["signal_date"], r["ticker"], "open"
        outcomes.append(o)

    day = {
        "signal_date": signal_date,
        "run_utc": run_utc,
        "rule_version": RULE_VERSION,
        "n_universe": str(len(universe)),
        "n_picks": str(len(new_rows)),
        "universe": " ".join(sorted({u.strip().upper() for u in universe})),
        "note": "",
        # Every stock that met the A+ rule today, including ones not logged because of the cooldown. It is
        # what the "still A+ a week later" flag is read from. "none" (not blank) means nobody qualified.
        "aplus": " ".join(sorted({str(pk["ticker"]).strip().upper() for pk in picks})) or "none",
    }
    prev_day = days[-1]["day_hash"] if days else GENESIS_HASH
    day["day_hash"] = compute_day_hash(prev_day, day, [r["row_hash"] for r in new_rows])
    days.append(day)
    return [r["ticker"] for r in new_rows]


# ---------------------------------------------------------------- entry fill (once)

def fill_entries(rec: dict[str, Any], s_open: pd.DataFrame, spy_open: pd.Series | None) -> int:
    """
    Fill entry_date / entry_open / spy_entry_open for signals whose next trading day has a bar.
    The entry is the first bar strictly after `signal_date`. Written once, then frozen.
    A signal with no usable open GIVE_UP_ENTRY_BARS bars later is settled as n/a (kept, not dropped).
    """
    if s_open is None or s_open.empty:
        return 0
    idx = _norm_index(s_open)
    ns = idx.values.astype("datetime64[ns]")
    n = len(ns)
    spy_al = _aligned(spy_open, idx, ffill=False)
    changed = 0
    for r in rec["ledger"]:
        if r["entry_date"] == "":
            j = int(np.searchsorted(ns, np.datetime64(pd.Timestamp(r["signal_date"]), "ns"), side="right"))
            if j >= n:
                continue  # the next trading day has not happened yet
            tkr = r["ticker"]
            px = float(s_open[tkr].values[j]) if tkr in s_open.columns else math.nan
            if math.isfinite(px) and px > 0:
                r["entry_date"] = idx[j].strftime("%Y-%m-%d")
                r["entry_open"] = f"{px:.4f}"
            elif (n - 1 - j) >= GIVE_UP_ENTRY_BARS:
                r["entry_date"] = idx[j].strftime("%Y-%m-%d")
                r["entry_open"] = NA
            else:
                continue
            if math.isfinite(spy_al[j]) and spy_al[j] > 0:
                r["spy_entry_open"] = f"{spy_al[j]:.4f}"
            changed += 1
        elif r["spy_entry_open"] == "":
            j = int(np.searchsorted(ns, np.datetime64(pd.Timestamp(r["entry_date"]), "ns"), side="left"))
            if j < n and ns[j] == np.datetime64(pd.Timestamp(r["entry_date"]), "ns") and math.isfinite(spy_al[j]) and spy_al[j] > 0:
                r["spy_entry_open"] = f"{spy_al[j]:.4f}"
                changed += 1
    return changed


# ---------------------------------------------------------------- week-later flag (once)

def fill_week_flags(rec: dict[str, Any], cal_dates: pd.DatetimeIndex) -> int:
    """
    Record, once, whether each signal was still A+ on the WEEK_CHECK_BARS-th trading day after its signal
    date ("yes" / "no"). It is read from that day's recorded A+ list, never recomputed, and written to the
    results file so the fact row is untouched. "n/a" = that day was not checked, or was checked before the
    A+ list was recorded. Blank = that day has not happened yet.
    """
    days_by_date = {d["signal_date"]: d for d in rec["days"]}
    if not rec["outcomes"] or len(cal_dates) == 0:
        return 0
    last_checked = max(days_by_date) if days_by_date else ""
    cal_ns = cal_dates.values.astype("datetime64[ns]")
    cells = 0
    for o in rec["outcomes"]:
        if o.get("aplus5", "") != "":
            continue
        pos = int(np.searchsorted(cal_ns, np.datetime64(pd.Timestamp(o["signal_date"]), "ns"), side="right")) - 1
        tpos = pos + WEEK_CHECK_BARS
        if pos < 0 or tpos >= len(cal_dates):
            continue  # the check day has not happened yet
        target = cal_dates[tpos].strftime("%Y-%m-%d")
        day = days_by_date.get(target)
        if day is None:
            if last_checked > target:
                o["aplus5"] = NA  # the job never checked that day; missed days are not back-filled
                cells += 1
            continue
        listed = day.get("aplus", "")
        if listed == "":
            o["aplus5"] = NA  # that day was logged before the A+ list was recorded
        else:
            o["aplus5"] = "yes" if o["ticker"] in listed.split() else "no"
        cells += 1
    return cells


# ---------------------------------------------------------------- results (once per horizon)

def _universe_excess_inputs(
    tickers: list[str], s_open: pd.DataFrame, s_close_ff: pd.DataFrame, d0: int, d1: int
) -> float | None:
    cols = [t for t in tickers if t in s_open.columns and t in s_close_ff.columns]
    if not cols:
        return None
    p0 = s_open[cols].iloc[d0].values.astype(float)
    p1 = s_close_ff[cols].iloc[d1].values.astype(float)
    ok = np.isfinite(p0) & (p0 > 0) & np.isfinite(p1) & (p1 > 0)
    if not ok.any():
        return None
    return float(np.mean((p1[ok] / p0[ok] - 1.0) * 100.0))


def backfill_outcomes(
    rec: dict[str, Any],
    s_open: pd.DataFrame,
    s_close: pd.DataFrame,
    spy_open: pd.Series | None,
    spy_close: pd.Series | None,
) -> int:
    """
    Fill each matured horizon exactly once: r{h} (pick, net of COST_PP), spy{h}, univ{h}, mae90.
    Returns the number of cells written. Existing cells are never touched; only `status` moves.
    """
    ledger, outcomes, days = rec["ledger"], rec["outcomes"], rec["days"]
    if not ledger or s_close is None or s_close.empty:
        return 0
    s_open = s_open.reindex(s_close.index) if s_open is not None and not s_open.index.equals(s_close.index) else s_open
    d_idx = _norm_index(s_close)
    d_ns = d_idx.values.astype("datetime64[ns]")
    nd = len(d_ns)
    spy_o = _aligned(spy_open, d_idx, ffill=False)
    spy_c = _aligned(spy_close, d_idx, ffill=True)
    s_close_ff = s_close.ffill()
    universe_by_day = {d["signal_date"]: d["universe"].split() for d in days if d.get("universe")}
    out_by_key = {(o["signal_date"], o["ticker"]): o for o in outcomes}
    cells = 0

    for r in ledger:
        key = (r["signal_date"], r["ticker"])
        o = out_by_key.get(key)
        if o is None:
            o = {c: "" for c in OUTCOME_COLUMNS}
            o["signal_date"], o["ticker"], o["status"] = key[0], key[1], "open"
            outcomes.append(o)
            out_by_key[key] = o
        ent_open_stored = _num(r["entry_open"])
        if not r["entry_date"] or r["entry_open"] == NA:
            continue
        ent_ns = np.datetime64(pd.Timestamp(r["entry_date"]), "ns")
        d0 = int(np.searchsorted(d_ns, ent_ns, side="left"))
        if d0 >= nd or d_ns[d0] != ent_ns:
            continue
        tkr = r["ticker"]
        has_tkr = tkr in s_close.columns
        px_close = s_close[tkr].values.astype(float) if has_tkr else None
        p0 = ent_open_stored
        if tkr in s_open.columns:
            v = float(s_open[tkr].values[d0])
            if math.isfinite(v) and v > 0:
                p0 = v
        if p0 is None or p0 <= 0:
            continue
        spy_p0 = _num(r["spy_entry_open"])
        if math.isfinite(spy_o[d0]) and spy_o[d0] > 0:
            spy_p0 = float(spy_o[d0])
        last_valid_idx = -1
        if px_close is not None:
            fin = np.where(np.isfinite(px_close) & (px_close > 0))[0]
            if len(fin):
                last_valid_idx = int(fin[-1])
        is_delisted = o["status"] == "delisted"
        tickers_u = universe_by_day.get(r["signal_date"])

        for h in HORIZONS:
            d1 = int(np.searchsorted(d_ns, ent_ns + np.timedelta64(h, "D"), side="left"))
            if d1 >= nd or d1 <= d0:
                continue
            ended_early = (not has_tkr) or (last_valid_idx < d1)
            if ended_early and ((nd - 1) - d1) > DELIST_AFTER_TRADING_DAYS:
                is_delisted = True

            if o[f"r{h}"] == "" and px_close is not None:
                p1 = float(px_close[d1]) if d1 <= last_valid_idx else math.nan
                if not (math.isfinite(p1) and p1 > 0) and is_delisted and last_valid_idx > d0:
                    p1 = float(px_close[last_valid_idx])
                if math.isfinite(p1) and p1 > 0:
                    o[f"r{h}"] = f"{(p1 / p0 - 1.0) * 100.0 - COST_PP:.2f}"
                    cells += 1
            elif o[f"r{h}"] == "" and is_delisted and not has_tkr:
                o[f"r{h}"] = NA  # settled: the price history is gone, so the result can never be computed
                cells += 1

            if o[f"spy{h}"] == "" and spy_p0 is not None and spy_p0 > 0:
                sp1 = spy_c[d1]
                if math.isfinite(sp1) and sp1 > 0:
                    o[f"spy{h}"] = f"{(sp1 / spy_p0 - 1.0) * 100.0:.2f}"
                    cells += 1

            if o[f"univ{h}"] == "":
                if tickers_u is None:
                    o[f"univ{h}"] = NA  # the scored universe was not recorded for this day
                    cells += 1
                else:
                    u = _universe_excess_inputs(tickers_u, s_open, s_close_ff, d0, d1)
                    if u is not None:
                        o[f"univ{h}"] = f"{u:.2f}"
                        cells += 1

            if h == 90 and o["mae90"] == "" and px_close is not None:
                end_mae = min(d1, last_valid_idx) if last_valid_idx >= 0 else -1
                if end_mae > d0:
                    seg = px_close[d0 + 1 : end_mae + 1]
                    seg = seg[np.isfinite(seg) & (seg > 0)]
                    if len(seg):
                        o["mae90"] = f"{(float(np.min(seg)) / p0 - 1.0) * 100.0:.2f}"
                        cells += 1

        if is_delisted:
            new_status = "delisted"
        elif _num(o["r365"]) is not None:
            new_status = "matured"
        else:
            new_status = "open"
        if o["status"] != new_status:
            o["status"] = new_status
    return cells


def compute_since_entry(
    rec_or_rows: dict[str, Any],
    s_open: pd.DataFrame,
    s_close: pd.DataFrame,
    spy_open: pd.Series | None,
    spy_close: pd.Series | None,
) -> dict[str, dict[str, Any]]:
    """
    Live "since entry" return for every signal with an entry: latest close vs entry open, minus
    COST_PP for the pick. Recomputed on every build and never stored, so it never feeds the
    scorecard. Key is "signal_date|ticker".
    """
    out: dict[str, dict[str, Any]] = {}
    if s_close is None or s_close.empty:
        return out
    s_open = s_open.reindex(s_close.index) if not s_open.index.equals(s_close.index) else s_open
    d_idx = _norm_index(s_close)
    d_ns = d_idx.values.astype("datetime64[ns]")
    close_ff = s_close.ffill()
    last_close = close_ff.iloc[-1]
    spy_o = _aligned(spy_open, d_idx, ffill=False)
    spy_c = _aligned(spy_close, d_idx, ffill=True)
    for r in rec_or_rows["ledger"]:
        if not r["entry_date"] or r["entry_open"] == NA:
            continue
        ent_ns = np.datetime64(pd.Timestamp(r["entry_date"]), "ns")
        d0 = int(np.searchsorted(d_ns, ent_ns, side="left"))
        if d0 >= len(d_ns) or d_ns[d0] != ent_ns:
            continue
        tkr = r["ticker"]
        p0 = _num(r["entry_open"])
        if tkr in s_open.columns and math.isfinite(float(s_open[tkr].values[d0])) and float(s_open[tkr].values[d0]) > 0:
            p0 = float(s_open[tkr].values[d0])
        p1 = _safe_float(last_close.get(tkr)) if tkr in close_ff.columns else None
        if not p0 or not p1:
            continue
        entry: dict[str, Any] = {"since_entry": round((p1 / p0 - 1.0) * 100.0 - COST_PP, 2),
                                 "price_date": d_idx[-1].strftime("%Y-%m-%d")}
        sp0 = spy_o[d0] if math.isfinite(spy_o[d0]) else _num(r["spy_entry_open"])
        sp1 = spy_c[-1]
        if sp0 and math.isfinite(sp1) and sp0 > 0:
            entry["spy_since_entry"] = round((float(sp1) / float(sp0) - 1.0) * 100.0, 2)
        out[f"{r['signal_date']}|{tkr}"] = entry
    return out


# ---------------------------------------------------------------- nightly job

def _load_prices() -> dict[str, Any]:
    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    return {
        "s_open": s_open,
        "s_close": s_close,
        "benchmarks": benchmarks,
        "spy_open": _spy_series(benchmarks, "open"),
        "spy_close": _spy_series(benchmarks, "close"),
    }


def _todays_picks(s_close: pd.DataFrame, benchmarks: Any) -> tuple[list[dict], list[str], str]:
    """Run the screener's directory for the latest bar and return (A+ picks, scored universe, bear state)."""
    from dca_engine import EXTRA_SECTOR_OVERRIDES, build_universe_directory
    import macro_pulse
    from data_store import VALUATIONS_PATH, extra_tickers, read_table

    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    hi_p = os.path.join(DATA_DIR, "sniper_high.pkl")
    lo_p = os.path.join(DATA_DIR, "sniper_low.pkl")
    s_high = pd.read_pickle(hi_p) if os.path.exists(hi_p) else s_close
    s_low = pd.read_pickle(lo_p) if os.path.exists(lo_p) else s_close

    def _opt(name: str, default: Any) -> Any:
        p = os.path.join(DATA_DIR, name)
        return pd.read_pickle(p) if os.path.exists(p) else default

    sector_etfs = _opt("sector_etfs.pkl", {})
    crypto_ohlcv = _opt("crypto_ohlcv.pkl", {})
    bear_indices = _opt("bear_indices.pkl", {})

    val_df = (
        read_table(VALUATIONS_PATH).drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
        if os.path.exists(VALUATIONS_PATH) else pd.DataFrame()
    )
    meta_p = os.path.join(DATA_DIR, "universe_meta.csv")
    if not os.path.exists(meta_p):
        meta_p = os.path.join(DATA_DIR, "sp500_meta.csv")
    sp_meta = pd.read_csv(meta_p)
    sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
    sector_map.update(EXTRA_SECTOR_OVERRIDES)

    with open(os.path.join(RESULTS_DIR, "screener_data.json"), "r", encoding="utf-8") as f:
        screener_payload = json.load(f)
    screener_by_ticker = {s["ticker"]: s for s in screener_payload.get("stocks", [])}

    directory = build_universe_directory(
        s_open, s_high, s_low, s_close, benchmarks, val_df, sector_map, screener_by_ticker,
        s_vol=s_vol, sector_etfs=sector_etfs, crypto_ohlcv=crypto_ohlcv,
    )
    bear_state = str(macro_pulse._eval_bear_signal(bear_indices).get("status") or "CLEAR")

    # The record stays on the original group: an added stock is never a pick or part of the benchmark.
    extra = extra_tickers()
    screener_by_ticker = {t: s for t, s in screener_by_ticker.items() if t not in extra}

    picks: list[dict] = []
    for d in directory:
        tkr = str(d.get("ticker", "")).strip().upper()
        scr = screener_by_ticker.get(tkr)
        if not scr or not bool(scr.get("qualified_setup")):
            continue
        if bool(scr.get("cyclical_trap")) or bool(scr.get("value_trap")):
            continue
        conv, exh = _safe_int(d.get("conviction")), _safe_int(d.get("exhaustion_score"))
        if conv is None or conv < 70 or exh is None or exh < 10:
            continue
        px = _safe_float(d.get("price"))
        if px is None or px <= 0.0:
            continue
        picks.append({
            "ticker": tkr, "signal_close": px, "conviction": conv, "fund_score": _safe_int(scr.get("score")),
            "tech_score": _safe_int(d.get("tech_score")), "exh_score": exh, "dca_zone": str(d.get("dca_zone") or ""),
        })
    return picks, sorted(screener_by_ticker), bear_state


def update_signal_ledger(path: str = LEDGER_PATH) -> dict:
    """
    One nightly run: log today's check (and any new A+ signals), fill entries for yesterday's
    signals, fill any horizon that matured, and save the three files.
    """
    px = _load_prices()
    s_close, benchmarks = px["s_close"], px["benchmarks"]
    rec = load_record(path)

    cal = _norm_index(s_close)
    signal_date = cal[-1].strftime("%Y-%m-%d")
    spy_c = px["spy_close"]
    spy_signal_close = None
    if spy_c is not None and not spy_c.empty:
        spy_signal_close = _safe_float(pd.Series(_aligned(spy_c, cal, ffill=True)).iloc[-1])

    added: list[str] = []
    bear_state = "CLEAR"
    already_checked = any(d["signal_date"] == signal_date for d in rec["days"])
    if not already_checked:
        picks, universe, bear_state = _todays_picks(s_close, benchmarks)
        run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        added = append_day(rec, signal_date, run_utc, picks, universe, bear_state, spy_signal_close, cal)

    entries = fill_entries(rec, px["s_open"], px["spy_open"])
    cells = backfill_outcomes(rec, px["s_open"], s_close, px["spy_open"], px["spy_close"])
    cells += fill_week_flags(rec, cal)
    save_record(rec)
    return {
        "entry_date": signal_date,
        "bear_state": bear_state,
        "migrated": rec["migrated"],
        "checked_new_day": not already_checked,
        "added": len(added),
        "entries_filled": entries,
        "cells_filled": cells,
        "total": len(rec["ledger"]),
        "added_tickers": added,
    }


# ---------------------------------------------------------------- statistics

def _empty_horizon_stats(h: int) -> dict[str, Any]:
    return {
        f"n_{h}d": 0,
        f"dates_{h}d": 0,
        f"beat_spy_{h}d": None,
        f"med_excess_{h}d": None,
        f"mean_excess_{h}d": None,
        f"n_univ_{h}d": 0,
        f"med_excess_univ_{h}d": None,
        f"by_date_med_excess_{h}d": None,
        f"dates_beat_spy_pct_{h}d": None,
        f"dates_beat_univ_pct_{h}d": None,
        f"med_excess_ex_top3_{h}d": None,
        f"reportable_{h}d": False,
    }


def _join(rec_rows: dict[str, list[dict]]) -> list[dict]:
    out_by = {(o["signal_date"], o["ticker"]): o for o in rec_rows["outcomes"]}
    joined = []
    for r in rec_rows["ledger"]:
        o = out_by.get((r["signal_date"], r["ticker"]), {})
        joined.append({**r, **{k: v for k, v in o.items() if k not in ("signal_date", "ticker")}})
    return joined


def _by_date_pct_positive(pairs: list[tuple[str, float]]) -> tuple[float | None, float | None]:
    """Average excess per signal date, then (median across dates, % of dates above zero)."""
    by: dict[str, list[float]] = {}
    for d, x in pairs:
        by.setdefault(d, []).append(x)
    if not by:
        return None, None
    means = [float(np.mean(v)) for v in by.values()]
    return round(float(np.median(means)), 1), round(100.0 * sum(1 for m in means if m > 0) / len(means), 1)


def _horizon_stats(joined: list[dict], h: int) -> dict[str, Any]:
    """
    Stats for one horizon, as excess return over SPY and over the same-day universe. Raw
    "% positive" win rates are deliberately not reported: in a rising market most stocks are
    up over 1-12 months, so a raw win rate says nothing about the signal.
    """
    out = _empty_horizon_stats(h)
    spy_pairs: list[tuple[str, float, float]] = []   # date, excess, (unused)
    univ_pairs: list[tuple[str, float]] = []
    for j in joined:
        r, sp, un = _num(j.get(f"r{h}")), _num(j.get(f"spy{h}")), _num(j.get(f"univ{h}"))
        if r is not None and sp is not None:
            spy_pairs.append((j["signal_date"], r - sp, 0.0))
        if r is not None and un is not None:
            univ_pairs.append((j["signal_date"], r - un))
    if spy_pairs:
        ex = np.array([x for _, x, _ in spy_pairs], dtype=float)
        n_dates = len({d for d, _, _ in spy_pairs})
        out[f"n_{h}d"] = int(len(ex))
        out[f"dates_{h}d"] = n_dates
        out[f"beat_spy_{h}d"] = round(float((ex > 0.0).mean() * 100.0), 1)
        out[f"med_excess_{h}d"] = round(float(np.median(ex)), 1)
        out[f"mean_excess_{h}d"] = round(float(np.mean(ex)), 1)
        bd_med, bd_pct = _by_date_pct_positive([(d, x) for d, x, _ in spy_pairs])
        out[f"by_date_med_excess_{h}d"] = bd_med
        out[f"dates_beat_spy_pct_{h}d"] = bd_pct
        if len(ex) > 3:
            out[f"med_excess_ex_top3_{h}d"] = round(float(np.median(np.sort(ex)[:-3])), 1)
        out[f"reportable_{h}d"] = bool(len(ex) >= MIN_REPORT_N and n_dates >= MIN_REPORT_DATES)
    if univ_pairs:
        ux = np.array([x for _, x in univ_pairs], dtype=float)
        out[f"n_univ_{h}d"] = int(len(ux))
        out[f"med_excess_univ_{h}d"] = round(float(np.median(ux)), 1)
        out[f"dates_beat_univ_pct_{h}d"] = _by_date_pct_positive(univ_pairs)[1]
    return out


ZONE_GROUPS = (("4X", "4X DCA"), ("3X", "3X DCA"), ("2X_or_lower", "2X DCA or lower"))


def zone_group(zone: Any) -> str:
    """Group a signal's DCA zone: 4X, 3X, or everything shallower (2X, 1X, trim zones). Blank = 'unknown'."""
    z = str(zone or "").strip().upper()
    if not z:
        return "unknown"
    if z.startswith("4X"):
        return "4X"
    if z.startswith("3X"):
        return "3X"
    return "2X_or_lower"


def _zone_breakdown(joined: list[dict]) -> list[dict[str, Any]]:
    """
    The same scorecard for each zone group. Each group has to clear the same 30-pick /
    10-date bar on its own before anything is shown for it, so a thin group stays 'too early'.
    """
    out: list[dict[str, Any]] = []
    for key, label in ZONE_GROUPS:
        part = [j for j in joined if zone_group(j.get("dca_zone")) == key]
        entry: dict[str, Any] = {"key": key, "label": label, "n_logged": len(part)}
        for h in HORIZONS:
            entry.update(_horizon_stats(part, h))
        out.append(entry)
    return out


def _by_date_view(joined: list[dict], reportable: dict[int, bool]) -> list[dict[str, Any]]:
    """
    One row per signal date, newest first: how many were logged and, for each horizon that has
    cleared the reporting bar, the average excess of that day's matured picks over SPY and over
    the same-day universe. Ten picks on one day are one row, because they share one market move.
    """
    by: dict[str, list[dict]] = {}
    for j in joined:
        by.setdefault(j["signal_date"], []).append(j)
    rows = []
    for d in sorted(by, reverse=True):
        grp = by[d]
        row: dict[str, Any] = {"signal_date": d, "n": len(grp)}
        for h in HORIZONS:
            ex_spy, ex_uni = [], []
            for j in grp:
                r, sp, un = _num(j.get(f"r{h}")), _num(j.get(f"spy{h}")), _num(j.get(f"univ{h}"))
                if r is not None and sp is not None:
                    ex_spy.append(r - sp)
                if r is not None and un is not None:
                    ex_uni.append(r - un)
            show = bool(reportable.get(h))
            row[f"n_{h}d"] = len(ex_spy) if show else None
            row[f"ex_spy_{h}d"] = round(float(np.mean(ex_spy)), 1) if (show and ex_spy) else None
            row[f"ex_univ_{h}d"] = round(float(np.mean(ex_uni)), 1) if (show and ex_uni) else None
        rows.append(row)
    return rows


def _confirm_view(joined: list[dict]) -> dict[str, Any]:
    """
    "Day one" (every signal) against "still A+ a week later" and "dropped out within a week", each with
    the same per-horizon excess stats and the same 30-signal / 10-date bar. All three are measured from the
    day-one entry, so the confirmed group's returns include the week it had to survive: a rough comparison,
    not a rule that could have been traded.
    """
    yes = [j for j in joined if j.get("aplus5") == "yes"]
    no = [j for j in joined if j.get("aplus5") == "no"]
    unknown = [j for j in joined if j.get("aplus5") == NA]
    out: dict[str, Any] = {
        "n_yes": len(yes), "n_no": len(no), "n_unknown": len(unknown),
        "n_pending": len(joined) - len(yes) - len(no) - len(unknown),
        "groups": [],
    }
    for key, label, part in (("all", "Day one (every signal)", joined), ("yes", "Still A+ a week later", yes),
                             ("no", "Dropped out within a week", no)):
        g: dict[str, Any] = {"key": key, "label": label, "n_logged": len(part)}
        for h in HORIZONS:
            g.update(_horizon_stats(part, h))
        out["groups"].append(g)
    return out


def _signal_row(j: dict, since_entry: dict[str, dict]) -> dict[str, Any]:
    row = {
        "signal_date": j["signal_date"], "ticker": j["ticker"],
        "signal_close": _num(j["signal_close"]),
        "entry_date": j["entry_date"] or None, "entry_open": _num(j["entry_open"]),
        "conviction": _safe_int(j["conviction"]), "fund_score": _safe_int(j["fund_score"]),
        "tech_score": _safe_int(j["tech_score"]), "exh_score": _safe_int(j["exh_score"]),
        "dca_zone": j["dca_zone"], "zone_group": zone_group(j["dca_zone"]), "bear_state": j["bear_state"],
        "mae90": _num(j.get("mae90")), "status": j.get("status") or "open",
        "rule_version": j.get("rule_version") or "",
        "aplus5": j.get("aplus5") or "",
    }
    for h in HORIZONS:
        row[f"r{h}"], row[f"spy{h}"], row[f"univ{h}"] = _num(j.get(f"r{h}")), _num(j.get(f"spy{h}")), _num(j.get(f"univ{h}"))
    row.update(since_entry.get(f"{j['signal_date']}|{j['ticker']}", {}))
    return row


def summarize_ledger(path: str = LEDGER_PATH, prices: tuple | None = None) -> dict[str, Any]:
    """
    JSON-safe summary for `/api/bootstrap` and static `bootstrap.json`.
    `prices` = (s_open, s_close, benchmarks) adds the live "since entry" figure to each signal row.
    """
    rec = load_record(path)
    joined = _join(rec)
    days = rec["days"]
    base: dict[str, Any] = {
        "since": None, "total_logged": 0, "open_count": 0, "matured_count": 0, "delisted_count": 0,
        "unpriced_count": 0, "rule_version": RULE_VERSION, "cost_pp": COST_PP,
        "min_report_n": MIN_REPORT_N, "min_report_dates": MIN_REPORT_DATES,
        "days_checked": len(days), "days_missed": [], "last_checked": None,
        "latest_row_hash": None, "latest_day_hash": None, "migrated_pending": bool(rec["migrated"]),
        **{k: None for h in HORIZONS for k in (f"first_{h}d_date",)},
        **{k: v for h in HORIZONS for k, v in _empty_horizon_stats(h).items()},
        "signals": [], "by_zone": [], "by_date": [], "confirm": None, "repo_url": REPO_URL,
    }
    if days:
        base["last_checked"] = max(d["signal_date"] for d in days)
        base["latest_day_hash"] = days[-1]["day_hash"]
        try:
            base["days_missed"] = missed_days(days, pd.Timestamp(base["last_checked"]).date())
        except Exception:
            pass
    if not joined:
        return base

    since_ts = min(pd.Timestamp(r["signal_date"]) for r in joined)
    base["since"] = since_ts.strftime("%Y-%m-%d")
    for h in HORIZONS:
        base[f"first_{h}d_date"] = (since_ts + pd.Timedelta(days=h + 1)).strftime("%Y-%m-%d")
    statuses = [(j.get("status") or "open") for j in joined]
    base["total_logged"] = len(joined)
    base["matured_count"] = statuses.count("matured")
    base["delisted_count"] = statuses.count("delisted")
    base["open_count"] = len(joined) - base["matured_count"] - base["delisted_count"]
    base["unpriced_count"] = sum(1 for j in joined if j.get("r365") == NA or j.get("r30") == NA)
    base["latest_row_hash"] = rec["ledger"][-1]["row_hash"]
    for h in HORIZONS:
        base.update(_horizon_stats(joined, h))

    since_entry: dict[str, dict] = {}
    if prices is not None:
        try:
            s_open, s_close, benchmarks = prices
            since_entry = compute_since_entry(
                rec, s_open, s_close, _spy_series(benchmarks, "open"), _spy_series(benchmarks, "close")
            )
        except Exception:
            since_entry = {}

    ordered = sorted(joined, key=lambda j: (j["signal_date"], _num(j["conviction"]) or 0, j["ticker"]), reverse=True)
    base["signals"] = [_signal_row(j, since_entry) for j in ordered]
    base["by_zone"] = _zone_breakdown(joined)
    base["confirm"] = _confirm_view(joined)
    base["by_date"] = _by_date_view(joined, {h: bool(base[f"reportable_{h}d"]) for h in HORIZONS})
    return base


if __name__ == "__main__":
    res = update_signal_ledger()
    summary = summarize_ledger()
    print(
        f"[A+ Signal Record | {res['entry_date']} | Bear={res['bear_state']}] "
        f"new_day={res['checked_new_day']} added={res['added']} entries_filled={res['entries_filled']} "
        f"cells_filled={res['cells_filled']} total={res['total']} migrated={res['migrated']} "
        f"(open={summary['open_count']}, matured={summary['matured_count']}, delisted={summary['delisted_count']}, "
        f"days_checked={summary['days_checked']}, missed={len(summary['days_missed'])})"
    )
    if res["added_tickers"]:
        print(f"  Logged A+ setups: {', '.join(res['added_tickers'])}")
