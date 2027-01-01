"""
Incremental, rate-limit-safe metadata refresher for Smart Money CI.

Runs daily in GitHub Actions with 3 priority tiers + throttled missing-earnings backfill
to keep actionable setups fresh without triggering Yahoo 429/401/403 bans:
  - Tier 1: Post-earnings window (1-4 days after release): skips Day 0 so 4:30 PM releases
            wait >=24h, refreshes valuations + 4Y history/revisions + annual fundamentals,
            and rolls earnings_dates.json forward once >=3 days have elapsed.
  - Tier 2: Stale actionable dips — all 3X/4X DCA stocks + Top 150 Conviction stocks whose
            `fetched_date` is > 7 days old.
  - Tier 3: Rolling trickle (default 40 oldest `fetched_date` equities/day) across remaining
            universe so mid-quarter analyst revisions stay current across ~1,521 equities.
Reported numbers (statements, share counts, annual rows) are only looked up after a new report: an SEC
filing (sec_reports.py) or a passed earnings date queues the stock in data/report_queue.json until Yahoo shows
that quarter. The tiers above refresh analyst numbers and valuation only, except for a stock with no history
row, with no annual rows, or with a yearly report due.
  - Missing-earnings backfill: up to 60 uncached equities/run via `news_engine.get_earnings`
            with jitter + 5-fail circuit breaker (`--backfill-earnings N`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import time

import numpy as np
import pandas as pd
from data_store import FUNDAMENTALS_PATH, read_table, write_table

from dca_engine import EXTRA_SECTOR_OVERRIDES, build_universe_directory
from expand_universe import _fetch_one_fundamentals
from fetch_history_metrics import (ESTIMATE_COLS, HIST_METRICS_PATH, REQUIRED_COLS, SH_NEW_COLS, TTM_COLS,
                                   fetch_one_history)
from fetch_valuations import VAL_FULL_PATH, _fetch_one as fetch_one_valuation
from news_engine import fetch_earnings_date, get_earnings
from sec_reports import recent_reports

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FUND_PATH = FUNDAMENTALS_PATH
EARN_PATH = os.path.join(DATA_DIR, "earnings_dates.json")
UNIVERSE_PATH = os.path.join(DATA_DIR, "universe_meta.csv")
DUPLICATES = {"GOOG", "FOX", "NWS"}
QUEUE_PATH = os.path.join(DATA_DIR, "report_queue.json")
FULL_MAX = 150  # full lookups a night (~13 requests each); Yahoo has cut runs off after 210-930
QUEUE_DAYS = 75  # give up on a report Yahoo never shows (its quarterly numbers can simply be missing)
# Yahoo showed a filed quarter after 34 days at the earliest (31 Dec 2026), so asking nightly only fills the cap.
FIRST_ASK_DAYS = 14
ASK_EVERY_DAYS = 7
LOOKBACK_DAYS = 14
# Reported numbers by the column that shows Yahoo answered for them. A refused statement leaves that one blank.
REPORTED_GROUPS = (("sh_asof", SH_NEW_COLS), ("ttm_end", TTM_COLS),
                   ("roic", ("roic", "roic_4y_med", "roic_trend")), ("share_cagr_3y", ("share_cagr_3y",)))


def _load_pkl(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            df = read_table(path)
            if isinstance(df, pd.DataFrame):
                return df.reset_index(drop=True) if df.index.name is None else df.reset_index()
        except Exception:
            pass
    return pd.DataFrame()


def _load_earnings() -> dict:
    if os.path.exists(EARN_PATH):
        try:
            with open(EARN_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get("tickers"), dict):
                return raw
        except Exception:
            pass
    return {"as_of": "", "tickers": {}}


def _recalc_earnings_days(earn_tickers: dict, today: pd.Timestamp) -> None:
    for info in earn_tickers.values():
        if not isinstance(info, dict):
            continue
        dt_s = info.get("date")
        if not dt_s:
            continue
        dt = pd.to_datetime(dt_s, errors="coerce")
        if pd.notna(dt):
            info["days"] = int((dt.normalize() - today).days)
            info["soon"] = bool(0 <= info["days"] <= 7)


def merge_earnings_entry(old: dict | None, new: dict, today: pd.Timestamp) -> dict:
    """Store a newly fetched next-earnings entry without losing the report that just happened.

    When the cached date is already in the past and the new date is later, the old date is kept
    as `last_date`, so the post-earnings refresh can still find stocks whose EPS predates their
    latest report after the next date has rolled in.
    """
    out = dict(new)
    if isinstance(old, dict):
        old_dt = pd.to_datetime(old.get("date"), errors="coerce")
        new_dt = pd.to_datetime(new.get("date"), errors="coerce")
        if pd.notna(old_dt) and pd.notna(new_dt) and old_dt.normalize() <= today and new_dt > old_dt:
            out["last_date"] = old_dt.strftime("%Y-%m-%d")
        elif old.get("last_date") and "last_date" not in out:
            out["last_date"] = old["last_date"]
    return out


def earnings_from_valuations(
    val_df: pd.DataFrame,
    earn_tickers: dict,
    equities: list[str],
    today: pd.Timestamp,
) -> int:
    """Fill missing earnings dates from the `valuations_full` table's `earnings_ts` (zero network calls).

    `fetch_valuations` already stores Yahoo's earningsTimestamp for every refreshed row, so any
    upcoming date there is used for tickers the calendar backfill has not reached yet.
    """
    if val_df.empty or "earnings_ts" not in val_df.columns or "ticker" not in val_df.columns:
        return 0
    eq_set = set(equities)
    added = 0
    for _, r in val_df.iterrows():
        tkr = str(r["ticker"]).strip().upper()
        if tkr not in eq_set:
            continue
        cur = earn_tickers.get(tkr)
        if isinstance(cur, dict) and cur.get("date"):
            cur_dt = pd.to_datetime(cur.get("date"), errors="coerce")
            if pd.notna(cur_dt) and cur_dt.normalize() >= today:
                continue
        ts = r.get("earnings_ts")
        try:
            ts_f = float(ts)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(ts_f) or ts_f <= 0:
            continue
        d = pd.Timestamp(ts_f, unit="s", tz="UTC").tz_convert("America/New_York").tz_localize(None).normalize()
        if d < today:
            continue
        entry = {"date": d.strftime("%Y-%m-%d"), "days": int((d - today).days), "eps_est": None, "source": "valuations"}
        earn_tickers[tkr] = merge_earnings_entry(cur, entry, today)
        added += 1
    return added


def _load_actionable_sets(
    val_df: pd.DataFrame,
    equities: list[str],
) -> tuple[set[str], set[str], dict[str, int], set[str]]:
    """
    Resolve (deep_dca_3x_4x, top150_conviction, conv_map, screener_set) strictly from local caches
    (zero network calls).
    """
    eq_set = set(equities)
    scr_by_ticker: dict[str, dict] = {}
    scr_path = os.path.join(RESULTS_DIR, "screener_data.json")
    if os.path.exists(scr_path):
        try:
            with open(scr_path, "r", encoding="utf-8") as f:
                scr_stocks = json.load(f).get("stocks", [])
            scr_by_ticker = {str(s["ticker"]).upper(): s for s in scr_stocks if isinstance(s, dict) and s.get("ticker")}
        except Exception:
            scr_by_ticker = {}
    scr_set = {t for t, s in scr_by_ticker.items() if t in eq_set and s.get("qualified_setup", True)}

    deep_dca: set[str] = set()
    top150_conv: set[str] = set()
    conv_map: dict[str, int] = {}

    close_p = os.path.join(DATA_DIR, "sniper_close.pkl")
    open_p = os.path.join(DATA_DIR, "sniper_open.pkl")
    bench_p = os.path.join(DATA_DIR, "benchmarks.pkl")
    if os.path.exists(close_p) and os.path.exists(open_p) and os.path.exists(bench_p):
        try:
            s_open = pd.read_pickle(open_p)
            s_close = pd.read_pickle(close_p)
            hi_p = os.path.join(DATA_DIR, "sniper_high.pkl")
            lo_p = os.path.join(DATA_DIR, "sniper_low.pkl")
            vol_p = os.path.join(DATA_DIR, "sniper_volume.pkl")
            s_high = pd.read_pickle(hi_p) if os.path.exists(hi_p) else s_close
            s_low = pd.read_pickle(lo_p) if os.path.exists(lo_p) else s_close
            s_vol = pd.read_pickle(vol_p) if os.path.exists(vol_p) else None
            benchmarks = pd.read_pickle(bench_p)
            sec_etf_p = os.path.join(DATA_DIR, "sector_etfs.pkl")
            sector_etfs = pd.read_pickle(sec_etf_p) if os.path.exists(sec_etf_p) else None
            crypto_p = os.path.join(DATA_DIR, "crypto_ohlcv.pkl")
            crypto_ohlcv = pd.read_pickle(crypto_p) if os.path.exists(crypto_p) else {}

            meta = pd.read_csv(UNIVERSE_PATH) if os.path.exists(UNIVERSE_PATH) else pd.DataFrame()
            sector_map = dict(zip(meta["Symbol"], meta["GICS Sector"])) if (not meta.empty and "Symbol" in meta.columns) else {}
            sector_map.update(EXTRA_SECTOR_OVERRIDES)

            v_idx = (
                val_df.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
                if (not val_df.empty and "ticker" in val_df.columns)
                else pd.DataFrame()
            )
            directory = build_universe_directory(
                s_open, s_high, s_low, s_close,
                benchmarks, v_idx, sector_map, scr_by_ticker,
                s_vol=s_vol, sector_etfs=sector_etfs, crypto_ohlcv=crypto_ohlcv,
            )
            conv_pairs: list[tuple[str, int]] = []
            for d in directory:
                t = str(d.get("ticker", "")).upper()
                if t not in eq_set:
                    continue
                if d.get("dca_zone") in ("3X DCA", "4X DCA"):
                    deep_dca.add(t)
                cv = d.get("conviction")
                if cv is not None:
                    try:
                        cvi = int(round(float(cv)))
                        conv_map[t] = cvi
                        conv_pairs.append((t, cvi))
                    except Exception:
                        pass
            conv_pairs.sort(key=lambda x: (-x[1], x[0]))
            top150_conv = {t for t, _ in conv_pairs[:150]}
        except Exception:
            pass

    if not top150_conv and scr_by_ticker:
        # Graceful fallback if OHLCV pickles are absent: rank by screener score
        scored = [
            (t, int(round(float(s["score"]))))
            for t, s in scr_by_ticker.items()
            if t in eq_set and s.get("score") is not None
        ]
        scored.sort(key=lambda x: (-x[1], x[0]))
        top150_conv = {t for t, _ in scored[:150]}
        conv_map = {t: sc for t, sc in scored}

    return deep_dca, top150_conv, conv_map, scr_set


def _select_targets(
    equities: list[str],
    val_df: pd.DataFrame,
    earn_tickers: dict,
    today: pd.Timestamp,
    trickle_n: int = 40,
    stale_days: int = 7,
    tier2_max: int = 80,
    deep_dca_set: set[str] | None = None,
    top150_conv_set: set[str] | None = None,
    conv_map: dict[str, int] | None = None,
    scr_set: set[str] | None = None,
    post_earn_catchup_days: int = 14,
    hist_tickers: set[str] | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """
    3-tier priority target selector (zero network calls):
      - Tier 1 (`post_earn`): Post-earnings window (1-4d after earnings date).
      - Tier 2 (`tier2_stale`): Stale actionable dips — 3X/4X DCA stocks + Top 150 Conviction
                                stocks whose `fetched_date` is > 7 days old (or missing),
                                prioritized by Top 150 Conviction then oldest `fetched_date`
                                and capped at `tier2_max` (default 80) to keep CI runs rate-limit safe.
      - Tier 3 (`trickle`): Oldest `fetched_date` trickle across remaining equities (up to `trickle_n`).
    A ticker missing from `hist_tickers` (no history_metrics row) counts as never fetched.
    Returns `(tier1_post_earn, roll_earn_3plus_d, tier2_stale_actionable, tier3_trickle)`.
    """
    eq_set = set(equities)
    post_earn: list[str] = []
    roll_earn: list[str] = []
    last_report: dict[str, pd.Timestamp] = {}

    for tkr, info in earn_tickers.items():
        if tkr not in eq_set or not isinstance(info, dict):
            continue
        dt = pd.to_datetime(info.get("date"), errors="coerce")
        if pd.notna(dt):
            days_since = int((today - dt.normalize()).days)
            if 1 <= days_since <= 4:
                post_earn.append(tkr)
            if days_since >= 3:
                roll_earn.append(tkr)
        last_dt = pd.to_datetime(info.get("last_date"), errors="coerce")
        if pd.notna(last_dt):
            last_report[tkr] = last_dt.normalize()

    fetched_map: dict[str, str] = {}
    fetched_age: dict[str, int] = {}
    if not val_df.empty and "ticker" in val_df.columns:
        f_col = "fetched_date" if "fetched_date" in val_df.columns else None
        for _, r in val_df.iterrows():
            t = str(r["ticker"]).strip().upper()
            raw_fd = r[f_col] if (f_col and pd.notna(r[f_col])) else None
            ts = pd.to_datetime(raw_fd, errors="coerce") if raw_fd is not None else pd.NaT
            # A new stock's valuation row is dated today even though its history was never fetched.
            if hist_tickers is not None and t not in hist_tickers:
                ts = pd.NaT
            if pd.notna(ts):
                fetched_map[t] = ts.strftime("%Y-%m-%d")
                fetched_age[t] = int((today - ts.normalize()).days)
            else:
                fetched_map[t] = "1970-01-01"
                fetched_age[t] = 99999

    if deep_dca_set is None or top150_conv_set is None or conv_map is None or scr_set is None:
        d_dca, t150, c_map, s_set = _load_actionable_sets(val_df, equities)
        if deep_dca_set is None:
            deep_dca_set = d_dca
        if top150_conv_set is None:
            top150_conv_set = t150
        if conv_map is None:
            conv_map = c_map
        if scr_set is None:
            scr_set = s_set

    # Tier 1b: reported in the last `post_earn_catchup_days` days but valuations were fetched on or
    # before the report date (e.g. the next date already rolled in, or a refresh was lost).
    post_set = set(post_earn)
    for tkr, last_dt in sorted(last_report.items()):
        if tkr in post_set:
            continue
        days_since_last = int((today - last_dt).days)
        if not (1 <= days_since_last <= post_earn_catchup_days):
            continue
        fd = pd.to_datetime(fetched_map.get(tkr), errors="coerce")
        if pd.isna(fd) or fd.normalize() <= last_dt:
            post_earn.append(tkr)
            post_set.add(tkr)

    actionable_set = (deep_dca_set | top150_conv_set) & eq_set

    # Tier 2: stale (>7d) 3X/4X DCA + Top 150 Conviction stocks, sorted by Top 150 priority then oldest fetched_date, capped at tier2_max
    tier2_stale = [
        t for t in equities
        if (t not in post_set) and (t in actionable_set) and (fetched_age.get(t, 99999) > stale_days)
    ]
    tier2_stale.sort(
        key=lambda t: (
            0 if t in top150_conv_set else 1,
            fetched_map.get(t, "0000-00-00"),
            -(conv_map.get(t, 0)),
            t,
        )
    )
    tier2_stale = tier2_stale[: max(0, int(tier2_max))]

    # Tier 3: oldest fetched_date trickle across remaining equities
    taken_set = post_set | set(tier2_stale)
    candidates = [t for t in equities if t not in taken_set]
    candidates.sort(key=lambda t: (fetched_map.get(t, "0000-00-00"), 0 if t in scr_set else 1, t))
    trickle = candidates[: max(0, int(trickle_n))]

    return post_earn, roll_earn, tier2_stale, trickle


def _select_missing_earnings(
    equities: list[str],
    earn_tickers: dict,
    limit: int = 60,
    priority_set: set[str] | None = None,
) -> list[str]:
    """Select up to `limit` equities missing a cached earnings date (prioritizing actionable stocks)."""
    prio = priority_set or set()
    missing = [
        t for t in equities
        if not (isinstance(earn_tickers.get(t), dict) and earn_tickers[t].get("date"))
    ]
    missing.sort(key=lambda t: (0 if t in prio else 1, t))
    return missing[: max(0, int(limit))]


def _backfill_missing_earnings(
    targets: list[str],
    earn_tickers: dict,
    max_workers: int = 2,
    max_consec_fail: int = 5,
    fetch_func=fetch_earnings_date,
    today: pd.Timestamp | None = None,
) -> int:
    """Throttled earnings date backfill with jitter + circuit breaker on consecutive request errors."""
    if not targets:
        return 0

    def _fetch_one_earn(tkr: str) -> tuple[str, str, dict | None]:
        time.sleep(random.uniform(0.25, 0.45))
        try:
            status, res = fetch_func(tkr)
        except Exception:
            return tkr, "error", None
        if status == "ok" and not (isinstance(res, dict) and res.get("date")):
            status = "none"
        return tkr, status, res

    added = 0
    consec_fail = 0
    if today is None:
        today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_one_earn, t): t for t in targets}
        for fut in as_completed(futs):
            tkr, status, res = fut.result()
            if status == "error":
                # Only real request failures (rate limits, network) count toward the breaker.
                consec_fail += 1
                if consec_fail >= max_consec_fail:
                    print(f"  [Earnings Backfill Circuit Breaker] {max_consec_fail} consecutive request errors; stopping backfill.")
                    for f in futs:
                        f.cancel()
                    break
                continue
            consec_fail = 0
            if status == "ok":
                earn_tickers[tkr] = merge_earnings_entry(earn_tickers.get(tkr), res, today)
                added += 1

    return added


def annual_due(hist_df: pd.DataFrame, fund_df: pd.DataFrame, min_days: int = 340) -> set[str]:
    """Stocks whose last-12-months figure is a year past their newest stored fiscal year, so the
    annual report is out (Yahoo often posts it weeks after the earnings-day refresh)."""
    if "ttm_end" not in hist_df.columns or "fye" not in fund_df.columns:
        return set()
    last = pd.to_datetime(fund_df["fye"], errors="coerce").groupby(fund_df["ticker"]).max()
    end = pd.to_datetime(hist_df.set_index("ticker")["ttm_end"], errors="coerce")
    gap = (end - last.reindex(end.index)).dt.days
    return set(gap[gap >= min_days].index)


def _load_queue() -> dict:
    try:
        with open(QUEUE_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {"sec_checked": raw.get("sec_checked"), "seeded": raw.get("seeded"), "queue": dict(raw["queue"])}
    except Exception:
        return {"sec_checked": None, "seeded": None, "queue": {}}


def _has(v) -> bool:
    return pd.notna(v) and v != ""


def merge_full_row(old: dict, new: dict, today: str) -> dict:
    """A full lookup over the stored row. Numbers Yahoo didn't return keep their old value and date, so the stock
    stays queued and the page doesn't claim they were checked."""
    kept = {c: old.get(c) for key, cols in REPORTED_GROUPS if _has(old.get(key)) and not _has(new.get(key)) for c in cols if c in old}
    return {**new, **kept, "fetched_date": old.get("fetched_date") if kept else today}


def update_queue(
    queue: dict,
    reports: dict,
    earn_tickers: dict,
    hist_df: pd.DataFrame,
    equities: list[str],
    today: pd.Timestamp,
) -> dict:
    """{ticker: {"want": quarter end Yahoo must reach, "since": report date}} of reports not yet fetched.

    `reports` is `recent_reports`' answer; a passed earnings date counts too (the only alarm for companies
    that file no 10-Q, and the fallback when the SEC can't be read).
    """
    day = lambda ts: ts.strftime("%Y-%m-%d")
    found = [(t, filed, day(pd.Timestamp(period) - pd.Timedelta(days=15))) for t, (filed, period) in reports.items()]
    for tkr, info in earn_tickers.items():
        for key in ("date", "last_date"):
            dt = pd.to_datetime(info.get(key) if isinstance(info, dict) else None, errors="coerce")
            if pd.notna(dt) and 1 <= (today - dt).days <= LOOKBACK_DAYS:
                # The quarter being reported ended under 100 days ago, the one before it did not.
                found.append((tkr, day(dt), day(dt - pd.Timedelta(days=100))))
    out = dict(queue)
    eq_set = set(equities)
    for tkr, since, want in found:
        if tkr in eq_set and (tkr not in out or want > out[tkr]["want"]):
            out[tkr] = {"want": want, "since": since}

    rows = hist_df.drop_duplicates("ticker", keep="last").set_index("ticker").to_dict("index") if "ticker" in hist_df.columns else {}
    for tkr, item in list(out.items()):
        row = rows.get(tkr, {})
        dates = [d for d in (row.get("sh_asof"), row.get("ttm_end")) if isinstance(d, str) and d]
        fetched = row.get("fetched_date")
        if dates:  # the balance sheet and the 12-month totals can arrive on different days
            have = min(dates) >= item["want"]
        else:  # no quarterly numbers to compare: one full lookup after the report has to do
            have = isinstance(fetched, str) and fetched > item["since"]
        if have or tkr not in eq_set or (today - pd.Timestamp(item["since"])).days > QUEUE_DAYS:
            del out[tkr]
    return out


def due_reports(queue: dict, hist_df: pd.DataFrame, today: pd.Timestamp) -> list[str]:
    """Queued stocks to ask in full tonight, oldest report first. `tried` covers a lookup that came back partial,
    which keeps the row's old `fetched_date`."""
    fetched = dict(zip(hist_df["ticker"], hist_df["fetched_date"])) if "fetched_date" in hist_df.columns else {}
    days = lambda d: (today - pd.Timestamp(d)).days
    out = []
    for tkr, item in queue.items():
        asked = [d for d in (fetched.get(tkr), item.get("tried")) if isinstance(d, str) and d]
        if days(item["since"]) >= FIRST_ASK_DAYS and (not asked or days(max(asked)) >= ASK_EVERY_DAYS):
            out.append(tkr)
    return sorted(out, key=lambda t: (queue[t]["since"], t))


def _pick_full(batch: list[str], needs_full: set[str], cap: int | None, have_row: set[str]) -> tuple[list[str], set[str]]:
    """(who is fetched tonight, who of them gets the full lookup). Over the cap, a stock with a history row still
    gets its analyst numbers; one without waits for a later night."""
    keep = set([t for t in batch if t in needs_full][:cap])
    return [t for t in batch if t in keep or t not in needs_full or t in have_row], keep


def _refresh_one(
    ticker: str,
    need_fund: bool,
    need_earn: bool,
    reported: bool = True,
) -> dict:
    time.sleep(random.uniform(0.25, 0.45))
    val_res = fetch_one_valuation(ticker)
    val_ok = isinstance(val_res, dict) and len(val_res) > 1

    hist_res = fetch_one_history(ticker, reported)
    cols = REQUIRED_COLS if reported else ESTIMATE_COLS
    hist_ok = isinstance(hist_res, dict) and any(np.isfinite(hist_res.get(c, np.nan)) for c in cols)

    fund_rows = _fetch_one_fundamentals(ticker) if need_fund else []
    earn_res = None
    if need_earn:
        try:
            earn_res = get_earnings(ticker)
        except Exception:
            earn_res = None

    return {
        "ticker": ticker,
        "val": val_res if val_ok else None,
        "hist": hist_res if hist_ok else None,
        "fund": fund_rows,
        "earn": earn_res,
        "reported": reported,
    }


def main(
    trickle_n: int = 40,
    tier2_max: int = 80,
    backfill_earnings_n: int = 200,
    max_workers: int = 2,
    dry_run: bool = False,
    full: bool = False,
) -> dict:
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    today_str = today.strftime("%Y-%m-%d")

    meta = pd.read_csv(UNIVERSE_PATH)
    equities = [
        str(t).strip().upper()
        for t in meta[meta["AssetType"] == "equity"]["Symbol"].tolist()
        if str(t).strip().upper() not in DUPLICATES
    ]

    val_df = _load_pkl(VAL_FULL_PATH)
    hist_df = _load_pkl(HIST_METRICS_PATH)
    fund_df = _load_pkl(FUND_PATH)
    earn_obj = _load_earnings()
    earn_tickers = earn_obj.get("tickers", {})

    deep_dca, top150_conv, conv_map, scr_set = _load_actionable_sets(val_df, equities)
    post_earn, roll_earn, tier2_stale, trickle = _select_targets(
        equities,
        val_df,
        earn_tickers,
        today,
        trickle_n=trickle_n,
        tier2_max=tier2_max,
        deep_dca_set=deep_dca,
        top150_conv_set=top150_conv,
        conv_map=conv_map,
        scr_set=scr_set,
        # None when the history file is missing or unreadable: don't call everything never fetched.
        hist_tickers=set(hist_df["ticker"].astype(str).str.upper()) if "ticker" in hist_df.columns else None,
    )
    have_fund = set(fund_df["ticker"].unique()) if (not fund_df.empty and "ticker" in fund_df.columns) else set()
    post_set = set(post_earn)
    roll_set = set(roll_earn)
    due_set = annual_due(hist_df, fund_df)

    state = _load_queue()
    reports, sec_checked = {}, state["sec_checked"]
    if not dry_run:
        ago = lambda n: (today - pd.Timedelta(days=n)).strftime("%Y-%m-%d")
        # Once, go back as far as the queue keeps reports: earlier runs only looked 14 days back.
        seeded = state["seeded"] == QUEUE_DAYS
        start = max(sec_checked or ago(LOOKBACK_DAYS), ago(LOOKBACK_DAYS)) if seeded else ago(QUEUE_DAYS)
        try:
            reports = recent_reports(start, today_str)
            sec_checked, state["seeded"] = today_str, QUEUE_DAYS
        except Exception as e:
            print(f"  [SEC unreachable: {e}] queueing from earnings dates only")
    queue = update_queue(state["queue"], reports, earn_tickers, hist_df, equities, today)
    # A row with neither date never got its statements (or Yahoo has none): ask for everything again.
    have_hist = {r["ticker"] for r in hist_df.to_dict("records") if _has(r.get("sh_asof")) or _has(r.get("ttm_end"))}
    # The rest of the due list waits for its turn: no extra nightly lookup, Yahoo cuts long runs off.
    queued = due_reports(queue, hist_df, today)[:None if full else FULL_MAX]
    batch = list(dict.fromkeys(queued + post_earn + tier2_stale + trickle))
    due_now = set(queued)
    needs_full = {t for t in batch if full or t in due_now or t not in have_hist or t not in have_fund or t in due_set}
    have_row = set(hist_df["ticker"]) if "ticker" in hist_df.columns else set()
    batch, full_set = _pick_full(batch, needs_full, None if full else FULL_MAX, have_row)
    batch_set = set(batch)

    # Missing-earnings backfill candidates not already handled in `batch`
    earn_backfill_targets = _select_missing_earnings(
        [t for t in equities if t not in batch_set],
        earn_tickers,
        limit=backfill_earnings_n,
        priority_set=(deep_dca | top150_conv | scr_set),
    )

    print(
        f"[Incremental Refresh | {today_str}] "
        f"Tier 1 post-earnings (1-4d): {len(post_earn)} | "
        f"Tier 2 stale actionable (3X/4X + Top150 >7d): {len(tier2_stale)} | "
        f"Tier 3 rolling trickle: {len(trickle)} | "
        f"new reports waiting: {len(queue)} (due tonight: {len(queued)}) | "
        f"batch total: {len(batch)} (full lookups: {len(full_set)}) | "
        f"missing-earnings backfill: {len(earn_backfill_targets)}"
    )

    if dry_run:
        return {
            "today": today_str,
            "equities": len(equities),
            "deep_dca_count": len(deep_dca),
            "top150_count": len(top150_conv),
            "tier1_post_earn": post_earn,
            "roll_earn": roll_earn,
            "tier2_stale": tier2_stale,
            "tier3_trickle": trickle,
            "batch_total": len(batch),
            "queued": queued,
            "full_lookups": len(full_set),
            "earn_backfill_targets": earn_backfill_targets,
        }

    new_vals: list[dict] = []
    new_hists: list[dict] = []
    new_funds: list[dict] = []
    earn_updates = 0
    consec_fail = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {}
        for tkr in batch:
            need_e = (tkr in roll_set) or (tkr not in earn_tickers)
            futs[ex.submit(_refresh_one, tkr, tkr in full_set, need_e, tkr in full_set)] = tkr

        for fut in as_completed(futs):
            res = fut.result()
            tkr = res["ticker"]
            if res["val"] is None and res["hist"] is None:
                consec_fail += 1
                if consec_fail >= 5:
                    print("  [Circuit Breaker] 5 consecutive empty Yahoo responses; keeping existing caches intact.")
                    for f in futs:
                        f.cancel()
                    break
                continue

            consec_fail = 0
            if res["reported"] and tkr in queue:
                queue[tkr] = {**queue[tkr], "tried": today_str}
            if res["val"] is not None:
                res["val"]["fetched_date"] = today_str
                new_vals.append(res["val"])
            if res["hist"] is not None:
                stored = hist_df[hist_df["ticker"] == tkr] if "ticker" in hist_df.columns else hist_df.iloc[:0]
                old = stored.iloc[-1].to_dict() if len(stored) else {}
                if res["reported"]:
                    new_hists.append(merge_full_row(old, res["hist"], today_str))
                else:
                    # Keep the reported numbers and their date (the page's "Checked" date); swap the analyst ones.
                    new_hists.append({**old, **{c: res["hist"][c] for c in ESTIMATE_COLS}})
            if res["fund"]:
                new_funds.extend(res["fund"])
            if isinstance(res["earn"], dict) and res["earn"].get("date"):
                earn_tickers[tkr] = merge_earnings_entry(earn_tickers.get(tkr), res["earn"], today)
                earn_updates += 1

    # Throttled missing-earnings backfill (up to backfill_earnings_n uncached equities)
    backfill_added = _backfill_missing_earnings(
        earn_backfill_targets,
        earn_tickers,
        max_workers=max_workers,
        max_consec_fail=5,
        today=today,
    )
    earn_updates += backfill_added

    # Zero-network fill from the earningsTimestamp that valuation refreshes already store
    if new_vals:
        v_tmp = pd.DataFrame(new_vals)
        val_for_earn = pd.concat([val_df, v_tmp], ignore_index=True).drop_duplicates(subset=["ticker"], keep="last") if not val_df.empty else v_tmp
    else:
        val_for_earn = val_df
    from_val = earnings_from_valuations(val_for_earn, earn_tickers, equities, today)
    earn_updates += from_val

    # Safely merge only valid new rows (never clobber existing data)
    if new_vals:
        v_new = pd.DataFrame(new_vals)
        val_df = pd.concat([val_df, v_new], ignore_index=True) if not val_df.empty else v_new
        val_df = val_df.drop_duplicates(subset=["ticker"], keep="last")
        write_table(val_df, VAL_FULL_PATH)

    if new_hists:
        h_new = pd.DataFrame(new_hists)
        hist_df = pd.concat([hist_df, h_new], ignore_index=True) if not hist_df.empty else h_new
        hist_df = hist_df.drop_duplicates(subset=["ticker"], keep="last")
        write_table(hist_df, HIST_METRICS_PATH)

    if new_funds:
        f_new = pd.DataFrame(new_funds)
        fund_df = pd.concat([fund_df, f_new], ignore_index=True) if not fund_df.empty else f_new
        fund_df = fund_df.drop_duplicates(subset=["ticker", "fye"], keep="last").sort_values(["ticker", "fye"])
        write_table(fund_df, FUND_PATH)

    _recalc_earnings_days(earn_tickers, today)
    earn_obj = {"as_of": today_str, "tickers": earn_tickers}
    with open(EARN_PATH, "w", encoding="utf-8") as f:
        json.dump(earn_obj, f, separators=(",", ":"))
    with open(QUEUE_PATH, "w", encoding="utf-8") as f:
        json.dump({"sec_checked": sec_checked, "seeded": state["seeded"], "queue": queue}, f, separators=(",", ":"), sort_keys=True)

    # Touch metadata caches so downstream steps use them without triggering full 1,525-ticker scrapes
    for p in (FUND_PATH, VAL_FULL_PATH, HIST_METRICS_PATH):
        if os.path.exists(p):
            os.utime(p, None)

    print(
        f"  Updated -> valuations: {len(new_vals)} | history_metrics: {len(new_hists)} | "
        f"fund rows: {len(new_funds)} | earnings dates: {earn_updates} (backfill: {backfill_added}, total tracked: {len(earn_tickers)})"
    )
    return {
        "valuations": len(new_vals),
        "history_metrics": len(new_hists),
        "fund_rows": len(new_funds),
        "earnings_updates": earn_updates,
        "earnings_backfill": backfill_added,
        "total_earnings": len(earn_tickers),
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Incremental Smart Money metadata & earnings refresher")
    p.add_argument("trickle_pos", nargs="?", type=int, default=None, help="Positional trickle count (backward compatible)")
    p.add_argument("--trickle", type=int, default=None, help="Tier 3 rolling trickle count (default 40)")
    p.add_argument("--tier2-max", type=int, default=80, help="Max Tier 2 stale actionable dips per run (default 80)")
    p.add_argument("--backfill-earnings", type=int, default=200, help="Max missing earnings dates to backfill per run (default 200)")
    p.add_argument("--max-workers", type=int, default=2, help="Max worker threads (default 2)")
    p.add_argument("--dry-run", action="store_true", help="Print target tiers without network calls")
    p.add_argument("--full", action="store_true", default=os.environ.get("REFRESH_FULL") == "true",
                   help="Refetch reported numbers too, with no nightly cap (after a new field is added)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    n_trickle = args.trickle if args.trickle is not None else (args.trickle_pos if args.trickle_pos is not None else 40)
    main(
        trickle_n=n_trickle,
        tier2_max=args.tier2_max,
        backfill_earnings_n=args.backfill_earnings,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        full=args.full,
    )
