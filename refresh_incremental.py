"""
Incremental, rate-limit-safe metadata refresher for Smart Money CI.

Runs daily in GitHub Actions (~40-70 tickers/day, ~45s total) to avoid Yahoo 429/401/403 bans:
  1. Post-earnings window (1-4 days after release): skips Day 0 so 4:30 PM releases wait >=24h,
     refreshes valuations + 4Y history/revisions + annual fundamentals, and rolls earnings_dates.json
     forward to next quarter once >=3 days have elapsed.
  2. Rolling trickle (default 40 oldest tickers/day): refreshes valuations, history metrics, and
     missing earnings dates so mid-quarter analyst revisions stay current across all ~1,525 equities.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd

from expand_universe import _fetch_one_fundamentals
from fetch_history_metrics import HIST_METRICS_PATH, REQUIRED_COLS, fetch_one_history
from fetch_valuations import VAL_FULL_PATH, _fetch_one as fetch_one_valuation
from news_engine import get_earnings

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FUND_PATH = os.path.join(DATA_DIR, "fundamentals.pkl")
EARN_PATH = os.path.join(DATA_DIR, "earnings_dates.json")
UNIVERSE_PATH = os.path.join(DATA_DIR, "universe_meta.csv")
DUPLICATES = {"GOOG", "FOX", "NWS"}


def _load_pkl(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            df = pd.read_pickle(path)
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


def _select_targets(
    equities: list[str],
    val_df: pd.DataFrame,
    earn_tickers: dict,
    today: pd.Timestamp,
    trickle_n: int = 40,
) -> tuple[list[str], list[str], list[str]]:
    """Return (post_earnings_1_to_4d, roll_earnings_3plus_d, trickle_tickers)."""
    eq_set = set(equities)
    post_earn: list[str] = []
    roll_earn: list[str] = []

    for tkr, info in earn_tickers.items():
        if tkr not in eq_set or not isinstance(info, dict):
            continue
        dt = pd.to_datetime(info.get("date"), errors="coerce")
        if pd.isna(dt):
            continue
        days_since = int((today - dt.normalize()).days)
        if 1 <= days_since <= 4:
            post_earn.append(tkr)
        if days_since >= 3:
            roll_earn.append(tkr)

    # Sort remaining equities by oldest fetched_date (missing first)
    fetched_map: dict[str, str] = {}
    if not val_df.empty and "ticker" in val_df.columns:
        f_col = "fetched_date" if "fetched_date" in val_df.columns else None
        for _, r in val_df.iterrows():
            t = str(r["ticker"])
            fetched_map[t] = str(r[f_col]) if (f_col and pd.notna(r[f_col])) else "1970-01-01"

    # Prioritize screener stocks when dates tie
    scr_set: set[str] = set()
    scr_path = os.path.join(RESULTS_DIR, "screener_data.json")
    if os.path.exists(scr_path):
        try:
            scr_set = {s["ticker"] for s in json.load(open(scr_path, encoding="utf-8")).get("stocks", [])}
        except Exception:
            pass

    post_set = set(post_earn)
    candidates = [t for t in equities if t not in post_set]
    candidates.sort(key=lambda t: (fetched_map.get(t, "0000-00-00"), 0 if t in scr_set else 1, t))
    trickle = candidates[:trickle_n]
    return post_earn, roll_earn, trickle


def _refresh_one(
    ticker: str,
    need_fund: bool,
    need_earn: bool,
) -> dict:
    time.sleep(random.uniform(0.25, 0.45))
    val_res = fetch_one_valuation(ticker)
    val_ok = isinstance(val_res, dict) and len(val_res) > 1

    hist_res = fetch_one_history(ticker)
    hist_ok = isinstance(hist_res, dict) and any(np.isfinite(hist_res.get(c, np.nan)) for c in REQUIRED_COLS)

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
    }


def main(trickle_n: int = 40, max_workers: int = 2) -> None:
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

    post_earn, roll_earn, trickle = _select_targets(equities, val_df, earn_tickers, today, trickle_n=trickle_n)
    have_fund = set(fund_df["ticker"].unique()) if (not fund_df.empty and "ticker" in fund_df.columns) else set()
    post_set = set(post_earn)
    roll_set = set(roll_earn)
    batch = list(dict.fromkeys(post_earn + trickle))

    print(
        f"[Incremental Refresh | {today_str}] "
        f"post-earnings (1-4d): {len(post_earn)} | rolling trickle: {len(trickle)} | total: {len(batch)}"
    )

    new_vals: list[dict] = []
    new_hists: list[dict] = []
    new_funds: list[dict] = []
    earn_updates = 0
    consec_fail = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {}
        for tkr in batch:
            need_f = (tkr in post_set) or (tkr not in have_fund)
            need_e = (tkr in roll_set) or (tkr not in earn_tickers)
            futs[ex.submit(_refresh_one, tkr, need_f, need_e)] = tkr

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
            if res["val"] is not None:
                res["val"]["fetched_date"] = today_str
                new_vals.append(res["val"])
            if res["hist"] is not None:
                res["hist"]["fetched_date"] = today_str
                new_hists.append(res["hist"])
            if res["fund"]:
                new_funds.extend(res["fund"])
            if isinstance(res["earn"], dict) and res["earn"].get("date"):
                earn_tickers[tkr] = res["earn"]
                earn_updates += 1

    # Safely merge only valid new rows (never clobber existing data)
    if new_vals:
        v_new = pd.DataFrame(new_vals)
        val_df = pd.concat([val_df, v_new], ignore_index=True) if not val_df.empty else v_new
        val_df = val_df.drop_duplicates(subset=["ticker"], keep="last")
        val_df.to_pickle(VAL_FULL_PATH)

    if new_hists:
        h_new = pd.DataFrame(new_hists)
        hist_df = pd.concat([hist_df, h_new], ignore_index=True) if not hist_df.empty else h_new
        hist_df = hist_df.drop_duplicates(subset=["ticker"], keep="last")
        hist_df.to_pickle(HIST_METRICS_PATH)

    if new_funds:
        f_new = pd.DataFrame(new_funds)
        fund_df = pd.concat([fund_df, f_new], ignore_index=True) if not fund_df.empty else f_new
        fund_df = fund_df.drop_duplicates(subset=["ticker", "fye"], keep="last").sort_values(["ticker", "fye"])
        fund_df.to_pickle(FUND_PATH)

    _recalc_earnings_days(earn_tickers, today)
    earn_obj = {"as_of": today_str, "tickers": earn_tickers}
    with open(EARN_PATH, "w", encoding="utf-8") as f:
        json.dump(earn_obj, f, separators=(",", ":"))

    # Touch metadata caches so downstream steps use them without triggering full 1,525-ticker scrapes
    for p in (FUND_PATH, VAL_FULL_PATH, HIST_METRICS_PATH):
        if os.path.exists(p):
            os.utime(p, None)

    print(
        f"  Updated -> valuations: {len(new_vals)} | history_metrics: {len(new_hists)} | "
        f"fund rows: {len(new_funds)} | earnings dates: {earn_updates} (total tracked: {len(earn_tickers)})"
    )


if __name__ == "__main__":
    n_trickle = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 40
    main(trickle_n=n_trickle)