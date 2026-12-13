r"""
Zero-Survivorship Live Forward Signal Ledger (`data/signal_ledger.csv`).

Maintains an append-only, idempotent forward audit log of every clean qualified A+ (70+)
setup produced by the Smart Money Screener + DCA Conviction engine:
  - Append rule: qualified_setup=True, non-trap (not cyclical_trap, not value_trap),
    conviction >= 70, exhaustion_score >= 10, and not already logged within the last
    20 trading days.
  - Forward update rule: causally backfills r60 / r90 / r180 / r365, spy60 / spy90 /
    spy180 / spy365, and mae90 from `data/sniper_close.pkl` & `data/benchmarks.pkl`
    as calendar horizons mature (`status = "closed"` once `r365` fills).
  - Exports `summarize_ledger()` for `/api/bootstrap` and static `bootstrap.json`.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import pandas as pd
from data_store import VALUATIONS_PATH, read_table

from dca_engine import EXTRA_SECTOR_OVERRIDES, build_universe_directory
import macro_pulse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LEDGER_PATH = os.path.join(DATA_DIR, "signal_ledger.csv")

LEDGER_COLUMNS = [
    "entry_date",
    "ticker",
    "entry_price",
    "conviction",
    "fund_score",
    "tech_score",
    "exh_score",
    "dca_zone",
    "bear_state",
    "spy_entry",
    "r60",
    "r90",
    "r180",
    "r365",
    "spy60",
    "spy90",
    "spy180",
    "spy365",
    "mae90",
    "status",
]

COOLDOWN_TRADING_DAYS = 20
HORIZONS = (60, 90, 180, 365)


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


class LedgerReadError(RuntimeError):
    """The ledger file exists but cannot be read safely. Never treat this as an empty ledger."""


class LedgerShrinkError(RuntimeError):
    """A save would leave fewer rows than the ledger already holds."""


# Columns a readable ledger must already have; later columns may be added as NaN.
_LEDGER_KEY_COLUMNS = ("entry_date", "ticker")


def _load_ledger_df(path: str = LEDGER_PATH) -> pd.DataFrame:
    """
    Load the ledger. A missing or empty file is a new, empty ledger. Any file that exists
    but cannot be parsed raises LedgerReadError, so a bad line can never be mistaken for
    "no signals yet" and saved over the real history.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    try:
        df = pd.read_csv(path, dtype={"entry_date": str, "ticker": str, "dca_zone": str, "bear_state": str, "status": str})
    except Exception as e:
        raise LedgerReadError(f"Cannot read signal ledger {path}: {e}. Fix the file by hand; it was not changed.") from e
    missing = [c for c in _LEDGER_KEY_COLUMNS if c not in df.columns]
    if missing:
        raise LedgerReadError(f"Signal ledger {path} is missing columns {missing}; it was not changed.")
    for col in LEDGER_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[LEDGER_COLUMNS].copy()


def _save_ledger_df(df: pd.DataFrame, path: str = LEDGER_PATH, min_rows: int = 0) -> None:
    """
    Write the ledger atomically (temp file, then rename), refusing to drop rows.
    `min_rows` is the row count that was loaded; saving fewer raises LedgerShrinkError.
    """
    if len(df) < min_rows:
        raise LedgerShrinkError(f"Refusing to save signal ledger with {len(df)} rows; it held {min_rows}.")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out = df[LEDGER_COLUMNS].copy()
    if not out.empty:
        out = out.sort_values(["entry_date", "conviction", "ticker"], ascending=[True, False, True]).reset_index(drop=True)
    tmp_path = f"{path}.tmp"
    out.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


def _backfill_forward_returns(
    df: pd.DataFrame,
    s_close: pd.DataFrame,
    spy_series: pd.Series,
) -> int:
    """
    Causally backfill matured r60/r90/r180/r365, spy60/90/180/365, mae90, and status.
    Uses same-series auto_adjust=True entry prices (`p0` at `d0` in `sniper_close.pkl`
    and `spy_p0` at `d0` in `benchmarks.pkl`, falling back to CSV entry values only if
    unavailable) to prevent post-entry split/dividend corruption. Marks tickers missing
    or ended >10 trading days past a target horizon as `status = "delisted"`.
    """
    if df.empty or s_close is None or s_close.empty:
        return 0

    d_idx = pd.to_datetime(s_close.index)
    if d_idx.tz is not None:
        d_idx = d_idx.tz_localize(None)
    d_idx = d_idx.normalize()
    d_ns = d_idx.values.astype("datetime64[ns]")
    nd = len(d_ns)

    spy_aligned = spy_series.reindex(s_close.index).ffill().values.astype(float) if (spy_series is not None and not spy_series.empty) else np.full(nd, np.nan)
    updated_rows = 0

    for row_i in range(len(df)):
        changed = False
        tkr = str(df.at[row_i, "ticker"]).strip().upper()
        ent_dt = pd.to_datetime(df.at[row_i, "entry_date"], errors="coerce")
        csv_ent_px = _safe_float(df.at[row_i, "entry_price"])
        csv_spy_ent = _safe_float(df.at[row_i, "spy_entry"])

        if pd.isna(ent_dt) or csv_ent_px is None or csv_ent_px <= 0.0:
            continue

        ent_ns = np.datetime64(ent_dt.normalize(), "ns")
        d0 = int(np.searchsorted(d_ns, ent_ns, side="right")) - 1
        if d0 < 0 or d0 >= nd:
            continue

        has_tkr = tkr in s_close.columns
        px_col = s_close[tkr].values.astype(float) if has_tkr else None

        # Same-series auto_adjust=True entry baselines (immune to future splits/dividends)
        p0 = csv_ent_px
        last_valid_idx = -1
        if px_col is not None:
            fin_idx = np.where(np.isfinite(px_col) & (px_col > 0.0))[0]
            if len(fin_idx) > 0:
                last_valid_idx = int(fin_idx[-1])
            if math.isfinite(px_col[d0]) and px_col[d0] > 0.0:
                p0 = float(px_col[d0])

        spy_p0 = csv_spy_ent
        if math.isfinite(spy_aligned[d0]) and spy_aligned[d0] > 0.0:
            spy_p0 = float(spy_aligned[d0])

        is_delisted = str(df.at[row_i, "status"]).strip().lower() == "delisted"

        for h in HORIZONS:
            tgt_ns = ent_ns + np.timedelta64(h, "D")
            d1 = int(np.searchsorted(d_ns, tgt_ns, side="left"))
            if d1 >= nd or d1 <= d0:
                continue

            past_by_td = (nd - 1) - d1
            ended_early = (not has_tkr) or (last_valid_idx < d1)
            if ended_early and past_by_td > 10:
                is_delisted = True

            r_col = f"r{h}"
            if _safe_float(df.at[row_i, r_col]) is None and px_col is not None:
                p1 = float(px_col[d1]) if (d1 <= last_valid_idx) else math.nan
                if not (math.isfinite(p1) and p1 > 0.0) and is_delisted and last_valid_idx > d0:
                    p1 = float(px_col[last_valid_idx])
                if math.isfinite(p1) and p1 > 0.0:
                    df.at[row_i, r_col] = round((p1 / p0 - 1.0) * 100.0, 2)
                    changed = True

            s_col = f"spy{h}"
            if _safe_float(df.at[row_i, s_col]) is None and spy_p0 is not None and spy_p0 > 0.0:
                sp1 = float(spy_aligned[d1])
                if math.isfinite(sp1) and sp1 > 0.0:
                    df.at[row_i, s_col] = round((sp1 / spy_p0 - 1.0) * 100.0, 2)
                    changed = True

            if h == 90 and _safe_float(df.at[row_i, "mae90"]) is None and px_col is not None:
                end_mae = min(d1, last_valid_idx) if last_valid_idx >= 0 else -1
                if end_mae > d0:
                    seg = px_col[d0 + 1 : end_mae + 1]
                    fin_seg = seg[np.isfinite(seg) & (seg > 0.0)]
                    if len(fin_seg) > 0:
                        df.at[row_i, "mae90"] = round((float(np.min(fin_seg)) / p0 - 1.0) * 100.0, 2)
                        changed = True

        if is_delisted:
            new_status = "delisted"
        elif _safe_float(df.at[row_i, "r365"]) is not None:
            new_status = "closed"
        else:
            new_status = "open"

        if str(df.at[row_i, "status"]) != new_status:
            df.at[row_i, "status"] = new_status
            changed = True

        if changed:
            updated_rows += 1

    return updated_rows


def update_signal_ledger(path: str = LEDGER_PATH) -> dict:
    """
    Append newly qualified clean A+ (70+, Exh >= 10) setups not logged within the last
    20 trading days, causally backfill matured forward returns, and persist `data/signal_ledger.csv`.
    """
    s_open = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    hi_p = os.path.join(DATA_DIR, "sniper_high.pkl")
    lo_p = os.path.join(DATA_DIR, "sniper_low.pkl")
    s_high = pd.read_pickle(hi_p) if os.path.exists(hi_p) else s_close
    s_low = pd.read_pickle(lo_p) if os.path.exists(lo_p) else s_close
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    sec_etf_p = os.path.join(DATA_DIR, "sector_etfs.pkl")
    sector_etfs = pd.read_pickle(sec_etf_p) if os.path.exists(sec_etf_p) else {}
    crypto_p = os.path.join(DATA_DIR, "crypto_ohlcv.pkl")
    crypto_ohlcv = pd.read_pickle(crypto_p) if os.path.exists(crypto_p) else {}
    bear_p = os.path.join(DATA_DIR, "bear_indices.pkl")
    bear_indices = pd.read_pickle(bear_p) if os.path.exists(bear_p) else {}

    val_p = VALUATIONS_PATH
    val_df = read_table(val_p).drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if os.path.exists(val_p) else pd.DataFrame()

    meta_p = os.path.join(DATA_DIR, "universe_meta.csv")
    if not os.path.exists(meta_p):
        meta_p = os.path.join(DATA_DIR, "sp500_meta.csv")
    sp_meta = pd.read_csv(meta_p)
    sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
    sector_map.update(EXTRA_SECTOR_OVERRIDES)

    scr_path = os.path.join(RESULTS_DIR, "screener_data.json")
    with open(scr_path, "r", encoding="utf-8") as f:
        screener_payload = json.load(f)
    screener_by_ticker = {s["ticker"]: s for s in screener_payload.get("stocks", [])}

    directory = build_universe_directory(
        s_open, s_high, s_low, s_close,
        benchmarks, val_df, sector_map, screener_by_ticker,
        s_vol=s_vol, sector_etfs=sector_etfs, crypto_ohlcv=crypto_ohlcv,
    )

    bear_info = macro_pulse._eval_bear_signal(bear_indices)
    bear_state = str(bear_info.get("status") or "CLEAR")

    cal_idx = pd.to_datetime(s_close.index)
    if cal_idx.tz is not None:
        cal_idx = cal_idx.tz_localize(None)
    cal_idx = cal_idx.normalize()
    cal_ns = cal_idx.values.astype("datetime64[ns]")
    entry_ts = pd.Timestamp(cal_idx[-1])
    entry_date_str = entry_ts.strftime("%Y-%m-%d")
    cur_pos = len(cal_ns) - 1

    spy_s = benchmarks["close"]["SPY"].dropna() if (isinstance(benchmarks, dict) and "close" in benchmarks and "SPY" in benchmarks["close"].columns) else pd.Series(dtype=float)
    spy_entry = round(float(spy_s.reindex(s_close.index).ffill().iloc[-1]), 2) if not spy_s.empty else None

    df = _load_ledger_df(path)
    rows_loaded = len(df)

    # Track the most recent logged trading-day index per ticker for 20-trading-day deduplication
    last_logged_pos: dict[str, int] = {}
    same_day_tickers: set[str] = set()
    for _, row in df.iterrows():
        t_prev = str(row["ticker"]).strip().upper()
        d_prev_str = str(row["entry_date"]).strip()
        if d_prev_str == entry_date_str:
            same_day_tickers.add(t_prev)
        dt_prev = pd.to_datetime(d_prev_str, errors="coerce")
        if pd.notna(dt_prev):
            p_prev = int(np.searchsorted(cal_ns, np.datetime64(dt_prev.normalize(), "ns"), side="right")) - 1
            if t_prev not in last_logged_pos or p_prev > last_logged_pos[t_prev]:
                last_logged_pos[t_prev] = p_prev

    new_rows: list[dict[str, Any]] = []
    for d in directory:
        tkr = str(d.get("ticker", "")).strip().upper()
        scr = screener_by_ticker.get(tkr)
        if not scr:
            continue
        if not bool(scr.get("qualified_setup")):
            continue
        if bool(scr.get("cyclical_trap")) or bool(scr.get("value_trap")):
            continue
        conv = _safe_int(d.get("conviction"))
        exh = _safe_int(d.get("exhaustion_score"))
        if conv is None or conv < 70 or exh is None or exh < 10:
            continue

        if tkr in same_day_tickers:
            continue
        prev_pos = last_logged_pos.get(tkr)
        if prev_pos is not None and 0 <= (cur_pos - prev_pos) <= COOLDOWN_TRADING_DAYS:
            continue

        px = _safe_float(d.get("price"))
        if px is None or px <= 0.0:
            continue

        new_rows.append({
            "entry_date": entry_date_str,
            "ticker": tkr,
            "entry_price": round(px, 2),
            "conviction": conv,
            "fund_score": _safe_int(scr.get("score")),
            "tech_score": _safe_int(d.get("tech_score")),
            "exh_score": exh,
            "dca_zone": str(d.get("dca_zone") or ""),
            "bear_state": bear_state,
            "spy_entry": spy_entry,
            "r60": np.nan,
            "r90": np.nan,
            "r180": np.nan,
            "r365": np.nan,
            "spy60": np.nan,
            "spy90": np.nan,
            "spy180": np.nan,
            "spy365": np.nan,
            "mae90": np.nan,
            "status": "open",
        })
        last_logged_pos[tkr] = cur_pos
        same_day_tickers.add(tkr)

    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows, columns=LEDGER_COLUMNS)], ignore_index=True)

    updated_fwd = _backfill_forward_returns(df, s_close, spy_s)
    _save_ledger_df(df, path, min_rows=rows_loaded)

    return {
        "entry_date": entry_date_str,
        "bear_state": bear_state,
        "added": len(new_rows),
        "updated_fwd": updated_fwd,
        "total": len(df),
        "added_tickers": [r["ticker"] for r in new_rows],
    }


def missing_from_ledger(previous_csv: str, path: str = LEDGER_PATH) -> list[str]:
    """
    Return the "entry_date ticker" keys present in `previous_csv` (the committed ledger text)
    but absent from the ledger at `path`. An empty list means no past signal was lost.
    Used by CI before it commits the refreshed ledger.
    """
    import io

    if not previous_csv.strip():
        return []
    prev = pd.read_csv(io.StringIO(previous_csv), dtype=str)
    cur = _load_ledger_df(path)
    have = set(zip(cur["entry_date"].astype(str), cur["ticker"].astype(str)))
    return [f"{d} {t}" for d, t in zip(prev["entry_date"].astype(str), prev["ticker"].astype(str)) if (d, t) not in have]


# A ledger result is only reported once it has this many matured entries from this many
# different signal dates. Entries logged on the same day share one market move, so 10 entries
# from one day are closer to 1 observation than to 10 (see review 9, signal backtest).
MIN_REPORT_N = 30
MIN_REPORT_DATES = 10


def _empty_horizon_stats(h: int) -> dict[str, Any]:
    return {
        f"n_{h}d": 0,
        f"dates_{h}d": 0,
        f"beat_spy_{h}d": None,
        f"med_excess_{h}d": None,
        f"mean_excess_{h}d": None,
        f"reportable_{h}d": False,
    }


def _horizon_stats(df: pd.DataFrame, h: int) -> dict[str, Any]:
    """
    Forward-ledger stats for one horizon, measured as excess return over SPY on the same dates.
    Raw "% positive" win rates are deliberately not reported: in a rising market most stocks are
    up over 60-365 days, so a raw win rate says nothing about the signal.
    """
    out = _empty_horizon_stats(h)
    if df is None or df.empty:
        return out
    r = pd.to_numeric(df[f"r{h}"], errors="coerce")
    sp = pd.to_numeric(df[f"spy{h}"], errors="coerce")
    ok = r.notna() & sp.notna()
    if not ok.any():
        return out
    ex = (r[ok] - sp[ok]).values.astype(float)
    n_dates = int(pd.to_datetime(df.loc[ok, "entry_date"], errors="coerce").dropna().dt.normalize().nunique())
    out[f"n_{h}d"] = int(len(ex))
    out[f"dates_{h}d"] = n_dates
    out[f"beat_spy_{h}d"] = round(float((ex > 0.0).mean() * 100.0), 1)
    out[f"med_excess_{h}d"] = round(float(np.median(ex)), 1)
    out[f"mean_excess_{h}d"] = round(float(np.mean(ex)), 1)
    out[f"reportable_{h}d"] = bool(len(ex) >= MIN_REPORT_N and n_dates >= MIN_REPORT_DATES)
    return out


def summarize_ledger(path: str = LEDGER_PATH) -> dict[str, Any]:
    """
    Return JSON-safe live forward ledger summary for `/api/bootstrap` and static `bootstrap.json`.
    """
    df = _load_ledger_df(path)
    if df.empty:
        return {
            "since": None,
            "total_logged": 0,
            "open_count": 0,
            "closed_count": 0,
            "delisted_count": 0,
            "first_60d_date": None,
            "min_report_n": MIN_REPORT_N,
            "min_report_dates": MIN_REPORT_DATES,
            **{k: v for h in HORIZONS for k, v in _empty_horizon_stats(h).items()},
            "recent": [],
        }

    dates_s = pd.to_datetime(df["entry_date"], errors="coerce").dropna()
    since_ts = dates_s.min() if not dates_s.empty else None
    since_str = since_ts.strftime("%Y-%m-%d") if since_ts is not None else None
    first_60d_date = (since_ts + pd.Timedelta(days=60)).strftime("%Y-%m-%d") if since_ts is not None else None

    statuses = df["status"].fillna("open").astype(str).str.lower()
    closed_count = int((statuses == "closed").sum())
    delisted_count = int((statuses == "delisted").sum())
    open_count = int(len(df) - closed_count - delisted_count)

    out: dict[str, Any] = {
        "since": since_str,
        "total_logged": int(len(df)),
        "open_count": open_count,
        "closed_count": closed_count,
        "delisted_count": delisted_count,
        "first_60d_date": first_60d_date,
    }

    out["min_report_n"] = MIN_REPORT_N
    out["min_report_dates"] = MIN_REPORT_DATES
    for h in HORIZONS:
        out.update(_horizon_stats(df, h))

    recent_df = df.sort_values(["entry_date", "conviction", "ticker"], ascending=[False, False, True]).head(10)
    recent_list: list[dict[str, Any]] = []
    for _, r in recent_df.iterrows():
        recent_list.append({
            "entry_date": str(r["entry_date"]),
            "ticker": str(r["ticker"]),
            "entry_price": _safe_float(r["entry_price"]),
            "conviction": _safe_int(r["conviction"]),
            "fund_score": _safe_int(r["fund_score"]),
            "tech_score": _safe_int(r["tech_score"]),
            "exh_score": _safe_int(r["exh_score"]),
            "dca_zone": str(r["dca_zone"]) if pd.notna(r["dca_zone"]) else "",
            "bear_state": str(r["bear_state"]) if pd.notna(r["bear_state"]) else "",
            "spy_entry": _safe_float(r["spy_entry"]),
            "r60": _safe_float(r["r60"]),
            "r90": _safe_float(r["r90"]),
            "r180": _safe_float(r["r180"]),
            "r365": _safe_float(r["r365"]),
            "spy60": _safe_float(r["spy60"]),
            "spy90": _safe_float(r["spy90"]),
            "spy180": _safe_float(r["spy180"]),
            "spy365": _safe_float(r["spy365"]),
            "mae90": _safe_float(r["mae90"]),
            "status": str(r["status"]) if pd.notna(r["status"]) else "open",
        })
    out["recent"] = recent_list
    return out


if __name__ == "__main__":
    res = update_signal_ledger()
    summary = summarize_ledger()
    print(
        f"[Signal Ledger | {res['entry_date']} | Bear={res['bear_state']}] "
        f"added={res['added']} | fwd_updated={res['updated_fwd']} | total={res['total']} "
        f"(open={summary['open_count']}, closed={summary['closed_count']}, delisted={summary['delisted_count']}, first_60d={summary['first_60d_date']})"
    )
    if res["added_tickers"]:
        print(f"  Logged A+ setups: {', '.join(res['added_tickers'])}")
