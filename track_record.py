r"""
DCA Signal Track Record (the backtest behind the colored candles).

Question it answers: "Historically, when a stock printed a Weekly 4X / 3X / 2X / 1X / Trim candle,
what happened over the next 3, 6 and 12 months?"

Method (no lookahead):
  - Weekly zones come from compute_candle_zones(), which only uses trailing data (rolling highs,
    moving averages, RSI, volatility). A zone printed on week t only knows prices up to week t.
  - An "entry" is the FIRST week a stock enters a zone after not being in it (so a stock sitting in
    4X for 10 straight weeks counts once, not 10 times).
  - Forward returns are measured close-to-close from the signal week. "Worst dip" is the deepest
    low within the next 26 weeks vs the signal close (how much pain you sat through).
  - "W+M aligned" uses the last COMPLETED monthly candle before the signal week.
  - Benchmarked against SPY over the exact same windows.

Caveats (shown in the UI too): today's index members only (survivorship bias flatters results),
zone thresholds were tuned on recent charts (some in-sample fit), and past behavior != future.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from dca_engine import compute_candle_zones, resample_ohlcv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUT_PATH = os.path.join(RESULTS_DIR, "zone_track_record.json")

ZONES = ["4X DCA", "3X DCA", "2X DCA", "1X DCA", "Light Trim", "Strong Trim"]
HORIZONS = {"3m": 13, "6m": 26, "12m": 52}


def zone_entries(zdf: pd.DataFrame, m_zdf: pd.DataFrame | None = None, spy_w: pd.Series | None = None, horizons: dict | None = None, warmup: int = 52) -> pd.DataFrame:
    """Return one row per zone entry with forward returns, worst dip and SPY forward returns."""
    hz = horizons or HORIZONS
    if zdf is None or zdf.empty or len(zdf) < warmup + 8:
        return pd.DataFrame()
    z = zdf["zone"].astype(str)
    c = zdf["close"].astype(float).values
    lo = zdf["low"].astype(float).values
    n = len(zdf)
    entry_mask = (z != z.shift(1)).to_numpy(copy=True)
    entry_mask[:warmup] = False  # skip warm-up (indicators not mature)

    m_zone_asof = None
    if m_zdf is not None and not m_zdf.empty:
        mz = m_zdf["zone"].astype(str).sort_index()
        # Last COMPLETED monthly candle strictly before the signal week's month (no partial-month peeking)
        prev_me = zdf.index.to_period("M").to_timestamp(how="start") - pd.Timedelta(days=1)
        m_zone_asof = pd.Series(mz.reindex(prev_me, method="ffill").values, index=zdf.index)

    spy_vals = spy_w.reindex(zdf.index).ffill().values if spy_w is not None else None

    rows = []
    for i in np.where(entry_mask)[0]:
        rec = {"date": zdf.index[i], "zone": z.iat[i], "px": c[i]}
        for lbl, k in hz.items():
            if i + k < n and np.isfinite(c[i + k]) and c[i] > 0:
                rec[f"r_{lbl}"] = c[i + k] / c[i] - 1.0
                if spy_vals is not None and np.isfinite(spy_vals[i]) and np.isfinite(spy_vals[i + k]) and spy_vals[i] > 0:
                    rec[f"spy_{lbl}"] = spy_vals[i + k] / spy_vals[i] - 1.0
        k26 = hz.get("6m", HORIZONS["6m"])
        if i + 1 < n:
            win = lo[i + 1 : min(n, i + 1 + k26)]
            if len(win) and np.isfinite(win).any() and c[i] > 0:
                rec["dip_6m"] = float(np.nanmin(win) / c[i] - 1.0)
        if m_zone_asof is not None:
            rec["m_zone"] = m_zone_asof.iat[i]
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize(ent: pd.DataFrame, group_col: str = "zone", groups: list[str] | None = None) -> list[dict]:
    out = []
    if ent is None or ent.empty:
        return out
    for g in groups or ZONES:
        sub = ent[ent[group_col] == g]
        if sub.empty:
            out.append({"zone": g, "n": 0})
            continue
        rec = {"zone": g, "n": int(len(sub))}
        for lbl in HORIZONS:
            col = f"r_{lbl}"
            s = sub[col].dropna() if col in sub else pd.Series(dtype=float)
            if len(s):
                rec[f"med_{lbl}"] = round(float(s.median()) * 100, 1)
                rec[f"avg_{lbl}"] = round(float(s.mean()) * 100, 1)
                rec[f"win_{lbl}"] = round(float((s > 0).mean()) * 100, 0)
                rec[f"n_{lbl}"] = int(len(s))
                sp = sub.loc[s.index, f"spy_{lbl}"].dropna() if f"spy_{lbl}" in sub else pd.Series(dtype=float)
                if len(sp):
                    both = pd.concat([s, sp], axis=1).dropna()
                    rec[f"beat_{lbl}"] = round(float((both.iloc[:, 0] > both.iloc[:, 1]).mean()) * 100, 0)
                    rec[f"spy_med_{lbl}"] = round(float(sp.median()) * 100, 1)
        if "dip_6m" in sub:
            d = sub["dip_6m"].dropna()
            if len(d):
                rec["dip_med"] = round(float(d.median()) * 100, 1)
                rec["dip_bad"] = round(float(d.quantile(0.10)) * 100, 1)  # 1-in-10 worst case
        if "date" in sub and len(sub):
            rec["last"] = str(pd.Timestamp(sub["date"].max()).date())
        out.append(rec)
    return out


WEIGHT_MAP = {
    "4X DCA": 4.0,
    "3X DCA": 3.0,
    "2X DCA": 2.0,
    "1X DCA": 1.0,
    "Light Trim": 0.0,
    "Strong Trim": 0.0,
}


def compare_weighted_vs_blind_dca(zdf: pd.DataFrame, tf: str = "W", years: float = 5.0) -> dict | None:
    """
    Fair equal-dollar comparison over the last `years` (default 5Y):
      - Zone-Weighted DCA: buys 4x/3x/2x/1x on buy zones, 0x on Light/Strong Trim.
      - Blind 1X DCA: invests the EXACT same total dollars evenly across every bar.
    """
    if zdf is None or zdf.empty:
        return None
    n_bars = int(round(years * (12 if tf.upper() == "M" else 52)))
    sub = zdf.tail(n_bars).dropna(subset=["close"])
    if len(sub) < (18 if tf.upper() == "M" else 52):
        return None

    px = sub["close"].astype(float).values
    zones = sub["zone"].astype(str).values
    if not np.all(np.isfinite(px)) or np.any(px <= 0):
        return None

    weights = np.array([WEIGHT_MAP.get(z, 1.0) for z in zones], dtype=float)
    total_w = float(weights.sum())
    if total_w <= 0:
        return None

    # Normalize both strategies to $10,000 total invested
    dollars_w = (weights / total_w) * 10000.0
    dollars_b = np.full(len(px), 10000.0 / len(px), dtype=float)

    shares_w = float((dollars_w / px).sum())
    shares_b = float((dollars_b / px).sum())
    end_px = float(px[-1])

    avg_cost_w = 10000.0 / shares_w
    avg_cost_b = 10000.0 / shares_b
    roi_w = (shares_w * end_px / 10000.0 - 1.0) * 100.0
    roi_b = (shares_b * end_px / 10000.0 - 1.0) * 100.0
    cost_edge = (1.0 - avg_cost_w / avg_cost_b) * 100.0

    return {
        "years": int(years),
        "bars": int(len(px)),
        "weighted_roi": round(roi_w, 1),
        "blind_roi": round(roi_b, 1),
        "roi_edge": round(roi_w - roi_b, 1),
        "avg_cost_w": round(avg_cost_w, 2),
        "avg_cost_b": round(avg_cost_b, 2),
        "cost_edge": round(cost_edge, 1),
        "beat_blind": bool(roi_w > roi_b),
        "deep_bars": int(np.sum(np.isin(zones, ["3X DCA", "4X DCA"]))),
        "trim_bars": int(np.sum(np.isin(zones, ["Light Trim", "Strong Trim"]))),
    }


def build_universe_track_record() -> dict:
    t0 = time.time()
    o = pd.read_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
    h = pd.read_pickle(os.path.join(DATA_DIR, "sniper_high.pkl"))
    l = pd.read_pickle(os.path.join(DATA_DIR, "sniper_low.pkl"))
    c = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    bench = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    spy_w = bench["close"]["SPY"].dropna().resample("W-FRI").last()

    eq_cols = [t for t in c.columns if not str(t).endswith("-USD")]
    parts = []
    vs_blind_rows = []
    for t in eq_cols:
        cs = c[t].dropna()
        if len(cs) < 400:
            continue
        w = resample_ohlcv(o[t], h[t], l[t], c[t], None, "W")
        m = resample_ohlcv(o[t], h[t], l[t], c[t], None, "M")
        wz = compute_candle_zones(w, "W")
        mz = compute_candle_zones(m, "M")
        e = zone_entries(wz, mz, spy_w)
        if not e.empty:
            e["ticker"] = t
            parts.append(e)
        cmp = compare_weighted_vs_blind_dca(wz, tf="W", years=5.0)
        if cmp:
            vs_blind_rows.append(cmp)
    ent = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    aligned = ent[(ent["zone"].isin(["4X DCA", "3X DCA"])) & (ent["m_zone"].isin(["4X DCA", "3X DCA"]))].copy() if not ent.empty else ent
    aligned["grp"] = "W+M aligned 3X-4X"
    weekly_only = ent[(ent["zone"].isin(["4X DCA", "3X DCA"])) & (~ent["m_zone"].isin(["4X DCA", "3X DCA"]))].copy() if not ent.empty else ent
    weekly_only["grp"] = "Weekly 3X-4X only"

    # Market regime split: 4X entries when SPY itself was below vs above its 40-week average
    spy_ma = spy_w.rolling(40, min_periods=30).mean()
    spy_below = (spy_w < spy_ma).reindex(ent["date"]).values if not ent.empty else []
    ent["spy_weak"] = spy_below
    fx = ent[ent["zone"] == "4X DCA"].copy()
    fx["grp"] = np.where(fx["spy_weak"] == True, "4X while S&P below 40w avg", "4X while S&P above 40w avg")

    vs_blind_summary = None
    if vs_blind_rows:
        vb = pd.DataFrame(vs_blind_rows)
        vs_blind_summary = {
            "years": 5,
            "n_stocks": int(len(vb)),
            "pct_beat_blind": round(float(vb["beat_blind"].mean()) * 100.0, 1),
            "med_cost_edge": round(float(vb["cost_edge"].median()), 1),
            "med_roi_edge": round(float(vb["roi_edge"].median()), 1),
            "med_weighted_roi": round(float(vb["weighted_roi"].median()), 1),
            "med_blind_roi": round(float(vb["blind_roi"].median()), 1),
        }

    res = {
        "built": time.strftime("%Y-%m-%d %H:%M"),
        "seconds": round(time.time() - t0, 1),
        "tickers": int(ent["ticker"].nunique()) if not ent.empty else 0,
        "start": str(pd.Timestamp(ent["date"].min()).date()) if not ent.empty else "",
        "end": str(pd.Timestamp(ent["date"].max()).date()) if not ent.empty else "",
        "entries": int(len(ent)),
        "zones": summarize(ent),
        "confluence": summarize(pd.concat([aligned, weekly_only]), "grp", ["W+M aligned 3X-4X", "Weekly 3X-4X only"]),
        "regime": summarize(fx, "grp", ["4X while S&P below 40w avg", "4X while S&P above 40w avg"]),
        "vs_blind": vs_blind_summary,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def load_universe_track_record(max_age_days: float = 3.0) -> dict | None:
    if os.path.exists(OUT_PATH):
        try:
            with open(OUT_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


if __name__ == "__main__":
    r = build_universe_track_record()
    print(f"Built in {r['seconds']}s: {r['tickers']} tickers, {r['entries']} zone entries, {r['start']} -> {r['end']}")
    for z in r["zones"] + r["confluence"] + r["regime"]:
        if z.get("n"):
            print(f"  {z['zone']:28s} n={z['n']:6d} | 3m med {z.get('med_3m')}% | 6m med {z.get('med_6m')}% win {z.get('win_6m')}% beatSPY {z.get('beat_6m')}% | 12m med {z.get('med_12m')}% win {z.get('win_12m')}% beatSPY {z.get('beat_12m')}% | dip med {z.get('dip_med')}% worst10 {z.get('dip_bad')}%")
