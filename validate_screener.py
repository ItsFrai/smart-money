r"""
Point-in-Time Validation & Backtest of the Upgraded Smart Money Screener Factors (2023-2026).

Tests zero-lookahead monthly snapshots across all 513 stocks using:
  - Point-in-time annual fundamentals lagged +65 calendar days (fundamentals.pkl)
  - Full-universe sub-industry & sector peer medians (valuations_full.pkl industries + sp500_meta.csv)
  - Growth-gated self-history & peer valuation compression (rewards compressed multiples on real growers,
    penalizes slow-growth value traps)
  - Surgical cyclical peak trap guard (extended price + expanded multiple or extreme cyclical spike)

Outputs verified forward 6M and 12M returns & SPY outperformance rates to
c:\Smart_Money\results\validation_summary.json.
"""

import json
import os
import numpy as np
import pandas as pd

from backtest_engine import compute_rsi
from sniper_backtest import build_point_in_time_fundamentals

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

DUPLICATE_SHARE_CLASSES = {"GOOG", "FOX", "NWS"}


def run_validation() -> dict:
    s_close = pd.read_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
    s_vol = pd.read_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
    benchmarks = pd.read_pickle(os.path.join(DATA_DIR, "benchmarks.pkl"))
    fund_df = pd.read_pickle(os.path.join(DATA_DIR, "fundamentals.pkl"))
    sp_meta = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))
    val_full = (
        pd.read_pickle(os.path.join(DATA_DIR, "valuations_full.pkl"))
        .drop_duplicates(subset=["ticker"], keep="last")
        .set_index("ticker")
    )

    spy = benchmarks["close"]["SPY"].reindex(s_close.index).ffill()
    sector_map = dict(zip(sp_meta["Symbol"], sp_meta["GICS Sector"]))
    industry_map = val_full["industry"].to_dict() if "industry" in val_full.columns else {}
    shares_map = val_full["shares_out"].to_dict() if "shares_out" in val_full.columns else {}

    pit = build_point_in_time_fundamentals(fund_df, s_close.index, s_close.columns)

    cal = pd.DataFrame({"date": s_close.index.astype("datetime64[ns]")})
    rev_mat = pd.DataFrame(np.nan, index=s_close.index, columns=s_close.columns)
    ni_mat = pd.DataFrame(np.nan, index=s_close.index, columns=s_close.columns)
    fcf_mat = pd.DataFrame(np.nan, index=s_close.index, columns=s_close.columns)

    for ticker, grp in fund_df.groupby("ticker"):
        if ticker not in s_close.columns:
            continue
        g = grp.sort_values("available_date").copy()
        g["available_date"] = pd.to_datetime(g["available_date"]).astype("datetime64[ns]")
        m = pd.merge_asof(
            cal,
            g[["available_date", "revenue", "net_income", "fcf"]],
            left_on="date",
            right_on="available_date",
            direction="backward",
        )
        rev_mat[ticker] = m["revenue"].values
        ni_mat[ticker] = m["net_income"].values
        fcf_mat[ticker] = m["fcf"].values

    shares_vec = pd.Series({t: shares_map.get(t, np.nan) for t in s_close.columns})
    mcap_hist = s_close.mul(shares_vec, axis=1)

    pe_hist = (mcap_hist / ni_mat.where(ni_mat > 0)).clip(lower=1.0, upper=150.0)
    ps_hist = (mcap_hist / rev_mat.where(rev_mat > 0)).clip(lower=0.1, upper=80.0)
    fcf_yield_hist = (fcf_mat / mcap_hist.where(mcap_hist > 0)).clip(lower=-0.50, upper=0.40)

    pe_self_med = pe_hist.rolling(504, min_periods=126).median()
    ps_self_med = ps_hist.rolling(504, min_periods=126).median()
    px_3y_med = s_close.rolling(756, min_periods=252).median()

    high_252 = s_close.rolling(252, min_periods=150).max()
    dd252 = s_close / high_252 - 1.0
    low_126 = s_close.rolling(126, min_periods=80).min()
    rsi14 = compute_rsi(s_close, 14)
    med_dv20 = (s_close * s_vol).rolling(20, min_periods=10).median()
    elig = s_close.notna() & (s_close > 5.0) & (med_dv20 > 10_000_000.0)

    fwd_126 = s_close.shift(-126) / s_close - 1.0
    fwd_252 = s_close.shift(-252) / s_close - 1.0
    spy_126 = spy.shift(-126) / spy - 1.0
    spy_252 = spy.shift(-252) / spy - 1.0

    dates = s_close.index
    month_ends = dates[(dates >= "2023-06-01") & (dates <= "2026-06-01")]
    eval_indices = []
    seen_ym = set()
    for dt in month_ends:
        ym = (dt.year, dt.month)
        if ym not in seen_ym:
            seen_ym.add(ym)
            eval_indices.append(dates.get_loc(dt))

    records = []
    for i in eval_indices:
        dt = dates[i]
        ind_pes: dict[str, list[float]] = {}
        sec_pes: dict[str, list[float]] = {}
        all_pes: list[float] = []
        for j, t in enumerate(s_close.columns):
            if t in DUPLICATE_SHARE_CLASSES:
                continue
            pe_val = float(pe_hist.iat[i, j])
            if np.isfinite(pe_val) and 2.0 < pe_val < 120.0:
                ind = industry_map.get(t, "")
                sec = sector_map.get(t, "Other")
                if ind:
                    ind_pes.setdefault(ind, []).append(pe_val)
                sec_pes.setdefault(sec, []).append(pe_val)
                all_pes.append(pe_val)

        glob_med = float(np.median(all_pes)) if all_pes else 20.0
        sec_med = {k: (float(np.median(v)) if len(v) >= 4 else glob_med) for k, v in sec_pes.items()}
        ind_med = {k: float(np.median(v)) for k, v in ind_pes.items() if len(v) >= 4}

        for j, t in enumerate(s_close.columns):
            if t in DUPLICATE_SHARE_CLASSES or not bool(elig.iat[i, j]):
                continue
            dd = float(dd252.iat[i, j])
            if not np.isfinite(dd) or dd > -0.15:
                continue

            r126 = float(fwd_126.iat[i, j])
            r252 = float(fwd_252.iat[i, j])
            if not np.isfinite(r126):
                continue

            rev_g = float(pit["rev_growth_yoy"].iat[i, j])
            op_m = float(pit["op_margin"].iat[i, j])
            fcf_m = float(pit["fcf_margin"].iat[i, j])
            ni_ok = bool(pit["net_income_pos"].iat[i, j])
            fcf_ok = bool(pit["fcf_pos"].iat[i, j])

            sec = sector_map.get(t, "Other")
            ind = industry_map.get(t, "")
            is_fin = sec == "Financials"

            qual_ok = (
                np.isfinite(rev_g) and rev_g >= 0.0 and ni_ok
                and (is_fin or (np.isfinite(op_m) and op_m >= 0.15) or (np.isfinite(fcf_m) and fcf_m >= 0.10))
            )

            pe_val = float(pe_hist.iat[i, j])
            ps_val = float(ps_hist.iat[i, j])
            fcf_y = float(fcf_yield_hist.iat[i, j])
            peer_pe = ind_med.get(ind, sec_med.get(sec, glob_med))
            vs_peer = (pe_val / peer_pe - 1.0) if (np.isfinite(pe_val) and peer_pe > 0) else np.nan

            pe_m = float(pe_self_med.iat[i, j])
            ps_m = float(ps_self_med.iat[i, j])
            vs_self_pe = (pe_val / pe_m - 1.0) if (np.isfinite(pe_val) and np.isfinite(pe_m) and pe_m > 0) else np.nan
            vs_self_ps = (ps_val / ps_m - 1.0) if (np.isfinite(ps_val) and np.isfinite(ps_m) and ps_m > 0) else np.nan
            if np.isfinite(vs_self_pe) and np.isfinite(vs_self_ps):
                vs_self = 0.70 * vs_self_pe + 0.30 * vs_self_ps
            else:
                vs_self = vs_self_pe if np.isfinite(vs_self_pe) else vs_self_ps

            px = float(s_close.iat[i, j])
            p3m = float(px_3y_med.iat[i, j])
            vs_3y = (px / p3m - 1.0) if (np.isfinite(p3m) and p3m > 0) else np.nan

            # Surgical Cyclical Peak Trap: Extended price AND expanded multiple (or extreme cyclical spike / Energy low-P/E)
            cyc_trap = (
                (np.isfinite(vs_3y) and vs_3y > 1.25 and np.isfinite(vs_self_ps) and vs_self_ps > 0.15)
                or (np.isfinite(rev_g) and rev_g > 1.50)
                or (sec == "Energy" and np.isfinite(pe_val) and pe_val < 12.0)
            )
            val_trap = (not is_fin and np.isfinite(fcf_y) and fcf_y < 0.0) or (np.isfinite(fcf_y) and fcf_y > 0.25)
            slow_trap = np.isfinite(rev_g) and rev_g < 0.08 and np.isfinite(vs_3y) and vs_3y < -0.15

            l126 = float(low_126.iat[i, j])
            r14 = float(rsi14.iat[i, j])
            near_supp = (np.isfinite(l126) and l126 > 0 and (px / l126 - 1.0) <= 0.10) or (np.isfinite(r14) and r14 < 38)

            # Growth-Gated Deep-Value Compounder Score (aligned with smart_money_sniper.py)
            rg_clean = rev_g if np.isfinite(rev_g) else 0.0
            growth_gate = float(np.clip((rg_clean - 0.04) / 0.12, 0.25, 1.0))  # dampens cheapness credit on slow (<8%) growers
            growth_sc = float(np.clip(rg_clean * 14.0, 0.0, 5.5))
            growth_cf = np.clip(rg_clean * 100.0, 2.0, 55.0) + np.clip((fcf_y * 100.0) if np.isfinite(fcf_y) else 0.0, 0.0, 12.0)
            pe_pwr = (pe_val / growth_cf) if (np.isfinite(pe_val) and pe_val < 100.0) else np.nan
            cheap_sc = ((1.8 / max(pe_pwr, 0.35)) if np.isfinite(pe_pwr) else 0.0) * growth_gate
            peer_sc = (float(np.clip(-vs_peer * 2.2, -1.2, 1.8)) if np.isfinite(vs_peer) else 0.0) * growth_gate
            self_sc = (float(np.clip(-vs_self * 2.4, -2.0, 2.2)) if np.isfinite(vs_self) else 0.0) * growth_gate
            fcf_sc = float(np.clip(fcf_y * 15.0, -1.5, 1.8)) if np.isfinite(fcf_y) else 0.0
            qual_sc = float(np.clip(np.nan_to_num(op_m, nan=0.15), 0.0, 0.45) * 1.8 + np.clip(np.nan_to_num(fcf_m, nan=0.10), 0.0, 0.35) * 1.4)
            trend_sc = 1.0 if (np.isfinite(vs_3y) and vs_3y > 0.0) else (-0.8 if (np.isfinite(vs_3y) and vs_3y < -0.25) else 0.0)
            supp_sc = 0.6 if near_supp else 0.0
            pen = (-4.5 if cyc_trap else 0.0) + (-2.5 if val_trap else 0.0) + (-1.5 if slow_trap else 0.0)
            score = growth_sc + cheap_sc + peer_sc + self_sc + fcf_sc + qual_sc + trend_sc + supp_sc + pen

            records.append({
                "date": str(dt.date()),
                "ticker": t,
                "qual_ok": qual_ok,
                "fast_comp": qual_ok and rg_clean >= 0.12 and (not cyc_trap) and (not val_trap),
                "cyc_trap": cyc_trap,
                "val_trap": val_trap,
                "slow_trap": slow_trap,
                "clean": qual_ok and (not cyc_trap) and (not val_trap) and (fcf_ok or is_fin),
                "score": score,
                "r126": r126,
                "r252": r252,
                "ex126": r126 - float(spy_126.iat[i]),
                "ex252": (r252 - float(spy_252.iat[i])) if np.isfinite(r252) and np.isfinite(spy_252.iat[i]) else np.nan,
                "spy126": float(spy_126.iat[i]),
                "spy252": float(spy_252.iat[i]),
            })

    df = pd.DataFrame(records)

    top10_rows = []
    for _, grp in df[df["clean"]].groupby("date"):
        top10_rows.append(grp.sort_values("score", ascending=False).head(10))
    top10 = pd.concat(top10_rows, ignore_index=True) if top10_rows else pd.DataFrame()

    def _agg(sub: pd.DataFrame, label: str) -> dict:
        if sub.empty:
            return {"cohort": label, "n": 0}
        sub252 = sub.dropna(subset=["r252", "ex252"])
        return {
            "cohort": label,
            "n": int(len(sub)),
            "avg_6m": round(float(sub["r126"].mean() * 100), 1),
            "med_6m": round(float(sub["r126"].median() * 100), 1),
            "win_6m": round(float((sub["r126"] > 0).mean() * 100), 1),
            "beat_spy_6m": round(float((sub["ex126"] > 0).mean() * 100), 1),
            "alpha_6m": round(float(sub["ex126"].mean() * 100), 1),
            "avg_12m": round(float(sub252["r252"].mean() * 100), 1) if len(sub252) else None,
            "alpha_12m": round(float(sub252["ex252"].mean() * 100), 1) if len(sub252) else None,
            "win_12m": round(float((sub252["r252"] > 0).mean() * 100), 1) if len(sub252) else None,
        }

    cohorts = [
        _agg(top10, "Top 10 Clean Compounders (Monthly)"),
        _agg(df[df["fast_comp"]], "Fast Secular Compounders (RevGr >=12%)"),
        _agg(df[df["clean"]], "All Clean Quality Pullbacks"),
        _agg(df[df["qual_ok"] & df["slow_trap"]], "Slow-Growth Value Traps (RevGr <8%, downtrend)"),
        _agg(df[df["qual_ok"] & (df["cyc_trap"] | df["val_trap"])], "Flagged Cyclical / Balance-Sheet Traps"),
    ]
    spy_avg_6m = round(float(df.drop_duplicates("date")["spy126"].mean() * 100), 1)
    spy_avg_12m = round(float(df.dropna(subset=["spy252"]).drop_duplicates("date")["spy252"].mean() * 100), 1)

    summary = {
        "window": f"{df['date'].min()} to {df['date'].max()}",
        "months_tested": int(df["date"].nunique()),
        "spy_avg_6m": spy_avg_6m,
        "spy_avg_12m": spy_avg_12m,
        "cohorts": cohorts,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "validation_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_validation()
    print(f"\n=== POINT-IN-TIME SCREENER FACTOR VALIDATION ({res['window']}, {res['months_tested']} monthly snapshots) ===")
    print(f"SPY Benchmark over same snapshots: Avg 6M = {res['spy_avg_6m']:+.1f}% | Avg 12M = {res['spy_avg_12m']:+.1f}%\n")
    print(pd.DataFrame(res["cohorts"]).to_string(index=False))
