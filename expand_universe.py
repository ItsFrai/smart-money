r"""
Expand Smart Money Universe to the Sweet Spot (~920 Equities + BTC-USD, ETH-USD, SOL-USD):
  - All S&P 500 (existing sp500_meta.csv)
  - All Nasdaq-100 (QQQ constituents from Wikipedia)
  - All S&P 400 MidCap (institutional mid-cap quality tier from Wikipedia)
  - Extra high-growth leaders (SHOP, MELI, SPOT, ASML, ARM, NET, SNOW, ZS, TEAM, DUOL, SOFI, HIMS, RKLB, ASTS, CAVA, TOST, AFRM, MSTR, etc.)
  - Exactly 3 Cryptos: BTC-USD, ETH-USD, SOL-USD (OHLCV only; skipped by equity fundamentals!)

Incrementally fetches ONLY newly added tickers so existing 513-stock caches stay untouched.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
import os
import re
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from fetch_valuations import load_or_fetch_full_valuations

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UNIVERSE_META_PATH = os.path.join(DATA_DIR, "universe_meta.csv")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SmartMoneyResearch/1.0"}

EXTRA_GROWTH = [
    ("SHOP", "Shopify", "Information Technology"),
    ("MELI", "MercadoLibre", "Consumer Discretionary"),
    ("SPOT", "Spotify", "Communication Services"),
    ("ASML", "ASML Holding", "Information Technology"),
    ("ARM", "Arm Holdings", "Information Technology"),
    ("NET", "Cloudflare", "Information Technology"),
    ("SNOW", "Snowflake", "Information Technology"),
    ("ZS", "Zscaler", "Information Technology"),
    ("TEAM", "Atlassian", "Information Technology"),
    ("DUOL", "Duolingo", "Consumer Discretionary"),
    ("SOFI", "SoFi Technologies", "Financials"),
    ("HIMS", "Hims & Hers Health", "Health Care"),
    ("RKLB", "Rocket Lab", "Industrials"),
    ("ASTS", "AST SpaceMobile", "Communication Services"),
    ("CAVA", "CAVA Group", "Consumer Discretionary"),
    ("TOST", "Toast", "Information Technology"),
    ("AFRM", "Affirm Holdings", "Financials"),
    ("MSTR", "Strategy", "Information Technology"),
    ("PDD", "PDD Holdings", "Consumer Discretionary"),
    ("NU", "Nu Holdings", "Financials"),
    ("SE", "Sea Limited", "Communication Services"),
    ("CPNG", "Coupang", "Consumer Discretionary"),
    ("MDB", "MongoDB", "Information Technology"),
    ("OKTA", "Okta", "Information Technology"),
    ("TWLO", "Twilio", "Information Technology"),
    ("ROKU", "Roku", "Communication Services"),
    ("U", "Unity Software", "Information Technology"),
    ("DKNG", "DraftKings", "Consumer Discretionary"),
    ("RBLX", "Roblox", "Communication Services"),
    ("ZETA", "Zeta Global", "Information Technology"),
    ("IONQ", "IonQ", "Information Technology"),
    ("OKLO", "Oklo", "Utilities"),
    ("MNDY", "monday.com", "Information Technology"),
    ("GLBE", "Global-E Online", "Consumer Discretionary"),
    ("GTLB", "GitLab", "Information Technology"),
    ("NBIS", "Nebius Group", "Information Technology"),
    ("TEM", "Tempus AI", "Health Care"),
    ("CRDO", "Credo Technology", "Information Technology"),
    ("ALAB", "Astera Labs", "Information Technology"),
    ("ONON", "On Holding", "Consumer Discretionary"),
    ("BROS", "Dutch Bros", "Consumer Discretionary"),
    ("DOCN", "DigitalOcean", "Information Technology"),
    ("VEEV", "Veeva Systems", "Health Care"),
]

SECTOR_ETFS = [
    ("XLK", "Information Technology"),
    ("XLF", "Financials"),
    ("XLV", "Health Care"),
    ("XLY", "Consumer Discretionary"),
    ("XLC", "Communication Services"),
    ("XLI", "Industrials"),
    ("XLP", "Consumer Staples"),
    ("XLE", "Energy"),
    ("XLU", "Utilities"),
    ("XLRE", "Real Estate"),
    ("XLB", "Materials"),
]

CRYPTOS = [
    ("BTC-USD", "Bitcoin", "Crypto"),
    ("ETH-USD", "Ethereum", "Crypto"),
    ("SOL-USD", "Solana", "Crypto"),
]


def _clean_sym(s: str) -> str:
    s = re.sub(r"\[[^\]]*\]", "", str(s))
    return s.strip().upper().replace(".", "-")


def _norm_idx(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_wiki_table(url: str, sym_hints: tuple[str, ...]) -> pd.DataFrame:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    for tbl in tables:
        cols_l = [str(c).lower() for c in tbl.columns]
        if any(any(h in c for h in sym_hints) for c in cols_l) and len(tbl) >= 80:
            return tbl
    return pd.DataFrame()


def build_universe_meta() -> pd.DataFrame:
    rows = {}

    # 1. Existing S&P 500
    sp = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))
    for _, r in sp.iterrows():
        sym = _clean_sym(r["Symbol"])
        rows[sym] = {
            "Symbol": sym,
            "Security": str(r.get("Security") or sym),
            "GICS Sector": str(r.get("GICS Sector") or "Other"),
            "Source": "SP500",
            "AssetType": "equity",
        }

    # 2. Nasdaq-100 (QQQ)
    try:
        ndx = fetch_wiki_table("https://en.wikipedia.org/wiki/Nasdaq-100", ("ticker", "symbol"))
        if not ndx.empty:
            t_col = next(c for c in ndx.columns if "ticker" in str(c).lower() or "symbol" in str(c).lower())
            n_col = next((c for c in ndx.columns if "company" in str(c).lower() or "security" in str(c).lower()), t_col)
            s_col = next((c for c in ndx.columns if "sector" in str(c).lower() or "industry" in str(c).lower()), None)
            added_ndx = 0
            for _, r in ndx.iterrows():
                sym = _clean_sym(r[t_col])
                if sym and sym not in rows:
                    rows[sym] = {
                        "Symbol": sym,
                        "Security": str(r[n_col]),
                        "GICS Sector": str(r[s_col]) if s_col and pd.notna(r[s_col]) else "Information Technology",
                        "Source": "QQQ",
                        "AssetType": "equity",
                    }
                    added_ndx += 1
            print(f"Nasdaq-100 (QQQ): added {added_ndx} non-S&P tickers")
    except Exception as e:
        print(f"Warning: Nasdaq-100 scrape failed ({e})")

    # 3. S&P 400 MidCap
    try:
        mid = fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", ("symbol", "ticker"))
        if not mid.empty:
            t_col = next(c for c in mid.columns if "symbol" in str(c).lower() or "ticker" in str(c).lower())
            n_col = next((c for c in mid.columns if "security" in str(c).lower() or "company" in str(c).lower()), t_col)
            s_col = next((c for c in mid.columns if "sector" in str(c).lower()), None)
            added_mid = 0
            for _, r in mid.iterrows():
                sym = _clean_sym(r[t_col])
                if sym and sym not in rows:
                    rows[sym] = {
                        "Symbol": sym,
                        "Security": str(r[n_col]),
                        "GICS Sector": str(r[s_col]) if s_col and pd.notna(r[s_col]) else "Industrials",
                        "Source": "SP400",
                        "AssetType": "equity",
                    }
                    added_mid += 1
            print(f"S&P 400 MidCap: added {added_mid} tickers")
    except Exception as e:
        print(f"Warning: S&P 400 scrape failed ({e})")

    # 3b. S&P 600 SmallCap (completes full S&P 1500 liquid US stock universe)
    try:
        sml = fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies", ("symbol", "ticker"))
        if not sml.empty:
            t_col = next(c for c in sml.columns if "symbol" in str(c).lower() or "ticker" in str(c).lower())
            n_col = next((c for c in sml.columns if "security" in str(c).lower() or "company" in str(c).lower()), t_col)
            s_col = next((c for c in sml.columns if "sector" in str(c).lower()), None)
            added_sml = 0
            for _, r in sml.iterrows():
                sym = _clean_sym(r[t_col])
                if sym and sym not in rows and re.match(r"^[A-Z0-9-]{1,6}$", sym):
                    rows[sym] = {
                        "Symbol": sym,
                        "Security": str(r[n_col]),
                        "GICS Sector": str(r[s_col]) if s_col and pd.notna(r[s_col]) else "Industrials",
                        "Source": "SP600",
                        "AssetType": "equity",
                    }
                    added_sml += 1
            print(f"S&P 600 SmallCap: added {added_sml} tickers")
    except Exception as e:
        print(f"Warning: S&P 600 scrape failed ({e})")

    # 4. Extra high-growth leaders
    for sym, name, sec in EXTRA_GROWTH:
        if sym not in rows:
            rows[sym] = {"Symbol": sym, "Security": name, "GICS Sector": sec, "Source": "Growth", "AssetType": "equity"}

    # 5. Exactly 3 Cryptos (BTC, ETH, SOL)
    for sym, name, sec in CRYPTOS:
        rows[sym] = {"Symbol": sym, "Security": name, "GICS Sector": sec, "Source": "Crypto", "AssetType": "crypto"}

    df = pd.DataFrame(list(rows.values()))
    df.to_csv(UNIVERSE_META_PATH, index=False)
    print(f"Saved {len(df)} total assets ({(df['AssetType']=='equity').sum()} equities + {(df['AssetType']=='crypto').sum()} cryptos) to {UNIVERSE_META_PATH}")
    return df


def _fetch_one_fundamentals(ticker: str) -> list[dict]:
    try:
        tk = yf.Ticker(ticker)
        inc = tk.income_stmt
        cf = tk.cashflow
        if inc is None or inc.empty:
            return []
        cols = sorted([c for c in inc.columns if pd.notna(c)])
        rev_row = next((r for r in ["Total Revenue", "Operating Revenue", "Revenue"] if r in inc.index), None)
        op_row = next((r for r in ["Operating Income", "EBIT"] if r in inc.index), None)
        ni_row = next((r for r in ["Net Income", "Net Income Common Stockholders"] if r in inc.index), None)
        gp_row = next((r for r in ["Gross Profit"] if r in inc.index), None)
        fcf_row = None
        if cf is not None and not cf.empty:
            fcf_row = next((r for r in ["Free Cash Flow"] if r in cf.index), None)

        recs = []
        prev_rev = np.nan
        for dt in cols:
            fye = pd.Timestamp(dt).tz_localize(None).normalize()
            avail = fye + pd.Timedelta(days=65)
            rev = float(inc.at[rev_row, dt]) if (rev_row and pd.notna(inc.at[rev_row, dt])) else np.nan
            op_i = float(inc.at[op_row, dt]) if (op_row and pd.notna(inc.at[op_row, dt])) else np.nan
            ni = float(inc.at[ni_row, dt]) if (ni_row and pd.notna(inc.at[ni_row, dt])) else np.nan
            gp = float(inc.at[gp_row, dt]) if (gp_row and pd.notna(inc.at[gp_row, dt])) else np.nan
            fcf = float(cf.at[fcf_row, dt]) if (fcf_row and dt in cf.columns and pd.notna(cf.at[fcf_row, dt])) else np.nan

            rev_g = ((rev / prev_rev) - 1.0) if (np.isfinite(rev) and np.isfinite(prev_rev) and prev_rev > 0) else np.nan
            op_m = (op_i / rev) if (np.isfinite(op_i) and np.isfinite(rev) and rev > 0) else np.nan
            gp_m = (gp / rev) if (np.isfinite(gp) and np.isfinite(rev) and rev > 0) else np.nan
            fcf_m = (fcf / rev) if (np.isfinite(fcf) and np.isfinite(rev) and rev > 0) else np.nan
            recs.append({
                "ticker": ticker, "fye": fye, "available_date": avail,
                "revenue": rev, "op_income": op_i, "net_income": ni, "gross_profit": gp, "fcf": fcf,
                "rev_growth_yoy": rev_g, "op_margin": op_m, "gross_margin": gp_m, "fcf_margin": fcf_m,
                "net_income_pos": bool(np.isfinite(ni) and ni > 0),
                "fcf_pos": bool(np.isfinite(fcf) and fcf > 0),
            })
            if np.isfinite(rev) and rev > 0:
                prev_rev = rev
        return recs
    except Exception:
        return []


def main() -> None:
    meta = build_universe_meta()
    all_syms = meta["Symbol"].tolist()
    equity_syms = meta[meta["AssetType"] == "equity"]["Symbol"].tolist()

    # Bootstrap benchmarks + VIX if running in a fresh CI checkout (e.g. GitHub Actions)
    start_dt = "2014-06-01"
    end_dt = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    bench_path = os.path.join(DATA_DIR, "benchmarks.pkl")
    vix_path = os.path.join(DATA_DIR, "vix.pkl")
    if not os.path.exists(bench_path) or not os.path.exists(vix_path):
        print("Bootstrapping benchmarks (SPY, QQQ, SHY, ^IRX, ^VIX)...")
        b_raw = yf.download(["SPY", "QQQ", "SHY", "^IRX", "^VIX"], start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
        b_close = _norm_idx(b_raw["Close"])
        spy_cal = b_close["SPY"].dropna().index
        pd.to_pickle({f.lower(): _norm_idx(b_raw[f]).reindex(spy_cal) for f in ("Open", "High", "Low", "Close", "Volume")}, bench_path)
        if "^VIX" in b_close.columns:
            b_close["^VIX"].reindex(spy_cal).ffill().to_pickle(vix_path)
    else:
        spy_cal = pd.read_pickle(bench_path)["close"]["SPY"].dropna().index

    # Load existing OHLCV matrices (or initialize empty on fresh CI checkout)
    def _load_or_empty(name: str) -> pd.DataFrame:
        p = os.path.join(DATA_DIR, name)
        return pd.read_pickle(p) if os.path.exists(p) else pd.DataFrame(index=spy_cal)

    s_open = _load_or_empty("sniper_open.pkl")
    s_high = _load_or_empty("sniper_high.pkl")
    s_low = _load_or_empty("sniper_low.pkl")
    s_close = _load_or_empty("sniper_close.pkl")
    s_vol = _load_or_empty("sniper_volume.pkl")
    if not s_close.empty:
        spy_cal = s_close.index

    missing_px = [t for t in all_syms if t not in s_close.columns]
    if missing_px:
        print(f"Downloading OHLCV for {len(missing_px)} new tickers in batches of 75...")
        start_dt = "2014-06-01"
        end_dt = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        buckets = {k: [] for k in ["Open", "High", "Low", "Close", "Volume"]}
        for i in range(0, len(missing_px), 75):
            batch = missing_px[i : i + 75]
            raw = yf.download(batch, start=start_dt, end=end_dt, auto_adjust=True, threads=True, progress=False, group_by="column")
            if raw is None or raw.empty:
                continue
            for field in buckets:
                sub = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: batch[0]})
                if isinstance(sub, pd.Series):
                    sub = sub.to_frame(name=batch[0])
                buckets[field].append(_norm_idx(sub).reindex(spy_cal))
            print(f"  Price batch {min(i + 75, len(missing_px))}/{len(missing_px)} done")

        if buckets["Close"]:
            new_o = pd.concat(buckets["Open"], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            new_h = pd.concat(buckets["High"], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            new_l = pd.concat(buckets["Low"], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            new_c = pd.concat(buckets["Close"], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            new_v = pd.concat(buckets["Volume"], axis=1).loc[:, lambda d: ~d.columns.duplicated()]

            # Keep only columns with >= 40 valid trading days
            valid_cols = [c for c in new_c.columns if new_c[c].notna().sum() >= 40]
            new_o, new_h, new_l, new_c, new_v = new_o[valid_cols], new_h[valid_cols], new_l[valid_cols], new_c[valid_cols], new_v[valid_cols]

            # Sanity clamp High >= Close and Low <= Close
            new_h = new_h.combine(new_c, lambda h, c: h.where(h >= c, c))
            new_l = new_l.combine(new_c, lambda l, c: l.where(l <= c, c))

            s_open = pd.concat([s_open, new_o], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            s_high = pd.concat([s_high, new_h], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            s_low = pd.concat([s_low, new_l], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            s_close = pd.concat([s_close, new_c], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
            s_vol = pd.concat([s_vol, new_v], axis=1).loc[:, lambda d: ~d.columns.duplicated()]

            s_open.to_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
            s_high.to_pickle(os.path.join(DATA_DIR, "sniper_high.pkl"))
            s_low.to_pickle(os.path.join(DATA_DIR, "sniper_low.pkl"))
            s_close.to_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
            s_vol.to_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
            print(f"Updated OHLCV caches -> {s_close.shape[1]} total assets")

    # Incremental fundamentals ONLY for new equities (skip Crypto!)
    fund_path = os.path.join(DATA_DIR, "fundamentals.pkl")
    fund_df = pd.read_pickle(fund_path) if os.path.exists(fund_path) else pd.DataFrame()
    have_fund = set(fund_df["ticker"].unique()) if not fund_df.empty else set()
    need_fund = [t for t in equity_syms if t in s_close.columns and t not in have_fund]
    if need_fund:
        print(f"Fetching annual financials for {len(need_fund)} new equities (skipping crypto)...")
        new_rows = []
        done = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_fetch_one_fundamentals, t): t for t in need_fund}
            for fut in as_completed(futs):
                new_rows.extend(fut.result())
                done += 1
                if done % 100 == 0 or done == len(need_fund):
                    print(f"  Financials progress: {done}/{len(need_fund)}")
        if new_rows:
            fund_df = pd.concat([fund_df, pd.DataFrame(new_rows)], ignore_index=True)
            fund_df = fund_df.drop_duplicates(subset=["ticker", "fye"], keep="last").sort_values(["ticker", "fye"])
            fund_df.to_pickle(fund_path)
            print(f"Saved fundamentals.pkl -> {fund_df['ticker'].nunique()} equities covered")

    # Incremental live valuations ONLY for new equities (existing cached stay intact!)
    valid_equities = [t for t in equity_syms if t in s_close.columns]
    val_df = load_or_fetch_full_valuations(valid_equities, force=False, max_workers=8)
    print(f"Valuations cache now covers {len(val_df)} equities!")

    # Fetch 11 GICS Sector ETFs into data/sector_etfs.pkl (clean OHLCV for Sector Radar)
    sec_syms = [t for t, _ in SECTOR_ETFS]
    print(f"Downloading 11 GICS Sector ETFs: {', '.join(sec_syms)}...")
    sec_raw = yf.download(
        sec_syms,
        start="2014-06-01",
        end=(pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        threads=True,
        progress=False,
        group_by="column",
    )
    if sec_raw is not None and not sec_raw.empty:
        sec_obj = {
            field.lower(): _norm_idx(sec_raw[field]).reindex(spy_cal)
            for field in ("Open", "High", "Low", "Close", "Volume")
        }
        pd.to_pickle(sec_obj, os.path.join(DATA_DIR, "sector_etfs.pkl"))
        print(f"Saved sector_etfs.pkl ({sec_obj['close'].shape[1]} ETFs x {sec_obj['close'].shape[0]} days)")


if __name__ == "__main__":
    main()
