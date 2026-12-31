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
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from data_store import FUNDAMENTALS_PATH, VALUATIONS_PATH, read_table, write_table
import requests
import yfinance as yf

import price_repair
from fetch_valuations import load_or_fetch_full_valuations

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UNIVERSE_META_PATH = os.path.join(DATA_DIR, "universe_meta.csv")
CUSTOM_TICKERS_PATH = os.path.join(DATA_DIR, "custom_tickers.txt")
EXTRA_TICKERS_PATH = os.path.join(DATA_DIR, "extra_tickers.csv")  # written by make_extra_tickers.py
BENCH_PATH = os.path.join(DATA_DIR, "benchmarks.pkl")
VIX_PATH = os.path.join(DATA_DIR, "vix.pkl")
BEAR_INDICES_PATH = os.path.join(DATA_DIR, "bear_indices.pkl")
MACRO_ASSETS_PATH = os.path.join(DATA_DIR, "macro_assets.pkl")
CRYPTO_OHLCV_PATH = os.path.join(DATA_DIR, "crypto_ohlcv.pkl")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SmartMoneyResearch/1.0"}

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]
BENCHMARK_SYMS = ["SPY", "QQQ", "IWM", "DIA", "SHY", "^IRX", "^VIX"]
BEAR_INDEX_SYMS = ["^GSPC", "^NDX", "^RUT", "^DJI"]
MACRO_ASSET_SYMS = ["^TNX", "^IRX", "DX-Y.NYB", "GLD", "CL=F"]
CUSTOM_TICKERS_TEMPLATE = (
    "# Custom tickers to include in the Smart Money universe.\n"
    "# Format: ticker[,Name,Sector]\n"
    "# Lines starting with '#' and blank lines are ignored.\n"
    "# Example:\n"
    "# PLTR,Palantir Technologies,Information Technology\n"
    "# BTC-USD,Bitcoin,Crypto\n"
)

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


# Tickers end up in the web page, and the index lists come from Wikipedia, which anyone
# can edit. Only plain ticker shapes get in: index members are 1-6 characters, custom
# tickers may be longer (e.g. BTC-USD).
_INDEX_SYM_RE = re.compile(r"^[A-Z0-9-]{1,6}$")
_CUSTOM_SYM_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{0,9}$")


def _is_index_sym(sym: str) -> bool:
    return bool(_INDEX_SYM_RE.match(sym or ""))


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


def _expected_latest_trading_day() -> pd.Timestamp:
    try:
        now_dt = pd.Timestamp.now(tz=ZoneInfo("America/New_York")).tz_localize(None)
    except Exception:
        now_dt = pd.Timestamp.now()
    today = now_dt.normalize()
    if today.weekday() == 5:
        return today - pd.Timedelta(days=1)
    if today.weekday() == 6:
        return today - pd.Timedelta(days=2)
    if now_dt.hour < 16 or (now_dt.hour == 16 and now_dt.minute < 30):
        return today - pd.Timedelta(days=3 if today.weekday() == 0 else 1)
    return today


def ensure_custom_tickers_template(path: str = CUSTOM_TICKERS_PATH) -> None:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(CUSTOM_TICKERS_TEMPLATE)


def load_custom_tickers(path: str = CUSTOM_TICKERS_PATH) -> list[tuple[str, str, str, str]]:
    """Parse data/custom_tickers.txt (ticker[,Name,Sector]), ignoring # comments & blanks."""
    if not os.path.exists(path):
        return []
    entries: list[tuple[str, str, str, str]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                sym = _clean_sym(parts[0]) if parts[0] else ""
                if not sym:
                    continue
                if not _CUSTOM_SYM_RE.match(sym):
                    print(f"Warning: skipping custom ticker {sym!r} (letters, digits and '-' only, up to 10 characters)")
                    continue
                is_crypto = sym.endswith("-USD")
                name = parts[1] if len(parts) >= 2 and parts[1] else sym
                sec = parts[2] if len(parts) >= 3 and parts[2] else ("Crypto" if is_crypto else "Other")
                asset_type = "crypto" if is_crypto else "equity"
                entries.append((sym, name, sec, asset_type))
    except Exception as e:
        print(f"Warning: failed to read {path} ({e})")
    return entries


def _checked_sp500(live: pd.DataFrame, saved: pd.DataFrame) -> pd.DataFrame:
    """The live S&P 500 table if it looks like one (500-510 plain tickers, at most 60 not in the saved list)."""
    if not {"Symbol", "Security", "GICS Sector"} <= set(live.columns):
        raise ValueError("columns not found")
    syms = {_clean_sym(s) for s in live["Symbol"]}
    new = syms - {_clean_sym(s) for s in saved["Symbol"]}
    if not 500 <= len(syms) <= 510 or not all(map(_is_index_sym, syms)) or len(new) > 60:
        raise ValueError(f"{len(syms)} tickers, {len(new)} new")
    return live


def build_universe_meta() -> pd.DataFrame:
    ensure_custom_tickers_template()
    rows = {}

    # 1. S&P 500: today's list, or the committed file when Wikipedia is down or the table looks wrong
    sp = saved_sp = pd.read_csv(os.path.join(DATA_DIR, "sp500_meta.csv"))
    try:
        live = fetch_wiki_table("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", ("symbol", "ticker"))
        sp = _checked_sp500(live, sp)
    except Exception as e:
        print(f"Warning: S&P 500 scrape failed ({e}); using data/sp500_meta.csv")
    for _, r in sp.iterrows():
        sym = _clean_sym(r["Symbol"])
        if not _is_index_sym(sym):
            continue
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
                if sym and sym not in rows and _is_index_sym(sym):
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
                if sym and sym not in rows and _is_index_sym(sym):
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
                if sym and sym not in rows and _is_index_sym(sym):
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

    # 3c. Companies that left the S&P 500 but still trade stay on the site (ARE and MOS in December 2026)
    for _, r in saved_sp.iterrows():
        sym = _clean_sym(r["Symbol"])
        if sym not in rows and _is_index_sym(sym):
            rows[sym] = {"Symbol": sym, "Security": str(r["Security"]), "GICS Sector": str(r["GICS Sector"]), "Source": "Former SP500", "AssetType": "equity"}

    # 4. Extra high-growth leaders
    for sym, name, sec in EXTRA_GROWTH:
        if sym not in rows:
            rows[sym] = {"Symbol": sym, "Security": name, "GICS Sector": sec, "Source": "Growth", "AssetType": "equity"}

    # 4b. User custom tickers from data/custom_tickers.txt
    custom_entries = load_custom_tickers()
    added_custom = 0
    for sym, name, sec, asset_type in custom_entries:
        if sym not in rows:
            rows[sym] = {"Symbol": sym, "Security": name, "GICS Sector": sec, "Source": "Custom", "AssetType": asset_type}
            added_custom += 1
    if added_custom:
        print(f"Custom tickers: added {added_custom} from {CUSTOM_TICKERS_PATH}")

    # 4c. The saved list beyond the indexes. `Extra` = never part of the yardstick (data_store.extra_tickers).
    added_extra = 0
    if os.path.exists(EXTRA_TICKERS_PATH):
        for _, r in pd.read_csv(EXTRA_TICKERS_PATH).iterrows():
            sym = _clean_sym(r["Symbol"])
            if sym not in rows and _is_index_sym(sym):
                rows[sym] = {"Symbol": sym, "Security": str(r["Security"]), "GICS Sector": str(r["GICS Sector"]), "Source": "Extra", "AssetType": "equity"}
                added_extra += 1
        print(f"Extra tickers: added {added_extra}")

    # 5. Exactly 3 Cryptos (BTC, ETH, SOL)
    for sym, name, sec in CRYPTOS:
        rows[sym] = {"Symbol": sym, "Security": name, "GICS Sector": sec, "Source": "Crypto", "AssetType": "crypto"}

    df = pd.DataFrame(list(rows.values()))
    index_rows = len(df) - added_extra  # extras must not hide a failed index scrape
    if index_rows < 1200 and os.path.exists(UNIVERSE_META_PATH):
        try:
            existing_df = pd.read_csv(UNIVERSE_META_PATH)
            if len(existing_df) >= 1200 or len(existing_df) > index_rows:
                print(
                    f"Warning: Wikipedia scrape returned only {index_rows} tickers (<1200); "
                    f"keeping existing {UNIVERSE_META_PATH} ({len(existing_df)} tickers)."
                )
                return existing_df
        except Exception as e:
            print(f"Warning: failed to read fallback {UNIVERSE_META_PATH} ({e})")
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


def _normalize_ohlcv_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return single-level OHLCV DataFrame with columns ['Open','High','Low','Close','Volume'] and clean DatetimeIndex."""
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = [str(c) for c in out.columns.get_level_values(0)]
        lvl1 = [str(c) for c in out.columns.get_level_values(1)]
        if ticker in lvl1:
            out = out.xs(ticker, axis=1, level=1)
        elif ticker in lvl0:
            out = out.xs(ticker, axis=1, level=0)
        else:
            out.columns = out.columns.get_level_values(0)
    col_map = {str(c).strip().lower(): c for c in out.columns}
    selected = {}
    for col in OHLCV_COLS:
        src = col_map.get(col.lower())
        if src is not None:
            selected[col] = pd.to_numeric(out[src], errors="coerce")
        elif col == "Volume":
            selected[col] = 0.0
        else:
            selected[col] = np.nan
    clean = pd.DataFrame(selected, index=out.index)
    clean = _norm_idx(clean).dropna(subset=["Close"])
    clean.columns = OHLCV_COLS
    return clean


def _repair_blank_latest_close(raw: pd.DataFrame, args: tuple, kwargs: dict) -> pd.DataFrame:
    """Fill the latest session's blank daily close from Yahoo's chart meta (see price_repair.py)."""
    if kwargs.get("interval", "1d") != "1d":
        return raw
    try:
        session = _expected_latest_trading_day().date()
        first = args[0] if args else kwargs.get("tickers")
        if isinstance(raw.columns, pd.MultiIndex):
            keep = [c for c in raw.columns if not str(c[1]).endswith("-USD")]  # crypto trades 24/7
            if not keep:
                return raw
            fixed, n = price_repair.repair_latest_close(raw[keep], session)
            if n:
                raw = raw.copy()
                raw.loc[:, keep] = fixed[keep].values
        elif isinstance(first, str) and not first.endswith("-USD"):
            raw, n = price_repair.repair_single(raw, first, session)
        else:
            n = 0
        if n:
            print(f"  Filled {n} blank {session} close(s) from Yahoo chart meta")
    except Exception as e:  # never let the repair break the download
        print(f"Warning: blank-close repair skipped ({e})")
    return raw


def _yf_download_with_retry(*args, retries: int = 2, sleep_sec: float = 2.0, **kwargs) -> pd.DataFrame:
    """Wrapper around yf.download with short backoff retry on empty/failed responses."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            raw = yf.download(*args, **kwargs)
            if raw is not None and not raw.empty:
                return _repair_blank_latest_close(raw, args, kwargs)
        except Exception as e:
            last_err = e
        if attempt < retries:
            time.sleep(sleep_sec * (attempt + 1))
    if last_err is not None:
        print(f"Warning: yf.download failed after {retries + 1} attempts ({last_err})")
    return pd.DataFrame()


def _download_ohlcv_dict(tickers: list[str], start_dt: str, end_dt: str) -> dict[str, pd.DataFrame]:
    """Download each ticker independently at daily (1d) interval with retries so calendars are never inner-joined."""
    out: dict[str, pd.DataFrame] = {}
    for tk in tickers:
        try:
            raw = _yf_download_with_retry(
                tk,
                start=start_dt,
                end=end_dt,
                interval="1d",
                auto_adjust=True,
                progress=False,
                retries=2,
                sleep_sec=1.5,
            )
            clean = _normalize_ohlcv_df(raw, tk)
            if not clean.empty:
                out[tk] = clean
        except Exception as e:
            print(f"Warning: failed daily download for {tk} ({e})")
    return out


def _is_ohlcv_dict_valid(
    obj: object,
    required_syms: list[str],
    expected_latest: pd.Timestamp,
    max_start_dt: pd.Timestamp | None = None,
    min_span_days: int | None = None,
) -> bool:
    if not isinstance(obj, dict):
        return False
    for tk in required_syms:
        df = obj.get(tk)
        if not isinstance(df, pd.DataFrame) or df.empty:
            return False
        if isinstance(df.columns, pd.MultiIndex) or list(df.columns) != OHLCV_COLS:
            return False
        if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is not None:
            return False
        if not df.index.is_monotonic_increasing or df.index.has_duplicates:
            return False
        if df["Close"].dropna().empty:
            return False
        first_dt = df.index[0].normalize()
        last_dt = df.index[-1].normalize()
        if last_dt < expected_latest:
            return False
        if max_start_dt is not None and first_dt > max_start_dt:
            return False
        if min_span_days is not None and (last_dt - first_dt).days < min_span_days:
            return False
    return True


def _fill_missing_symbols(
    fields: dict[str, pd.DataFrame],
    symbols: list[str],
    end_dt: str,
    start_dt: str = "2014-06-01",
) -> dict[str, pd.DataFrame]:
    """
    Re-download, one at a time and single-threaded, any symbol whose Close column came back
    missing or empty from a threaded multi-ticker download.

    yfinance's threaded downloads share one timezone cache and sometimes fail a single symbol
    with "database is locked" (^VIX on 11 and 13 Dec 2026, SPY on 11 Dec). The batch still
    "succeeds", so without this the symbol silently becomes all-NaN.
    """
    close = fields.get("Close", pd.DataFrame())
    missing = [s for s in symbols if s not in close.columns or close[s].dropna().empty]
    if not missing:
        return fields
    out = {f: df.copy() for f, df in fields.items()}
    for sym in missing:
        print(f"Retrying {sym} on its own (it came back empty from the batch download)...")
        raw = _yf_download_with_retry(
            sym, start=start_dt, end=end_dt, interval="1d", auto_adjust=True,
            threads=False, progress=False, retries=2, sleep_sec=3.0,
        )
        clean = _normalize_ohlcv_df(raw, sym)
        if clean.empty:
            print(f"Warning: {sym} is still empty after a single-symbol retry")
            continue
        for f in OHLCV_COLS:
            frame = out.get(f, pd.DataFrame())
            idx = frame.index.union(clean.index) if len(frame.index) else clean.index
            frame = frame.reindex(idx)
            frame[sym] = clean[f].reindex(idx)
            out[f] = frame
        print(f"Recovered {sym} through {clean.index[-1].date()}")
    return out


def ensure_benchmarks(end_dt: str, expected_latest: pd.Timestamp) -> pd.DatetimeIndex:
    """Ensure benchmarks.pkl includes SPY, QQQ, IWM, DIA, SHY, ^IRX, ^VIX and is fresh."""
    cached = None
    need_refresh = not os.path.exists(BENCH_PATH) or not os.path.exists(VIX_PATH)
    if not need_refresh:
        try:
            cached = pd.read_pickle(BENCH_PATH)
            b_c = cached.get("close") if isinstance(cached, dict) else None
            if not isinstance(b_c, pd.DataFrame) or b_c.empty:
                need_refresh = True
            elif any(sym not in b_c.columns for sym in BENCHMARK_SYMS):
                need_refresh = True
            else:
                spy_s = b_c["SPY"].dropna()
                if spy_s.empty or spy_s.index[-1].normalize() < expected_latest:
                    need_refresh = True
        except Exception:
            need_refresh = True

    if need_refresh:
        print(f"Downloading/refreshing benchmarks ({', '.join(BENCHMARK_SYMS)})...")
        try:
            b_raw = _yf_download_with_retry(
                BENCHMARK_SYMS,
                start="2014-06-01",
                end=end_dt,
                interval="1d",
                auto_adjust=True,
                threads=True,
                progress=False,
                group_by="column",
                retries=2,
                sleep_sec=2.0,
            )
            if b_raw is not None and not b_raw.empty:
                fields = _fill_missing_symbols({f: _norm_idx(b_raw[f]) for f in OHLCV_COLS}, BENCHMARK_SYMS, end_dt)
                b_close = fields["Close"]
                if "SPY" in b_close.columns and not b_close["SPY"].dropna().empty:
                    spy_cal = b_close["SPY"].dropna().index
                    b_obj = {f.lower(): fields[f].reindex(spy_cal) for f in OHLCV_COLS}
                    pd.to_pickle(b_obj, BENCH_PATH)
                    if "^VIX" in b_close.columns:
                        b_close["^VIX"].reindex(spy_cal).ffill().to_pickle(VIX_PATH)
                    print(f"Saved benchmarks.pkl ({len(b_obj['close'].columns)} symbols through {spy_cal[-1].date()})")
                    return spy_cal
        except Exception as e:
            print(f"Warning: benchmark refresh failed ({e})")

    if isinstance(cached, dict) and isinstance(cached.get("close"), pd.DataFrame) and "SPY" in cached["close"].columns:
        return cached["close"]["SPY"].dropna().index
    return pd.read_pickle(BENCH_PATH)["close"]["SPY"].dropna().index


def ensure_bear_indices(end_dt: str, expected_latest: pd.Timestamp) -> None:
    """Ensure data/bear_indices.pkl holds daily 1995-present OHLCV for ^GSPC, ^NDX, ^RUT, ^DJI."""
    cached = None
    if os.path.exists(BEAR_INDICES_PATH):
        try:
            cached = pd.read_pickle(BEAR_INDICES_PATH)
        except Exception:
            cached = None
    if _is_ohlcv_dict_valid(cached, BEAR_INDEX_SYMS, expected_latest, max_start_dt=pd.Timestamp("1995-02-01")):
        return

    print(f"Downloading/refreshing daily bear_indices.pkl ({', '.join(BEAR_INDEX_SYMS)}, 1995-01-01 -> present)...")
    data = _download_ohlcv_dict(BEAR_INDEX_SYMS, start_dt="1995-01-01", end_dt=end_dt)
    if len(data) == len(BEAR_INDEX_SYMS):
        pd.to_pickle(data, BEAR_INDICES_PATH)
        spans = ", ".join(f"{k}:{v.index[0].date()}..{v.index[-1].date()}({len(v)})" for k, v in data.items())
        print(f"Saved bear_indices.pkl -> {spans}")
    elif data and isinstance(cached, dict):
        merged = dict(cached)
        merged.update(data)
        pd.to_pickle(merged, BEAR_INDICES_PATH)
        print(f"Warning: bear_indices partial refresh ({len(data)}/{len(BEAR_INDEX_SYMS)}); merged with cached series.")
    elif cached is not None:
        print("Warning: bear_indices refresh incomplete; keeping existing cache.")


def ensure_macro_assets(end_dt: str, expected_latest: pd.Timestamp) -> None:
    """Ensure data/macro_assets.pkl holds daily >=5Y OHLCV for ^TNX, ^IRX, DX-Y.NYB, GLD, CL=F."""
    cached = None
    if os.path.exists(MACRO_ASSETS_PATH):
        try:
            cached = pd.read_pickle(MACRO_ASSETS_PATH)
        except Exception:
            cached = None
    if _is_ohlcv_dict_valid(cached, MACRO_ASSET_SYMS, expected_latest, min_span_days=5 * 365):
        return

    print(f"Downloading/refreshing daily macro_assets.pkl ({', '.join(MACRO_ASSET_SYMS)}, >=5Y)...")
    data = _download_ohlcv_dict(MACRO_ASSET_SYMS, start_dt="2014-06-01", end_dt=end_dt)
    if len(data) == len(MACRO_ASSET_SYMS):
        pd.to_pickle(data, MACRO_ASSETS_PATH)
        spans = ", ".join(f"{k}:{v.index[0].date()}..{v.index[-1].date()}({len(v)})" for k, v in data.items())
        print(f"Saved macro_assets.pkl -> {spans}")
    elif data and isinstance(cached, dict):
        merged = dict(cached)
        merged.update(data)
        pd.to_pickle(merged, MACRO_ASSETS_PATH)
        print(f"Warning: macro_assets partial refresh ({len(data)}/{len(MACRO_ASSET_SYMS)}); merged with cached series.")
    elif cached is not None:
        print("Warning: macro_assets refresh incomplete; keeping existing cache.")


def ensure_crypto_ohlcv(crypto_syms: list[str], end_dt: str, expected_latest: pd.Timestamp) -> None:
    """
    Store full 7-day daily OHLCV for crypto assets (BTC-USD, ETH-USD, SOL-USD) separately in
    data/crypto_ohlcv.pkl so weekend wicks/volume are preserved and win=7 fires without mixing
    weekend NaN rows into weekday-only sniper_*.pkl equity caches.
    """
    if not crypto_syms:
        return
    cached = None
    if os.path.exists(CRYPTO_OHLCV_PATH):
        try:
            cached = pd.read_pickle(CRYPTO_OHLCV_PATH)
        except Exception:
            cached = None
    if _is_ohlcv_dict_valid(cached, crypto_syms, expected_latest) and all(
        bool((cached[tk].index.day_of_week >= 5).any()) for tk in crypto_syms
    ):
        return

    print(f"Downloading/refreshing 7-day crypto_ohlcv.pkl ({', '.join(crypto_syms)})...")
    data = _download_ohlcv_dict(crypto_syms, start_dt="2014-06-01", end_dt=end_dt)
    if len(data) == len(crypto_syms):
        pd.to_pickle(data, CRYPTO_OHLCV_PATH)
        spans = ", ".join(f"{k}:{v.index[0].date()}..{v.index[-1].date()}({len(v)})" for k, v in data.items())
        print(f"Saved crypto_ohlcv.pkl -> {spans}")
    elif data:
        merged = dict(cached) if isinstance(cached, dict) else {}
        merged.update(data)
        pd.to_pickle(merged, CRYPTO_OHLCV_PATH)
        print(f"Saved partial crypto_ohlcv.pkl ({len(data)}/{len(crypto_syms)} refreshed)")
    elif cached is not None:
        print("Warning: crypto_ohlcv refresh incomplete; keeping existing cache.")


def _download_equity_batches(
    tickers: list[str],
    start_dt: str,
    end_dt: str,
    target_index: pd.DatetimeIndex,
    batch_size: int = 75,
    label: str = "Price",
) -> dict[str, pd.DataFrame]:
    """Download batched OHLCV matrices with retry + backoff and align onto target_index."""
    buckets: dict[str, list[pd.DataFrame]] = {k: [] for k in OHLCV_COLS}
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        raw = _yf_download_with_retry(
            batch,
            start=start_dt,
            end=end_dt,
            auto_adjust=True,
            threads=True,
            progress=False,
            group_by="column",
            retries=2,
            sleep_sec=2.0,
        )
        if raw is None or raw.empty:
            print(f"  Warning: {label} batch {i // batch_size + 1} returned empty after retries ({len(batch)} tickers)")
            continue
        for field in OHLCV_COLS:
            sub = raw[field].copy() if isinstance(raw.columns, pd.MultiIndex) else raw[[field]].rename(columns={field: batch[0]})
            if isinstance(sub, pd.Series):
                sub = sub.to_frame(name=batch[0])
            buckets[field].append(_norm_idx(sub).reindex(target_index))
        print(f"  {label} batch {min(i + batch_size, len(tickers))}/{len(tickers)} done")

    if not buckets["Close"]:
        return {}
    out: dict[str, pd.DataFrame] = {}
    for field in OHLCV_COLS:
        out[field] = pd.concat(buckets[field], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
    out["High"] = out["High"].combine(out["Close"], lambda h, c: h.where(h >= c, c))
    out["Low"] = out["Low"].combine(out["Close"], lambda l, c: l.where(l <= c, c))
    return out


def main() -> None:
    meta = build_universe_meta()
    all_syms = meta["Symbol"].tolist()
    equity_syms = meta[meta["AssetType"] == "equity"]["Symbol"].tolist()
    crypto_syms = meta[meta["AssetType"] == "crypto"]["Symbol"].tolist()

    expected_latest = _expected_latest_trading_day()
    end_dt = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    spy_cal = ensure_benchmarks(end_dt, expected_latest)
    if len(spy_cal) == 0:
        # Every price below is aligned to SPY's calendar; an empty one silently discards them all
        # (seen 11 Dec 2026 when SPY failed with "database is locked").
        raise SystemExit("ABORT: SPY benchmark history is empty; refusing to rebuild price caches.")
    if spy_cal[-1].normalize() < expected_latest:
        print(
            f"Warning: SPY's latest bar is {spy_cal[-1].date()}, expected {expected_latest.date()}; "
            "quality_gate.py will block the deploy if the data is still stale."
        )
    ensure_bear_indices(end_dt, expected_latest)
    ensure_macro_assets(end_dt, expected_latest)
    ensure_crypto_ohlcv(crypto_syms, end_dt, expected_latest)

    # Load existing weekday-only OHLCV matrices (or initialize empty on fresh CI checkout)
    def _load_or_empty(name: str) -> pd.DataFrame:
        p = os.path.join(DATA_DIR, name)
        if os.path.exists(p):
            df = _norm_idx(pd.read_pickle(p))
            return df[df.index.day_of_week < 5]
        return pd.DataFrame(index=spy_cal)

    s_open = _load_or_empty("sniper_open.pkl")
    s_high = _load_or_empty("sniper_high.pkl")
    s_low = _load_or_empty("sniper_low.pkl")
    s_close = _load_or_empty("sniper_close.pkl")
    s_vol = _load_or_empty("sniper_volume.pkl")

    ohlcv_dirty = False

    # 1. Catch up stale existing equities whenever sniper_close.pkl lags fresh spy_cal[-1]
    if not s_close.empty and s_close.index[-1] < spy_cal[-1]:
        existing_last = s_close.index[-1]
        missing_dates = spy_cal[spy_cal > existing_last]
        existing_cols = list(s_close.columns)
        tail_start = (existing_last - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        print(
            f"Equity cache ({existing_last.date()}) lags benchmarks ({spy_cal[-1].date()}) by "
            f"{len(missing_dates)} trading day(s); refreshing tail for {len(existing_cols)} tickers..."
        )
        tail = _download_equity_batches(
            existing_cols,
            start_dt=tail_start,
            end_dt=end_dt,
            target_index=missing_dates,
            batch_size=75,
            label="Tail refresh",
        )
        if tail:
            s_open = pd.concat([s_open, tail["Open"].reindex(columns=existing_cols)], axis=0).reindex(spy_cal)
            s_high = pd.concat([s_high, tail["High"].reindex(columns=existing_cols)], axis=0).reindex(spy_cal)
            s_low = pd.concat([s_low, tail["Low"].reindex(columns=existing_cols)], axis=0).reindex(spy_cal)
            s_close = pd.concat([s_close, tail["Close"].reindex(columns=existing_cols)], axis=0).reindex(spy_cal)
            s_vol = pd.concat([s_vol, tail["Volume"].reindex(columns=existing_cols)], axis=0).reindex(spy_cal)
            ohlcv_dirty = True
            print(f"Extended OHLCV caches through {s_close.index[-1].date()} ({s_close.shape[0]} days x {s_close.shape[1]} tickers)")

    # 2. Download full history for any brand-new universe tickers missing from s_close
    missing_px = [t for t in all_syms if t not in s_close.columns]
    if missing_px:
        print(f"Downloading OHLCV for {len(missing_px)} new tickers in batches of 75...")
        new_px = _download_equity_batches(
            missing_px,
            start_dt="2014-06-01",
            end_dt=end_dt,
            target_index=spy_cal,
            batch_size=75,
            label="Price",
        )
        if new_px:
            valid_cols = [c for c in new_px["Close"].columns if new_px["Close"][c].notna().sum() >= 40]
            if valid_cols:
                s_open = pd.concat([s_open.reindex(spy_cal), new_px["Open"][valid_cols]], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
                s_high = pd.concat([s_high.reindex(spy_cal), new_px["High"][valid_cols]], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
                s_low = pd.concat([s_low.reindex(spy_cal), new_px["Low"][valid_cols]], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
                s_close = pd.concat([s_close.reindex(spy_cal), new_px["Close"][valid_cols]], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
                s_vol = pd.concat([s_vol.reindex(spy_cal), new_px["Volume"][valid_cols]], axis=1).loc[:, lambda d: ~d.columns.duplicated()]
                ohlcv_dirty = True

    if ohlcv_dirty:
        s_open.to_pickle(os.path.join(DATA_DIR, "sniper_open.pkl"))
        s_high.to_pickle(os.path.join(DATA_DIR, "sniper_high.pkl"))
        s_low.to_pickle(os.path.join(DATA_DIR, "sniper_low.pkl"))
        s_close.to_pickle(os.path.join(DATA_DIR, "sniper_close.pkl"))
        s_vol.to_pickle(os.path.join(DATA_DIR, "sniper_volume.pkl"))
        print(f"Saved OHLCV caches -> {s_close.shape[1]} total assets through {s_close.index[-1].date()}")

    # Incremental fundamentals ONLY for new equities (skip Crypto!)
    fund_path = FUNDAMENTALS_PATH
    fund_df = read_table(fund_path)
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
            write_table(fund_df, fund_path)
            print(f"Saved fundamentals.parquet -> {fund_df['ticker'].nunique()} equities covered")

    # Incremental live valuations ONLY for missing equities (avoid unthrottled full scrape when cache exists)
    valid_equities = [t for t in equity_syms if t in s_close.columns]
    val_path = VALUATIONS_PATH
    if os.path.exists(val_path):
        try:
            cached_val = read_table(val_path)
        except Exception:
            cached_val = pd.DataFrame()
        if not cached_val.empty and "ticker" in cached_val.columns:
            have_val = set(cached_val["ticker"].astype(str))
            missing_val = [t for t in valid_equities if t not in have_val]
            if missing_val:
                val_df = load_or_fetch_full_valuations(missing_val, force=False, max_workers=4)
            else:
                val_df = cached_val.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")
        else:
            val_df = load_or_fetch_full_valuations(valid_equities, force=False, max_workers=8)
    else:
        val_df = load_or_fetch_full_valuations(valid_equities, force=False, max_workers=8)
    print(f"Valuations cache now covers {len(val_df)} equities!")

    # Fetch 11 GICS Sector ETFs into data/sector_etfs.pkl (always reindexed to fresh spy_cal)
    sec_syms = [t for t, _ in SECTOR_ETFS]
    print(f"Downloading 11 GICS Sector ETFs: {', '.join(sec_syms)}...")
    sec_raw = _yf_download_with_retry(
        sec_syms,
        start="2014-06-01",
        end=end_dt,
        auto_adjust=True,
        threads=True,
        progress=False,
        group_by="column",
        retries=2,
        sleep_sec=2.0,
    )
    if sec_raw is not None and not sec_raw.empty:
        sec_obj = {
            field.lower(): _norm_idx(sec_raw[field]).reindex(spy_cal)
            for field in OHLCV_COLS
        }
        pd.to_pickle(sec_obj, os.path.join(DATA_DIR, "sector_etfs.pkl"))
        print(f"Saved sector_etfs.pkl ({sec_obj['close'].shape[1]} ETFs x {sec_obj['close'].shape[0]} days through {spy_cal[-1].date()})")


if __name__ == "__main__":
    main()
