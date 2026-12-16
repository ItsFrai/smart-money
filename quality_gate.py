"""
Data quality gate for docs/data/bootstrap.json, run by CI before it commits data or deploys.

    python quality_gate.py [docs/data/bootstrap.json]

Exit code 1 means "refuse to overwrite the live site"; the site keeps its last good build.
Exit code 3 means the ONLY problem is timing: the prices are not yet the last completed session
(a late vendor), or are from a session still open (an intraday bar): CI treats that as "waiting for data", not a failure, and the live site stays as it is.
Besides the original size and coverage checks (moved here from update_site.yml), it refuses:

  - stale data: the price calendar (`as_of`) is older than the last completed NYSE session
  - unfinished data: `as_of` is a session that has not closed yet (intraday bar); exit 3, wait
  - silent ticker loss: the directory covers less than MIN_UNIVERSE_SHARE of universe_meta.csv
  - missing last bars: too few equities have a close on the `as_of` day
  - missing pieces users see: VIX, breadth, 3 cryptos, 11 sectors
  - insane prices: SPY moved more than MAX_SPY_DAY_MOVE in a session, or directory prices
    disagree with the price cache they were built from

Override knobs (environment variables):
  GATE_MAX_STALE_SESSIONS   sessions `as_of` may lag the last completed session (default 0)
  GATE_NOW                  ISO timestamp to judge freshness against (tests only)
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from market_calendar import last_completed_session, sessions_between

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEFAULT_BOOT = os.path.join(BASE_DIR, "docs", "data", "bootstrap.json")

MAX_BOOT_BYTES = int(2.2 * 1024 * 1024)
MIN_DIRECTORY = 1450
MIN_UNIVERSE_SHARE = 0.98       # directory entries / universe_meta.csv rows
MIN_LAST_BAR_SHARE = 0.97       # equities with a close on the as_of day
MIN_QUALIFIED = 40
MIN_FWD_PE = 0.85
MIN_ROIC = 0.50
MIN_EQ_CONVICTION = 0.98
MAX_SPY_DAY_MOVE = 0.15
MAX_PRICE_MISMATCH_SHARE = 0.02  # directory price vs cached close differ by > 1%
REQUIRED_CRYPTO = ("BTC-USD", "ETH-USD", "SOL-USD")
MIN_SECTORS = 11
BEAR_KEYS = ("SPY", "QQQ", "IWM", "DIA")
CROSS_KEYS = ("^TNX", "^IRX", "DX-Y.NYB", "GLD", "CL=F")
NON_EQUITY_SECTORS = ("Crypto", "Index ETF", "Sector ETF")

EXIT_FAILED = 1
EXIT_STALE_ONLY = 3
STALE_PREFIX = "data is stale:"
UNFINISHED_PREFIX = "data is unfinished:"
WAIT_PREFIXES = (STALE_PREFIX, UNFINISHED_PREFIX)


def is_stale_only(reasons: list[str]) -> bool:
    """
    True when the only reasons to block are about timing: prices lag the last completed session
    (late vendor), or the newest bar is a session that has not closed yet (built during market hours).
    Both mean "wait and retry", not "something is broken".
    """
    return bool(reasons) and all(r.startswith(WAIT_PREFIXES) for r in reasons)


@dataclass
class GateResult:
    failures: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def fail(self, msg: str) -> None:
        self.failures.append(msg)


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_date(s) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def check_bootstrap(
    raw: str,
    size_bytes: int,
    *,
    universe_count: int | None = None,
    last_close: dict[str, float | None] | None = None,
    spy_prev_close: float | None = None,
    now: datetime | None = None,
    max_stale_sessions: int = 0,
) -> tuple[list[str], str]:
    """
    Return (failure reasons, one-line summary). No reasons means the build may deploy.
    Raises ValueError on NaN/Infinity. Optional inputs come from the price caches:
      universe_count  rows in data/universe_meta.csv
      last_close      {ticker: close on the cache's last row (None if missing)}
      spy_prev_close  SPY close one session before the last row
    """
    boot = _strict_json(raw)
    if "score_series" in raw or "daily_score_series" in raw:
        return ["bootstrap.json must not contain score_series or daily_score_series"], ""
    r = _evaluate(boot, size_bytes, universe_count, last_close, spy_prev_close, now, max_stale_sessions)
    return r.failures, _summary(boot, size_bytes, r.stats)


def _evaluate(boot, size_bytes, universe_count, last_close, spy_prev_close, now, max_stale_sessions) -> "GateResult":
    r = GateResult()
    stocks = boot.get("stocks") or []
    directory = boot.get("directory") or []
    macro = boot.get("macro") or {}
    pulse = boot.get("pulse") or {}

    # --- Original checks -------------------------------------------------------------
    if size_bytes >= MAX_BOOT_BYTES:
        r.fail(f"bootstrap.json is 2.2 MB or larger ({size_bytes / 1048576:.2f} MB)")

    qualified = [s for s in stocks if s.get("qualified_setup") is True]
    nq = max(len(qualified), 1)
    pe_ok = sum(1 for s in qualified if s.get("fwd_pe") is not None) / nq
    roic_ok = sum(1 for s in qualified if s.get("roic") is not None) / nq
    equities = [x for x in directory if x.get("sector") not in NON_EQUITY_SECTORS]
    conv_ok = sum(1 for x in equities if x.get("conviction") is not None) / max(len(equities), 1)
    r.stats.update(dir=len(directory), qualified=len(qualified), fwd_pe=pe_ok, roic=roic_ok, eq_conv=conv_ok)

    if len(directory) < MIN_DIRECTORY:
        r.fail(f"directory has fewer than {MIN_DIRECTORY} tickers ({len(directory)})")
    if len(qualified) < MIN_QUALIFIED:
        r.fail(f"fewer than {MIN_QUALIFIED} qualified setups ({len(qualified)})")
    if pe_ok < MIN_FWD_PE:
        r.fail(f"forward P/E coverage too low ({pe_ok:.1%}, minimum {MIN_FWD_PE:.0%})")
    if roic_ok < MIN_ROIC:
        r.fail(f"ROIC coverage too low ({roic_ok:.1%}, minimum {MIN_ROIC:.0%})")
    if conv_ok < MIN_EQ_CONVICTION:
        r.fail(f"conviction coverage too low ({conv_ok:.1%}, minimum {MIN_EQ_CONVICTION:.0%})")

    bear = pulse.get("bear_signal") or {}
    if not all(isinstance(bear.get(k), dict) and bear[k].get("state") in ("CLEAR", "WARNING", "BEAR") for k in BEAR_KEYS):
        r.fail("bear signal missing or invalid for SPY/QQQ/IWM/DIA")
    cross = pulse.get("cross_assets") or {}
    if not (isinstance(cross, dict) and all(isinstance(cross.get(k), dict) and _num(cross[k].get("price")) is not None for k in CROSS_KEYS)):
        r.fail("cross-asset prices missing for one of " + ", ".join(CROSS_KEYS))

    # --- Freshness ------------------------------------------------------------------
    as_of = _parse_date(macro.get("as_of"))
    pulse_as_of = _parse_date(pulse.get("as_of"))
    expected = last_completed_session(now)
    r.stats.update(as_of=str(as_of), expected_session=str(expected))
    if as_of is None:
        r.fail("macro.as_of is missing")
    else:
        lag = sessions_between(as_of, expected)
        r.stats["stale_sessions"] = lag
        if lag > max_stale_sessions:
            r.fail(
                f"{STALE_PREFIX} prices as of {as_of}, last completed session is {expected} "
                f"({lag} session(s) behind, allowed {max_stale_sessions})"
            )
    if as_of is not None and as_of > expected:
        # Built while the market is open (or before Yahoo settles): the newest bar is an intraday
        # snapshot, not a close. Never publish it as if it were final.
        r.stats["unfinished"] = True
        r.fail(
            f"{UNFINISHED_PREFIX} prices are as of {as_of}, but that session has not closed yet "
            f"(last completed session is {expected}); wait for the final close"
        )
    if pulse_as_of is not None and as_of is not None and pulse_as_of < as_of:
        r.fail(f"market pulse as_of {pulse_as_of} is older than prices as_of {as_of}")

    # --- Coverage of what users see ---------------------------------------------------
    if universe_count:
        share = len(directory) / universe_count
        r.stats["universe_share"] = share
        if share < MIN_UNIVERSE_SHARE:
            r.fail(
                f"directory covers {len(directory)} of {universe_count} universe tickers "
                f"({share:.1%}, minimum {MIN_UNIVERSE_SHARE:.0%}); a download batch was probably dropped"
            )

    vix = pulse.get("vix") or {}
    if _num(vix.get("level")) is None:
        r.fail("VIX level is missing")
    if _num(macro.get("breadth_200")) is None:
        r.fail("breadth (share of stocks above 200-day average) is missing")
    have_crypto = {x.get("ticker") for x in directory if x.get("sector") == "Crypto" and _num(x.get("price"))}
    missing_crypto = [c for c in REQUIRED_CRYPTO if c not in have_crypto]
    if missing_crypto:
        r.fail("crypto missing: " + ", ".join(missing_crypto))
    sectors = boot.get("sectors") or []
    if len(sectors) < MIN_SECTORS:
        r.fail(f"sector table has {len(sectors)} sectors (expected {MIN_SECTORS})")

    # --- Price sanity ------------------------------------------------------------------
    bad_px = [x.get("ticker") for x in directory if not (_num(x.get("price")) and _num(x.get("price")) > 0)]
    if len(bad_px) > len(directory) * 0.01:
        r.fail(f"{len(bad_px)} directory entries have no positive price (e.g. {', '.join(map(str, bad_px[:5]))})")

    spy_px = _num(macro.get("spy_px"))
    if spy_px is None or spy_px <= 0:
        r.fail("SPY price is missing")
    elif spy_prev_close:
        move = spy_px / spy_prev_close - 1.0
        r.stats["spy_day_move"] = move
        if abs(move) > MAX_SPY_DAY_MOVE:
            r.fail(f"SPY moved {move:+.1%} in one session (limit ±{MAX_SPY_DAY_MOVE:.0%}); likely bad data")

    if last_close:
        eq_tickers = [x.get("ticker") for x in equities]
        with_bar = [t for t in eq_tickers if _num(last_close.get(t)) is not None]
        bar_share = len(with_bar) / max(len(eq_tickers), 1)
        r.stats["last_bar_share"] = bar_share
        if bar_share < MIN_LAST_BAR_SHARE:
            r.fail(
                f"only {bar_share:.1%} of equities have a close on {as_of} (minimum {MIN_LAST_BAR_SHARE:.0%}); "
                "the rest would show an older price"
            )
        compared = mismatched = 0
        for x in equities:
            c = _num(last_close.get(x.get("ticker")))
            p = _num(x.get("price"))
            if c is None or p is None or c <= 0:
                continue
            compared += 1
            if abs(p / c - 1.0) > 0.01:
                mismatched += 1
        if compared:
            mm = mismatched / compared
            r.stats["price_mismatch"] = mm
            if mm > MAX_PRICE_MISMATCH_SHARE:
                r.fail(f"{mismatched} of {compared} directory prices differ from the price cache by more than 1%")

    return r


def _load_cache_inputs(data_dir: str) -> tuple[int | None, dict | None, float | None]:
    """Read universe size, last-row closes and SPY's previous close from the local caches."""
    universe_count = last_close = spy_prev = None
    try:
        import pandas as pd

        meta_p = os.path.join(data_dir, "universe_meta.csv")
        if os.path.exists(meta_p):
            universe_count = int(len(pd.read_csv(meta_p)))
        close_p = os.path.join(data_dir, "sniper_close.pkl")
        if os.path.exists(close_p):
            s_close = pd.read_pickle(close_p)
            if len(s_close.index):
                row = s_close.iloc[-1]
                last_close = {str(k): (None if pd.isna(v) else float(v)) for k, v in row.items()}
        bench_p = os.path.join(data_dir, "benchmarks.pkl")
        if os.path.exists(bench_p):
            b = pd.read_pickle(bench_p)
            spy = b["close"]["SPY"].dropna() if isinstance(b, dict) and "close" in b else None
            if spy is not None and len(spy) >= 2:
                spy_prev = float(spy.iloc[-2])
    except Exception as e:  # the cache checks are extra; never crash the gate on them
        print(f"Warning: could not read price caches for the gate ({e})")
    return universe_count, last_close, spy_prev


def _strict_json(raw: str) -> dict:
    def _reject(c):
        raise ValueError(f"Invalid strict JSON constant: {c}")

    return json.loads(raw, parse_constant=_reject)


def _summary(boot: dict, size_bytes: int, s: dict) -> str:
    pct = lambda k: f"{s[k]:.1%}" if isinstance(s.get(k), float) else "n/a"
    return (
        f"loaded_at: {boot.get('loaded_at')} | as_of: {s.get('as_of')} (expected {s.get('expected_session')}) | "
        f"size: {size_bytes / 1048576:.2f}MB ({size_bytes}B) | dir: {s.get('dir')} ({pct('universe_share')} of universe) | "
        f"last bar: {pct('last_bar_share')} | qualified: {s.get('qualified')} | fwd_pe: {pct('fwd_pe')} | "
        f"roic: {pct('roic')} | eq_conv: {pct('eq_conv')}"
    )


def main(path: str = DEFAULT_BOOT) -> int:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    universe_count, last_close, spy_prev = _load_cache_inputs(DATA_DIR)
    now = None
    if os.environ.get("GATE_NOW"):
        now = datetime.fromisoformat(os.environ["GATE_NOW"])
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
    try:
        reasons, summary = check_bootstrap(
            raw,
            os.path.getsize(path),
            universe_count=universe_count,
            last_close=last_close,
            spy_prev_close=spy_prev,
            now=now,
            max_stale_sessions=int(os.environ.get("GATE_MAX_STALE_SESSIONS") or 0),
        )
    except ValueError as e:
        print(f"ABORT: {e}")
        return EXIT_FAILED
    if summary:
        print(summary)

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        verdict = "waiting for data (live site unchanged)" if is_stale_only(reasons) else ("FAILED" if reasons else "passed")
        lines = [f"### Data quality gate: {verdict}", "", summary, ""]
        lines += [f"- {m}" for m in reasons]
        with open(step_summary, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    if reasons:
        for m in reasons:
            print(f"FAIL: {m}")
        if is_stale_only(reasons):
            print("WAITING: prices are older than the last completed session and nothing else is wrong; "
                  "leaving the live site as it is.")
            return EXIT_STALE_ONLY
        print("ABORT: Data quality gate failed; refusing to overwrite live site: " + "; ".join(reasons))
        return EXIT_FAILED
    print("Data quality gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
