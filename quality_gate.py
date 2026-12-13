"""
Data quality gate for docs/data/bootstrap.json, run by CI before it commits data or deploys.

Moved out of .github/workflows/update_site.yml so tests can exercise it. The thresholds
and checks are unchanged. Exit code 1 means "refuse to overwrite the live site".
"""

from __future__ import annotations

import json
import os
import sys

MAX_BYTES = 2.2 * 1024 * 1024
MIN_DIRECTORY = 1450
MIN_QUALIFIED = 40
MIN_FWD_PE_COVERAGE = 0.85
MIN_ROIC_COVERAGE = 0.50
MIN_CONVICTION_COVERAGE = 0.98
BEAR_INDICES = ("SPY", "QQQ", "IWM", "DIA")
CROSS_ASSETS = ("^TNX", "^IRX", "DX-Y.NYB", "GLD", "CL=F")


def _reject_const(c):
    raise ValueError(f"Invalid strict JSON constant: {c}")


def check_bootstrap(raw: str, size_bytes: int) -> tuple[list[str], str]:
    """Return (failure reasons, one-line summary). No reasons means the build may deploy."""
    d = json.loads(raw, parse_constant=_reject_const)
    if "score_series" in raw or "daily_score_series" in raw:
        return ["bootstrap.json must not contain score_series or daily_score_series"], ""

    stocks = d.get("stocks", [])
    directory = d.get("directory", [])
    qualified = [s for s in stocks if s.get("qualified_setup") is True]
    pe_ok = sum(1 for s in qualified if s.get("fwd_pe") is not None) / max(len(qualified), 1)
    roic_ok = sum(1 for s in qualified if s.get("roic") is not None) / max(len(qualified), 1)

    equities_dir = [x for x in directory if x.get("sector") not in ("Crypto", "Index ETF", "Sector ETF")]
    conv_ok = sum(1 for x in equities_dir if x.get("conviction") is not None) / max(len(equities_dir), 1)

    pulse = d.get("pulse", {})
    bear = pulse.get("bear_signal", {})
    bear_ok = all(isinstance(bear.get(k), dict) and bear[k].get("state") in ("CLEAR", "WARNING", "BEAR") for k in BEAR_INDICES)
    cross = pulse.get("cross_assets", {})
    cross_ok = isinstance(cross, dict) and all(isinstance(cross.get(k), dict) and cross[k].get("price") is not None for k in CROSS_ASSETS)

    summary = (
        f"loaded_at: {d.get('loaded_at')} | as_of: {d.get('macro', {}).get('as_of')} | "
        f"size: {size_bytes / (1024 * 1024):.2f}MB ({size_bytes}B) | dir: {len(directory)} | qualified: {len(qualified)} | "
        f"fwd_pe: {pe_ok:.1%} | roic: {roic_ok:.1%} | eq_conv: {conv_ok:.1%} | bear: {bear_ok} | cross: {cross_ok}"
    )
    reasons = []
    if size_bytes >= MAX_BYTES:
        reasons.append("bootstrap.json is 2.2 MB or larger")
    if len(directory) < MIN_DIRECTORY:
        reasons.append(f"directory has fewer than {MIN_DIRECTORY} tickers")
    if len(qualified) < MIN_QUALIFIED:
        reasons.append(f"fewer than {MIN_QUALIFIED} qualified setups")
    if pe_ok < MIN_FWD_PE_COVERAGE:
        reasons.append("forward P/E coverage too low")
    if roic_ok < MIN_ROIC_COVERAGE:
        reasons.append("ROIC coverage too low")
    if conv_ok < MIN_CONVICTION_COVERAGE:
        reasons.append("conviction coverage too low")
    if not bear_ok:
        reasons.append("bear signal missing or invalid")
    if not cross_ok:
        reasons.append("cross-asset prices missing")
    return reasons, summary


def main(path: str = "docs/data/bootstrap.json") -> int:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    try:
        reasons, summary = check_bootstrap(raw, os.path.getsize(path))
    except ValueError as e:
        print(f"ABORT: {e}")
        return 1
    if summary:
        print(summary)
    if reasons:
        print("ABORT: Data quality gate failed; refusing to overwrite live site: " + "; ".join(reasons))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
