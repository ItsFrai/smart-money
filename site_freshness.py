"""
Is the LIVE site up to date? Stdlib only, so CI can run it with no `pip install`.

    python site_freshness.py [URL_OR_FILE]      (default: the live bootstrap.json)

    python site_freshness.py --not-older FILE   (is FILE's data at least as new as the live site?)

    python site_freshness.py --same-page FILE   (is the live page the same as this web_ui.html?)

Exit code 0 = the live prices are for the last completed NYSE session (fresh).
Exit code 2 = they are older (stale). Exit code 1 = could not read the live site.
Used two ways:
  - update_site.yml "check-fresh" job: an outside-scheduler retry skips the 18-minute build when
    the site is already current, so three triggers a night make one build.
  - site_watch.yml: opens one issue when the live site is more than a session behind.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import date, datetime, timezone

from market_calendar import last_completed_session, sessions_between

LIVE_URL = "https://itsfrai.github.io/smart-money/data/bootstrap.json"
LIVE_PAGE_URL = "https://itsfrai.github.io/smart-money/index.html"
EXIT_FRESH, EXIT_ERROR, EXIT_STALE, EXIT_OLDER = 0, 1, 2, 4


def judge(boot: dict, now: datetime | None = None) -> tuple[int, str]:
    """(exit code, one line) for a parsed bootstrap.json."""
    raw = (boot.get("macro") or {}).get("as_of")
    try:
        as_of = date.fromisoformat(str(raw)[:10])
    except ValueError:
        return EXIT_ERROR, f"live site has no usable as_of ({raw!r})"
    expected = last_completed_session(now)
    lag = sessions_between(as_of, expected)
    if lag > 0:
        return EXIT_STALE, f"stale: live prices are as of {as_of}, last completed session is {expected} ({lag} behind)"
    return EXIT_FRESH, f"fresh: live prices are as of {as_of} (last completed session {expected})"


def read_text(source: str) -> str:
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "site-freshness-check", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8")
    with open(source, encoding="utf-8") as f:
        return f.read()


def load(source: str) -> dict:
    return json.loads(read_text(source))


def _as_of(boot: dict) -> date | None:
    try:
        return date.fromisoformat(str((boot.get("macro") or {}).get("as_of"))[:10])
    except ValueError:
        return None


def older_than_live(local: dict, live: dict) -> bool:
    """True when the saved site data has older prices than the live site (never publish that)."""
    a, b = _as_of(local), _as_of(live)
    return a is None or (b is not None and a < b)


def check_not_older(path: str, live_source: str = LIVE_URL) -> int:
    try:
        local = load(path)
    except Exception as e:
        print(f"error: could not read {path}: {e}")
        return EXIT_OLDER  # unreadable saved data is never published
    try:
        live = load(live_source)
    except Exception as e:  # cannot compare: nothing to protect, let the normal gates decide
        print(f"warning: could not read the live site ({e}); skipping the comparison")
        return EXIT_FRESH
    if older_than_live(local, live):
        print(f"saved data is as of {_as_of(local)}, live site is as of {_as_of(live)}: refusing to go backwards")
        return EXIT_OLDER
    print(f"saved data is as of {_as_of(local)}, not older than the live site ({_as_of(live)})")
    return EXIT_FRESH


def check_same_page(path: str, live_source: str = LIVE_PAGE_URL) -> int:
    """Fresh prices are not enough to skip a run: a merge whose own deploy was cancelled or failed must still go out."""
    try:
        same = read_text(path).split() == read_text(live_source).split()
    except Exception as e:
        print(f"error: could not compare the live page: {e}")
        return EXIT_ERROR
    print("live page matches" if same else "live page is an older version")
    return EXIT_FRESH if same else EXIT_OLDER


def main(source: str = LIVE_URL) -> int:
    try:
        boot = load(source)
    except Exception as e:  # network, bad JSON, missing file
        print(f"error: could not read {source}: {e}")
        return EXIT_ERROR
    code, line = judge(boot, datetime.now(tz=timezone.utc))
    print(line)
    return code


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--not-older":
        sys.exit(check_not_older(*sys.argv[2:4]))
    if len(sys.argv) >= 3 and sys.argv[1] == "--same-page":
        sys.exit(check_same_page(*sys.argv[2:4]))
    sys.exit(main(*sys.argv[1:]))
