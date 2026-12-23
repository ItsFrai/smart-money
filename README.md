# SmartMoney: a calm price check for stocks

**Live site:** https://itsfrai.github.io/smart-money/

A dark dashboard that shows how far each of about 1,500 stocks and ETFs sits below its usual price for the past year, with plain-words warnings. It rebuilds every weekday after the US market closes (GitHub Actions) and is served as a static site from `docs/`.

> **Research, not investment advice.** Scores and price zones describe how far a price has pulled back and how healthy the business looks. A 2015-2026 backtest found no zone, Conviction tier or A+ setup that beat random stocks bought on the same days by a reliable margin. Do not quote historical win rates or returns as performance claims.

## What the site has

- **The list (the landing page, `web_ui.html`).** A small market panel (market mood, fear and swings, indexes vs usual), then every company grouped by price zone (Deep discount to Far above usual), biggest fall from the 1-year high first. It opens on large companies (over $10 billion). Lists: Large companies, All, Deep discount, New signals (the Buy gap crossed 75 in the past 4 weeks), My watchlist. Dropdowns: price zone, sector, company size. Each row has a mini chart of the past year and short warning chips (losing money, burning cash, shares diluting and so on). Crypto is hidden.
- **Stock page (`#t=TICKER`).** One price chart coloured by zone with RSI under it, the price zone, "What could be wrong", the price facts, "How the business has done" and a valuation table. Share copies a link (`s/TICKER/`, written by `share_pages.py`) whose preview shows the company's name.
- **Watchlist** lives in the browser (localStorage); zone-change alerts are in-page only.

## How it is built

| Part | What it does |
|---|---|
| `web_ui.html` | The whole front end (one file). The nightly build copies it to `docs/index.html`. |
| `build_static_site.py` | Writes `docs/data/bootstrap.json` (kept under 1.5 MB) and one `docs/data/dca/<TICKER>.json` per ticker. |
| `smart_money_sniper.py` | Fundamental score (Growth, Value, Business health, Analyst outlook), trap guards and the qualified-setup check. |
| `dca_engine.py` | Price zones, timing, chart series, Conviction and the A+ rule. |
| `macro_pulse.py` | Market panel data and the monthly bear signal. |
| `signal_ledger.py`, `ledger_verify.py` | The append-only A+ signal record (page hidden for now). |
| `share_pages.py` | One tiny page per stock so shared links show the company's name. |
| `quality_gate.py`, `site_freshness.py`, `market_calendar.py`, `price_repair.py` | Nightly data checks, freshness and the blank-close repair. |
| `expand_universe.py`, `fetch_history_metrics.py`, `fetch_valuations.py`, `fetch_fundamentals.py`, `refresh_incremental.py` | Price and company data refresh. |
| `validate_conviction.py`, `validate_bear_signal.py`, `sniper_backtest.py`, `backtest_engine.py` | Backtests and the second copy of the history score (see `CLAUDE.md`). |

`CLAUDE.md` lists the scoring rules and the gotchas that matter before changing anything.

## Running Locally (Live Refresh Mode)

```bash
pip install --require-hashes -r requirements.lock   # exact, hash-checked versions (same as CI)
python web_app.py
```

Opens locally at `http://127.0.0.1:8765` with live Yahoo Finance refresh and on-demand custom ticker lookups. Add custom symbols via `data/custom_tickers.txt` (one ticker per line, optional `,Name,Sector`; letters, digits and `-` only).

`requirements.txt` lists the direct dependencies; `requirements.lock` pins every package with hashes. After changing `requirements.txt`, regenerate the lock with the command at the top of `requirements.lock`.

### Security notes

- The local server only answers requests addressed to `127.0.0.1`/`localhost`, and only accepts same-origin JSON `POST`s, so other websites can't send it commands. With `HOST=0.0.0.0` it runs read-only (watchlists stay in each browser; refreshes have a cooldown).
- The tracked metadata tables (`data/fundamentals.parquet`, `valuations_full.parquet`, `history_metrics.parquet`) are Parquet, not pickle, because loading a pickle can run code. Read and write them through `data_store.py`.

## Tests

```bash
pip install --require-hashes -r requirements.lock
pip install -r requirements-dev.txt
pytest
```

The tests use seeded synthetic data (`tests/synthetic.py`), so they need no network and no `data/*.pkl` price files. They run on every pull request (`.github/workflows/tests.yml`). The JS parity tests need Node.js, and `test_browser_smoke.py` needs Chrome or Chromium; each is skipped without it.

- Tests marked `xfail(strict=True)` pin known bugs. When a fix lands, that test starts passing and pytest reports it, so remove the marker in the same pull request.
- `tests/golden/directory.json` is a snapshot of zones and scores. After an intended scoring change, regenerate it with `UPDATE_GOLDEN=1 pytest tests/test_directory_golden.py` and explain the diff in the pull request.
- The CI data-quality gate now lives in `quality_gate.py` with the same thresholds as before.
