# Smart Money v2 — Market Pulse, Screener & DCA Chart Lab

**Live Site:** https://itsfrai.github.io/smart-money/

A colorblind-safe, 2-tab investment dashboard covering **1,525+ equities, 11 GICS sector ETFs, 4 major index ETFs, and 3 cryptos** (`BTC-USD`, `ETH-USD`, `SOL-USD`), auto-updated every weekday after US market close via GitHub Actions.

> **Research, not investment advice.** Scores and price zones (Deep discount to Far above usual) describe business quality and how far a stock has pulled back. A 2015–2026 backtest (next-day entry, 0.1% cost per side, one open trade per stock) found no zone, Conviction tier or A+ setup that beat random stocks bought on the same days by a reliable margin. Do not quote historical win rates or median returns as performance claims; the only performance record is the forward `data/signal_ledger.csv`, reported as excess return over SPY once enough independent entries have matured.

## Architecture Overview

- **Tab 1 — `Market Pulse` (`macro_pulse.py`):**
  - **Market Climate** (`Calm` / `Chop` / `Storm`) with regime duration and concise *Investors* vs. *Traders* guidance.
  - **Market Temperature** (`Bullish` / `Neutral` / `Bearish`) with `SPY`, `QQQ`, and `IWM` status vs. 20-week average.
  - **Monthly Bear Signal** (`CLEAR` / `WARNING` / `BEAR`) computed strictly on completed month-end bars (`1995–present` daily proxies `^GSPC`, `^NDX`, `^RUT`, `^DJI`) plus intra-month preview note.
  - **Sentiment Gauge** (0–100 with `1W` / `1M` / `1Y` history and component breakdown), **VIX** (level + 1Y percentile), **Market Breadth** (`% > 200d` & `% > 50d`), **11-Sector Leaders & Laggards** (`1M` / `YTD` toggle + price zone), **Index price vs usual** (`SPY`, `QQQ`, `IWM`, `DIA`), **Cross-Assets** (`10Y Yield`, `Short Yield`, `DXY`, `Gold`, `Oil`, `BTC`), and the **On sale today** card.
- **Tab 2 — `Stocks` (Unified Screener + Chart Lab):**
  - **`On sale` list (the landing page) & `Chart View`** sharing one filter bar (`On sale`, `Discount`, `★ Watchlist`, `All`, plus `More`: `Meets all checks`, `New Triggers`, `Selling Exhausted`; Sector & Sort). Sorted by discount depth, with warning chips per row. Crypto is hidden in the UI.
  - **Full-Universe Fundamental Scoring (`smart_money_sniper.py`):** Every equity receives a **Pure Fundamental Score (1–99)** across 4 pillars (**A. Growth Power 0–30**, **B. Valuation Discount 0–30**, **C. Moat, Cash Flow & Health 0–25**, **D. Forward Consensus & Revision Momentum 0–15**) plus Cyclical/Value Trap guards. Pullback/quality screening is surfaced as `qualified_setup` + `setup_note` rather than hiding scores.
  - **Smooth Technical & Selling Exhaustion Engine (`dca_engine.py`):** Continuous **Location (1–63)** + strictly causal 3-signal **Selling Exhaustion (0–36)** (`Vol-Absorb` using True Range with 3-week decay & floor-break invalidation, `RS-Sec`, `RS-SPY`), combined into **Geometric Conviction** (`Fund^0.55 × Tech^0.45`) with smooth quality-floor & falling-knife caps and a hard Trap cap (`≤ 42`).
  - **Synchronized Score Chart:** Plotted directly beneath the Weekly/Monthly DCA candlestick chart (`Vol Demand` & `Fib .786–.843` toggles) in two modes:
    - **`Synced (W/M)`** — shares exact horizontal axis and crosshair with the DCA candles using point-in-time historical fundamentals (`available_date <= bar_date`) and live fundamentals pinned on the final bar.
    - **`Daily (90D / 1Y)`** — true day-by-day causal score series (`252` trading days for equities, `365` calendar days for crypto) using a shared rolling 5d/7d partial-week helper so the latest daily bar matches the weekly snapshot identically.
- **Searchable `Wiki` Overlay:** Two-pane documentation (*30-Second Playbook*, *Conviction & Guardrail Caps*, *Fundamentals A–D*, *Discount Zones & Exhaustion*, *How I use it*, *Market Pulse & Bear Signal*, *Glossary A–Z*) with plain-English explanations first and exact formulas + dynamic live worked examples inside collapsible dropdowns.

## Core Pipeline & Validation Scripts

| Script | Purpose |
|---|---|
| `expand_universe.py` | Refreshes daily OHLCV prices (`1,525+` equities + optional `data/custom_tickers.txt`), `benchmarks.pkl`, `sector_etfs.pkl`, `bear_indices.pkl` (`1995–present`), and `macro_assets.pkl`. |
| `fetch_history_metrics.py` | Fetches 4Y valuation bands, ROIC, margin trends, EPS revisions, and forward consensus growth (`--backfill-missing` for throttled full-universe backfill). |
| `refresh_incremental.py` | Daily post-earnings (1–4d) and rolling trickle metadata refresh used in GitHub Actions. |
| `smart_money_sniper.py` | Computes Pure Fundamental Scores, Valuation tables, and Trap guards for all equities (Conviction is combined with the technical scores in `dca_engine.py`). |
| `dca_engine.py` | Computes Weekly/Monthly DCA zones, continuous Location + Selling Exhaustion, Geometric Conviction, Fib `.786–.843` zones, `score_series`, and `daily_score_series`. |
| `macro_pulse.py` | Builds the `Market Pulse` payload (Climate, Temperature, Monthly Bear Signal, Sentiment, VIX, Breadth, Sectors, Cross-Assets). |
| `build_static_site.py` | Exports `docs/index.html` (synced from `web_ui.html`), `docs/data/bootstrap.json` (`< 1.5 MB`), and per-ticker `docs/data/dca/<TICKER>.json` payloads. |
| `validate_conviction.py` | Walk-forward A/B validation (`2015–2026`), PIT Conviction monotonicity, 4-regime robustness (`2022` bear test), 1-week score stability, and an honest-edge summary (non-overlapping trades, excess over SPY and over random stocks on the same dates). Its raw-return tables are diagnostics, not performance claims. |
| `validate_bear_signal.py` | `1995–present` Monthly Bear Signal audit across `^GSPC`, `^NDX`, `^RUT`, and `^DJI` (2000, 2008, 2020, 2022 vs. corrections). |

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

The tests use seeded synthetic data (`tests/synthetic.py`), so they need no network and no `data/*.pkl` price files. They run on every pull request (`.github/workflows/tests.yml`). The JS parity tests need Node.js and are skipped without it.

- Tests marked `xfail(strict=True)` pin known bugs. When a fix lands, that test starts passing and pytest reports it, so remove the marker in the same pull request.
- `tests/golden/directory.json` is a snapshot of zones and scores. After an intended scoring change, regenerate it with `UPDATE_GOLDEN=1 pytest tests/test_directory_golden.py` and explain the diff in the pull request.
- The CI data-quality gate now lives in `quality_gate.py` with the same thresholds as before.
