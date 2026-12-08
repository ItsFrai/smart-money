# Smart Money — Screener & DCA Optimizer

**Live Site:** https://itsfrai.github.io/smart-money/

A 2-tab colorblind-safe investment dashboard covering **1,525 equities, 11 GICS sector ETFs, and 3 cryptos** (BTC, ETH, SOL), auto-updated every weekday after US market close via GitHub Actions:

- **Tab 1 — Screener:** 0–100 Fundamental Setup Score (Growth Power, Valuation vs Peers & 4Y History, Cash Flow & Health, Support Timing, Cyclical/Value Trap Guards), Unified Conviction Score, collapsible 11-Sector Rotation Radar, and Selection Funnel (`1,521 → 196 clean compounders`).
- **Tab 2 — DCA Optimizer:** Weekly & Monthly OHLC zone candlesticks (`4X DCA` → `Strong Trim`), Volume Demand shelf, `Fib .786–.843` retracement toggle, Weekly/Daily RSI Divergence, 5-Year Zone-Weighted DCA vs Blind 1X Track Record, and per-stock "Why is it moving?" catalysts & earnings dates.

## Running Locally (Live Refresh Mode)

```bash
pip install -r requirements.txt
python web_app.py
```

Opens locally at `http://127.0.0.1:8765` with live Yahoo Finance refresh and on-demand custom ticker lookups.
