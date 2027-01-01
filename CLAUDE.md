# SmartMoney: notes for Claude

Personal investing dashboard, free for everyone and run at no cost (Fraidoon, 23 Dec: no charging, no paid subscriptions of our own). Do not propose paid data, hosts or tools. Scores are research, not advice.

## Rules
- Never push to `main` or merge without the owner's OK: `main` deploys the live site.
- One branch and one pull request per change.
- Any change to scoring logic needs a test.
- Robinhood access is read-only. Never place, change or cancel trades.

## Running things
- Tests: `python -m pytest tests` (or `python -m unittest discover tests` for the stdlib-only scoring tests).
  Tests use synthetic data and never read `data/`. Install `requirements.txt` first: the fundamentals
  files are Parquet now, so pandas needs `pyarrow`.
- `tests/golden/directory.json` pins Universe scores. After an intended scoring change, regenerate it
  with `UPDATE_GOLDEN=1 python -m pytest tests/test_directory_golden.py` and explain the diff in the PR.
- The pipeline rewrites tracked data files (`data/*.pkl`, `results/screener_data.json`, `docs/index.html`).
  Don't commit those from a feature branch. Never edit the A+ record files (`data/signal_ledger.csv`, `signal_outcomes.csv`, `signal_days.csv`) by hand.
- `bootstrap.json` (the browser copy) has a 1.5 MB ceiling and was trimmed to about 1.14 MB on 17 Dec: `LEAN_STOCK_KEYS` / `DIR_OMIT_KEYS` in `build_static_site.py` ship only fields `web_ui.html` reads or the quality gate checks. A new field the page reads must be added there; later size notes in this file are older than this one.

## Scoring gotchas
- **Two copies of the history (PIT) Fundamental score.** `dca_engine.compute_pit_fund_for_dates`
  (charts) and `validate_conviction._build_pit_fund_scores` (backtests) must give identical numbers.
  Both use the shared `pit_trap_flags` and `pit_quality_cap` helpers; change those, not one copy.
- **History score is not the live score.** Live uses analyst estimates, leverage and revisions that
  history doesn't have, so the history line on the chart only approximates the live number
  (correlation about 0.5 on the full universe). Don't promise users they match.
- **One A+ rule.** A+ = qualified setup, no trap, Conviction >= 70, Exhaustion >= 10. It is used by the
  A+ filter, the tier badge (`isFullAplus` in `web_ui.html`), the "New A+" trigger and the signal
  ledger. A 70+ score that misses the rest shows as "A". Copies: `dca_engine.is_full_aplus` (Python,
  also used by the trigger and the per-bar `aplus` flag the chart dots read) and `isFullAplus` (JS).
  `tests/test_one_aplus_rule.py` pins the numbers. Change the rule in both, never in just one.
- **Chart A+ dots use a history version of "qualified".** `pit_qualified_daily` rebuilds price > $5,
  liquidity, 15% pullback and profit/growth from history, but skips the live forward P/E cap (no
  historical estimates), so a past dot can be a setup the live screener would reject. The tooltip
  says so. Real data: history Conviction rarely reaches 70 (2 dots in 152k bars), so dots are rare.
- **"New A+" counts qualification.** A stock already 70+ that becomes qualified today gets the badge:
  `detect_new_trigger_5d(qual_hist=...)`. The history flag is only used when it also says qualified
  today, so history-vs-live differences can't fake a badge.
- **`build_dca_chart_payload` needs `val_df`.** Without it every stock is treated as an ETF
  (tech-only scores, no A+). Pass it in any script that measures real charts.
- **RSI with no down moves is 100, not 50.** Use `dca_engine.rsi_from_wilder_avgs` for any new
  pandas RSI. Warm-up bars stay at a neutral 50.
- **Daily RSI in the Universe list must match the chart.** Use `daily_rsi_matrix`, which drops
  missing days before differencing, like the chart path does.
- **Bull Div needs confirmed lows.** The latest bar is never a pivot.
- **Don't key caches on `id()` alone.** Python reuses ids of freed objects; use `_identity_cache_get/put`
  (weak-reference checked) in `dca_engine.py`.
- **Fib pocket and volume shelf are kept in the data, not shown** (`detect_fib_smart_money_zone`,
  `detect_smart_money_zone`; the page copies went 23 Dec with the Chart options menu).
- **"Shrinking forward EPS" trap.** Trailing EPS is GAAP and forward EPS is adjusted, so a big gap
  alone is common for growers (AMZN, GOOGL). The trap only fires when estimates are being cut,
  FY+1 revenue is shrinking, or sales growth is under 3% (`is_shrinking_eps_trap`).
- **pandas column names.** Don't name DataFrame columns `lt`, `gt`, `pt` etc. and read them as
  attributes: `df.lt` is the "less than" method, not your column. Use `df["lt"]`.

- **Added stocks never move the original group** (`data_store.extra_tickers`, `Source` == "Extra" in `universe_meta.csv`).
  Any new median, percentile, cut, breadth count or forward record must leave them out. Directory rows carry
  `extra: 1` (the page's Low quality cut and industry median skip them). Test: `tests/test_yardstick.py`.
- **Under a year of prices = no zone.** `MIN_ZONE_HISTORY_BARS` marks rows and stock files `young`; the zone is still
  computed (scores don't move), and the page swaps it for `NEW` ("Too new to judge", `markYoung`). The Deep discount log
  skips them. Test: `tests/test_too_new.py`.

- **Extra stocks come from a saved file**, `data/extra_tickers.csv`, rebuilt about monthly by `make_extra_tickers.py`
  (run it after the market closes). $1B+, $5+, $5M+ traded a day, listed exchanges; funds, preferred shares, shells and
  second share classes are dropped. Empty the file to switch them off. Nightly refresh is 240 stocks; a first fill is one
  manual run with `trickle` = 2500 and `full` on. Test: `tests/test_extra_tickers.py`.
  Their valuation row is dated the day they join, so `refresh_incremental` counts a ticker with no `history_metrics`
  row as never fetched (selection only). A ticker Yahoo never answers for stays at the front every night.
  The first list (30 Dec) is missing BN, SLF, PRMB, VIST, TX, NUVB, LIME, TSAT and FLNC (Fraidoon: leave them out for
  now). After the next rebuild, check they came through: BN and SLF were likely refused lookups (now retried); the cause
  for the rest is not known.

## A+ Signal Record (ledger v2)
- **Three files, written only by the nightly job.** `signal_ledger.csv` = facts (hash-chained, entry fields
  filled once), `signal_outcomes.csv` = results (each horizon cell filled once, then frozen; only `status`
  moves), `signal_days.csv` = one row per checked day, zero-pick days included. Rules and code: `signal_ledger.py`.
- **`ledger_verify.py` is stdlib only on purpose** so CI can run it with no `pip install`. It fails the build
  (`update_site.yml`) and the daily `verify_ledger.yml` (walks all git history) on any removed/changed row or
  cell, refilled result, removed column, back-dated row or broken hash chain. If you add a column, change
  `ledger_verify.py` deliberately: a changed header is treated as tampering.
- **Deep discount record (`deep_log.py`, 28 Dec).** `data/deep_days.csv` = every plain stock in Deep discount each
  checked day with its close, plus the S&P 500's % off its high; `deep_entries.csv` = one row per move into Deep (13+
  weeks out = a new one; `kind` `start` = already there when the log began), next open filled once. It reads the built
  `bootstrap.json`, so it runs after the quality gate. Same append-only checks as A+. Not shown on the site.
  `check-fresh` won't skip a night that isn't in this log. Test: `tests/test_deep_log.py`.
  `DEEP_RULE_VERSION` is `deep-v2`: stocks under a year of prices are no longer counted (the page shows them no zone).
  Nights logged as `deep-v1` (from 30 Dec) included them; both versions live in the same files, so compare with that in mind.
- **Entry = next trading day's open**, never the signal-day close. Returns use the same adjusted series at
  calculation time, minus `COST_PP` (0.2) for the pick only. Horizons are 30/90/180/365 calendar days from entry.
- **Universe benchmark** = equal-weighted average of the tickers listed in `signal_days.csv` for that signal
  date, same next-open entry. Stopped tickers keep their last price. The 10 signals migrated from the first
  format (11 Dec 2026) have no stored universe, so their universe cells are `n/a`.
- **Bump `RULE_VERSION`** (in `ledger_verify.py`) whenever the A+ rule or scoring changes. Old rows are never re-scored. `MIGRATED_RULE_VERSION` stays `aplus-v1` for good: the
  first-format rows' hashes contain it (only `--history` on a full clone catches a mistake here, so run it after a bump).
- **`n/a` in a result cell** means settled but not computable (price history gone, no usable open, universe not
  recorded). It is never refilled and is ignored by the stats.
- **Missed days** (no `signal_days` row for a trading day) are listed, never back-filled.
- Tests for this use synthetic data only: `test_signal_ledger.py`, `test_ledger_append_only.py`,
  `test_ledger_summary.py`, `test_ledger_nightly.py`.
- **The A+ Record tab** (`recordTabHtml` in `web_ui.html`, reads `BOOT.ledger` from `summarize_ledger`).
  Results stay hidden behind the same 30-signal / 10-date bar per horizon, and again per zone group
  (`by_zone`: 4X / 3X / 2X or lower, from the zone stored at signal time). The by-date rows (`by_date`) are
  blanked server-side until the horizon is reportable. The page shows excess vs SPY and vs the same-day
  universe, never raw win rates or an "average return" headline. Any new number on it needs that gate.
- **Rings on the chart** mark logged signals (`ringBarIndexes`): a signal sits on the first W-FRI or month-end
  bar dated on or after `signal_date`. They draw with the "A+ Dots" toggle. `summarize_ledger` now sends every
  signal in `signals` (the old `recent` list is gone), so the payload grows by one row per signal.
- Tests for the tab run its pure HTML builders in Node on fixture data (`tests/test_record_tab.py`, skipped
  without Node); no browser test is in CI, so open `#record` by hand after changing the layout.
- **"Still A+ a week later" flag.** `signal_days.csv` now has an `aplus` column (every ticker that met the A+ rule that
  day, cooldown-blocked ones included; `none` = nobody, blank = recorded before the column existed). The outcomes file has
  `aplus5`, written once by `fill_week_flags` from the day row 5 trading days after the signal (`yes` / `no` / `n/a`). The
  fact row is never touched. Both columns sit at the END of their files and are listed in `ledger_verify.ADDED_LATER`, so a
  file committed without them accepts them once; any other added or moved column is still tampering. `compute_day_hash`
  only adds `aplus` when it is non-empty, so older day rows hash exactly as before. The page compares day one, still-A+ and
  dropped-out groups from the day-one entry, which is a rough comparison (the confirmed group includes the week it had to
  survive); a real wait-a-week rule would need its own later entry price.
- **A+ Record tab is hidden (`SHOW_RECORD = false` in `web_ui.html`).** Button, `#record` route, key `3`, the Top-10 status pill, wiki card and chart rings are off; the builders, `BOOT.ledger`, the nightly log and the CI record checks are untouched. Flip to `true` to bring the page back. Don't link to the Record from new copy while it is off.
- **Stock page "At a glance" card.** Built by `glanceWarnings`/`glanceHtml` in `web_ui.html` from raw facts in `meta` (traps, `dilution_warning`/`share_cagr_3y`, `financials_4y` losses and margin, `eps_rev_*_30d`, `earnings.soon`). Never use `quality_grade` or the Quality score to say a stock is fine: RSI-like names grade "Strong" while losing money and diluting. Swing Levels, R:R and the Position-Size Calculator were removed from the page; `meta.swing_levels` is still produced by the pipeline but nothing reads it. Tests: `tests/test_glance.py` (Node).
- **The list is sorted by discount, never by Conviction.** `discountCmp` in `web_ui.html`: zone depth, then % below the 1-year high (deepest first), then ticker (18 Dec, Fraidoon OK, reversing the 14 Dec order: the own-4Y earnings number was the weakest buy input). `vs_self_val` never orders the list (the sort dropdown was removed 22 Dec). Backtest: 4X + Conviction 60+ did worse than 4X alone, so don't rank the shortlist by Conviction. Row warnings come from `rowWarnChips` (same rules as the At a glance card). New data fields: `vs_self_val` on directory rows (`build_universe_directory`); warning facts on every row (see the 22 Dec note below). `bootstrap.json` was ~1.34 MB with a 1.5 MB ceiling: check the size after adding row fields. Crypto is filtered out of `UNIVERSE` in the UI only; the pipeline still builds it. Tests: `tests/test_on_sale.py` (Node), `tests/test_payload_contract.py`.
- **Weekly bars are labelled with their Friday.** On a Monday the current week's label is a future date. In `macro_pulse._eval_index_weekly_status` the last weekly bar is relabelled to the latest real trading day (`_clamp_last_bar_label`), so "Since ..." on the Index card and the weekly temperature never shows a date that hasn't happened. Any new "since" text built from a weekly index must do the same. Test: `tests/test_index_since_date.py`.
- **Zone display names live only in `ZONE_LABEL` / `ZONE_SHORT` (`web_ui.html`).** Internal keys (`'4X DCA'` ... `'Strong Trim'`) are never renamed: the hash-chained ledger, `ledger_verify.py`, the golden file and Python logic use them. Show names with `zoneLabel(z)` / `zoneShort(z)`. Names: Deep discount, Discount, Mild discount, Fair price, Above usual, Far above usual. `tests/test_zone_labels.py` fails if an old name shows in visible text. The hidden Record tab's `by_zone` groups still use the old 4X/3X names.
- **The "Meets all checks" badge is hidden (15 Dec, Fraidoon).** No stock-page chip, no list filter pill, no "Newly meets all checks" trigger badge, no How entry. The A+ rule (`isFullAplus`, `is_full_aplus`), the ledger, the `New A+` trigger data and the chart dots are untouched; the New triggers filter skips `New A+`. No A/A-/B tier sizing words. No 4X/zone return numbers anywhere in UI copy or README until a delisted-stock rerun; any future help text must stay number-free. (Changed 26 Dec for one place only: see "Great entry point" below.)
- **Watchlist zone alerts are in-page only** (`checkWatchlistAlerts`, `watchlistZoneChanges` in `web_ui.html`). Last-seen zones per watchlist ticker sit in localStorage `sm_wl_zones`; on load a ticker that moved into Discount or Deep discount (or deeper inside them) gets a dismissible banner and a dot on the Watchlist chip, then the new zones are saved so it shows once. First visit, newly added tickers, removed tickers and upward moves give nothing. No email or push. Tests: `tests/test_watchlist_alerts.py` (Node).
- **Peer numbers are hidden on the stock page, not removed from the score.** The price card and valuation table show no "similar companies" numbers (valuation table = `valTableHtml`: rows with a 4-year usual plus Forward P/E). Quality's Value part still uses the peer P/E, and `vs_peers_pe` / band `peer` stay in the payload on purpose. The bands themselves ship only in the stock file (`meta.val_bands`), not in `bootstrap.json`.
- **Fresh share counts (`sh_*`) are display and warning only.** `fetch_history_metrics.share_change_metrics` reads the last 5 quarterly balance sheets ("Ordinary Shares Number"; Yahoo no longer gives "Diluted Average Shares") and gives `sh_qoq`, `sh_yoy`, `sh_fytd` (+`sh_fytd_q`), `sh_last_fy` (+label) and `sh_asof`. They are NOT in `REQUIRED_COLS` on purpose (that would force a full refetch and treat old rows as broken); they fill on the next nightly refresh. `compute_dilution_warning(share_cagr, is_pct, sh_yoy)` fires on the 3-year rate OR the 12-month change above 3%. Quality and `share_nudge` still use only `share_cagr_3y`, so the golden file does not move. Lean stock items carry `sh_yoy` only when above 3 (bytes).

- **Nothing above the phone list may grow after it first paints (28 Dec).** Under 1000px the CSS holds room for `#marketToggle` and `#zoneBar`
  before the data lands and hides the "Loading" text in `main`. If you change their height, change the reserved sizes too.
- **The page today (23 Dec, Fraidoon chose the dark "split screen" look: "Love the dark one").** One `web_ui.html`, dark only. From 1000px (`WIDE`): the list
  stays on the left (`.side`), and `#main` on the right shows the market until a company is opened, then that company. Below 1000px it is one column, the list
  or one company, with three fixed tabs at the bottom (`.tabs`, `data-nav`: Companies, Watchlist, Search). The tabs were approved with this look; they replace the 17 Dec "no tabs" rule.
  Still gone, don't bring back without a new decision: Market tab, How page, Advanced section, light theme, Copy tickers, Exhaustion/Quality/Timing numbers, Vs SPY tile, trigger badges, sort dropdown. `tests/test_cuts.py`,
  `test_landing.py`, `test_feedback_fixes.py` fail if the words return. No "sale" word in visible text; zone words only via `zoneLabel`. `#stocks`, `#pulse` and `#how` open the list, `#t=TICKER` a company.
- **Design tokens.** Colour means price, red means a warning, the rest is ink on near-black. Every colour is a token in `:root` (never a hex or rgba in markup or JS). Zones: `--z-*` fill, `--on-*` text on the fill,
  `--zt-*` text on the page, `--zl-*` chart lines. Green, teal, light blue, grey, yellow, orange: Fraidoon asked for zones that are easy to tell apart, so keep the hues different, not shades of one colour, and neighbours apart for color-blind readers too (CIEDE2000 over 10 in all three simulated types; lowest now 12.2). RSI marks are pink
  (`--rsi-low`) so they can't be read as a zone. Font Hanken Grotesk (also in `openShare` and the two legal pages), body 16px, nothing under 13px. One stylesheet with no override blocks: edit the rule itself. `tests/test_design_tokens.py` checks 4.5:1 for every text pair.
- **Page structure.** `.side` = search, filter pills, the zone bar (`#zoneBar`, `zoneBarHtml`: counts per zone of the current list, a tap narrows it, a second tap clears), sector and size, then `#stocksTableView` (rows are plain links: `saleRowHtml`, 20 a page) and a fixed
  "Research, not advice" line. `#main` = `#marketStrip` or `#stocksChartView` (name, price, zone sentence, price scale, chart with its controls underneath, warnings, price and valuation, business, others in the industry). `setStocksMode` sets `data-mode` on `#shellRoot` and the CSS does the rest.
  `followRow` keeps the open company's row lit and in view; the list and the page scroll apart. A row shows a warning count only (names on hover and for screen readers); the words are on the company page. Watch is only on the company page. The warnings card sits under the chart, so the verdict line carries the count (`#btnWarns`): keep it, or a visitor sees a discount and no warning on the first screen.
  Open notices push `.side` down; `setNoticeHeight` takes that off its height so "Research, not advice" stays on screen. In the first-visit notice only `.intro-line` may be cut. Business charts pick their columns by container width (`@container`), because the list takes part of the screen. **The page shows where a stock stands, it never says "buy"** (23 Dec, Fraidoon: the indicators aren't "to tell you to buy or not buy but to just show u relative to everything else"). So there are no dots, rings, Score gap, New signals list or Chart options menu, and the word "signal" is not in visible text. Why the dot went: `rule-compare-23dec.md` in project memory (no reliable gain over any Deep discount week, 2009 to 2025). The chart is one weekly line coloured by zone, or candles (the Line / Candles buttons, 24 Dec; still no chart menu), 1Y/3Y/5Y/10Y, log on for 5Y and 10Y, with weekly RSI under it (`rsiOnBars`, from the full weekly closes, `weekly_candles` in `loadTicker`, so the range never changes it; `weeklyRsi` is unrounded: never use the candles' `rsi`, rounded to 0.1, so 29.97 reads 30.0). A pink dot ("Heavy selling (RSI under 30)") marks the first week under 30 after 4 quiet weeks. A week that isn't over shows no reading. One readout line (`#candleReadout`) shows the last finished week, or the hovered bar. **Kept in the data, not shown,** so the dots can return if new signals prove them: `gap_x`, `gap_bar`, `conv_hist`, fib and volume fields, and the Python rules `dca_engine.buy_gap_series` / `buy_gap_signals` / `weeks_since_gap_cross` (`tests/test_cross_filter.py`, `test_friday_gap.py`). Tests: `tests/test_score_card.py` (Node), `tests/test_where_it_stands.py`. Quality shows only as the "Low quality score" chip (bottom fifth of stocks, `lowQualityCut`); no Quality or Timing number is printed. Chart: price and RSI in separate bands (`chartBands`). The hover readout (`#candleReadout`) has a fixed height: never let hover text change the layout (`tests/test_chart_layout.py`).
- **Market page.** `marketStripHtml(pulse, pick, news, total)`: one index at a time (`marketPick`) with its past-year line from the fund's own file, then mood, fear score, VIX and breadth as plain numbers, then "Largest companies at a discount": the four biggest by market value in Discount or Deep discount (`bigNames`), because the four deepest are already the first rows of the list beside it. Below 1000px
  `placeMarket` moves the same block under `#marketToggle`, folded. The mood word comes from `macro_pulse._eval_temperature` (S&P 500 and Nasdaq-100 vs 20-week averages plus 200-day breadth). The fear label comes from the data; only the VIX word (`vixWord`: 15/20/25/30) is made in the page.
- **Text rules.** One sentence under any heading; longer text goes behind a `title`. Plain words: Growth / Value / Business health / Analyst outlook, "Price levels". Explaining zone names is a tooltip job now, not a page.
- **Warning chips (display only).** `rowWarnChips` (list) and `glanceWarnings` (stock page) follow the same rules: Burning cash (`fcf_neg_last` / `fcfNegLast`, kept equal by `tests/test_adds_ui.py`), Low quality score, Not cheap on earnings, dilution, losses. Stock verdict has the "Strong setup" tag (`dca_engine.strong_setup_flag`), a volatility word (`vol_lbl`) and a trim note only for Far above usual. `build_static_site` writes `bootstrap.json` AFTER the DCA loop because Strong setup needs the weekly series. The glance card's fund text follows the sector (Crypto "About this coin", Sector ETF, Index ETF).
- **Size ceiling.** `bootstrap.json` has a 1.5 MB ceiling: check its size after adding any row field.
- **Deploys after a merge come in two kinds (`update_site.yml`, 16 Dec).** A push to `main` that only changes `web_ui.html`, `legal/`, `tests/`, `audits/` or the docs files is a *page-only* deploy (~1-2 min): it copies the new page onto the site data (`docs/data`) that the last good full build saved in the Actions cache (`site-data-*`, saved after the quality gate) and publishes. It commits nothing and never touches the A+ record files. Any other changed file (any Python, the workflow, `data/`, requirements), a missing cache entry, or a manual/nightly run does the full ~18-minute build. So a merge that changes Python still takes the long path, and the data the page reads can only be as fresh as the last nightly. If you add a new file type that feeds the site data, it must NOT be in the allowed list in the "Decide" step. Caches expire after 7 days unused; the nightly refreshes them.
- **Push deploys must never publish older prices than the live site (16 Dec).** PR 47 let merge builds pass the quality gate with prices one session old. It backfired: the nightly had published 15 Dec, Yahoo still had no final 15 Dec bar after hours, so the merge build re-pulled prices, got 14 Dec, passed, and overwrote the fresher live data (NVDA $119.22 -> $123.62, red "Data is late" banner). Reverted: the gate is strict (0) on every run. A merge build that fails the gate leaves the live site as it was; page-only deploys (cache from the last good build) are the normal path. Don't loosen the gate for push builds.

- **Blank latest close from Yahoo (16 Dec).** On 15 Dec `yf.download` gave every ticker a 15 Dec row with an empty Close, so the stale-data gate failed every build. `price_repair.py` (called from `expand_universe._yf_download_with_retry`, daily downloads only, crypto skipped) fills ONLY that blank close from the chart endpoint's `meta.regularMarketPrice`, and only when `regularMarketTime` is on the session date at or after 16:00 New York. Real closes and older rows are never touched; a ticker that fails the check stays blank. So does a ticker with no closes at all (30 Dec: the lone filled day hid a failed SPY download from the retry, and the run crashed). The gate itself stays strict (0 stale sessions): never loosen it for this. Test: `tests/test_price_repair.py`.
- **`${{ cond && 0 || 1 }}` is always 1 in Actions** (0 is false, so it falls through). That is why `update_site.yml`'s old `fetch-depth` never gave a push the full history and page-only deploys never ran. Checkout is now depth 1 and the Decide step fetches the push's `before` commit itself (with the job token, since `persist-credentials` is false). If that fetch fails the run falls back to the full build. Don't use `&& 0 ||` for numbers in workflows.
- **Pipeline reliability (16 Dec, `update_site.yml`).** (1) `quality_gate.py` exits **3** when the ONLY problem is stale prices (`is_stale_only`: every reason starts with `STALE_PREFIX`); the `gate` step turns that into a green run with `waiting=true`, and every step after it, `commit-data` and `deploy` are skipped, so the live site is untouched. Any other failure is still exit 1 (red, issue). The gate stays strict (0): "waiting" is not "accepting old data". Keep new gate messages out of the `data is stale:` / `data is unfinished:` prefixes (`WAIT_PREFIXES`) unless they really are only timing. **Unfinished day (16 Dec):** a build run while the market is open got an intraday bar dated today and published it (live site showed 16 Dec prices at 3:50 PM ET). The gate now also fails with `data is unfinished:` when `as_of` is later than the last completed session (`market_calendar.last_completed_session`, ready from 16:30 ET); that is a "waiting" exit 3 too, so the live site keeps its last good data and the nightly retries after the close. Equity `as_of` only: crypto is stored apart, so weekends are not affected. (2) `check-fresh` job: scheduled runs and dispatches with `only_if_stale=true` (what the outside Cloudflare Worker `ops/cron-worker.js` sends) skip the build when `site_freshness.py` says the live `bootstrap.json` is already the last completed session; pushes and plain manual runs always build. (3) After a good full build `publish-site-data` saves `docs/data` as `site-data.zip` on Release `site-data-latest`; page-only deploys fall back to it when the cache is gone, and `site_freshness.py --not-older` stops any saved data older than live from being published. (4) `site_watch.yml` (daily) opens one `site-stale` issue when live prices lag. `site_freshness.py` is stdlib only, no installs. Owner steps for the Worker are in `DEPLOY_GITHUB_PAGES.md`. Tests: `tests/test_pipeline_reliability.py`. Untested on live GitHub until the first runs: check the Actions log after merge.
- **The zone and `vs_self_val` measure different things and may disagree (16 Dec, B1).** The zone is the price against the past year (50-week average, 1Y high, own swings, RSI). `vs_self_val` is an earnings-based number (P/E, price-to-free-cash-flow, price-to-sales vs the stock's own 4 years). On 16 Dec 38 of 143 Deep discount stocks were above their 4-year usual on earnings (ICHR +1495%). Never print one as the other: the price card says "From its 1-year high"; the 4-year number appears twice under the same name, "Priced on earnings": the first row of the valuation table and a list column (`vsOwnPlain`, over 200% above is capped at "200%+"). "Usual price" on the How page means the past year, never "four years". Discount/Deep with `vs_self_val` >= +10 gets the chip "Not cheap on earnings" (`cheapNotEarnings`). The chart hover "from high" uses the highest close of the past 52 weeks of loaded candles (`closeDdAt`; the latest bar uses the card's `off_52wh`), not the intraday `dd`. Tests: `tests/test_usual_meaning.py`.
- **Trap reasons are shown as plain sentences (16 Dec, B2).** `val_reason` / `cyc_reason` / `trap_warn` are raw model text ("Negative FCF (-0.6% vs ... med 3.4%)"). Never print them: `trapWarns` in `web_ui.html` maps each reason by prefix (`TRAP_PLAIN`) to its own warning, drops the cash reason (the Burning cash rule decides), and falls back to "Weak-business flag" for unknown text. A new reason in `smart_money_sniper.py` needs a `TRAP_PLAIN` row; `tests/test_glance.py` fails if one is missing. The Python strings stay as they are. Quality shows only as a chip, never a number.
- **Email sign-up and Follow on X (17 Dec).** One `.reach` block (footer) in `web_ui.html`, driven by `const REACH = { bdUser, xHandle }` in the last script. Empty value = that part stays hidden. Both are set to FryTradesX (X handle and Buttondown username). The form posts to Buttondown's embed endpoint (`buttondown.com/api/emails/embed-subscribe/<bdUser>`, opens in a new tab, no JS, nothing stored in the page); the X link is a plain link, no widget. `legal/legal.html` names Buttondown; if the provider changes, change both. Link previews: og/twitter tags in `<head>`; the 1200x630 card is `legal/share.png`, copied to the site root by both deploy modes. Crawlers ignore the `#t=` part, so every link shares the same card. Test: `tests/test_reach.py`.
- **Tests slice `web_ui.html` by marker text** (for example `/* ==================== TAB 2: STOCKS FILTERING` and `// Up to two plain-words warnings`). If you move or delete a marker, update the tests that cut on it; run the whole suite after any `web_ui.html` clean-up and compare screenshots before and after (CSS removal is only safe if they match).

- **18 Dec page fixes (Fraidoon, review doc fixes 1-3 + UI asks).** (1) Stale banner: `staleBannerInfo` gives `note` (grey, `.stale-banner.is-note`) when exactly one session is missing and it is the same evening or before 10:00 AM New York next day (GitHub starts the nightly hours late), `late` (red) after that or at 2+ sessions behind. Both are ONE line (`white-space: nowrap`), details in the `title`. Test: `tests/test_review_fixes_18dec.py` (fixed clocks). `site_freshness.py` was NOT changed (review: low priority; it would force a full build). The Cloudflare Worker is still the owner's step. (2) Valuation table: the "Now" cell for the P/E is the band's own value, never `trail_pe`, so it matches its 4-year usual. (3) Disclaimer banner is one line on desktop; under 800px only "Research, not advice." + the two buttons show.
- **No "Below usual" filter (18 Dec, Fraidoon).** `activeFilter` is `ALL` or `WL` (`LARGE` and `DEEP` went 23 Dec); the old `SETUPS` branch and the hidden-trap note are gone. `qualified_setup` still feeds `onSaleRows` and the data.
- **List and stock page must agree on warnings (22 Dec).** The page reads the weekly payload's `meta`; list rows never
  had most of it, so 232 "No warning signs found" stocks warned on their page. `build_static_site.row_warning_fields`
  now copies the facts from that same `meta` onto directory and screener rows (losses, cash burn, thin margin, net
  estimate cuts, dilution, trap reasons, and `trap_warn` for stocks outside the screener, which have no trap flags).
  A new warning needs its field there and in `warnFacts`, one line in `rowWarnChips` (the only copy of the rules, 23 Dec)
  and a case in `tests/test_list_truth.py`, which compares the list and the page word for word. `meta["is_fin"]` is set from the sector in the build (rows outside the screener lack it);
  financials get no free cash flow chart and no cash or thin-margin warning.
- **Trap chips name the problem.** `TRAP_PLAIN` rows are `[prefix, warning, rest of the phrase]`. "Weak-business flag" is
  only the fallback for unknown text.
- **Below 1000px** the market block is folded behind `#marketToggle` (`marketSummaryHtml`).
- **Final design pass (23 Dec).** The chart draws the 1-year high as a short dotted line over the past 52 weeks (`.year-high`, the same `yearRange` as the 1-year
  range bar, only when the price is 10%+ below it). Green means price only: links and the active tab are ink. On phones Back shows its name so it can't be mistaken
  for Previous, and a tagline under the logo says what the site is. "Normal swings" is not printed (only Steady and Volatile). The last-fiscal-year share change shows
  only when it differs from the 12-month one by a point or more.
- **"Is it just this stock?" (23 Dec)** on the price card (`whereBars` / `whereHtml`): the stock (`offHighOf`), the median
  `dd52` of the others in its industry (sector when fewer than 5), and the S&P 500 (the market page's `index_zones.SPY.dd52`).
  Price falls only, so the "no peer valuation numbers" rule stands. Funds keep the "From its 1-year high" row, and so does a
  stock with fewer than two bars.
- **"Last 12 mo" business bar (22 Dec).** `fetch_history_metrics.ttm_metrics` stores Yahoo's own 12-month revenue, profit
  and free cash flow (`ttm_*`, not in `REQUIRED_COLS`); a number more than 5% off the four-quarter sum is left empty.
  `extract_financials_ttm` sends `meta.financials_ttm` (stock files only) when it runs over 45 days past the last fiscal
  year. Never append it to `financials_4y`. (`financials_ttm` is display only, but the same `ttm_*` totals feed the Value score since 23 Dec, see
  "Price vs its own 4 years".) Burning cash reads its `fcf` first (last fiscal year when missing; never financials), and `ni` < 0 gives "Losing money now" (`lose_now`; the list shows it instead of the "Lost money N of 4" chip). The scoring's "Negative FCF" reason still reads the fiscal year, so the page never shows it. `refresh_incremental.annual_due`
  refetches yearly rows once the 12-month figure is a year past them. Merge builds don't fetch company data: a manual
  workflow run with `trickle` = 2500 and `full` on (outside market hours) asks for everything at once, else each stock fills when it
  next reports.
- **List and stock page, 23 Dec.** (1) **Mini chart per row:** `build_static_site.spark_text` puts the past year's 53
  weekly closes on each directory row as `spark`, one character a week (0 = $0, 63 = the year's top close), decoded by
  `sparkPoints` / drawn by `sparkHtml` in the page: `SPARK_CHARS` exists in both files, change both. The scale
  runs from the year's low to its high but never covers less than half the high, so a big fall fills the height and a calm year stays calm (23 Dec look). `gap_bar` and `gap_x` are still built but not drawn. Together about +0.1 MB (`bootstrap.json` ~1.29 MB
  of 1.5, measured on all 1,531 real stock files). The per-row price ladder is gone (it was the same in every row of a zone). (2) **`activeZone`** (zone bar)
  narrows any list. (3) **Previous/Next** (`goStep`, left/right keys)
  walk the list the reader came from and replace the address, so Back returns to the list on the right page. Up/down only
  scroll. A stock opened from search that isn't in the list hides the stepper; search never changes the filter.
  (4) **`renderStockShell`** shows name, price and zone from the list row and clears the last stock while a file loads:
  anything new on the stock page must be cleared there too. (5) Day move and the 1-year range come from
  `daily_score_series` closes.
  (6) Losses hang under the zero line (`--up` / `--dn`). Tests: `tests/test_list_and_stock_page_23dec.py`.
- **`legal/icon.png`** is the phone home-screen icon, copied to the site root like `share.png`. The legal
  page copies the app's colours by hand: change them there too if the palette moves.
- **Second review, 23 Dec.** (1) **Warnings have one rule set:** `rowWarnChips` gives `{t, tip}`; `t` is the list chip and the
  bold words on the stock page, `tip` finishes the phrase there. Order: losing money and burning cash first, then trap
  reasons, then the rest. The page calls it through `warnFacts(d)`. (2) **Search** compares letters and digits only
  (`searchKey`); everyday names that aren't in the company name go in `ALSO_KNOWN` (google, facebook, square). (3) **Back**
  returns the reader to where they left the list (`listScrollY`, page kept); only after Previous/Next (`stepped`) does the list
  move to the company they stopped at. (4) **Tap to explain:** on touch screens a tap on anything with a `title` shows it in
  `#tapTip`, except inside buttons, links and list rows. Put new explanations in a `title` and mark the word with class `tt`.
  (5) "All" also clears the sector. (6) Previous/Next fetches the next file ahead. (7) The page's "From its 1-year high" uses
  the list row's `dd52`, so the two never round differently. Tests: `tests/test_second_review_23dec.py`.
- **Third review, 23 Dec.** (1) **"Not cheap on earnings" states the number and its basis, never a cause.** It used to say
  "because profits fell faster", which was false for 67 of 94 stocks. (It read the last fiscal year then; since 23 Dec it reads
  the last 12 months, see "Price vs its own 4 years" below.) (2) (removed with the 23 Dec look.) (3) **Company size** (`sizeSel`, `sizeOf`: $10B / $2B) reads `mcap_b` on directory rows; "All" clears it.
  (4) Earnings countdowns use `erDays` (from today); rows carry the date up to 12 days ahead. Yahoo's date is a forecast
  (52 of 59 matched the company's own), so the page says "expected". (5) `full_name` in the build swaps names Yahoo
  cut at 31 characters for the index-list name. (6) **S&P 500 members come from Wikipedia each build** like the other
  indexes; `_checked_sp500` falls back to `data/sp500_meta.csv` if the table looks wrong, and members that left the index stay on the site. (7) **Share pages:** `share_pages.py` writes
  `docs/s/<TICKER>/` in both deploy modes; never put a price or zone in them (previews are cached for days). (8) **Six cron chances**
  a night, and `check-fresh` also compares the live page with `web_ui.html`, so a merge whose deploy was replaced in the queue still
  goes out. (9) `tests/test_browser_smoke.py` opens the page in Chrome on made-up data. New visitors start with an empty watchlist.
  Tests: `tests/test_deep_review_23dec.py`.
- **First-time visitor pass, 23 Dec (newer than the filter notes above).** (1) The list opens on **Large companies** (`LARGE`,
  over $10B by `mcap_b`), because sorted by discount the "All" list opened on tiny names. Two lists: Companies (`ALL`,
  opens on size "Over $10B"), Watchlist (`WL`). `setFilter` clears zone and sector for every list and sets All sizes for the Watchlist, so it never
  hides small companies; Deep discount only is a tap on the zone bar. Below 1000px the two buttons are hidden (the bottom tabs are
  the same lists; the watchlist alert mark is on both). Without `mcap_b` in the data the size menu is hidden and set to All (a page-only deploy can run on site data saved before a new row field existed, so new page code must cope with a missing field). (2) (New signals is gone.) (3) **Others in <industry>** (`industryPeers`, bottom of the stock page): the 4 largest, price zones only, never
  peer valuation numbers. (4) A ticker the site doesn't have shows `renderUnknownTicker`. (5) On touch the chart keeps the tapped week until a tap elsewhere.
  (6) 641-999px screens show two business charts a row; three overlap. Tests: `tests/test_newcomers_23dec.py`.
- **Price vs its own 4 years reads the last 12 months (23 Dec, `RULE_VERSION` aplus-v2).** `compute_historical_self_bands` builds a 12-month
  series per stock (`_twelve_month_series`): fiscal years plus Yahoo's latest 12-month total (`ttm_*`), joined by straight lines, each
  counting from 45 days after its period ends. "Now" and the 4-year usual must stay on the same basis: 12-month profit against fiscal-year
  history makes every grower look cheap. The last day takes the newest total without the wait. A loss or cash burn over the 12 months means no
  P/E or Price / FCF at all: never fall back to Yahoo's `trail_pe` or `fcf_y`, which are on another basis. It feeds `vs_self_val`, the Value score, and the cyclical trap. Checked against SEC filings (random
  191 stocks): same side of the "Not cheap on earnings" line for 92%, was 73%; median gap 4 points, was 14. Files:
  `/mnt/project-files/research-ttm-valuation/` (SEC data covered 64% of that sample). The history copy (`compute_pit_fund_for_dates`, `_build_pit_fund_scores`) still uses fiscal
  years, because joining the lines looks ahead; never use these bands in a backtest. Tests: `tests/test_twelve_month_bands.py`.
- **Share picture (23 Dec, redrawn 24 Dec "Colored drop, tall").** Share on a stock page opens `#shareDialog`: a 1080x1350 picture drawn in the browser
  (`shareCardFacts`, `drawShareCard(f, kind)`), with a Line / Candles switch (opens on the chart's view; hidden under 13 weeks), Save, Copy link and, on phones,
  Share picture. `shareCardFacts` is the only source of facts and every warning comes from the page's own functions (`offHighOf`, `glanceWarnings`).
  Keep "Research, not advice." on it. Funds get no warnings line. Candle weeks come from `weekly_candles`, never `candles` (cut by the range buttons), and are always weekly.
  The scale does not start at $0: it runs from the year's low and always covers at least a quarter of the high. Fair price is white (`--ink`). In candle view
  the dotted line says "Highest close", because wicks go above it. Colours are CSS tokens. Tests: `tests/test_share_picture.py`.
- **Candles on the stock chart (24 Dec, Weekly / Monthly since 26 Dec).** `candleBars(cs, span, months)` draws exactly what the reader picked, Weekly by
  default. Never switch to months because weeks get thin (it did that until 26 Dec and Fraidoon read it as broken weekly candles): `candlesSvg` thins the lines
  instead. Months take their prices from the file's `M` bars; place and zone come from the weeks. Hollow = up, solid = down, zone
  colours, never green / red. The hover steps through the bars that are drawn (26 Dec, Fraidoon): on Monthly a month's name,
  its own close and drop, plus "Weekly RSI" of its last week, because the RSI panel stays weekly. Starts on Line; the choice lasts until reload.
- **Anything that looks back a year on the chart reads `weekly_candles`, never `candles`** (cut to the range): `closeDdAt` got this wrong until 26 Dec, so the
  hover's "from high" was off by up to 29 points in the first year of every range. A week is over when no trading day is left before its Friday (`sessionsBehind`).
- **Known data gap:** a new listing can carry placeholder bars from before it traded (MFP, June 2026: zero volume, $200
  high), which fakes a deep drop from its high. Fixing it changes scoring input, so it needs its own PR.
- **"Did the business fall too?" (23 Dec).** `build_static_site.business_code` is the only copy of the verdict (`loss`, `back`, `exp`, `shrink`, `grow`, `mixed`, or nothing
  when a number is missing). The build puts it on the stock file's `meta.biz` and the directory row's `biz`; `didHtml` in the page words it and draws the numbers. It drives
  the "Still growing" toggle (`growOnly`, cleared by `clearSelects`) and the market cards "Down, but still growing" / "See all N" (`activeZone = 'DOWN'` = both discount
  zones; old cards when fewer than four). `business_basis` picks the two periods: the last 12 months against the last year, but when that year ended two quarters
  ago or less (`financials_ttm.early`) it is still most of those 12 months, so last year is compared with the year before, unless either step shows a fall or a
  loss (then the newest numbers count). The page follows it through `meta.biz_by_year`; never pick the periods in JS. A fact, never a pick: no "best" or "buy". Data without `biz` shows no sentence and no button. Not a scoring input. Tests:
  `tests/test_business_fell.py`.
- **Public address (24 Dec, Fraidoon): https://stocksonsale.pages.dev** (Cloudflare Pages, direct upload from the
  `cloudflare` job in `update_site.yml`, secret `CLOUDFLARE_API_TOKEN`). Published files must not name the GitHub
  account (`tests/test_public_address.py`). Terms and Privacy are one page, `legal/legal.html`. Cloudflare adds its Web Analytics script to the live page by itself (not in the repo; Fraidoon keeps it, 26 Dec), and the page says so: change both together. The site is named **Stocks on Sale**
  (24 Dec; repo, `sm_*` browser keys and code names keep the old name, don't rename them). GitHub Pages stays on until Fraidoon says to switch it off: then remove the `deploy` job and point
  `site_freshness.py` (`LIVE_URL`, `LIVE_PAGE_URL`) at the new address in the same PR, or `check-fresh` always builds.
- **A merge that needs a full build during market hours publishes nothing** (it ends "waiting for data"). A push that only
  touches docs, tests, `legal/` or `web_ui.html` publishes the saved site data at once, to both addresses.
- **"Past buys at a discount" (26 Dec, first titled "Is this an entry point?").** The entry rule is Deep discount, nothing else (frozen: don't tune).
  Visitors never see "entry zone" or a second name for it (Fraidoon, 26 Dec): say Deep discount, with its price. `entryState` in
  `web_ui.html` is the only copy of the rule. **The section is about this stock only** (Fraidoon, 26 Dec: not generalized): the
  all-S&P 500 odds and the sizing plan that shipped first are gone, don't put them back on the stock page. `entryHistory` has one row per
  stretch of Deep weeks (13+ weeks out starts a new one), as if equal dollars went in every Deep week (Fraidoon, 26 Dec: not just
  the first week): average price paid, and the average change 3/6/12 months after each of those weeks, dashed until the last week
  is that old, plus "Now" (today against the average paid). From the weekly candles. A Deep / Discount switch (Deep by default, two radios and CSS) shows the same rows for weeks that closed in Discount; each week counts once, and the entry zone stays Deep only. It is a few cases, never worded as odds, and these are the only return numbers in the UI. The page describes, it never says "buy".
  `dca_engine.entry_price` finds the
  price by re-running `compute_candle_zones` on a lower last close (never a second zone formula); the build writes `meta.entry_at`
  on every plain stock that isn't Deep (`null` = out of reach, no key = older data, never read as "far"), stock files only. Adds about
  4 minutes to a full build. Not a scoring input. Tests: `tests/test_entry_point.py`.
- **The monthly half of a stock file is candles only (31 Dec).** The page reads nothing else from it, so the build passes
  `candles_only=True` to `build_dca_chart_payload` (no scoring). The local app's `/api/dca?tf=M` still gets the full payload.
  If the page starts reading another monthly field, add it there. `entry_price` searches with `_eval_zone_bar_incremental`;
  that one gives a zone before there is a 1-year high, so `entry_price` returns None under 17 weeks itself.
- **Reported numbers are fetched only after a report (31 Dec, `refresh_incremental.py`).** `sec_reports.py` (SEC full-text
  search; www.sec.gov and its daily index return 403 to GitHub) and passed earnings dates put a stock in
  `data/report_queue.json` until Yahoo's `sh_asof` and `ttm_end` reach that quarter (75 days at most). Yahoo is 34+ days behind the filing, so a queued stock is asked in full from
  day 14, then weekly, oldest report first; stocks past the nightly cap wait their turn (analyst numbers only when the usual tiers pick them). Don't shorten the 75 days. A statement Yahoo
  refuses must never blank a stored number (`merge_full_row`), and a row with neither date is asked in full again. Everything else in the nightly
  batch refreshes analyst numbers and valuation only (`ESTIMATE_COLS`), keeping the stored reported numbers and their
  `fetched_date`, so a stock page's "Checked" date is the last reported-numbers lookup. At most 150 full lookups a night.
  A new field from the statements fills only as companies report: run the workflow with `full` on to fill it at once.
  Test: `tests/test_report_queue.py`.
- **"Cheap for its sales" (26 Dec).** `cheapForSales` in `web_ui.html` is the only copy of the limit: Price / Sales 25%+ under the stock's own 4-year usual, from the unrounded `vs_med` on that `val_bands` row (stock files only; absent on the fallback basis, then no row, never "No"). Display only: no pick wording, returns, list column or filter. Tests: `tests/test_cheap_for_sales.py`.
