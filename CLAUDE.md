# SmartMoney: notes for Claude

Personal investing dashboard, planned to become a paid product. Scores are research, not advice.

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
- **Fib zone exists twice** (`detect_fib_smart_money_zone` in Python and `computeFibZoneJS` in
  `web_ui.html`). Change both and compare them on the same candles.
- **"Shrinking forward EPS" trap.** Trailing EPS is GAAP and forward EPS is adjusted, so a big gap
  alone is common for growers (AMZN, GOOGL). The trap only fires when estimates are being cut,
  FY+1 revenue is shrinking, or sales growth is under 3% (`is_shrinking_eps_trap`).
- **pandas column names.** Don't name DataFrame columns `lt`, `gt`, `pt` etc. and read them as
  attributes: `df.lt` is the "less than" method, not your column. Use `df["lt"]`.

## A+ Signal Record (ledger v2)
- **Three files, written only by the nightly job.** `signal_ledger.csv` = facts (hash-chained, entry fields
  filled once), `signal_outcomes.csv` = results (each horizon cell filled once, then frozen; only `status`
  moves), `signal_days.csv` = one row per checked day, zero-pick days included. Rules and code: `signal_ledger.py`.
- **`ledger_verify.py` is stdlib only on purpose** so CI can run it with no `pip install`. It fails the build
  (`update_site.yml`) and the daily `verify_ledger.yml` (walks all git history) on any removed/changed row or
  cell, refilled result, removed column, back-dated row or broken hash chain. If you add a column, change
  `ledger_verify.py` deliberately: a changed header is treated as tampering.
- **Entry = next trading day's open**, never the signal-day close. Returns use the same adjusted series at
  calculation time, minus `COST_PP` (0.2) for the pick only. Horizons are 30/90/180/365 calendar days from entry.
- **Universe benchmark** = equal-weighted average of the tickers listed in `signal_days.csv` for that signal
  date, same next-open entry. Stopped tickers keep their last price. The 10 signals migrated from the first
  format (11 Dec 2026) have no stored universe, so their universe cells are `n/a`.
- **Bump `RULE_VERSION`** (in `ledger_verify.py`) whenever the A+ rule or scoring changes. Old rows are never re-scored.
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
- **"On sale" list is sorted by discount, never by Conviction.** `discountCmp` in `web_ui.html`: zone depth, then `vs_self_val` (% vs its own 4Y usual, lowest first), then off-1Y-high, then ticker. Backtest: 4X + Conviction 60+ did worse than 4X alone, so don't rank the shortlist by Conviction. Row warnings come from `rowWarnChips` (same rules as the At a glance card). New data fields: `vs_self_val` on directory rows (`build_universe_directory`), `loss_years_4y` on lean stock items (`build_static_site._with_loss_years`, only when > 0 to save bytes). `bootstrap.json` was ~1.34 MB with a 1.5 MB ceiling: check the size after adding row fields. Crypto is filtered out of `UNIVERSE` in the UI only; the pipeline still builds it. Tests: `tests/test_on_sale.py` (Node), `tests/test_payload_contract.py`.
- **Weekly bars are labelled with their Friday.** On a Monday the current week's label is a future date. In `macro_pulse._eval_index_weekly_status` the last weekly bar is relabelled to the latest real trading day (`_clamp_last_bar_label`), so "Since ..." on the Index card and the weekly temperature never shows a date that hasn't happened. Any new "since" text built from a weekly index must do the same. Test: `tests/test_index_since_date.py`.
- **The site lands on the On sale list.** Tab 1 is `stocks` (labelled "On sale", list mode), tab 2 is `pulse` (labelled "Market"). A bare URL becomes `#stocks`; `#pulse`, `#stocks` and `#t=TICKER` still work, so keep those hashes (old links, share cards). Keys 1 and 2 follow the tab order. The first-visit intro is the same banner as the disclaimer (`discBanner`, ack key `sm_disclaimer_ack_v1`), so it shows once. Tests: `tests/test_landing.py`; no browser test is in CI, so check a bare URL at 1440 and 390 px by hand.
- **Zone display names live only in `ZONE_LABEL` / `ZONE_SHORT` (`web_ui.html`).** Internal keys (`'4X DCA'` ... `'Strong Trim'`) are never renamed: the hash-chained ledger, `ledger_verify.py`, the golden file and Python logic use them. Show names with `zoneLabel(z)` / `zoneShort(z)`. Names: Deep discount, Discount, Mild discount, Fair price, Above usual, Far above usual. `tests/test_zone_labels.py` fails if an old name shows in visible text. The hidden Record tab's `by_zone` groups still use the old 4X/3X names.
- **The "Meets all checks" badge is hidden (15 Dec, Fraidoon).** No stock-page chip, no list filter pill, no "Newly meets all checks" trigger badge, no How entry. The A+ rule (`isFullAplus`, `is_full_aplus`), the ledger, the `New A+` trigger data and the chart dots are untouched; the New triggers filter skips `New A+`. No A/A-/B tier sizing words. No 4X/zone return numbers anywhere in UI copy or README until a delisted-stock rerun; the How to use it page must stay number-free.
- **Site design = "calm price check" (design A, `web_ui.html`).** Colour means price, red means a warning, the rest is ink on paper. Price candles take the zone colour (`ZONE_LINE`, `--zl-*`) like the line, strip and legend; direction is the fill (hollow = closed up, filled = closed down). Fraidoon asked for this over green/red on 15 Dec. Chart overlays (Fib, volume shelf) are dashed edge lines in `--ov-fib` / `--ov-shelf`, never fills, with their label as a tag in the right gutter. All colours are tokens in `:root` (light) and `[data-theme="dark"]` (same names); never hard-code a hex or rgba in markup or JS, use `var(--...)`. Zone fills are `--z-deep` ... `--z-far`, text-safe versions `--zt-*`, text on a fill `--on-*`; `ZONE_COLOR` / `ZONE_BG` / `ZONE_TEXT` point at them (use `ZONE_TEXT` for text, never the fill). The theme is set before first paint by a head script (saved `sm_theme`, else the system setting). One font (Schibsted Grotesk), body 16px, nothing under 13px; `.mono` is only an old class name now. Don't use `tabular-nums`: this font's tabular figures look letter-spaced. The late "DESIGN A" CSS block at the end of `<style>` overrides older rules by order. `tests/test_design_tokens.py` checks WCAG 4.5:1 for every text pair in both themes.
- **List and stock page are separate pages.** `#stocksTableView` is the list (grouped by zone, one table per zone, `saleGroupsHtml`); `#stocksChartView` is the stock page (desktop grid: chart left, `.glance-side` right with verdict, warnings and price; then the full-width "How the business has done" card with revenue/profit/free-cash-flow bars, the only 4-year financials view; `#glanceCard` is `display: contents` so its two parts join the grid; then the valuation table, closed "Advanced" section holding scores, signals and chart overlays). `ladderHtml(zoneKey, 'row'|'big')` is the price ladder. Chart is a line by default ("Show candles" toggles; line and candles are both coloured by zone). Header nav and the phone tab bar share `data-nav` buttons (`goNav`). The "Deep discount only" filter is the 4X zone only. Tests: `test_design_a_list.py`, `test_glance.py`.
- **Watchlist zone alerts are in-page only** (`checkWatchlistAlerts`, `watchlistZoneChanges` in `web_ui.html`). Last-seen zones per watchlist ticker sit in localStorage `sm_wl_zones`; on load a ticker that moved into Discount or Deep discount (or deeper inside them) gets a dismissible banner and a dot on the Watchlist chip, then the new zones are saved so it shows once. First visit, newly added tickers, removed tickers and upward moves give nothing. No email or push. Tests: `tests/test_watchlist_alerts.py` (Node).
- **Chart layout.** Price and volume have separate bands (`chartBands`: price top 78%, volume bottom 20%); never draw volume inside the price area. Weekly/Monthly, Log scale, Show candles and the overlays live in the "Chart options" menu. Tests: `tests/test_chart_layout.py`.
- **How to use it is a page (`#how`, `view-how`), and there is no Wiki pop-up any more.** It holds the six steps, the price scale, the warning chips and six "How the scores work" cards (`how-card`, ids `how-discount` ... `how-terms`), short and number-free. Every `?` button keeps its `data-wiki` key; `openWiki(key)` goes to `#how` and scrolls to the card named in `HOW_CARD_FOR`. A new `?` key needs an entry there. "Research, not advice" lives in the footer (plus the one-time intro banner and the full disclaimer dialog), nowhere else. Tests: `tests/test_polish.py`, `tests/test_feedback_fixes.py`.
- **Market page has no summary line and no VIX box.** Each Fear and swings reading shows its raw driver under the name (`compDetail`), so a reading pinned at 0 (e.g. SPY/QQQ 7% under the 50-day) reads as real, not broken. The 0-100 component scale saturates by design in `macro_pulse.py`; don't "fix" it in the UI.
- **Weekly means weekly at every range.** `effectiveTf()` returns the user's choice; when a slot is under 4px, candles draw as thin high-low bars (`thinBars`). The line view is coloured by zone (`zoneLineSvg`, tokens `--zl-*` in both themes) with a six-swatch legend under the strip. Chart overlays (Volume shelf, Fib pocket, All-checks dots) live in the Chart options menu, not in Advanced.
- **Scores and price card (`#scoreCard`) sits right under the price chart**, not in Advanced (Fraidoon asked, 15 Dec). On desktop it fills column 1 row 4 while `.glance-side` spans rows 3-4. It draws the share price as a grey area (`--series-price`) on its own scale, log when the price chart's Log scale is on; `scorePrices` matches weekly/monthly points to candles by date and uses `c` on daily points. Price tile (`showPrice`) is on by default, Vs SPY off (the two lines look alike). Tests: `tests/test_score_card.py`.
- **Score history uses stat tiles** (`.sp-stat`, ids `svConv` ... `svRs`): each tile is the legend, the live value under the cursor and the line toggle (the hidden `showFund`/`showTech`/`showExh`/`showRsSpy` checkboxes live inside them). Conviction is always on and drawn in `--series-conv`; Vs SPY uses its own purple (`--series-rs-up`) so it never looks like Quality.
- **Text budget.** One sentence under any heading; longer explanations go behind a `?` (a card on How to use it) or a `title`. The Market page keeps its original boxes (Fraidoon prefers that layout) with short labels; no summary line on top (he asked for it gone). The list's filter rules live in each filter pill's `title`, not a line of text.
- **Plain words in Advanced and Market.** Quality parts are Growth / Value / Business health / Analyst outlook; Timing parts are Pullback depth / Selling slowing; "Price levels", "Volume shelf", "Fib pocket", "More numbers", "Forecast changes, 90 days". Don't bring back the old jargon titles. The Long-term trend card has no big status word on top (it contradicted the sentence); the per-index pills carry the status. Light `--z-fair` is `#C3CBD6` (the old `#E4E8ED` vanished on white).
- **Score averages (under "Scores and price") compare history-version values only.** `scoreAverages` (`web_ui.html`) reads `daily_score_series`; the last bar uses `conv_hist` / `fund_hist` (added by `build_dca_chart_payload` through the same `_hist_bar_scores` path as every past bar, stocks only) instead of the live `conv` / `fund`, because live and history Quality/Conviction differ by about 20 points. Never compare the live number with these averages. ETFs show Timing and Selling only. Arrows use ink, not green/red. Tests: `tests/test_score_averages.py`.
- **Peer numbers are hidden on the stock page, not removed from the score.** The price card and valuation table show no "similar companies" numbers (valuation table = `valTableHtml`: rows with a 4-year usual plus Forward P/E). Quality's Value part still uses the peer P/E, and `vs_peers_pe` / band `peer` stay in the payload on purpose.
- **Fresh share counts (`sh_*`) are display and warning only.** `fetch_history_metrics.share_change_metrics` reads the last 5 quarterly balance sheets ("Ordinary Shares Number"; Yahoo no longer gives "Diluted Average Shares") and gives `sh_qoq`, `sh_yoy`, `sh_fytd` (+`sh_fytd_q`), `sh_last_fy` (+label) and `sh_asof`. They are NOT in `REQUIRED_COLS` on purpose (that would force a full refetch and treat old rows as broken); they fill on the next nightly refresh. `compute_dilution_warning(share_cagr, is_pct, sh_yoy)` fires on the 3-year rate OR the 12-month change above 3%. Quality and `share_nudge` still use only `share_cagr_3y`, so the golden file does not move. Lean stock items carry `sh_yoy` only when above 3 (bytes).
- **Score tiles under the price chart.** The Exhaustion tile is the buy-side Exhaustion score (0-36, sellers running out on a dip), never called "Selling" (it read as a sell signal); the score table row says "Seller exhaustion". The Vs SPY tile shows its status tag under the number (`svRsTag`): "Catching up" (relative strength rising while Timing location `loc` >= 35, i.e. in a dip) / "Beating SPY" (rising, not in a dip) / "Lagging SPY" (falling), same rule as the old chart readout (4-bar slope of relative strength); the time frame is in the tile `title`, the text stays short so it fits the tile. Only on Weekly/Monthly; Daily has no RS series so it shows a dash. Test: `tests/test_score_card.py`.
- **Chart hover readout has a fixed height.** `#candleReadout` (the line above the price chart) changes text on every hover, and the zone label ("Deep discount" etc.) used to wrap onto a second line, pushing the chart down and up. It is now a fixed box (28px desktop, 46px phone, nowrap zone label, long left text clamped). The score readout under it (`#scoreReadout`, synced to the price chart hover) is fixed the same way (28px, 56px on phone). Never let hover text change the height of anything on the page. Test: `tests/test_chart_layout.py`.
- **Fear and swings: percentile and hidden cards.** VIX volatility and 50-day breadth show "Higher/Lower than X% of the past year" (`_year_percentile` in `macro_pulse.py`, trailing 252 trading days, display only, `pct_1y` on the component, text by `pctYearText`). "Stocks vs bonds" and "SPY/QQQ momentum" were removed (UI and score) on 15 Dec 2026; the 0-100 score is now 0.40 VIX + 0.34 breadth + 0.26 highs vs washout (`SENT_W_*`). Past sentiment history values (week/month/year ago) use the new weights too, so they differ from what the old site showed. Tests: `tests/test_market_sentences.py`.

- **Cuts (display only, 15 Dec).** Removed from `web_ui.html`: the Exhaustion tile and line on the score chart, the Seller exhaustion averages row, the "Still falling" message, the Daily RSI chips and the Selling slowing box. The Falling Knife cap is still in scoring; only its message is hidden. Vs SPY tile stays. Don't bring these back without a new backtest. `tests/test_cuts.py` fails if they return.
- **Adds (display only, 15 Dec).** New warning chips in `rowWarnChips` and the At a glance card: **Burning cash** (free cash flow negative in the latest reported year; Python `dca_engine.fcf_negative_last` for list rows → lean field `fcf_neg_last`, JS `fcfNegLast` for the stock page; `tests/test_adds_ui.py` keeps the two equal; skipped for financials) and **Low quality score**. **Quality is shown as a flag only**: outside Advanced never print "Quality NN/99"; the flag is the bottom fifth of stock `score` across `UNIVERSE` (ETFs and crypto left out), worked out at load by `lowQualityCut`. Don't call it "Weak-business flag" (that is the trap). List rows show "−32% from 1Y high" under the price (`offHighText`, `dd52`). Stock verdict: **Strong setup** tag (`dca_engine.strong_setup_flag`: Deep discount, close ≥20% under the lowest close of weeks t-26..t-4, Conviction ≥5 above that week; uses the chart's weekly history Conviction, last bar live; lean field `strong_setup`, blue, no return numbers), volatility word (`vol_lbl` s/n/v = thirds of 252-day annualised volatility across stocks → Steady / Normal swings / Volatile) and a trim note only for Far above usual (ink, not red). `build_static_site` now writes `bootstrap.json` AFTER the DCA loop (the Strong setup tags need the weekly series). Simulated size with the new fields: about 1.453 MB of the 1.5 MB ceiling, so check it again before adding row fields. Tests: `tests/test_adds.py`, `tests/test_adds_ui.py`.
- **How to use it rewrite (15 Dec, Fraidoon asked for worked examples and fuller definitions).** The page now has jump buttons (`data-jump-to`, smooth scroll; plain `#id` links would break the hash router), two made-up worked examples (`#how-ex-buy`, `#how-ex-sell`: "Example Co" / "Sample Inc", invented figures, labelled as made-up), eight warning chips (incl. Burning cash, Low quality score) and the six `how-card`s with a short "Example" `<details>` each (the count of six and their ids stay pinned by tests). This replaces the old "one sentence under any heading" budget for THIS page only. Rules that stay: no backtest or return numbers (worked-example prices are allowed because they are invented and labelled), no "not advice" text outside the footer, no Exhaustion / Selling slowing words, and the Vs SPY entry stays. When a chip or score is added, add it to the warning list or the "Words you'll see" card here in the same PR. Tests: `tests/test_how_page.py`.
