# Share Smart Money for Free on GitHub Pages

Your app already builds a 100% static version into `docs/` (with zero backend required) and includes an automatic daily GitHub Actions workflow (`.github/workflows/update_site.yml`) that refreshes after US market close every weekday.

## 60-Second Setup
1. **Create a new GitHub repo** (e.g., `smart-money`) — public repos get unlimited free GitHub Pages hosting.
2. **Push this folder from PowerShell:**
   ```powershell
   cd c:\Smart_Money
   git init
   git add smart_money_sniper.py dca_engine.py news_engine.py expand_universe.py fetch_valuations.py fetch_fundamentals.py backtest_engine.py sniper_backtest.py web_app.py web_ui.html build_static_site.py requirements.txt .github/ data/sp500_meta.csv data/universe_meta.csv docs/
   git commit -m "Initial Smart Money Jarvis dashboard"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/smart-money.git
   git push -u origin main
   ```
3. **Turn on GitHub Pages:**
   - Open your repo → **Settings** → **Pages**
   - Under **Build and deployment → Source**, choose **GitHub Actions**
   - Go to the **Actions** tab → click **Update Smart Money GitHub Pages** → **Run workflow** (and it will also auto-run Mon–Fri at 5:15 PM ET!).
4. **Share the link** (`https://<YOUR_USERNAME>.github.io/smart-money/`) with your friends — instant load, never sleeps, 100% free!

## Outside scheduler (so a skipped GitHub cron can't stall the site)

GitHub's own scheduler has skipped whole days. A free Cloudflare Worker pokes the workflow instead; GitHub's cron stays as a backup. The poke only asks for `update_site.yml` with `only_if_stale=true`: the first job looks at the live site and does nothing if prices are already current, so three pokes a night make one build.

One-time setup (about 10 minutes, owner only):
1. GitHub, Settings, Developer settings, Fine-grained tokens: new token, repository `ItsFrai/smart-money` only, permission **Actions: Read and write** and nothing else, long expiry (note the date in your calendar).
2. Cloudflare, Workers & Pages: create a Worker named `smart-money-cron`, paste in `ops/cron-worker.js` (or `npx wrangler deploy` from `ops/`). Add a secret named `GITHUB_TOKEN` with the token. Triggers: `40 22 * * 1-5`, `0 1 * * 2-6`, `0 4 * * 2-6` (UTC; already in `ops/wrangler.toml`).
3. Check: in the Worker, trigger a cron by hand. A run named "Deploy Smart Money GitHub Pages" appears in Actions; if the site is current its `build` job shows as skipped.

What the pipeline does when things go wrong:
- **Yahoo late:** the build ends green as "waiting for data". Nothing is committed or deployed; the live site keeps its last good data; the next poke retries. Any other quality failure is still red and opens an issue.
- **Cache expired:** after each good full build the site data is also saved as a zip on the Release `site-data-latest`. Page-only deploys use it when the Actions cache is gone, and never use saved data older than what is live.
- **Site stuck:** `site_watch.yml` runs daily at 11:23 UTC and opens one issue (label `site-stale`) if the live prices are a session or more behind.
