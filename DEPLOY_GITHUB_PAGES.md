# Share Smart Money for Free on GitHub Pages

Your app already builds a 100% static version into `docs/` (with zero backend required) and includes an automatic daily GitHub Actions workflow (`.github/workflows/update_site.yml`) that refreshes after US market close every weekday.

## 60-Second Setup
1. **Create a new GitHub repo** (e.g., `smart-money`) — public repos get unlimited free GitHub Pages hosting.
2. **Push this folder from PowerShell:**
   ```powershell
   cd c:\Smart_Money
   git init
   git add smart_money_sniper.py dca_engine.py news_engine.py track_record.py expand_universe.py fetch_valuations.py fetch_fundamentals.py backtest_engine.py sniper_backtest.py web_app.py web_ui.html build_static_site.py requirements.txt .github/ data/sp500_meta.csv data/universe_meta.csv docs/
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
