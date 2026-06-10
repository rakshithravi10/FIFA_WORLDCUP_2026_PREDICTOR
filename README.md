# FIFA World Cup 2026 — Prediction System

> XGBoost match predictor + Monte Carlo tournament bracket simulator  
> Built with real historical FIFA data (2000–2026), 25,316 matches, 31 engineered features

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download historical data + rankings
python setup_data.py

# 3. Build features + train both models
python main.py train

# 4. Simulate the full tournament (10,000 runs)
python main.py simulate

# 5. Predict a specific match
python main.py predict --team1 Brazil --team2 France

# 6. (Optional) Pull live 2026 results before simulating
python main.py scrape
python main.py simulate --live
```

---

## Project Structure

```
fifa_worldcup_2026_predictor/
├── data/
│   ├── raw/
│   │   ├── results.csv             # 25k+ historical international matches (from 2000)
│   │   ├── fifa_rankings.csv       # Historical FIFA ranking snapshots (1992–2026, ~68k rows)
│   │   ├── wc2026_fixtures.csv     # Real 2026 group-stage fixtures (48 teams, 12 groups)
│   │   ├── fifa_rankings.csv       # Monthly FIFA rankings 1992–2026 (67,970 rows)
│   │   └── goalscorers.csv         # Historical goalscorer data
│   └── processed/
│       ├── features.csv            # Engineered feature matrix (25,316 × 44 cols)
│       └── team_stats.csv          # Per-team rolling stats cache
├── models/
│   ├── xgb_model_baseline.pkl      # Baseline XGBoost — used for knockout rounds
│   ├── xgb_model_weighted.pkl      # Draw-weighted XGBoost — used for group stage
│   └── xgb_model.pkl               # Legacy alias → baseline
├── scripts/
│   └── fetch_historical_rankings.py  # Scrapes + builds historical FIFA ranking timeline
├── src/
│   ├── scraper.py    # Live 2026 result fetcher (football-data.org + Wikipedia)
│   ├── features.py   # Feature engineering pipeline
│   ├── train.py      # XGBoost training + 5-fold CV + calibration
│   ├── simulate.py   # Monte Carlo tournament simulator
│   └── utils.py      # Constants, logger, shared config
├── main.py           # CLI entry point
├── setup_data.py     # One-time data download
└── requirements.txt
```

---

## Features Used by the Model (31 total)

| Feature | Description |
|---|---|
| `team_rank` / `opp_rank` | FIFA rank at match date (from historical snapshots) |
| `rank_diff` × 3 | `opp_rank − team_rank`, duplicated for feature importance |
| `elo_diff_log` | Log-scaled FIFA points difference — captures strength gap |
| `rank_diff_weighted` | `rank_diff × tournament_weight` |
| `team_avg_goals_scored_5` | Rolling avg goals scored (last 5 matches) |
| `team_avg_goals_conceded_5` | Rolling avg goals conceded (last 5 matches) |
| `team_win_rate_5` / `draw_rate_5` | Win/draw rate over last 5 matches |
| `team_goal_diff_avg_10` | Avg goal difference over last 10 matches |
| `team_clean_sheet_rate_10` | Clean sheet rate over last 10 matches |
| `team_days_since_last_match` | Fatigue proxy |
| `team_quality_of_opposition_rank_5` | Avg FIFA rank of last 5 opponents (strength of schedule) |
| `opp_*` | All above features mirrored for the opponent |
| `h2h_win_rate` | Head-to-head win rate (all-time) |
| `h2h_goal_diff` | Avg H2H goal difference |
| `is_neutral` | 1 = neutral venue (always 1 at WC) |
| `tournament_weight` | Match importance weight (WC=2.0, Qualifier=1.5, Friendly=0.7) |

---

## Model Architecture

### Two Specialist Models
The system trains two XGBoost models and uses them in different tournament stages:

| Model | Used For | Key Tuning |
|---|---|---|
| `xgb_model_baseline.pkl` | Knockout rounds (R32 → Final) | Standard weights, optimises Win accuracy (67.2%) |
| `xgb_model_weighted.pkl` | Group stage | Draw class weight 2.0×, improves Draw recall (32% → 54%) |

This context-aware model selection reflects the reality that draws are relevant in group stage (points-based) but irrelevant in knockouts (must-win).

### Training Details
- **Algorithm**: `XGBClassifier` with `multi:softprob` objective
- **Target**: `{0=Loss, 1=Draw, 2=Win}` from home team perspective
- **Training data**: 25,316 matches from 2000–2026 (major tournaments + qualifiers)
- **Validation**: 5-fold time-series cross-validation (no data leakage)
- **Calibration**: `CalibratedClassifierCV` with isotonic regression
- **Baseline CV accuracy**: 67.2% (vs 33% random baseline for 3-class)

### Per-Class Performance (Baseline Model)

| Class | Precision | Recall |
|---|---|---|
| Win | 71.2% | 86.6% |
| Draw | 54.1% | 32.9% |
| Loss | 65.7% | 63.5% |

---

## Tournament Simulator

- **48 teams** across **12 groups** (A–L), real 2026 WC draw
- Already-played matches use real scores; unplayed matches sampled from model probabilities
- **Group stage**: full round-robin → points → GD → GF sort (weighted model)
- **Qualifier selection**: top 2 per group (24 teams) + best 8 third-place finishers = 32 teams
- **Knockout rounds**: R32 → R16 → QF → SF → Final (baseline model)
- **Draws in knockouts**: extra-time simulation (reduced draw probability) → penalties (50/50)
- **10,000 Monte Carlo simulations** → stable win probabilities per team

---

## Data Sources

| Data | Source |
|---|---|
| Historical match results | [martj42/international-football](https://github.com/martj42/international-football) |
| Historical FIFA rankings (1992–2024) | [minguinho26/fifa_ranking](https://github.com/minguinho26/fifa_ranking) |
| 2026 FIFA rankings snapshot | Scraped June 2026 (top 87 nations) |
| Live 2026 WC results | football-data.org API + Wikipedia |
| 2026 WC fixtures & groups | Real draw (December 2024) |

---

## CLI Reference

```bash
python main.py setup                         # Download historical data
python main.py scrape                        # Pull live 2026 results
python main.py train                         # Train both models
python main.py train --min-year 2000         # Train from specific year
python main.py predict --team1 Brazil --team2 France
python main.py simulate                      # Default: 10,000 sims, top 8
python main.py simulate --n 10000 --top 32  # Full table
python main.py simulate --live               # Use live scores
python main.py simulate --save               # Save results to JSON
```

---

## Status

> 🚧 **In Development** — simulation output under calibration  
> Model training and feature pipeline complete. Final probability calibration in progress.

---

## Tech Stack

`Python` · `XGBoost` · `scikit-learn` · `pandas` · `NumPy` · `requests` · `BeautifulSoup4` · `Rich` · `tqdm`
