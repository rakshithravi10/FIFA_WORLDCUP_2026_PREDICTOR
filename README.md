# FIFA World Cup 2026 — Prediction System

> XGBoost match predictor + Monte Carlo tournament bracket simulator

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download historical data (~46k international matches)
python setup_data.py

# 3. Build features + train model
python main.py train

# 4. Simulate the full tournament (10 000 runs)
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
│   │   ├── results.csv           # 46k historical international matches
│   │   ├── fifa_rankings.csv     # FIFA ranking snapshots
│   │   └── wc2026_fixtures.csv   # 2026 group-stage fixtures + live scores
│   └── processed/
│       ├── features.csv          # Engineered feature matrix
│       └── team_stats.csv        # Per-team rolling stats cache
├── models/
│   └── xgb_model.pkl             # Trained + calibrated XGBoost model
├── src/
│   ├── scraper.py    # Live 2026 result scraper (Wikipedia)
│   ├── features.py   # Feature engineering pipeline
│   ├── train.py      # XGBoost training + cross-validation + Optuna
│   └── simulate.py   # Monte Carlo tournament simulator
├── main.py           # CLI entry point
├── setup_data.py     # One-time data download
└── requirements.txt
```

---

## Features Used by the Model

| Feature | Description |
|---|---|
| `team_rank` / `opp_rank` | FIFA rank at match date |
| `rank_diff` | `opp_rank − team_rank` (positive = team favoured) |
| `team_avg_goals_scored_5` | Rolling avg goals scored (last 5 matches) |
| `team_avg_goals_conceded_5` | Rolling avg goals conceded |
| `team_win_rate_5` / `draw_rate_5` | Win/draw rate over last 5 matches |
| `opp_avg_goals_scored_5` | Same, opponent perspective |
| `h2h_win_rate` | Head-to-head win rate (all time) |
| `h2h_goal_diff` | Avg H2H goal difference |
| `is_neutral` | 1 = neutral venue (always 1 at WC) |
| `tournament_weight` | Match importance weight (WC=2.0, Friendly=0.7) |

---

## Model Architecture

- **Algorithm**: `XGBClassifier` (multiclass softmax)
- **Target**: `{0=Loss, 1=Draw, 2=Win}` from home team perspective
- **Validation**: 5-fold time-series split (no data leakage)
- **Calibration**: `CalibratedClassifierCV` with isotonic regression
- **Hyperparameter tuning**: Optuna (optional, `--retune` flag)

---

## Tournament Simulator

- Loads 2026 fixtures; already-played matches use real scores
- For unplayed matches → samples scoreline from model probabilities using a Poisson goal model
- **Group stage**: full round-robin → points → GD → GF sort
- **Qualifier selection**: top 2 per group (24) + best 8 third-place finishers = 32 teams
- **Knockout rounds**: R32 → R16 → QF → SF → Final
- **Draws**: extra-time simulation → penalties (50/50)
- **10 000 simulations** → stable probabilities

---

## CLI Reference

```
python main.py setup      # Download historical data
python main.py scrape     # Pull live 2026 results
python main.py train      # Train model (--min-year 2000 --retune)
python main.py predict    # --team1 <name> --team2 <name>
python main.py simulate   # --n 10000 --top 32 --live --save
```

---

## Data Sources

- **Historical results**: [martj42/international-football](https://github.com/martj42/international-football)
- **Live 2026 results**: Wikipedia group-stage page
- **FIFA Rankings**: Approximate June 2026 rankings (seeded in `setup_data.py`)
