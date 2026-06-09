"""
utils.py — Shared helpers: paths, logging, config constants.
"""
import logging
from pathlib import Path

# ──────────────────────────────────────────────
# Project Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Raw data files
RESULTS_CSV = DATA_RAW / "results.csv"          # Historical international results
RANKINGS_CSV = DATA_RAW / "fifa_rankings.csv"   # FIFA ranking snapshots
FIXTURES_CSV = DATA_RAW / "wc2026_fixtures.csv" # 2026 group-stage fixture list

# Processed data files
FEATURES_CSV = DATA_PROCESSED / "features.csv"
TEAM_STATS_CSV = DATA_PROCESSED / "team_stats.csv"

# Model artefacts
MODEL_PATH = MODELS_DIR / "xgb_model.pkl"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"

# Ensure directories exist
for _dir in (DATA_RAW, DATA_PROCESSED, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# Tournament Config
# ──────────────────────────────────────────────
NUM_GROUPS = 12
TEAMS_PER_GROUP = 4
GROUPS = list("ABCDEFGHIJKL")

# How many from each group advance
DIRECT_ADVANCE_PER_GROUP = 2          # 1st and 2nd place
BEST_THIRD_ADVANCE = 8               # 8 best 3rd-place teams
TOTAL_KNOCKOUT_TEAMS = NUM_GROUPS * DIRECT_ADVANCE_PER_GROUP + BEST_THIRD_ADVANCE  # 32

# Points system
POINTS_WIN = 3
POINTS_DRAW = 1
POINTS_LOSS = 0

# Tournament name weighting for training
TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 2.0,
    "Copa América": 1.6,
    "UEFA Euro": 1.6,
    "Africa Cup of Nations": 1.4,
    "AFC Asian Cup": 1.4,
    "CONCACAF Gold Cup": 1.3,
    "Confederations Cup": 1.3,
    "Friendly": 0.7,
}

# ──────────────────────────────────────────────
# Model Config
# ──────────────────────────────────────────────
TARGET_CLASSES = {0: "Loss", 1: "Draw", 2: "Win"}  # From home team's perspective
FEATURE_COLS = [
    "team_rank",
    "opp_rank",
    "rank_diff",
    "team_avg_goals_scored_5",
    "team_avg_goals_conceded_5",
    "team_win_rate_5",
    "team_draw_rate_5",
    "opp_avg_goals_scored_5",
    "opp_avg_goals_conceded_5",
    "opp_win_rate_5",
    "h2h_win_rate",
    "h2h_goal_diff",
    "is_neutral",
    "tournament_weight",
]

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """Return a nicely formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s  %(name)s — %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger
