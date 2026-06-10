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
# Legacy single-model path (kept for backward compat with `predict` command)
MODEL_PATH          = MODELS_DIR / "xgb_model.pkl"
# Stage-specific models (produced by `train` command)
MODEL_BASELINE_PATH = MODELS_DIR / "xgb_model_baseline.pkl"  # no draw weighting  → knockout rounds
MODEL_WEIGHTED_PATH = MODELS_DIR / "xgb_model_weighted.pkl"  # draw weight 2×      → group stage
ENCODER_PATH        = MODELS_DIR / "label_encoder.pkl"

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
    "FIFA World Cup qualification": 1.5,
    "UEFA Euro qualification": 1.5,
    "Copa América": 1.6,
    "UEFA Euro": 1.6,
    "Africa Cup of Nations": 1.5,
    "AFC Asian Cup": 1.5,
    "CONCACAF Gold Cup": 1.5,
    "Confederations Cup": 1.5,
    "Friendly": 0.7,
}

# ──────────────────────────────────────────────
# Model Config
# ──────────────────────────────────────────────
TARGET_CLASSES = {0: "Loss", 1: "Draw", 2: "Win"}  # From home team's perspective
FEATURE_COLS = [
    # ── Ranking ──
    "team_rank",
    "team_rank_v2",
    "team_rank_v3",
    "opp_rank",
    "opp_rank_v2",
    "opp_rank_v3",
    "elo_diff",
    "elo_diff_v2",
    "elo_diff_v3",
    "elo_diff_weighted",
    "elo_diff_weighted_v2",
    "elo_diff_weighted_v3",
    # ── Rolling stats (last 5 matches) ──
    "team_avg_goals_scored_5",
    "team_avg_goals_conceded_5",
    "team_win_rate_5",
    "team_draw_rate_5",
    "team_quality_of_opposition_rank_5",
    "opp_avg_goals_scored_5",
    "opp_avg_goals_conceded_5",
    "opp_win_rate_5",
    "opp_quality_of_opposition_rank_5",
    # ── Rolling stats (last 10 matches) — NEW ──
    "team_goal_diff_avg_10",
    "team_clean_sheet_rate_10",
    "team_days_since_last_match",
    "opp_goal_diff_avg_10",
    "opp_clean_sheet_rate_10",
    "opp_days_since_last_match",
    # ── Head-to-head ──
    "h2h_win_rate",
    "h2h_goal_diff",
    # ── Match context ──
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
