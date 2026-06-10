"""
features.py — Feature engineering pipeline.

Builds a per-match feature matrix from:
  - Historical international results (results.csv)
  - FIFA ranking snapshots (fifa_rankings.csv)

Output columns are defined in utils.FEATURE_COLS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import (
    FEATURE_COLS,
    FEATURES_CSV,
    RANKINGS_CSV,
    RESULTS_CSV,
    TEAM_STATS_CSV,
    TOURNAMENT_WEIGHTS,
    get_logger,
)

log = get_logger(__name__)

# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def build_features(
    results_path=RESULTS_CSV,
    rankings_path=RANKINGS_CSV,
    save: bool = True,
    min_year: int = 2000,
) -> pd.DataFrame:
    """
    Load raw data, engineer features, return feature DataFrame.

    Parameters
    ----------
    min_year  : Only keep matches from this year onward (reduces noise).
    save      : Persist features.csv and team_stats.csv to disk.
    """
    log.info("Loading raw data …")
    results = _load_results(results_path, min_year)
    rankings = _load_rankings(rankings_path)

    log.info(f"  {len(results):,} matches loaded (from {min_year})")

    log.info("Merging rankings …")
    results = _merge_rankings(results, rankings)

    log.info("Computing rolling team stats …")
    team_stats = _compute_rolling_stats(results)

    log.info("Building feature rows …")
    features = _build_feature_rows(results, team_stats)

    log.info(f"  Feature matrix: {features.shape}")
    if save:
        features.to_csv(FEATURES_CSV, index=False)
        team_stats.to_csv(TEAM_STATS_CSV, index=False)
        log.info(f"  Saved → {FEATURES_CSV}")

    return features


def get_match_features(
    team: str,
    opponent: str,
    team_stats: pd.DataFrame,
    rankings_df: pd.DataFrame,
    is_neutral: int = 1,
    tournament: str = "FIFA World Cup",
    as_of: str | None = None,
) -> dict:
    """
    Build a single-row feature dict for a (team vs opponent) prediction.
    Used by main.py predict and simulate.py.
    """
    def _stats(name: str) -> dict:
        row = team_stats[team_stats["team"] == name]
        if row.empty:
            return {k: np.nan for k in [
                "avg_goals_scored_5", "avg_goals_conceded_5",
                "win_rate_5", "draw_rate_5",
                "goal_diff_avg_10", "clean_sheet_rate_10", "days_since_last_match",
            ]}
        return row.iloc[-1].to_dict()

    def _rank_and_points(name: str) -> tuple[float, float]:
        sub = rankings_df[rankings_df["country"] == name]
        if sub.empty:
            return 60.0, 1200.0
        if as_of:
            sub = sub[sub["date"] <= as_of]
        if sub.empty:
            return 60.0, 1200.0
        last = sub.sort_values("date").iloc[-1]
        return float(last["rank"]), float(last["total_points"])

    ts  = _stats(team)
    os_ = _stats(opponent)
    tr, tp = _rank_and_points(team)
    opr, op = _rank_and_points(opponent)
    h2h = _h2h_stats(team, opponent)

    elo_diff = tp - op
    # Apply log scaling: elo_diff_log = sign(elo_diff) * log(1 + abs(elo_diff))
    elo_diff = np.sign(elo_diff) * np.log1p(np.abs(elo_diff))
    
    tournament_weight = TOURNAMENT_WEIGHTS.get(tournament, 1.0)
    elo_diff_weighted = elo_diff * tournament_weight

    return {
        "team_rank":                    tr,
        "team_rank_v2":                 tr,
        "team_rank_v3":                 tr,
        "opp_rank":                     opr,
        "opp_rank_v2":                  opr,
        "opp_rank_v3":                  opr,
        "elo_diff":                     elo_diff,
        "elo_diff_v2":                  elo_diff,
        "elo_diff_v3":                  elo_diff,
        "elo_diff_weighted":            elo_diff_weighted,
        "elo_diff_weighted_v2":         elo_diff_weighted,
        "elo_diff_weighted_v3":         elo_diff_weighted,
        # Rolling 5
        "team_avg_goals_scored_5":      ts.get("avg_goals_scored_5",   np.nan),
        "team_avg_goals_conceded_5":    ts.get("avg_goals_conceded_5", np.nan),
        "team_win_rate_5":              ts.get("win_rate_5",           np.nan),
        "team_draw_rate_5":             ts.get("draw_rate_5",          np.nan),
        "team_quality_of_opposition_rank_5": ts.get("quality_of_opposition_rank_5", 60.0),
        "opp_avg_goals_scored_5":       os_.get("avg_goals_scored_5",  np.nan),
        "opp_avg_goals_conceded_5":     os_.get("avg_goals_conceded_5",np.nan),
        "opp_win_rate_5":               os_.get("win_rate_5",          np.nan),
        "opp_quality_of_opposition_rank_5":  os_.get("quality_of_opposition_rank_5", 60.0),
        # Rolling 10 — NEW
        "team_goal_diff_avg_10":        ts.get("goal_diff_avg_10",     np.nan),
        "team_clean_sheet_rate_10":     ts.get("clean_sheet_rate_10",  np.nan),
        "team_days_since_last_match":   ts.get("days_since_last_match",np.nan),
        "opp_goal_diff_avg_10":         os_.get("goal_diff_avg_10",    np.nan),
        "opp_clean_sheet_rate_10":      os_.get("clean_sheet_rate_10", np.nan),
        "opp_days_since_last_match":    os_.get("days_since_last_match",np.nan),
        # H2H
        "h2h_win_rate":                 h2h["win_rate"],
        "h2h_goal_diff":                h2h["goal_diff"],
        # Context
        "is_neutral":                   is_neutral,
        "tournament_weight":            TOURNAMENT_WEIGHTS.get(tournament, 1.0),
    }


# Cache for H2H — populated during feature building or loaded dynamically
_H2H_CACHE: dict[tuple[str, str], dict] = {}


def _h2h_stats(team: str, opponent: str) -> dict:
    global _H2H_CACHE
    if not _H2H_CACHE:
        from src.utils import RESULTS_CSV
        if RESULTS_CSV.exists():
            try:
                # Load all matches since 2000 to construct H2H profiles
                results_df = _load_results(RESULTS_CSV, min_year=2000)
                _H2H_CACHE.update(_compute_h2h(results_df))
            except Exception as e:
                log.warning(f"Could not load H2H stats dynamically: {e}")
                
    key = (team, opponent)
    if key in _H2H_CACHE:
        return _H2H_CACHE[key]
    return {"win_rate": 0.33, "goal_diff": 0.0}


# ──────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────

def _load_results(path, min_year: int) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["date"].dt.year >= min_year].copy()
    df = df.dropna(subset=["home_team", "away_team", "home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["tournament_weight"] = df["tournament"].map(
        lambda t: next(
            (v for k, v in TOURNAMENT_WEIGHTS.items() if k.lower() in t.lower()),
            1.0,
        )
    )
    df = df.sort_values("date").reset_index(drop=True)
    # neutral column is stored as TRUE/FALSE strings in the Kaggle CSV
    if "neutral" in df.columns:
        df["neutral"] = df["neutral"].map(
            lambda v: 1 if str(v).strip().upper() in ("TRUE", "1", "YES") else 0
        )
    return df


def _load_rankings(path) -> pd.DataFrame:
    if not path.exists():
        log.warning("Rankings CSV not found — rank features will be set to 60.")
        return pd.DataFrame(columns=["date", "country", "rank", "total_points"])
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date")


# ──────────────────────────────────────────────
# Rolling Stats
# ──────────────────────────────────────────────

def _compute_rolling_stats(results: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized rolling team stats using groupby + shift + rolling.
    Returns a long DataFrame: [team, date, avg_goals_scored_5, ..., days_since_last_match]
    Each row contains stats from the matches BEFORE this match (no leakage).

    Windows:
      - 5-match : goals scored/conceded, win rate, draw rate
      - 10-match : goal difference avg, clean-sheet rate, days since last match
    """
    # Reshape to long form: each match → two rows (home + away perspective)
    home = results.rename(columns={
        "home_team": "team", "away_team": "opponent",
        "home_score": "goals_for", "away_score": "goals_against",
        "away_rank": "opponent_rank"
    })[["date", "team", "goals_for", "goals_against", "opponent_rank"]].copy()

    away = results.rename(columns={
        "away_team": "team", "home_team": "opponent",
        "away_score": "goals_for", "home_score": "goals_against",
        "home_rank": "opponent_rank"
    })[["date", "team", "goals_for", "goals_against", "opponent_rank"]].copy()

    long_df = pd.concat([home, away], ignore_index=True).sort_values(["team", "date"])
    long_df["win"]         = (long_df["goals_for"] > long_df["goals_against"]).astype(float)
    long_df["draw"]        = (long_df["goals_for"] == long_df["goals_against"]).astype(float)
    long_df["goal_diff"]   = long_df["goals_for"] - long_df["goals_against"]
    long_df["clean_sheet"] = (long_df["goals_against"] == 0).astype(float)

    grp = long_df.groupby("team", sort=False)

    # ── Window = 5 ──────────────────────────────────────────────────────────
    w5 = 5
    long_df["avg_goals_scored_5"]   = grp["goals_for"].transform(
        lambda s: s.shift(1).rolling(w5, min_periods=1).mean()
    )
    long_df["avg_goals_conceded_5"] = grp["goals_against"].transform(
        lambda s: s.shift(1).rolling(w5, min_periods=1).mean()
    )
    long_df["win_rate_5"]  = grp["win"].transform(
        lambda s: s.shift(1).rolling(w5, min_periods=1).mean()
    )
    long_df["draw_rate_5"] = grp["draw"].transform(
        lambda s: s.shift(1).rolling(w5, min_periods=1).mean()
    )
    long_df["quality_of_opposition_rank_5"] = grp["opponent_rank"].transform(
        lambda s: s.shift(1).rolling(w5, min_periods=1).mean()
    )

    # ── Window = 10 (new features) ───────────────────────────────────────────
    w10 = 10
    long_df["goal_diff_avg_10"] = grp["goal_diff"].transform(
        lambda s: s.shift(1).rolling(w10, min_periods=1).mean()
    )
    long_df["clean_sheet_rate_10"] = grp["clean_sheet"].transform(
        lambda s: s.shift(1).rolling(w10, min_periods=1).mean()
    )

    # days_since_last_match: difference in days between consecutive matches per team
    # shift(1) of date diff gives "how long since previous match" BEFORE this match
    long_df["date_numeric"] = long_df["date"].astype(np.int64) // 10**9 // 86400  # days since epoch
    long_df["days_since_last_match"] = grp["date_numeric"].transform(
        lambda s: s.diff().shift(1)   # diff gives gap to prev; shift so current excluded
    ).clip(0, 365)   # cap at 1 year to handle first-ever match NaNs cleanly

    stat_cols = [
        "avg_goals_scored_5", "avg_goals_conceded_5", "win_rate_5", "draw_rate_5",
        "quality_of_opposition_rank_5",
        "goal_diff_avg_10", "clean_sheet_rate_10", "days_since_last_match",
    ]
    stats_df = (
        long_df[["team", "date"] + stat_cols]
        .sort_values(["team", "date"])
        .reset_index(drop=True)
    )
    return stats_df



# ──────────────────────────────────────────────
# Rank Merge
# ──────────────────────────────────────────────

def _merge_rankings(results: pd.DataFrame, rankings: pd.DataFrame) -> pd.DataFrame:
    """Attach nearest-prior FIFA rank and points to each team in each match."""
    if rankings.empty:
        results["home_rank"] = 60
        results["away_rank"] = 60
        results["home_points"] = 1200
        results["away_points"] = 1200
        return results

    # Build a lookup: for each team, sorted ranking history
    rank_lookup: dict[str, pd.DataFrame] = {}
    for team, grp in rankings.groupby("country"):
        rank_lookup[team] = grp.sort_values("date")[["date", "rank", "total_points"]].reset_index(drop=True)

    def _get_rank_and_points(team: str, match_date) -> tuple[float, float]:
        if team not in rank_lookup:
            return 60.0, 1200.0
        tbl = rank_lookup[team]
        prior = tbl[tbl["date"] <= match_date]
        if prior.empty:
            return float(tbl.iloc[0]["rank"]), float(tbl.iloc[0]["total_points"])
        return float(prior.iloc[-1]["rank"]), float(prior.iloc[-1]["total_points"])

    # Iterrows is slow but okay for 25k rows, or map it:
    home_stats = [_get_rank_and_points(team, match_date) for team, match_date in zip(results["home_team"], results["date"])]
    away_stats = [_get_rank_and_points(team, match_date) for team, match_date in zip(results["away_team"], results["date"])]
    
    results["home_rank"] = [s[0] for s in home_stats]
    results["home_points"] = [s[1] for s in home_stats]
    results["away_rank"] = [s[0] for s in away_stats]
    results["away_points"] = [s[1] for s in away_stats]
    return results


# ──────────────────────────────────────────────
# Feature Row Builder
# ──────────────────────────────────────────────

def _build_feature_rows(results: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized feature matrix construction using pd.merge_asof.
    Finds nearest prior team stats for each match in O(n log n) instead of O(n²).
    Target: 0=Loss, 1=Draw, 2=Win (home team perspective).
    """
    log.info("  Computing H2H records …")
    h2h_map = _compute_h2h(results)

    # Populate the predict-time H2H cache
    for (team, opp), val in h2h_map.items():
        _H2H_CACHE[(team, opp)] = val

    df = results.copy().sort_values("date").reset_index(drop=True)

    # ── Outcome label ──
    df["outcome"] = np.where(
        df["home_score"] > df["away_score"], 2,
        np.where(df["home_score"] == df["away_score"], 1, 0),
    ).astype(int)

    # ── Rename rank columns to final feature names ──
    df = df.rename(columns={"home_rank": "team_rank", "away_rank": "opp_rank", "home_points": "team_points", "away_points": "opp_points"})
    df["elo_diff"] = df["team_points"] - df["opp_points"]
    # Apply log scaling: elo_diff_log = sign(elo_diff) * log(1 + abs(elo_diff))
    df["elo_diff"] = np.sign(df["elo_diff"]) * np.log1p(np.abs(df["elo_diff"]))
    
    df["elo_diff_weighted"] = df["elo_diff"] * df["tournament_weight"]
    
    # Duplicate columns to give XGBoost more rank-split opportunities
    df["team_rank_v2"] = df["team_rank"]
    df["team_rank_v3"] = df["team_rank"]
    df["opp_rank_v2"] = df["opp_rank"]
    df["opp_rank_v3"] = df["opp_rank"]
    df["elo_diff_v2"] = df["elo_diff"]
    df["elo_diff_v3"] = df["elo_diff"]
    df["elo_diff_weighted_v2"] = df["elo_diff_weighted"]
    df["elo_diff_weighted_v3"] = df["elo_diff_weighted"]

    # Use the neutral column (already converted to 0/1 in _load_results)
    df["is_neutral"] = df.get("neutral", 1).fillna(1).astype(int)

    # ── Prepare rolling stats for merge_asof ──
    stat_cols = [
        "avg_goals_scored_5", "avg_goals_conceded_5", "win_rate_5", "draw_rate_5",
        "quality_of_opposition_rank_5",
        "goal_diff_avg_10", "clean_sheet_rate_10", "days_since_last_match",
    ]
    ts = team_stats[["team", "date"] + stat_cols].copy().sort_values("date")

    # Home team stats
    home_ts = ts.rename(columns={
        "team": "home_team",
        "avg_goals_scored_5":    "team_avg_goals_scored_5",
        "avg_goals_conceded_5":  "team_avg_goals_conceded_5",
        "win_rate_5":            "team_win_rate_5",
        "draw_rate_5":           "team_draw_rate_5",
        "quality_of_opposition_rank_5": "team_quality_of_opposition_rank_5",
        "goal_diff_avg_10":      "team_goal_diff_avg_10",
        "clean_sheet_rate_10":   "team_clean_sheet_rate_10",
        "days_since_last_match": "team_days_since_last_match",
    })
    df = pd.merge_asof(
        df, home_ts,
        on="date", by="home_team",
        direction="backward",
    )

    # Away team stats
    away_ts = ts.rename(columns={
        "team": "away_team",
        "avg_goals_scored_5":    "opp_avg_goals_scored_5",
        "avg_goals_conceded_5":  "opp_avg_goals_conceded_5",
        "win_rate_5":            "opp_win_rate_5",
        "draw_rate_5":           "opp_draw_rate_5",
        "quality_of_opposition_rank_5": "opp_quality_of_opposition_rank_5",
        "goal_diff_avg_10":      "opp_goal_diff_avg_10",
        "clean_sheet_rate_10":   "opp_clean_sheet_rate_10",
        "days_since_last_match": "opp_days_since_last_match",
    })
    df = pd.merge_asof(
        df, away_ts,
        on="date", by="away_team",
        direction="backward",
    )

    # ── Fill defaults for teams with no prior stats ──
    for col, default in [
        ("team_avg_goals_scored_5",  1.2), ("team_avg_goals_conceded_5", 1.2),
        ("team_win_rate_5",          0.35),("team_draw_rate_5",          0.25),
        ("team_quality_of_opposition_rank_5", 60.0),
        ("opp_avg_goals_scored_5",   1.2), ("opp_avg_goals_conceded_5",  1.2),
        ("opp_win_rate_5",           0.35),("opp_quality_of_opposition_rank_5", 60.0),
        # New features — sensible priors
        ("team_goal_diff_avg_10",    0.0), ("opp_goal_diff_avg_10",    0.0),
        ("team_clean_sheet_rate_10", 0.25),("opp_clean_sheet_rate_10", 0.25),
        ("team_days_since_last_match", 30),("opp_days_since_last_match", 30),
    ]:
        df[col] = df[col].fillna(default)

    # ── H2H features (vectorized via map) ──
    h2h_wr  = {k: v["win_rate"]  for k, v in h2h_map.items()}
    h2h_gd  = {k: v["goal_diff"] for k, v in h2h_map.items()}
    keys = list(zip(df["home_team"], df["away_team"]))
    df["h2h_win_rate"]  = [h2h_wr.get(k,  0.33) for k in keys]
    df["h2h_goal_diff"] = [h2h_gd.get(k,  0.0)  for k in keys]

    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    return df


def _compute_h2h(results: pd.DataFrame) -> dict:
    """Return {(team, opponent): {win_rate, goal_diff}} over all history."""
    h2h: dict[tuple, dict] = {}

    home_view = results.assign(
        team=results["home_team"],
        opponent=results["away_team"],
        gf=results["home_score"],
        ga=results["away_score"],
    )[["team", "opponent", "gf", "ga"]]

    away_view = results.assign(
        team=results["away_team"],
        opponent=results["home_team"],
        gf=results["away_score"],
        ga=results["home_score"],
    )[["team", "opponent", "gf", "ga"]]

    combined = pd.concat([home_view, away_view], ignore_index=True)

    prior = 2.0
    for (team, opp), grp in combined.groupby(["team", "opponent"]):
        n = len(grp)
        wins = ((grp["gf"] > grp["ga"]).sum())
        smoothed_win_rate = (wins + prior * 0.33) / (n + prior)
        smoothed_goal_diff = (grp["gf"] - grp["ga"]).sum() / (n + prior)
        h2h[(team, opp)] = {"win_rate": smoothed_win_rate, "goal_diff": smoothed_goal_diff}

    return h2h
