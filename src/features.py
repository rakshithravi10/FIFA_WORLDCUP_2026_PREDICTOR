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

    log.info("Computing rolling team stats …")
    team_stats = _compute_rolling_stats(results)

    log.info("Merging rankings …")
    results = _merge_rankings(results, rankings)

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
            return {k: np.nan for k in
                    ["avg_goals_scored_5", "avg_goals_conceded_5",
                     "win_rate_5", "draw_rate_5"]}
        return row.iloc[-1].to_dict()

    def _rank(name: str) -> float:
        sub = rankings_df[rankings_df["country"] == name]
        if sub.empty:
            return 100.0
        if as_of:
            sub = sub[sub["date"] <= as_of]
        return float(sub.sort_values("date").iloc[-1]["rank"]) if not sub.empty else 100.0

    ts = _stats(team)
    os_ = _stats(opponent)
    tr = _rank(team)
    opr = _rank(opponent)
    h2h = _h2h_stats(team, opponent)

    return {
        "team_rank": tr,
        "opp_rank": opr,
        "rank_diff": opr - tr,
        "team_avg_goals_scored_5": ts.get("avg_goals_scored_5", np.nan),
        "team_avg_goals_conceded_5": ts.get("avg_goals_conceded_5", np.nan),
        "team_win_rate_5": ts.get("win_rate_5", np.nan),
        "team_draw_rate_5": ts.get("draw_rate_5", np.nan),
        "opp_avg_goals_scored_5": os_.get("avg_goals_scored_5", np.nan),
        "opp_avg_goals_conceded_5": os_.get("avg_goals_conceded_5", np.nan),
        "opp_win_rate_5": os_.get("win_rate_5", np.nan),
        "h2h_win_rate": h2h["win_rate"],
        "h2h_goal_diff": h2h["goal_diff"],
        "is_neutral": is_neutral,
        "tournament_weight": TOURNAMENT_WEIGHTS.get(tournament, 1.0),
    }


# Cache for H2H — populated during feature building
_H2H_CACHE: dict[tuple[str, str], dict] = {}


def _h2h_stats(team: str, opponent: str) -> dict:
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
        log.warning("Rankings CSV not found — rank features will be set to 100.")
        return pd.DataFrame(columns=["date", "country", "rank", "total_points"])
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date")


# ──────────────────────────────────────────────
# Rolling Stats
# ──────────────────────────────────────────────

def _compute_rolling_stats(results: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized rolling team stats using groupby + shift + rolling.
    Returns a long DataFrame: [team, date, avg_goals_scored_5, ..., win_rate_5]
    Each row contains stats from the 5 matches BEFORE this match (no leakage).
    """
    # Reshape to long form: each match → two rows (home + away perspective)
    home = results.rename(columns={
        "home_team": "team", "away_team": "opponent",
        "home_score": "goals_for", "away_score": "goals_against",
    })[["date", "team", "goals_for", "goals_against"]].copy()

    away = results.rename(columns={
        "away_team": "team", "home_team": "opponent",
        "away_score": "goals_for", "home_score": "goals_against",
    })[["date", "team", "goals_for", "goals_against"]].copy()

    long_df = pd.concat([home, away], ignore_index=True).sort_values(["team", "date"])
    long_df["win"]  = (long_df["goals_for"] > long_df["goals_against"]).astype(float)
    long_df["draw"] = (long_df["goals_for"] == long_df["goals_against"]).astype(float)

    # Rolling over last 5 matches — shift(1) so current match is excluded
    grp = long_df.groupby("team", sort=False)
    w = 5
    long_df["avg_goals_scored_5"]   = grp["goals_for"].transform(
        lambda s: s.shift(1).rolling(w, min_periods=1).mean()
    )
    long_df["avg_goals_conceded_5"] = grp["goals_against"].transform(
        lambda s: s.shift(1).rolling(w, min_periods=1).mean()
    )
    long_df["win_rate_5"]  = grp["win"].transform(
        lambda s: s.shift(1).rolling(w, min_periods=1).mean()
    )
    long_df["draw_rate_5"] = grp["draw"].transform(
        lambda s: s.shift(1).rolling(w, min_periods=1).mean()
    )

    # For the very first match of each team, shift(1) gives NaN — keep as NaN
    stat_cols = ["avg_goals_scored_5", "avg_goals_conceded_5", "win_rate_5", "draw_rate_5"]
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
    """Attach nearest-prior FIFA rank to each team in each match."""
    if rankings.empty:
        results["home_rank"] = 100
        results["away_rank"] = 100
        return results

    # Build a lookup: for each team, sorted ranking history
    rank_lookup: dict[str, pd.DataFrame] = {}
    for team, grp in rankings.groupby("country"):
        rank_lookup[team] = grp.sort_values("date")[["date", "rank"]].reset_index(drop=True)

    def _get_rank(team: str, match_date) -> float:
        if team not in rank_lookup:
            return 100.0
        tbl = rank_lookup[team]
        prior = tbl[tbl["date"] <= match_date]
        if prior.empty:
            return float(tbl.iloc[0]["rank"])
        return float(prior.iloc[-1]["rank"])

    results["home_rank"] = results.apply(
        lambda r: _get_rank(r["home_team"], r["date"]), axis=1
    )
    results["away_rank"] = results.apply(
        lambda r: _get_rank(r["away_team"], r["date"]), axis=1
    )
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
    df = df.rename(columns={"home_rank": "team_rank", "away_rank": "opp_rank"})
    df["rank_diff"] = df["opp_rank"] - df["team_rank"]

    # Use the neutral column (already converted to 0/1 in _load_results)
    df["is_neutral"] = df.get("neutral", 1).fillna(1).astype(int)

    # ── Prepare rolling stats for merge_asof ──
    stat_cols = ["avg_goals_scored_5", "avg_goals_conceded_5", "win_rate_5", "draw_rate_5"]
    ts = team_stats[["team", "date"] + stat_cols].copy().sort_values("date")

    # Home team stats
    home_ts = ts.rename(columns={
        "team": "home_team",
        "avg_goals_scored_5":  "team_avg_goals_scored_5",
        "avg_goals_conceded_5": "team_avg_goals_conceded_5",
        "win_rate_5":  "team_win_rate_5",
        "draw_rate_5": "team_draw_rate_5",
    })
    df = pd.merge_asof(
        df, home_ts,
        on="date", by="home_team",
        direction="backward",
    )

    # Away team stats
    away_ts = ts.rename(columns={
        "team": "away_team",
        "avg_goals_scored_5":  "opp_avg_goals_scored_5",
        "avg_goals_conceded_5": "opp_avg_goals_conceded_5",
        "win_rate_5":  "opp_win_rate_5",
        "draw_rate_5": "opp_draw_rate_5",
    })
    df = pd.merge_asof(
        df, away_ts,
        on="date", by="away_team",
        direction="backward",
    )

    # ── Fill defaults for teams with no prior stats ──
    for col, default in [
        ("team_avg_goals_scored_5", 1.2), ("team_avg_goals_conceded_5", 1.2),
        ("team_win_rate_5", 0.35),        ("team_draw_rate_5", 0.25),
        ("opp_avg_goals_scored_5", 1.2),  ("opp_avg_goals_conceded_5", 1.2),
        ("opp_win_rate_5", 0.35),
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

    for (team, opp), grp in combined.groupby(["team", "opponent"]):
        n = len(grp)
        wins = ((grp["gf"] > grp["ga"]).sum())
        avg_gd = float((grp["gf"] - grp["ga"]).mean())
        h2h[(team, opp)] = {"win_rate": wins / n, "goal_diff": avg_gd}

    return h2h
