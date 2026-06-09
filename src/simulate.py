"""
simulate.py — Monte Carlo tournament bracket simulator.

Runs N complete 2026 WC simulations and aggregates probabilities.

Usage:
    python main.py simulate [--n 10000]
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from src.features import get_match_features
from src.train import load_model, predict_match
from src.utils import (
    BEST_THIRD_ADVANCE,
    DIRECT_ADVANCE_PER_GROUP,
    FIXTURES_CSV,
    GROUPS,
    NUM_GROUPS,
    POINTS_DRAW,
    POINTS_LOSS,
    POINTS_WIN,
    RANKINGS_CSV,
    TEAM_STATS_CSV,
    get_logger,
)

console = Console()
log = get_logger(__name__)

# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def run_simulation(
    n_simulations: int = 10_000,
    live_fixtures: bool = False,
) -> dict[str, dict[str, float]]:
    """
    Run N Monte Carlo simulations of the 2026 WC.

    Returns
    -------
    {
      "Brazil": {
          "win_tournament": 0.24,
          "reach_final": 0.41,
          ...
      },
      ...
    }
    """
    log.info("Loading model, fixtures, and team stats …")
    model = load_model()
    fixtures_df = _load_fixtures(live_fixtures)
    team_stats, rankings_df = _load_support_data()

    # Identify groups and their teams
    group_map = _build_group_map(fixtures_df)
    all_teams = [t for teams in group_map.values() for t in teams]

    # ── Precompute pairwise probabilities (one batch call per unique pair) ──
    log.info("Precomputing pairwise match probabilities …")
    prob_table = _precompute_probabilities(all_teams, model, team_stats, rankings_df)
    log.info(f"  {len(prob_table):,} matchup probabilities cached.")

    # Counters
    stage_counts: dict[str, dict[str, int]] = {
        team: defaultdict(int) for team in all_teams
    }

    log.info(f"Running {n_simulations:,} tournament simulations …")

    rng = np.random.default_rng(42)

    for _ in range(n_simulations):
        # ── Group Stage ──
        group_results = {}
        for grp, teams in group_map.items():
            standings = _simulate_group_fast(
                grp, teams, fixtures_df, prob_table, rng
            )
            group_results[grp] = standings

        # ── Determine 32 qualifiers ──
        qualifiers = _select_qualifiers(group_results)
        qualifier_set = set(qualifiers)

        # Track group-stage exits
        for team in all_teams:
            if team not in qualifier_set:
                stage_counts[team]["exit_group"] += 1

        # ── Knockout Rounds: R32 (16 games) → R16 → QF → SF → Final ──
        r32_bracket = _build_r32_bracket(group_results, qualifiers)
        round_names = ["reach_r32", "reach_r16", "reach_quarters", "reach_semi", "reach_final", "win_tournament"]
        current_bracket = r32_bracket

        for round_name in round_names:
            winners = _simulate_knockout_round_fast(
                current_bracket, prob_table, rng
            )
            for team in winners:
                stage_counts[team][round_name] += 1
            if len(winners) < 2:
                break
            current_bracket = list(zip(winners[::2], winners[1::2]))

    # ── Aggregate ──
    results: dict[str, dict[str, float]] = {}
    for team in all_teams:
        c = stage_counts[team]
        w   = c["win_tournament"]
        fin = c["reach_final"]    + w
        sf  = c["reach_semi"]     + fin
        qf  = c["reach_quarters"] + sf
        r16 = c["reach_r16"]      + qf
        r32 = c["reach_r32"]      + r16
        results[team] = {
            "win_tournament":  w   / n_simulations,
            "reach_final":     fin / n_simulations,
            "reach_semi":      sf  / n_simulations,
            "reach_quarters":  qf  / n_simulations,
            "reach_r16":       r16 / n_simulations,
            "reach_r32":       r32 / n_simulations,
            "exit_group":      c["exit_group"] / n_simulations,
        }

    return results





def print_simulation_results(results: dict[str, dict[str, float]], top_n: int = 32):
    """Pretty-print simulation results sorted by tournament win probability."""
    sorted_teams = sorted(results.items(), key=lambda x: x[1]["win_tournament"], reverse=True)[:top_n]

    table = Table(
        title="🏆 FIFA World Cup 2026 — Monte Carlo Simulation Results",
        style="bold",
        header_style="bold magenta",
    )
    table.add_column("Rank",       justify="center", style="dim")
    table.add_column("Team",       style="bold white")
    table.add_column("Win 🏆",     justify="right",  style="bold yellow")
    table.add_column("Final",      justify="right",  style="green")
    table.add_column("Semi",       justify="right",  style="cyan")
    table.add_column("QF",         justify="right",  style="blue")
    table.add_column("R16",        justify="right",  style="blue")
    table.add_column("Exit Groups",justify="right",  style="red")

    for rank, (team, probs) in enumerate(sorted_teams, 1):
        table.add_row(
            str(rank),
            team,
            f"{probs['win_tournament']*100:.1f}%",
            f"{probs['reach_final']*100:.1f}%",
            f"{probs['reach_semi']*100:.1f}%",
            f"{probs['reach_quarters']*100:.1f}%",
            f"{probs['reach_r16']*100:.1f}%",
            f"{probs['exit_group']*100:.1f}%",
        )

    console.print(table)


# ──────────────────────────────────────────────
# Precomputed probability table
# ──────────────────────────────────────────────

def _precompute_probabilities(
    teams: list[str],
    model,
    team_stats: pd.DataFrame,
    rankings_df: pd.DataFrame,
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """
    Compute (p_win, p_draw, p_loss) for every ordered pair (A, B) in one
    batch model.predict_proba() call. Returns a dict keyed by (home, away).
    """
    pairs = [(a, b) for a in teams for b in teams if a != b]

    rows = []
    for home, away in pairs:
        feats = get_match_features(
            home, away, team_stats, rankings_df,
            is_neutral=1, tournament="FIFA World Cup"
        )
        rows.append(feats)

    from src.utils import FEATURE_COLS
    feat_df = pd.DataFrame(rows)[FEATURE_COLS].fillna(0)
    proba = model.predict_proba(feat_df)  # shape (n_pairs, 3): [P(L), P(D), P(W)]

    prob_table: dict[tuple[str, str], tuple[float, float, float]] = {}
    for (home, away), p in zip(pairs, proba):
        prob_table[(home, away)] = (float(p[2]), float(p[1]), float(p[0]))  # (win, draw, loss)

    return prob_table


def _simulate_group_fast(
    group: str,
    teams: list[str],
    fixtures_df: pd.DataFrame,
    prob_table: dict,
    rng: np.random.Generator,
) -> list[str]:
    """
    Simulate a group stage using precomputed probability table.
    Returns teams sorted by pts → GD → GF.
    """
    stats = {t: {"pts": 0, "gf": 0, "ga": 0, "gd": 0} for t in teams}
    group_fixtures = fixtures_df[fixtures_df["group"] == group]

    matchups = [(teams[i], teams[j]) for i in range(4) for j in range(i + 1, 4)]

    for home, away in matchups:
        # Check if already played
        played_row = group_fixtures[
            ((group_fixtures["home_team"] == home) & (group_fixtures["away_team"] == away)) |
            ((group_fixtures["home_team"] == away) & (group_fixtures["away_team"] == home))
        ]
        if not played_row.empty and bool(played_row.iloc[0].get("played", False)):
            row = played_row.iloc[0]
            hs = int(row["home_score"]) if row["home_team"] == home else int(row["away_score"])
            as_ = int(row["away_score"]) if row["home_team"] == home else int(row["home_score"])
        else:
            # Simulate using precomputed probs
            p_win, p_draw, p_loss = prob_table.get((home, away), (0.35, 0.25, 0.40))
            outcome = rng.choice(["W", "D", "L"], p=[p_win, p_draw, p_loss])
            home_xg = max(0.3, 1.3 + (p_win - p_loss) * 1.5)
            away_xg = max(0.3, 1.3 - (p_win - p_loss) * 1.5)
            if outcome == "W":
                hs = max(1, rng.poisson(home_xg))
                as_ = rng.poisson(away_xg)
                if hs <= as_:
                    as_ = hs - 1
            elif outcome == "D":
                g = rng.poisson(1.1)
                hs = as_ = int(g)
            else:
                hs = rng.poisson(home_xg)
                as_ = max(1, rng.poisson(away_xg))
                if as_ <= hs:
                    hs = as_ - 1

        stats[home]["gf"] += hs; stats[home]["ga"] += as_; stats[home]["gd"] += hs - as_
        stats[away]["gf"] += as_; stats[away]["ga"] += hs;  stats[away]["gd"] += as_ - hs

        if hs > as_:
            stats[home]["pts"] += POINTS_WIN
        elif hs == as_:
            stats[home]["pts"] += POINTS_DRAW
            stats[away]["pts"] += POINTS_DRAW
        else:
            stats[away]["pts"] += POINTS_WIN

    return sorted(teams, key=lambda t: (stats[t]["pts"], stats[t]["gd"], stats[t]["gf"]), reverse=True)


def _simulate_knockout_round_fast(
    bracket: list[tuple[str, str]],
    prob_table: dict,
    rng: np.random.Generator,
) -> list[str]:
    """Simulate one knockout round using precomputed probabilities."""
    winners = []
    for home, away in bracket:
        p_win, p_draw, p_loss = prob_table.get((home, away), (0.35, 0.25, 0.40))
        outcome = rng.choice(["home", "draw", "away"], p=[p_win, p_draw, p_loss])
        if outcome == "home":
            winners.append(home)
        elif outcome == "away":
            winners.append(away)
        else:
            # Extra time: squeeze the draw probability
            p_et = p_draw * 0.2
            total = p_win + p_loss + p_et
            et_outcome = rng.choice(
                ["home", "draw", "away"],
                p=[(p_win + p_draw * 0.4) / total,
                   p_et / total,
                   (p_loss + p_draw * 0.4) / total],
            )
            if et_outcome == "home":
                winners.append(home)
            elif et_outcome == "away":
                winners.append(away)
            else:
                winners.append(rng.choice([home, away]))  # penalties
    return winners


# ──────────────────────────────────────────────
# Group Stage Simulation (model-based, kept for reference)
# ──────────────────────────────────────────────

def _simulate_group(
    group: str,
    teams: list[str],
    fixtures_df: pd.DataFrame,
    model,
    team_stats: pd.DataFrame,
    rankings_df: pd.DataFrame,
) -> list[str]:
    """
    Simulate all unplayed matches in a group.
    Returns teams sorted by: points → GD → GF → H2H.
    """
    stats = {t: {"pts": 0, "gf": 0, "ga": 0, "gd": 0} for t in teams}
    h2h_pts: dict[tuple, int] = defaultdict(int)

    # Get group fixtures
    group_fixtures = fixtures_df[fixtures_df["group"] == group]

    # Process each match
    matchups = [(teams[i], teams[j]) for i in range(4) for j in range(i + 1, 4)]

    for home, away in matchups:
        # Check if already played
        played_row = group_fixtures[
            ((group_fixtures["home_team"] == home) & (group_fixtures["away_team"] == away)) |
            ((group_fixtures["home_team"] == away) & (group_fixtures["away_team"] == home))
        ]
        if not played_row.empty and bool(played_row.iloc[0].get("played", False)):
            row = played_row.iloc[0]
            if row["home_team"] == home:
                hs, as_ = int(row["home_score"]), int(row["away_score"])
            else:
                hs, as_ = int(row["away_score"]), int(row["home_score"])
        else:
            # Simulate via model
            hs, as_ = _simulate_score(home, away, model, team_stats, rankings_df)

        # Update standings
        stats[home]["gf"] += hs
        stats[home]["ga"] += as_
        stats[home]["gd"] += hs - as_
        stats[away]["gf"] += as_
        stats[away]["ga"] += hs
        stats[away]["gd"] += as_ - hs

        if hs > as_:
            stats[home]["pts"] += POINTS_WIN
            h2h_pts[(home, away)] += POINTS_WIN
        elif hs == as_:
            stats[home]["pts"] += POINTS_DRAW
            stats[away]["pts"] += POINTS_DRAW
            h2h_pts[(home, away)] += POINTS_DRAW
            h2h_pts[(away, home)] += POINTS_DRAW
        else:
            stats[away]["pts"] += POINTS_WIN
            h2h_pts[(away, home)] += POINTS_WIN

    # Sort: pts → GD → GF → H2H
    def sort_key(team):
        s = stats[team]
        return (s["pts"], s["gd"], s["gf"])

    ranked = sorted(teams, key=sort_key, reverse=True)
    return ranked


def _simulate_score(
    home: str,
    away: str,
    model,
    team_stats: pd.DataFrame,
    rankings_df: pd.DataFrame,
) -> tuple[int, int]:
    """
    Get model probabilities and sample a plausible scoreline.
    Uses a Poisson goal model calibrated to WC averages (~2.5 goals/game).
    """
    feats = get_match_features(
        home, away, team_stats, rankings_df,
        is_neutral=1, tournament="FIFA World Cup"
    )
    probs = predict_match(model, feats)  # {Win, Draw, Loss}
    p_home_win = probs["Win"]
    p_draw = probs["Draw"]
    p_away_win = probs["Loss"]

    # Expected goals: blend model strength signal with WC average
    home_xg = max(0.3, 1.3 + (p_home_win - p_away_win) * 1.5)
    away_xg = max(0.3, 1.3 - (p_home_win - p_away_win) * 1.5)

    # Sample from Poisson
    rng = np.random.default_rng()
    max_attempts = 50
    for _ in range(max_attempts):
        hs = rng.poisson(home_xg)
        as_ = rng.poisson(away_xg)
        outcome = 2 if hs > as_ else (1 if hs == as_ else 0)
        # Accept if outcome matches the modal predicted outcome, with some randomness
        r = rng.random()
        if outcome == 2 and r < p_home_win:
            return int(hs), int(as_)
        elif outcome == 1 and r < p_draw:
            return int(hs), int(as_)
        elif outcome == 0 and r < p_away_win:
            return int(hs), int(as_)

    # Fallback: just sample outcome directly
    outcome_draw = rng.choice([2, 1, 0], p=[p_home_win, p_draw, p_away_win])
    if outcome_draw == 2:
        return max(1, rng.poisson(1.5)), rng.poisson(0.8)
    elif outcome_draw == 1:
        g = rng.poisson(1.1)
        return int(g), int(g)
    else:
        return rng.poisson(0.8), max(1, rng.poisson(1.5))


# ──────────────────────────────────────────────
# Qualifier Selection (best 8 third-place teams)
# ──────────────────────────────────────────────

def _select_qualifiers(group_results: dict[str, list[str]]) -> list[str]:
    """
    Select 32 teams: top 2 per group (24 teams) + best 8 third-place finishers.
    Returns list of 32 qualified team names.
    """
    qualifiers = []
    third_place = []

    for grp, ranked in group_results.items():
        qualifiers.append(ranked[0])  # 1st
        qualifiers.append(ranked[1])  # 2nd
        if len(ranked) > 2:
            third_place.append(ranked[2])

    # Sort 3rd-place teams (in a full simulation we'd use pts/GD; here use random ranking)
    # In a proper sim, we'd need to track their stats too. Simplified: take first 8.
    random.shuffle(third_place)
    qualifiers.extend(third_place[:BEST_THIRD_ADVANCE])

    return qualifiers


# ──────────────────────────────────────────────
# Knockout Bracket
# ──────────────────────────────────────────────

def _build_r32_bracket(
    group_results: dict[str, list[str]],
    qualifiers: list[str],
) -> list[tuple[str, str]]:
    """
    Build the Round of 32 bracket.
    Official 2026 WC bracket pairs:
      1A vs 2B, 1C vs 2D, 1E vs 2F, 1G vs 2H, 1I vs 2J, 1K vs 2L
      + 8 best 3rd-place matchups
    """
    firsts = {g: group_results[g][0] for g in GROUPS}
    seconds = {g: group_results[g][1] for g in GROUPS}

    # Standard matchups (simplified pairing)
    pairs_fg = [
        (firsts["A"], seconds["B"]),
        (firsts["C"], seconds["D"]),
        (firsts["E"], seconds["F"]),
        (firsts["G"], seconds["H"]),
        (firsts["I"], seconds["J"]),
        (firsts["K"], seconds["L"]),
        (firsts["B"], seconds["A"]),
        (firsts["D"], seconds["C"]),
        (firsts["F"], seconds["E"]),
        (firsts["H"], seconds["G"]),
        (firsts["J"], seconds["I"]),
        (firsts["L"], seconds["K"]),
    ]

    # Add 8 best third-place teams vs TBD opponents
    third_placers = [group_results[g][2] for g in GROUPS if len(group_results[g]) > 2]
    random.shuffle(third_placers)
    thirds = third_placers[:8]

    # Pair 3rd-place qualifiers in 4 matches
    third_pairs = list(zip(thirds[::2], thirds[1::2]))

    return pairs_fg + third_pairs


def _simulate_knockout_round(
    bracket: list[tuple[str, str]],
    model,
    team_stats: pd.DataFrame,
    rankings_df: pd.DataFrame,
) -> list[str]:
    """Simulate one knockout round. Returns list of winners."""
    winners = []
    rng = np.random.default_rng()

    for home, away in bracket:
        feats = get_match_features(
            home, away, team_stats, rankings_df,
            is_neutral=1, tournament="FIFA World Cup"
        )
        probs = predict_match(model, feats)
        p_home = probs["Win"]
        p_draw = probs["Draw"]
        p_away = probs["Loss"]

        # First, determine if normal time ends in draw
        outcome = rng.choice(["home", "draw", "away"], p=[p_home, p_draw, p_away])
        if outcome == "home":
            winners.append(home)
        elif outcome == "away":
            winners.append(away)
        else:
            # Extra time: slightly reduce draw prob
            p_et_home = p_home + p_draw * 0.4
            p_et_away = p_away + p_draw * 0.4
            p_et_draw = p_draw * 0.2
            total = p_et_home + p_et_away + p_et_draw
            et_outcome = rng.choice(
                ["home", "draw", "away"],
                p=[p_et_home / total, p_et_draw / total, p_et_away / total],
            )
            if et_outcome == "home":
                winners.append(home)
            elif et_outcome == "away":
                winners.append(away)
            else:
                # Penalties: 50/50
                winners.append(rng.choice([home, away]))

    return winners


# ──────────────────────────────────────────────
# Data Loaders
# ──────────────────────────────────────────────

def _load_fixtures(live: bool) -> pd.DataFrame:
    from src.scraper import load_fixtures
    return load_fixtures(live=live)


def _load_support_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load team_stats and rankings for feature generation."""
    if TEAM_STATS_CSV.exists():
        team_stats = pd.read_csv(TEAM_STATS_CSV, parse_dates=["date"])
    else:
        log.warning("team_stats.csv not found — using empty. Run `train` first.")
        team_stats = pd.DataFrame(
            columns=["team", "date", "avg_goals_scored_5", "avg_goals_conceded_5", "win_rate_5", "draw_rate_5"]
        )

    if RANKINGS_CSV.exists():
        rankings_df = pd.read_csv(RANKINGS_CSV, parse_dates=["date"])
    else:
        rankings_df = pd.DataFrame(columns=["date", "country", "rank"])

    return team_stats, rankings_df


def _build_group_map(fixtures_df: pd.DataFrame) -> dict[str, list[str]]:
    """Extract {group: [team1, team2, team3, team4]} from fixtures."""
    group_map: dict[str, set[str]] = defaultdict(set)
    for _, row in fixtures_df.iterrows():
        g = str(row.get("group", "?"))
        group_map[g].add(str(row["home_team"]))
        group_map[g].add(str(row["away_team"]))
    return {g: sorted(list(teams)) for g, teams in group_map.items()}
