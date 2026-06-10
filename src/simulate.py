"""
simulate.py — Monte Carlo tournament bracket simulator.

Runs N complete 2026 WC simulations and aggregates probabilities.

Usage (via main.py — recommended):
    python3 main.py simulate [--n 10000] [--live] [--top 8]

Usage (direct — also works):
    python3 src/simulate.py [--n 10000] [--live] [--top 8]
"""
from __future__ import annotations

# ── Path bootstrap ─────────────────────────────────────────────────────────────
# When this file is executed directly (`python3 src/simulate.py`), Python puts
# the `src/` directory on sys.path, making `from src.xxx` fail.  We detect that
# case and insert the project root so all sibling imports resolve correctly.
import sys as _sys
from pathlib import Path as _Path
_project_root = _Path(__file__).resolve().parent.parent
if str(_project_root) not in _sys.path:
    _sys.path.insert(0, str(_project_root))
# ───────────────────────────────────────────────────────────────────────────────

import random
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.features import get_match_features
from src.train import load_baseline_model, load_weighted_model, predict_match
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
    Run N Monte Carlo simulations of the 2026 WC using two specialist models:
      • Weighted model (Draw 2×)  →  Group stage  (draws earn points)
      • Baseline model (uniform)  →  Knockout rounds (must-win, no draws)

    Parameters
    ----------
    n_simulations : int
        Number of full tournament simulations to run.
    live_fixtures : bool
        If True, scrape current live results before simulating.

    Returns
    -------
    dict mapping team name → dict of stage probabilities.
    """
    log.info("Loading fixtures and team support data …")
    fixtures_df            = _load_fixtures(live_fixtures)
    team_stats, rankings_df = _load_support_data()

    # ── Load both specialist models ─────────────────────────────────────────
    log.info("Loading models …")
    model_group    = load_weighted_model()   # Draw 2× → group stage
    model_knockout = load_baseline_model()   # uniform  → knockout rounds
    log.info("  ✔ Weighted model  (group stage)   → better draw recall (recall=0.54)")
    log.info("  ✔ Baseline model  (knockout rounds) → better win precision (acc=0.67)")

    # Identify groups and their teams
    group_map  = _build_group_map(fixtures_df)
    all_teams  = [t for teams in group_map.values() for t in teams]

    # ── Precompute pairwise probability tables (one per model) ───────────────
    log.info("Precomputing group-stage probabilities  (weighted model) …")
    prob_table_group    = _precompute_probabilities(all_teams, model_group,    team_stats, rankings_df)
    log.info("Precomputing knockout-round probabilities (baseline model) …")
    prob_table_knockout = _precompute_probabilities(all_teams, model_knockout, team_stats, rankings_df)
    log.info(f"  {len(prob_table_group):,} matchup probabilities cached per model.")

    # Counters
    stage_counts: dict[str, dict[str, int]] = {
        team: defaultdict(int) for team in all_teams
    }

    log.info(f"Running {n_simulations:,} tournament simulations …")

    # Try tqdm for a progress bar; fall back silently if not installed
    try:
        from tqdm import tqdm
        sim_iter = tqdm(range(n_simulations), desc="Simulating", unit="sim", ncols=80)
    except ImportError:
        sim_iter = range(n_simulations)

    rng = np.random.default_rng(42)

    for _ in sim_iter:
        # ── Group Stage  (weighted model) ───────────────────────────────────
        group_results: dict[str, list[str]] = {}
        group_stats:   dict[str, dict[str, dict]] = {}   # grp → {team: {pts,gd,gf}}

        for grp, teams in group_map.items():
            ranked, stats = _simulate_group_fast(
                grp, teams, fixtures_df, prob_table_group, rng
            )
            group_results[grp] = ranked
            group_stats[grp]   = stats

        # ── Determine 32 qualifiers ──
        qualifiers = _select_qualifiers(group_results, group_stats)
        qualifier_set = set(qualifiers)

        # Track group-stage exits
        for team in all_teams:
            if team not in qualifier_set:
                stage_counts[team]["exit_group"] += 1

        # ── Knockout Rounds  (baseline model) ──────────────────────────────
        # Round naming: a team that WINS a round is tagged with what they
        # now reach.  16 pairs → 8 winners reach R16, … 1 pair → 1 winner
        # wins the tournament.
        #
        # Round bracket sizes (input pairs → winners):
        #   R32 : 16 pairs → 8 reach_r16
        #   R16 :  8 pairs → 4 reach_quarters
        #   QF  :  4 pairs → 2 reach_semi
        #   SF  :  2 pairs → 2 reach_final  (both finalists)
        #   F   :  1 pair  → 1 win_tournament
        r32_bracket = _build_r32_bracket(group_results, qualifiers)

        # Stage labels for the WINNER of each round
        round_names = [
            "reach_r16",         # win R32 game  → advance to R16
            "reach_quarters",    # win R16 game  → advance to QF
            "reach_semi",        # win QF        → advance to SF
            "reach_final",       # win SF        → advance to Final
            "win_tournament",    # win Final     → champion
        ]
        current_bracket = r32_bracket

        for round_name in round_names:
            winners = _simulate_knockout_round_fast(
                current_bracket, prob_table_knockout, rng
            )
            for team in winners:
                stage_counts[team][round_name] += 1
            # Pair winners for the next round; stop when only 1 team left
            if len(winners) < 2:
                break
            current_bracket = list(zip(winners[::2], winners[1::2]))

    # ── Aggregate ──
    results: dict[str, dict[str, float]] = {}
    for team in all_teams:
        c   = stage_counts[team]
        w   = c["win_tournament"]
        fin = c["reach_final"]    + w     # finalists = final winner + runner-up
        sf  = c["reach_semi"]     + fin   # semis = finalists + those who lost in SF
        qf  = c["reach_quarters"] + sf
        r16 = c["reach_r16"]      + qf
        # All 32 qualifiers entered R32 — track that via exit_group complement
        qualified = 1 - c["exit_group"] / n_simulations
        results[team] = {
            "win_tournament": w   / n_simulations,
            "reach_final":    fin / n_simulations,
            "reach_semi":     sf  / n_simulations,
            "reach_quarters": qf  / n_simulations,
            "reach_r16":      r16 / n_simulations,
            "reach_r32":      qualified,   # = made it out of groups (entered R32)
            "exit_group":     c["exit_group"] / n_simulations,
        }

    return results


def print_simulation_results(results: dict[str, dict[str, float]], top_n: int = 32):
    """
    Pretty-print simulation results:
      1. Top-8 summary panel with probability bars
      2. Full ranked table for all teams
    """
    sorted_teams = sorted(
        results.items(), key=lambda x: x[1]["win_tournament"], reverse=True
    )

    # ── 1. Top-8 Spotlight Panel ───────────────────────────────────────────
    _print_top8_panel(sorted_teams[:8])

    # ── 2. Full Table ─────────────────────────────────────────────────────
    _print_full_table(sorted_teams[:top_n])


# ──────────────────────────────────────────────
# Display helpers
# ──────────────────────────────────────────────

_MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}
_BAR_WIDTH = 20


def _prob_bar(p: float, color: str = "green") -> str:
    filled = round(p * _BAR_WIDTH)
    return f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (_BAR_WIDTH - filled)}[/dim]"


def _print_top8_panel(top8: list[tuple[str, dict]]):
    """Render a rich panel spotlighting the top 8 contenders."""
    table = Table.grid(padding=(0, 2))
    table.add_column(justify="center", style="bold dim", width=4)   # rank/medal
    table.add_column(style="bold white", width=18)                   # team
    table.add_column(justify="right", style="bold yellow", width=7)  # win%
    table.add_column(width=_BAR_WIDTH + 2)                           # bar
    table.add_column(justify="right", style="green", width=7)        # final%
    table.add_column(justify="right", style="cyan", width=6)         # semi%

    table.add_row(
        "[bold dim]#[/bold dim]",
        "[bold dim]Team[/bold dim]",
        "[bold dim]Win 🏆[/bold dim]",
        "",
        "[bold dim]Final[/bold dim]",
        "[bold dim]Semi[/bold dim]",
    )

    for rank, (team, probs) in enumerate(top8, 1):
        medal = _MEDALS.get(rank, str(rank))
        p_win = probs["win_tournament"]
        # Colour the bar hotter for top favourites
        bar_color = "bright_yellow" if rank <= 2 else ("yellow" if rank <= 4 else "green")
        table.add_row(
            medal,
            team,
            f"{p_win * 100:.1f}%",
            _prob_bar(p_win * 4, bar_color),   # scale ×4 so 25% fills the bar
            f"{probs['reach_final'] * 100:.1f}%",
            f"{probs['reach_semi'] * 100:.1f}%",
        )

    console.print(
        Panel(
            table,
            title="[bold yellow]🏆 Top 8 Contenders — Win Probability[/bold yellow]",
            border_style="yellow",
            padding=(1, 2),
        )
    )


def _print_full_table(sorted_teams: list[tuple[str, dict]]):
    """Render the complete ranked table for all teams."""
    table = Table(
        title="📊 Full Tournament Win Probabilities — Monte Carlo (10,000 sims)",
        style="bold",
        header_style="bold magenta",
        show_lines=False,
    )
    table.add_column("Rank",        justify="center", style="dim",         width=5)
    table.add_column("Team",        style="bold white",                    width=20)
    table.add_column("Win 🏆",      justify="right",  style="bold yellow", width=8)
    table.add_column("Final",       justify="right",  style="green",       width=7)
    table.add_column("Semi",        justify="right",  style="cyan",        width=7)
    table.add_column("QF",          justify="right",  style="blue",        width=7)
    table.add_column("R16",         justify="right",  style="blue",        width=7)
    table.add_column("R32",         justify="right",  style="dim blue",    width=7)
    table.add_column("Exit Groups", justify="right",  style="red",         width=12)

    for rank, (team, probs) in enumerate(sorted_teams, 1):
        row_style = ""
        if rank == 1:
            row_style = "bold yellow"
        elif rank <= 3:
            row_style = "bold"

        table.add_row(
            _MEDALS.get(rank, str(rank)),
            team,
            f"{probs['win_tournament'] * 100:.1f}%",
            f"{probs['reach_final']    * 100:.1f}%",
            f"{probs['reach_semi']     * 100:.1f}%",
            f"{probs['reach_quarters'] * 100:.1f}%",
            f"{probs['reach_r16']      * 100:.1f}%",
            f"{probs['reach_r32']      * 100:.1f}%",
            f"{probs['exit_group']     * 100:.1f}%",
            style=row_style,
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
    proba   = model.predict_proba(feat_df)   # shape (n_pairs, 3): [P(L), P(D), P(W)]

    from src.train import calibrate_probabilities
    proba = calibrate_probabilities(proba)

    prob_table: dict[tuple[str, str], tuple[float, float, float]] = {}
    for (home, away), p in zip(pairs, proba):
        # index mapping: 0=Loss, 1=Draw, 2=Win  (from home team's perspective)
        prob_table[(home, away)] = (float(p[2]), float(p[1]), float(p[0]))  # (win, draw, loss)

    return prob_table


# ──────────────────────────────────────────────
# Group Stage
# ──────────────────────────────────────────────

def _simulate_group_fast(
    group: str,
    teams: list[str],
    fixtures_df: pd.DataFrame,
    prob_table: dict,
    rng: np.random.Generator,
) -> tuple[list[str], dict[str, dict]]:
    """
    Simulate a group stage using the precomputed probability table.

    Returns
    -------
    ranked : list[str]
        Teams sorted by pts → GD → GF (best first).
    stats  : dict[str, dict]
        Per-team {pts, gf, ga, gd} for use in 3rd-place ranking.
    """
    stats = {t: {"pts": 0, "gf": 0, "ga": 0, "gd": 0} for t in teams}
    group_fixtures = fixtures_df[fixtures_df["group"] == group]

    matchups = [(teams[i], teams[j]) for i in range(4) for j in range(i + 1, 4)]

    for home, away in matchups:
        # ── Check if the match was already played (live mode) ──
        played_row = group_fixtures[
            ((group_fixtures["home_team"] == home) & (group_fixtures["away_team"] == away)) |
            ((group_fixtures["home_team"] == away) & (group_fixtures["away_team"] == home))
        ]
        if not played_row.empty and bool(played_row.iloc[0].get("played", False)):
            row = played_row.iloc[0]
            hs  = int(row["home_score"]) if row["home_team"] == home else int(row["away_score"])
            as_ = int(row["away_score"]) if row["home_team"] == home else int(row["home_score"])
        else:
            # ── Simulate using precomputed probs ──
            p_win, p_draw, p_loss = prob_table.get((home, away), (0.35, 0.25, 0.40))
            outcome   = rng.choice(["W", "D", "L"], p=[p_win, p_draw, p_loss])
            home_xg   = max(0.3, 1.3 + (p_win - p_loss) * 1.5)
            away_xg   = max(0.3, 1.3 - (p_win - p_loss) * 1.5)
            if outcome == "W":
                hs  = max(1, rng.poisson(home_xg))
                as_ = rng.poisson(away_xg)
                if hs <= as_:
                    as_ = hs - 1
            elif outcome == "D":
                g   = rng.poisson(1.1)
                hs  = as_ = int(g)
            else:
                hs  = rng.poisson(home_xg)
                as_ = max(1, rng.poisson(away_xg))
                if as_ <= hs:
                    hs = as_ - 1

        # ── Update stats ──
        stats[home]["gf"] += hs;  stats[home]["ga"] += as_;  stats[home]["gd"] += hs - as_
        stats[away]["gf"] += as_; stats[away]["ga"] += hs;   stats[away]["gd"] += as_ - hs

        if hs > as_:
            stats[home]["pts"] += POINTS_WIN
        elif hs == as_:
            stats[home]["pts"] += POINTS_DRAW
            stats[away]["pts"] += POINTS_DRAW
        else:
            stats[away]["pts"] += POINTS_WIN

    ranked = sorted(
        teams,
        key=lambda t: (stats[t]["pts"], stats[t]["gd"], stats[t]["gf"]),
        reverse=True,
    )
    return ranked, stats


# ──────────────────────────────────────────────
# Knockout Rounds
# ──────────────────────────────────────────────

def _simulate_knockout_round_fast(
    bracket: list[tuple[str, str]],
    prob_table: dict,
    rng: np.random.Generator,
) -> list[str]:
    """
    Simulate one knockout round using precomputed probabilities.
    Draws go to extra time (reduced draw chance) then penalties (50/50).
    """
    winners = []
    for home, away in bracket:
        p_win, p_draw, p_loss = prob_table.get((home, away), (0.35, 0.25, 0.40))
        outcome = rng.choice(["home", "draw", "away"], p=[p_win, p_draw, p_loss])
        if outcome == "home":
            winners.append(home)
        elif outcome == "away":
            winners.append(away)
        else:
            # Extra time: squeeze the draw probability, then renormalise to guard
            # against floating-point precision issues before passing to rng.choice
            p_et_home = p_win  + p_draw * 0.4
            p_et_draw = p_draw * 0.2
            p_et_away = p_loss + p_draw * 0.4
            total     = p_et_home + p_et_draw + p_et_away
            et_prob   = np.array([p_et_home, p_et_draw, p_et_away], dtype=np.float64)
            et_prob  /= et_prob.sum()   # guarantee exact sum = 1.0
            et_outcome = rng.choice(["home", "draw", "away"], p=et_prob)
            if et_outcome == "home":
                winners.append(home)
            elif et_outcome == "away":
                winners.append(away)
            else:
                winners.append(rng.choice([home, away]))   # penalties
    return winners


# ──────────────────────────────────────────────
# Qualifier Selection (best 8 third-place teams)
# ──────────────────────────────────────────────

def _select_qualifiers(
    group_results: dict[str, list[str]],
    group_stats:   dict[str, dict[str, dict]],
) -> list[str]:
    """
    Select 32 teams advancing to the knockout stage:
      • Top 2 from each of the 12 groups  → 24 teams
      • Best 8 third-place finishers       →  8 teams
        (ranked by pts → GD → GF, as per official FIFA rules)

    Returns a list of 32 qualified team names.
    """
    qualifiers  = []
    third_place = []   # list of (pts, gd, gf, team_name)

    for grp, ranked in group_results.items():
        qualifiers.append(ranked[0])   # 1st
        qualifiers.append(ranked[1])   # 2nd
        if len(ranked) > 2:
            third = ranked[2]
            s = group_stats[grp][third]
            third_place.append((s["pts"], s["gd"], s["gf"], third))

    # Sort 3rd-place teams by pts → GD → GF and take the best 8
    third_place.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
    qualifiers.extend(tp[3] for tp in third_place[:BEST_THIRD_ADVANCE])

    return qualifiers


# ──────────────────────────────────────────────
# Knockout Bracket
# ──────────────────────────────────────────────

def _build_r32_bracket(
    group_results: dict[str, list[str]],
    qualifiers:    list[str],
) -> list[tuple[str, str]]:
    """
    Build the Round of 32 bracket.

    Official 2026 WC bracket (12 groups, 32 teams):
      • 12 cross-group first vs second pairs
      • 4 matches pairing the 8 best 3rd-place teams
    """
    firsts  = {g: group_results[g][0] for g in GROUPS}
    seconds = {g: group_results[g][1] for g in GROUPS}

    # Standard first-vs-second cross-group pairings
    pairs_fg = [
        (firsts["A"],  seconds["B"]),
        (firsts["C"],  seconds["D"]),
        (firsts["E"],  seconds["F"]),
        (firsts["G"],  seconds["H"]),
        (firsts["I"],  seconds["J"]),
        (firsts["K"],  seconds["L"]),
        (firsts["B"],  seconds["A"]),
        (firsts["D"],  seconds["C"]),
        (firsts["F"],  seconds["E"]),
        (firsts["H"],  seconds["G"]),
        (firsts["J"],  seconds["I"]),
        (firsts["L"],  seconds["K"]),
    ]

    # 8 best third-place qualifiers (already ranked in _select_qualifiers)
    # They appear at the end of the qualifiers list
    thirds = [t for t in qualifiers if t not in set(t for pair in pairs_fg for t in pair)]
    thirds = thirds[:8]
    # Pair them: 4 matches
    third_pairs = list(zip(thirds[::2], thirds[1::2]))

    return pairs_fg + third_pairs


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
            columns=["team", "date", "avg_goals_scored_5", "avg_goals_conceded_5",
                     "win_rate_5", "draw_rate_5"]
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


# ──────────────────────────────────────────────
# Direct-execution entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="FIFA WC 2026 Monte Carlo Simulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n",    type=int,  default=10_000, help="Number of simulations")
    parser.add_argument("--top",  type=int,  default=8,      help="Teams to show in summary")
    parser.add_argument("--live", action="store_true",        help="Scrape live results first")
    parser.add_argument("--save", action="store_true",        help="Save results to JSON")
    args = parser.parse_args()

    console.print(
        f"[bold cyan]Running {args.n:,} Monte Carlo simulations …[/bold cyan]"
    )
    results = run_simulation(n_simulations=args.n, live_fixtures=args.live)
    print_simulation_results(results, top_n=args.top)

    if args.save:
        import json, datetime
        out = f"simulation_results_{datetime.date.today()}.json"
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"[green]✓[/green] Saved → {out}")
