"""
main.py — CLI entry point for the FIFA WC 2026 Predictor.

Commands:
    scrape      Pull live 2026 results from Wikipedia
    train       Build features + train XGBoost model
    predict     Predict a single match
    simulate    Run Monte Carlo tournament simulation
    setup       Download historical results dataset
"""
import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

console = Console()

BANNER = """
[bold yellow]⚽  FIFA World Cup 2026 — Prediction System[/bold yellow]
[dim]XGBoost match predictor · Monte Carlo bracket simulator[/dim]
"""


def cmd_setup(args):
    """Download historical data and seed fixtures."""
    import setup_data
    setup_data.run(force=args.force)


def cmd_scrape(args):
    from src.scraper import fetch_live_results
    df = fetch_live_results(save=True)
    console.print(f"\n[green]✓[/green] Scraped {len(df)} fixtures ({int(df['played'].sum())} played).")


def cmd_train(args):
    from src.features import build_features
    from src.train import train

    console.print(Panel("[bold cyan]Step 1/2:[/bold cyan] Building feature matrix …", expand=False))
    features = build_features(save=True, min_year=args.min_year)

    console.print(Panel("[bold cyan]Step 2/2:[/bold cyan] Training XGBoost model …", expand=False))
    train(retune=args.retune)
    console.print("\n[bold green]✓ Training complete.[/bold green]")


def cmd_predict(args):
    from src.features import get_match_features, _load_rankings
    from src.train import load_model, predict_match
    from src.utils import RANKINGS_CSV, TEAM_STATS_CSV
    import pandas as pd

    team1 = args.team1
    team2 = args.team2

    model = load_model()

    team_stats = pd.read_csv(TEAM_STATS_CSV, parse_dates=["date"]) if TEAM_STATS_CSV.exists() else pd.DataFrame()
    rankings_df = pd.read_csv(RANKINGS_CSV, parse_dates=["date"]) if RANKINGS_CSV.exists() else pd.DataFrame(columns=["date", "country", "rank"])

    feats = get_match_features(
        team1, team2, team_stats, rankings_df,
        is_neutral=1, tournament="FIFA World Cup"
    )
    probs = predict_match(model, feats)

    console.print()
    console.print(Panel(
        f"[bold white]{team1}[/bold white]  [dim]vs[/dim]  [bold white]{team2}[/bold white]",
        title="⚽ Match Prediction",
        border_style="yellow",
    ))

    from rich.table import Table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Outcome", style="bold")
    table.add_column("Probability", justify="right")
    table.add_column("Bar", justify="left")

    outcomes = [
        (f"{team1} Win", probs["Win"], "green"),
        ("Draw", probs["Draw"], "yellow"),
        (f"{team2} Win", probs["Loss"], "red"),
    ]
    for label, p, color in outcomes:
        bar_len = int(p * 30)
        bar = f"[{color}]{'█' * bar_len}[/{color}][dim]{'░' * (30 - bar_len)}[/dim]"
        table.add_row(label, f"[bold]{p*100:.1f}%[/bold]", bar)

    console.print(table)

    # Predicted winner
    winner_label, winner_p, _ = max(outcomes, key=lambda x: x[1])
    console.print(f"\n[bold]Most likely:[/bold] {winner_label} [dim]({winner_p*100:.1f}%)[/dim]\n")


def cmd_simulate(args):
    from src.simulate import print_simulation_results, run_simulation

    console.print(Panel(
        f"Running [bold]{args.n:,}[/bold] Monte Carlo simulations … (may take 30–120 s)",
        title="🎲 Tournament Simulator",
        border_style="cyan",
    ))

    results = run_simulation(n_simulations=args.n, live_fixtures=args.live)
    print_simulation_results(results, top_n=args.top)

    if args.save:
        import json, datetime
        out_path = f"simulation_results_{datetime.date.today()}.json"
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"\n[green]✓[/green] Results saved → {out_path}")


# ──────────────────────────────────────────────
# CLI Definition
# ──────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wc2026",
        description="FIFA World Cup 2026 Prediction System",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # setup
    p_setup = sub.add_parser("setup", help="Download historical match data")
    p_setup.add_argument("--force", action="store_true", help="Re-download even if file exists")
    p_setup.set_defaults(func=cmd_setup)

    # scrape
    p_scrape = sub.add_parser("scrape", help="Scrape live 2026 WC results")
    p_scrape.set_defaults(func=cmd_scrape)

    # train
    p_train = sub.add_parser("train", help="Build features and train model")
    p_train.add_argument("--min-year", type=int, default=2000,
                         help="Earliest match year to include (default: 2000)")
    p_train.add_argument("--retune", action="store_true",
                         help="Run Optuna hyperparameter search")
    p_train.set_defaults(func=cmd_train)

    # predict
    p_pred = sub.add_parser("predict", help="Predict a single match")
    p_pred.add_argument("--team1", required=True, help="First team (e.g. Brazil)")
    p_pred.add_argument("--team2", required=True, help="Second team (e.g. France)")
    p_pred.set_defaults(func=cmd_predict)

    # simulate
    p_sim = sub.add_parser("simulate", help="Run Monte Carlo tournament simulation")
    p_sim.add_argument("--n", type=int, default=10_000, help="Number of simulations (default: 10000)")
    p_sim.add_argument("--top", type=int, default=32, help="Show top N teams (default: 32)")
    p_sim.add_argument("--live", action="store_true", help="Scrape latest results before simulating")
    p_sim.add_argument("--save", action="store_true", help="Save results to JSON")
    p_sim.set_defaults(func=cmd_simulate)

    return parser


def main():
    console.print(Panel(Text.from_markup(BANNER), border_style="yellow", padding=(0, 2)))
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
