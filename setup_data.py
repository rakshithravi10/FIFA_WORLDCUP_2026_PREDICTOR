"""
setup_data.py — Download historical international football results.

DATA SOURCES
------------
Historical results (training):
  PRIMARY  → Kaggle dataset (martj42/international-football-results-from-1872-to-2017)
             Requires kaggle CLI:  pip install kaggle
             Set up credentials:  https://www.kaggle.com/docs/api
             Run:                 kaggle datasets download -d martj42/international-football-results-from-1872-to-2017

  FALLBACK → Direct download from martj42 GitHub raw file

Live 2026 results:
  football-data.org API  (free key: https://www.football-data.org/client/register)
  Set env var:  export FOOTBALL_DATA_API_KEY=<your_key>
  Then run:     python main.py scrape

Usage:
    python setup_data.py
    python setup_data.py --force   # re-download even if exists
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_RAW.mkdir(parents=True, exist_ok=True)

# Kaggle dataset slug
KAGGLE_DATASET = "martj42/international-football-results-from-1872-to-2017"

# GitHub fallback URLs (try multiple branches)
GITHUB_URLS = [
    "https://github.com/martj42/international-football/raw/HEAD/results.csv",
    "https://raw.githubusercontent.com/martj42/international-football/master/results.csv",
    "https://raw.githubusercontent.com/martj42/international-football/main/results.csv",
]
GOALSCORERS_URL = (
    "https://raw.githubusercontent.com/martj42/international-football/"
    "master/goalscorers.csv"
)

console = Console()

# ──────────────────────────────────────────────
# Approximate FIFA Rankings — June 2026
# ──────────────────────────────────────────────
# Source: FIFA World Ranking (approximate)
FIFA_RANKINGS_2026 = [
    ("Argentina", 1), ("France", 2), ("Spain", 3), ("England", 4),
    ("Brazil", 5), ("Portugal", 6), ("Belgium", 7), ("Netherlands", 8),
    ("Germany", 9), ("Italy", 10), ("Croatia", 11), ("Morocco", 12),
    ("Colombia", 13), ("USA", 14), ("Mexico", 15), ("Uruguay", 16),
    ("Japan", 17), ("Senegal", 18), ("Denmark", 19), ("Ecuador", 20),
    ("Switzerland", 21), ("South Korea", 22), ("Canada", 23), ("Iran", 24),
    ("Turkey", 25), ("Australia", 26), ("Serbia", 27), ("Poland", 28),
    ("Chile", 29), ("Venezuela", 30), ("Peru", 31), ("Saudi Arabia", 32),
    ("Egypt", 33), ("South Africa", 34), ("Nigeria", 35), ("Cameroon", 36),
    ("Ivory Coast", 37), ("Ghana", 38), ("Mali", 39), ("Senegal", 18),
    ("Albania", 40), ("Scotland", 41), ("Austria", 42), ("Hungary", 43),
    ("Jordan", 44), ("Iraq", 45), ("Panama", 46), ("Honduras", 47),
    ("Jamaica", 48), ("Bolivia", 49), ("DR Congo", 50), ("New Zealand", 51),
    ("Uzbekistan", 52), ("Mozambique", 53),
]


def run(force: bool = False):
    _download_results(force=force)
    _seed_rankings()
    _seed_fixtures()
    console.print("\n[bold green]✓ Data setup complete.[/bold green]")
    console.print("  Next: [bold]python main.py train[/bold]")


def _download_results(force: bool = False):
    out_path = DATA_RAW / "results.csv"
    if out_path.exists() and not force:
        console.print("[yellow]⚠[/yellow]  results.csv already exists (use --force to re-download).")
        return

    # ── Strategy 1: Kaggle CLI ──
    console.print("Attempting Kaggle download (kaggle CLI) …")
    if _try_kaggle_download(out_path):
        return

    # ── Strategy 2: GitHub direct download (multiple URL candidates) ──
    console.print("Kaggle unavailable. Trying GitHub direct download …")
    for url in GITHUB_URLS:
        if _try_http_download(url, out_path):
            return

    # ── All strategies failed ──
    console.print("[red]✗[/red] All download strategies failed.\n")
    console.print("  [bold]Manual option:[/bold]")
    console.print("    1. Go to https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017")
    console.print("    2. Download the ZIP and extract results.csv")
    console.print(f"    3. Place it at: {out_path}")
    sys.exit(1)


def _try_kaggle_download(out_path: Path) -> bool:
    """Attempt download via kaggle CLI. Returns True on success."""
    try:
        # Check kaggle is installed
        subprocess.run(["kaggle", "--version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        console.print("  [dim]kaggle CLI not found — skipping (pip install kaggle to enable)[/dim]")
        return False

    try:
        zip_path = DATA_RAW / "international-football-results-from-1872-to-2017.zip"
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(DATA_RAW), "--force"],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            console.print(f"  [dim]kaggle error: {result.stderr.strip()[:200]}[/dim]")
            return False

        # Unzip
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extract("results.csv", DATA_RAW)
            zip_path.unlink()

        if out_path.exists():
            df = pd.read_csv(out_path)
            console.print(f"  [green]✓[/green] results.csv — {len(df):,} matches (Kaggle) → {out_path}")
            return True
    except Exception as e:
        console.print(f"  [dim]Kaggle download error: {e}[/dim]")
    return False


def _try_http_download(url: str, out_path: Path) -> bool:
    """Try downloading results.csv directly from a URL. Returns True on success."""
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console,
    ) as progress:
        progress.add_task(f"GET {url[:60]}…", total=None)
        try:
            resp = requests.get(url, timeout=60, stream=True, allow_redirects=True)
            if resp.status_code != 200:
                return False
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    f.write(chunk)
        except requests.RequestException:
            return False

    try:
        df = pd.read_csv(out_path)
        if "home_team" not in df.columns:
            out_path.unlink(missing_ok=True)
            return False
        console.print(f"  [green]✓[/green] results.csv — {len(df):,} matches (GitHub) → {out_path}")
        return True
    except Exception:
        out_path.unlink(missing_ok=True)
        return False


def _seed_rankings():
    out_path = DATA_RAW / "fifa_rankings.csv"
    if out_path.exists():
        console.print(f"[yellow]⚠[/yellow]  fifa_rankings.csv already exists — skipping seed.")
        return

    rows = []
    for country, rank in FIFA_RANKINGS_2026:
        rows.append({"date": "2026-06-01", "country": country, "rank": rank, "total_points": 2000 - rank * 20})
    df = pd.DataFrame(rows).drop_duplicates(subset=["country"])
    df.to_csv(out_path, index=False)
    console.print(f"  [green]✓[/green] fifa_rankings.csv — {len(df)} teams seeded → {out_path}")


def _seed_fixtures():
    """Generate seeded fixtures if not already present."""
    out_path = DATA_RAW / "wc2026_fixtures.csv"
    if out_path.exists():
        console.print(f"[yellow]⚠[/yellow]  wc2026_fixtures.csv already exists — skipping seed.")
        return

    # Import scraper to generate seeded fixture list
    from src.scraper import _load_seeded_fixtures
    _load_seeded_fixtures()
    console.print(f"  [green]✓[/green] wc2026_fixtures.csv — seeded group-stage fixtures")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download and seed project data")
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    args = parser.parse_args()
    run(force=args.force)
