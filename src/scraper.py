"""
scraper.py — Fetches live 2026 World Cup results.

PRIMARY:  football-data.org v4 API  (set FOOTBALL_DATA_API_KEY env var)
FALLBACK: Seeded fixture CSV (generates group-stage schedule from draw data)

Usage (standalone):
    python -m src.scraper

Usage (via main.py):
    python main.py scrape [--live]
"""
from __future__ import annotations

import os
from typing import Optional

import pandas as pd
import requests

from src.utils import FIXTURES_CSV, get_logger

log = get_logger(__name__)

# football-data.org v4 — WC competition code
FDORG_BASE = "https://api.football-data.org/v4"
FDORG_WC_CODE = "WC"

# ──────────────────────────────────────────────
# Seeded group data (2026 WC draw — December 2023, approximate)
# Update these once official groups are confirmed / run `scrape` to pull live.
# ──────────────────────────────────────────────
_SEEDED_GROUPS: dict[str, list[str]] = {
    "A": ["USA", "Panama", "Honduras", "Bolivia"],
    "B": ["Canada", "Morocco", "Belgium", "Croatia"],
    "C": ["Mexico", "Ecuador", "Switzerland", "Cameroon"],
    "D": ["Argentina", "Chile", "Serbia", "Ivory Coast"],
    "E": ["France", "Japan", "Albania", "Nigeria"],
    "F": ["Brazil", "Colombia", "South Korea", "Saudi Arabia"],
    "G": ["Spain", "Turkey", "South Africa", "Iran"],
    "H": ["Portugal", "Uruguay", "Senegal", "Scotland"],
    "I": ["England", "Mali", "Jordan", "Venezuela"],
    "J": ["Netherlands", "Egypt", "Australia", "New Zealand"],
    "K": ["Germany", "DR Congo", "Iraq", "Denmark"],
    "L": ["Italy", "Austria", "Peru", "Uzbekistan"],
}


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def fetch_live_results(save: bool = True) -> pd.DataFrame:
    """
    Fetch live 2026 WC group-stage results from football-data.org.
    Requires FOOTBALL_DATA_API_KEY environment variable.
    Falls back to seeded fixtures if key is missing or API call fails.
    """
    api_key = os.environ.get("FOOTBALL_DATA_API_KEY", "")
    if not api_key:
        log.warning(
            "FOOTBALL_DATA_API_KEY not set. "
            "Get a free key at https://www.football-data.org/client/register "
            "and set it with: export FOOTBALL_DATA_API_KEY=<your_key>\n"
            "Falling back to seeded fixtures."
        )
        return _load_seeded_fixtures()

    log.info("Fetching live 2026 WC results from football-data.org …")
    try:
        df = _fetch_fdorg_matches(api_key)
        log.info(f"  {len(df)} fixtures, {int(df['played'].sum())} played.")
        if save:
            df.to_csv(FIXTURES_CSV, index=False)
            log.info(f"  Saved → {FIXTURES_CSV}")
        return df
    except Exception as exc:
        log.warning(f"football-data.org fetch failed ({exc}). Falling back to seeded fixtures.")
        return _load_seeded_fixtures()


def load_fixtures(live: bool = False) -> pd.DataFrame:
    """Load fixtures — fetch live if live=True, else load from disk or seed."""
    if live:
        return fetch_live_results(save=True)
    if FIXTURES_CSV.exists():
        log.info(f"Loading fixtures from {FIXTURES_CSV}")
        return pd.read_csv(FIXTURES_CSV)
    log.warning("No fixture file found — generating seeded fixtures.")
    return _load_seeded_fixtures()


# ──────────────────────────────────────────────
# football-data.org v4 API
# ──────────────────────────────────────────────

def _fetch_fdorg_matches(api_key: str) -> pd.DataFrame:
    """
    Pull all group-stage matches for the 2026 WC from football-data.org v4.

    Endpoint: GET /v4/competitions/WC/matches?stage=GROUP_STAGE
    Docs:     https://docs.football-data.org
    """
    headers = {"X-Auth-Token": api_key}
    url = f"{FDORG_BASE}/competitions/{FDORG_WC_CODE}/matches"
    params = {"stage": "GROUP_STAGE"}

    resp = requests.get(url, headers=headers, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    matches = data.get("matches", [])
    if not matches:
        raise ValueError("No matches returned from football-data.org (competition may not be available yet).")

    records = []
    for m in matches:
        home = m["homeTeam"]["name"]
        away = m["awayTeam"]["name"]
        score = m.get("score", {})
        ft = score.get("fullTime", {})
        hs = ft.get("home")
        as_ = ft.get("away")
        played = m.get("status") == "FINISHED"
        group_raw = m.get("group", "")  # e.g. "GROUP_A"
        group_letter = group_raw.replace("GROUP_", "") if group_raw else "?"
        match_date = m.get("utcDate", "")[:10] if m.get("utcDate") else None

        records.append({
            "date": match_date,
            "home_team": home,
            "away_team": away,
            "home_score": int(hs) if hs is not None else None,
            "away_score": int(as_) if as_ is not None else None,
            "group": group_letter,
            "played": played,
            "stage": "Group Stage",
            "is_neutral": 1,
        })

    return pd.DataFrame(records)


# ──────────────────────────────────────────────
# Seeded fixtures (generated from draw data)
# ──────────────────────────────────────────────

def _generate_group_matches(group: str, teams: list) -> list:
    """Standard WC round-robin: each team plays the other 3 once."""
    matchups = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    records = []
    for md_idx, (i, j) in enumerate(matchups):
        records.append({
            "date": None,
            "home_team": teams[i],
            "away_team": teams[j],
            "home_score": None,
            "away_score": None,
            "group": group,
            "matchday": (md_idx // 2) + 1,
            "played": False,
            "stage": "Group Stage",
            "is_neutral": 1,
        })
    return records


def _load_seeded_fixtures() -> pd.DataFrame:
    records = []
    for group, teams in _SEEDED_GROUPS.items():
        records.extend(_generate_group_matches(group, teams))
    df = pd.DataFrame(records)
    df.to_csv(FIXTURES_CSV, index=False)
    log.info(f"Seeded {len(df)} fixtures → {FIXTURES_CSV}")
    return df


if __name__ == "__main__":
    df = fetch_live_results(save=True)
    print(df.to_string(index=False))

