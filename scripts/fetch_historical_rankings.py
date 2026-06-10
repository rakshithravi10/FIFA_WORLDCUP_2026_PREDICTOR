import os
import sys
import pandas as pd
import requests

# Add name mapping to align with match results dataset
NAME_MAPPING = {
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Korea DPR": "North Korea",
    "Congo DR": "DR Congo",
    "Cabo Verde": "Cape Verde",
    "Cape Verde Islands": "Cape Verde",
    "Czech Republic": "Czechia",
    "Curaçao": "Curacao",
    "United Arab Emirates": "UAE",
    "Côte d'Ivoire": "Ivory Coast",
    "Türkiye": "Turkey",
    "Turkiye": "Turkey",
}

def main():
    os.makedirs("scripts", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)
    
    url_primary = "https://raw.githubusercontent.com/minguinho26/fifa_ranking/main/fifa_ranking.csv"
    url_fallback = "https://raw.githubusercontent.com/Dato-Futbol/fifa-ranking/refs/heads/master/ranking_fifa_historical.csv"
    
    print("Attempting to download from primary source...")
    try:
        response = requests.get(url_primary, timeout=15)
        if response.status_code == 200:
            print("Successfully downloaded from primary source.")
            # Save raw to temporary file first, then parse
            with open("data/raw/fifa_rankings_raw.csv", "w", encoding="utf-8") as f:
                f.write(response.text)
            df = pd.read_csv("data/raw/fifa_rankings_raw.csv")
            # If the primary source is the standard tadhgfitzgerald style:
            # columns: rank, country_full, country_abrv, total_points, previous_points, ..., rank_date
            if "rank_date" in df.columns:
                df = df.rename(columns={"rank_date": "date", "country_full": "country"})
            df = df[["date", "country", "rank", "total_points"]]
        else:
            raise Exception(f"Primary source returned HTTP {response.status_code}")
    except Exception as e:
        print(f"Primary source failed: {e}. Falling back to Dato-Futbol source...")
        response = requests.get(url_fallback, timeout=15)
        if response.status_code != 200:
            print(f"Fallback source also failed with HTTP {response.status_code}")
            sys.exit(1)
        
        print("Successfully downloaded from fallback source.")
        with open("data/raw/fifa_rankings_raw.csv", "w", encoding="utf-8") as f:
            f.write(response.text)
        
        df_raw = pd.read_csv("data/raw/fifa_rankings_raw.csv")
        
        # Parse Dato-Futbol format: team, total_points, date, id, id_num, team_short
        df = df_raw.rename(columns={"team": "country", "total_points": "total_points", "date": "date"})
        df = df[["date", "country", "total_points"]]
        
        # Clean team names
        df["country"] = df["country"].map(lambda x: NAME_MAPPING.get(x, x))
        
        # Drop duplicates or NaNs
        df = df.dropna(subset=["country", "total_points"])
        
        # Sort by date and points to calculate rank
        df = df.sort_values(by=["date", "total_points"], ascending=[True, False])
        
        # Calculate rank
        df["rank"] = df.groupby("date")["total_points"].rank(ascending=False, method="min").astype(int)
        
        # Scale total_points historically
        df["year"] = pd.to_datetime(df["date"]).dt.year
        
        def scale_points(row):
            yr = row["year"]
            pts = row["total_points"]
            if yr < 1999:
                return pts * 25.0
            elif yr <= 2005:
                return pts * 2.15
            else:
                return pts
                
        df["total_points"] = df.apply(scale_points, axis=1)
        df = df[["date", "country", "rank", "total_points"]]

    # Load existing 2026 data to merge/preserve it
    existing_path = "data/raw/fifa_rankings.csv"
    if os.path.exists(existing_path):
        df_existing = pd.read_csv(existing_path)
        # Filter existing data to keep ONLY 2026-06-01 entries (our scraped/curated ones)
        df_2026 = df_existing[df_existing["date"] == "2026-06-01"]
        print(f"Found {len(df_2026)} curated rankings for 2026-06-01 to preserve.")
        
        # Filter new historical data to not include 2026 if any
        df = df[df["date"] != "2026-06-01"]
        
        # Combine
        df_combined = pd.concat([df, df_2026], ignore_index=True)
    else:
        df_combined = df

    # Final cleanup: sort by date and rank
    df_combined = df_combined.sort_values(by=["date", "rank"], ascending=[True, True])
    df_combined.to_csv(existing_path, index=False)
    print(f"Saved {len(df_combined):,} ranking rows to {existing_path}")

if __name__ == "__main__":
    main()
